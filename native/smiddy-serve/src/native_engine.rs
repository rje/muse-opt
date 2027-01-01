//! Dynamic in-process loader for `libsmiddy_engine.so` (Linux) / `smiddy_engine.dll` (Windows)
//! via `libloading` + pure-Rust `tokenizers` crate. Zero Python, zero ExecuTorch, zero link-time CUDA.

use crate::worker::{GenerateParams, WorkerError, WorkerEvent, WorkerStats};
use libloading::{Library, Symbol};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

#[repr(C)]
struct SmiddyEngineOpaque {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SmiddyEngineConfig {
    ptd_path: *const std::os::raw::c_char,
    max_ctx: i32,
    offload_mlps: i32,
    kv_dtype: i32,
    use_tidal: i32,
    tidal_topk: i32,
    use_draft_graph: i32,
    eos_token_id: i32,
    sam_in_tree: i32,
    tree_size: i32,
    use_pdl: i32,
    _reserved: [i32; 1],
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct SmiddyStats {
    prompt_tokens: i32,
    generated_tokens: i32,
    draft_steps: i32,
    hit_eos: i32,
    load_s: f64,
    prefill_s: f64,
    decode_s: f64,
    avg_accept: f64,
    avg_draft_ms: f64,
    avg_target_ms: f64,
    reused_prompt_tokens: i32,
    _reserved: i32,
}

const SMIDDY_SAMPLE_NO_PREFIX_CACHE: u32 = 1;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct SmiddySampleParams {
    temperature: f32,
    top_p: f32,
    top_k: i32,
    repetition_penalty: f32,
    seed: u64,
    presence_penalty: f32,
    flags: u32,
}

fn should_pass_sample_params(sp: &SmiddySampleParams) -> bool {
    sp.temperature > 0.0
        || (sp.repetition_penalty - 1.0).abs() > 1e-6
        || sp.presence_penalty.abs() > 1e-6
        || sp.flags != 0
}

fn should_build_shortlist(ptd_path: &Path, tokenizer: &Tokenizer) -> bool {
    if tokenizer.get_vocab_size(false) > 202_048 {
        return false;
    }
    let cfg_path = if ptd_path.is_dir() {
        ptd_path.join("config.json")
    } else if let Some(parent) = ptd_path.parent() {
        parent.join("config.json")
    } else {
        return true;
    };
    let Ok(raw) = std::fs::read_to_string(cfg_path) else {
        return true;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return true;
    };
    let mtype = val
        .get("model_type")
        .or_else(|| val.get("text_config").and_then(|tc| tc.get("model_type")))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    mtype.is_empty() || mtype.starts_with("muse_glimmer")
}

type TokenCb = extern "C" fn(token_id: i32, user_data: *mut std::ffi::c_void) -> i32;
type FnDefaultConfig = unsafe extern "C" fn(*const std::os::raw::c_char) -> SmiddyEngineConfig;
type FnCreate = unsafe extern "C" fn(*const SmiddyEngineConfig, *mut std::os::raw::c_char, usize) -> *mut SmiddyEngineOpaque;
type FnCreateWithShortlist = unsafe extern "C" fn(
    *const SmiddyEngineConfig,
    *const i32,
    i32,
    *mut std::os::raw::c_char,
    usize,
) -> *mut SmiddyEngineOpaque;
type FnCreateEx = unsafe extern "C" fn(
    *const SmiddyEngineConfig,
    *const i32,
    i32,
    *const i32,
    *const i32,
    i32,
    *mut std::os::raw::c_char,
    usize,
) -> *mut SmiddyEngineOpaque;
type FnGenerateSampled = unsafe extern "C" fn(
    *mut SmiddyEngineOpaque,
    *const i32,
    i32,
    i32,
    i32,
    *const SmiddySampleParams,
    Option<TokenCb>,
    *mut std::ffi::c_void,
    *mut SmiddyStats,
    *mut std::os::raw::c_char,
    usize,
) -> i32;
type FnSamIngest = unsafe extern "C" fn(*mut SmiddyEngineOpaque, *const i32, i32, i32) -> i64;
type FnSamClear = unsafe extern "C" fn(*mut SmiddyEngineOpaque);
type FnSetKvRamMb = unsafe extern "C" fn(*mut SmiddyEngineOpaque, usize);
type FnDestroy = unsafe extern "C" fn(*mut SmiddyEngineOpaque);
type FnLoadVision = unsafe extern "C" fn(
    *mut SmiddyEngineOpaque,
    *const std::os::raw::c_char,
    i32,
    i32,
    *mut std::os::raw::c_char,
    usize,
) -> i32;
type FnLoadVisionArchive = unsafe extern "C" fn(
    *mut SmiddyEngineOpaque,
    *const std::os::raw::c_char,
    *const std::os::raw::c_char,
    i32,
    i32,
    *mut std::os::raw::c_char,
    usize,
) -> i32;
type FnGenerateVision = unsafe extern "C" fn(
    *mut SmiddyEngineOpaque,
    *const i32,
    i32,
    *const *const u8,
    *const i32,
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    *const SmiddySampleParams,
    Option<TokenCb>,
    *mut std::ffi::c_void,
    *mut SmiddyStats,
    *mut std::os::raw::c_char,
    usize,
) -> i32;

pub struct NativeEngineOptions {
    pub lib_path: std::path::PathBuf,
    pub ptd_path: std::path::PathBuf,
    pub tokenizer_path: std::path::PathBuf,
    pub vision_path: Option<std::path::PathBuf>,
    pub pos_embed_path: Option<std::path::PathBuf>,
    pub vision_keep_on_host: bool,
    pub max_ctx: i32,
    pub offload_mlps: i32,
    pub kv_dtype: i32,
    pub use_tidal: bool,
    pub tidal_topk: i32,
    pub tree_size: i32,
    pub sam_in_tree: bool,
    pub use_pdl: bool,
    pub kv_cache_ram_mb: usize,
    pub gpu_devices: Vec<i32>,
    pub gpu_layer_counts: Vec<i32>,
}

struct Handle {
    ptr: *mut SmiddyEngineOpaque,
    lib: Library,
}

// SAFETY: Access to `Handle::ptr` is strictly serialized via `Mutex<Option<Handle>>`, and the
// underlying C API holds no thread-local CUDA state required to remain pinned to the creator thread.
unsafe impl Send for Handle {}

/// Incremental O(1) decoder that preserves special control tokens verbatim for `StreamParser`.
///
/// The Rust `tokenizers` crate omits `special=true` tokens during `decode(..., false)` on
/// Glimmer 1.5's added vocabulary (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, etc.).
/// Keeps only a bounded sliding window (normally 1–2 tokens, growing only while waiting for
/// an incomplete multi-token UTF-8 sequence) so per-token decode cost stays strictly O(1) even
/// on 4K-token reasoning or code-edit blocks.
struct SpecialAwareDecoder {
    tokenizer: Arc<Tokenizer>,
    special_map: Arc<HashMap<u32, String>>,
    window_ids: Vec<u32>,
    anchor_bytes: usize,
}

impl SpecialAwareDecoder {
    fn new(tokenizer: Arc<Tokenizer>, special_map: Arc<HashMap<u32, String>>) -> Self {
        Self {
            tokenizer,
            special_map,
            window_ids: Vec::with_capacity(8),
            anchor_bytes: 0,
        }
    }

    fn build_special_map(tokenizer: &Tokenizer) -> HashMap<u32, String> {
        let mut map = HashMap::new();
        for (tok, &id) in tokenizer.get_added_vocabulary().get_vocab() {
            let is_proto = matches!(
                tok.as_str(),
                "<think>"
                    | "</think>"
                    | "<tool_call>"
                    | "</tool_call>"
                    | "<|im_start|>"
                    | "<|im_end|>"
                    | "<|endoftext|>"
                    | "<|channel>"
                    | "<channel|>"
                    | "<|tool>"
                    | "<tool|>"
                    | "<|tool_call>"
                    | "<tool_call|>"
                    | "<|tool_response>"
                    | "<tool_response|>"
                    | "<|\"|>"
                    | "<|turn>"
                    | "<turn|>"
                    | "<|think|>"
                    | "<eos>"
                    | "<bos>"
            );
            if id >= 200_000 || is_proto {
                map.insert(id, tok.clone());
            }
        }
        // Guarantee Glimmer protocol delimiters exist even on minimal test tokenizers,
        // without clobbering real BPE vocabulary IDs on >200K-vocab models (Qwen4/Gemma4).
        if tokenizer.get_vocab_size(false) <= 200_000 {
            for (id, tok) in [
                (200_000u32, "<|begin_of_text|>"),
                (200_001, "<|end_of_text|>"),
                (200_007, "<|eom|>"),
                (200_008, "<|eot|>"),
                (200_022, "<|start|>"),
                (200_023, "<|message|>"),
            ] {
                if tokenizer.id_to_token(id).is_none() {
                    map.entry(id).or_insert_with(|| tok.to_string());
                }
            }
        }
        map
    }

    fn slide_window_keep_last(&mut self, token_id: u32) {
        self.window_ids.clear();
        self.window_ids.push(token_id);
        self.anchor_bytes = self
            .tokenizer
            .decode(&self.window_ids, true)
            .map(|s| s.len())
            .unwrap_or(0);
    }

    fn push(&mut self, token_id: u32) -> Option<String> {
        if let Some(special) = self.special_map.get(&token_id) {
            let mut out = String::new();
            if !self.window_ids.is_empty() {
                if let Ok(full) = self.tokenizer.decode(&self.window_ids, true) {
                    if full.len() > self.anchor_bytes && full.is_char_boundary(self.anchor_bytes) {
                        out.push_str(&full[self.anchor_bytes..]);
                    }
                }
                self.window_ids.clear();
                self.anchor_bytes = 0;
            }
            out.push_str(special);
            return Some(out);
        }

        self.window_ids.push(token_id);
        if let Ok(full) = self.tokenizer.decode(&self.window_ids, true) {
            if full.len() > self.anchor_bytes && full.is_char_boundary(self.anchor_bytes) {
                let delta = full[self.anchor_bytes..].to_string();
                // Avoid flushing a trailing U+FFFD replacement char produced by an incomplete
                // multi-token UTF-8 byte sequence (e.g. emoji split across BPE tokens).
                if !delta.ends_with('\u{FFFD}') {
                    self.slide_window_keep_last(token_id);
                    return Some(delta);
                }
            }
        }
        // Safety cap if an invalid lone byte token never completes.
        if self.window_ids.len() > 16 {
            self.slide_window_keep_last(token_id);
        }
        None
    }

    fn flush(&mut self) -> Option<String> {
        if self.window_ids.is_empty() {
            return None;
        }
        let res = self.tokenizer.decode(&self.window_ids, true).ok().and_then(|full| {
            if full.len() > self.anchor_bytes && full.is_char_boundary(self.anchor_bytes) {
                Some(full[self.anchor_bytes..].to_string())
            } else {
                None
            }
        });
        self.window_ids.clear();
        self.anchor_bytes = 0;
        res
    }
}

const EOS_TOKEN_TEXT: u32 = 200_001; // <|end_of_text|>
const EOS_TOKEN_TURN: u32 = 200_008; // <|eot|>

fn extract_eos_ids_from_value(val: &serde_json::Value) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    match val {
        serde_json::Value::Number(n) => {
            if let Some(id) = n.as_u64().and_then(|v| u32::try_from(v).ok()) {
                ids.push(id);
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                if let Some(id) = item.as_u64().and_then(|v| u32::try_from(v).ok()) {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
            }
        }
        _ => {}
    }
    ids
}

/// Loads `eos_token_id` (single integer or array of integers) from `generation_config.json`,
/// `config.json` (`eos_token_id` / `text_config.eos_token_id`), or `tokenizer_config.json`
/// (`eos_token`) beside the model/tokenizer, falling back to Glimmer's `[200001, 200008]`.
fn load_eos_token_ids(
    ptd_path: &Path,
    tokenizer_path: &Path,
    tokenizer: Option<&Tokenizer>,
) -> Vec<u32> {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if ptd_path.is_dir() {
        dirs.push(ptd_path.to_path_buf());
    } else if let Some(parent) = ptd_path.parent() {
        dirs.push(parent.to_path_buf());
    }
    if let Some(parent) = tokenizer_path.parent() {
        let p = parent.to_path_buf();
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    for dir in &dirs {
        let Ok(raw) = std::fs::read_to_string(dir.join("generation_config.json")) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        if let Some(ev) = val.get("eos_token_id") {
            let ids = extract_eos_ids_from_value(ev);
            if !ids.is_empty() {
                return ids;
            }
        }
    }
    for dir in &dirs {
        let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        for ev in [
            val.get("eos_token_id"),
            val.get("text_config").and_then(|tc| tc.get("eos_token_id")),
        ]
        .into_iter()
        .flatten()
        {
            let ids = extract_eos_ids_from_value(ev);
            if !ids.is_empty() {
                return ids;
            }
        }
    }
    if let Some(tok) = tokenizer {
        for dir in &dirs {
            let Ok(raw) = std::fs::read_to_string(dir.join("tokenizer_config.json")) else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
                continue;
            };
            let eos_str = val.get("eos_token").and_then(|v| {
                v.as_str()
                    .or_else(|| v.get("content").and_then(|c| c.as_str()))
            });
            if let Some(s) = eos_str {
                if let Some(id) = tok.token_to_id(s) {
                    return vec![id];
                }
            }
        }
    }
    vec![EOS_TOKEN_TEXT, EOS_TOKEN_TURN]
}

struct CallbackState {
    decoder: SpecialAwareDecoder,
    tx: mpsc::Sender<WorkerEvent>,
    cancelled: Arc<AtomicBool>,
    stop_eos: bool,
    eos_token_ids: Vec<u32>,
    stop: Vec<String>,
    accum_text: String,
    emitted_len: usize,
    hit_stop: bool,
    hit_eos: bool,
}

fn emit_delta(st: &mut CallbackState, delta: String) -> i32 {
    if delta.is_empty() {
        return 0;
    }
    if !st.stop.is_empty() {
        let prev_len = st.accum_text.len();
        st.accum_text.push_str(&delta);
        let max_stop = st.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut scan_start = prev_len.saturating_sub(max_stop);
        while scan_start > 0 && !st.accum_text.is_char_boundary(scan_start) {
            scan_start -= 1;
        }
        let hay = &st.accum_text[scan_start..];
        if let Some(rel_pos) = st
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| hay.find(s.as_str()))
            .min()
        {
            let pos = scan_start + rel_pos;
            st.hit_stop = true;
            if pos > st.emitted_len && st.accum_text.is_char_boundary(pos) {
                let prefix = st.accum_text[st.emitted_len..pos].to_string();
                st.emitted_len = pos;
                if !prefix.is_empty() {
                    let _ = st.tx.blocking_send(WorkerEvent::Token(prefix));
                }
            }
            return 1;
        }
        // Hold back up to `max_stop - 1` bytes so partial stop-sequence prefixes never leak.
        let keep = max_stop.saturating_sub(1);
        let mut safe_end = st.accum_text.len().saturating_sub(keep);
        while safe_end > st.emitted_len && !st.accum_text.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        if safe_end > st.emitted_len {
            let chunk = st.accum_text[st.emitted_len..safe_end].to_string();
            st.emitted_len = safe_end;
            if st.tx.blocking_send(WorkerEvent::Token(chunk)).is_err() {
                st.cancelled.store(true, Ordering::Relaxed);
                return 1;
            }
        }
        return 0;
    }
    if st.tx.blocking_send(WorkerEvent::Token(delta)).is_err() {
        st.cancelled.store(true, Ordering::Relaxed);
        return 1;
    }
    0
}

fn flush_stop_holdback(st: &mut CallbackState) {
    if !st.stop.is_empty() && !st.hit_stop && st.emitted_len < st.accum_text.len() {
        let tail = st.accum_text[st.emitted_len..].to_string();
        st.emitted_len = st.accum_text.len();
        if !tail.is_empty() {
            let _ = st.tx.blocking_send(WorkerEvent::Token(tail));
        }
    }
}

extern "C" fn on_token_cb(token_id: i32, user_data: *mut std::ffi::c_void) -> i32 {
    // SAFETY: `user_data` points to `CallbackState` on the synchronous caller's stack.
    let st = unsafe { &mut *(user_data as *mut CallbackState) };
    if st.cancelled.load(Ordering::Relaxed) {
        return 1;
    }
    if token_id < 0 {
        return 0;
    }
    let tid = token_id as u32;
    if st.stop_eos && st.eos_token_ids.contains(&tid) {
        if let Some(tail) = st.decoder.flush() {
            let _ = emit_delta(st, tail);
        }
        st.hit_eos = true;
        return 1;
    }
    if let Some(delta) = st.decoder.push(tid) {
        return emit_delta(st, delta);
    }
    0
}

pub struct NativeEngine {
    handle: Mutex<Option<Handle>>,
    tokenizer: Arc<Tokenizer>,
    special_map: Arc<HashMap<u32, String>>,
    eos_token_ids: Arc<Vec<u32>>,
    max_ctx: i32,
    has_vision: AtomicBool,
    healthy: AtomicBool,
    next_id: AtomicU64,
    active_cancel: Mutex<HashMap<u64, Arc<AtomicBool>>>,
}

impl Drop for NativeEngine {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.handle.lock() {
            if let Some(h) = guard.take() {
                unsafe {
                    if let Ok(destroy) = h.lib.get::<FnDestroy>(b"smiddy_engine_destroy\0") {
                        destroy(h.ptr);
                    }
                }
                drop(h.lib);
            }
        }
    }
}

/// Collects decoded ASCII plus common typography/punctuation and added/control tokens
/// (`200000..202048`) for the zero-extra-VRAM lossless split `lm_head` fast path.
/// Non-ASCII outputs automatically fall back to the full vocabulary inside the engine.
fn build_ascii_special_shortlist(tokenizer: &Tokenizer) -> Vec<i32> {
    let is_extra = |c: char| {
        matches!(
            c,
            '–' | '—'
                | '…'
                | '‘'
                | '’'
                | '“'
                | '”'
                | '•'
                | '·'
                | '×'
                | '÷'
                | '±'
                | '≤'
                | '≥'
                | '≠'
                | '→'
                | '←'
                | '↔'
                | '≈'
                | '°'
                | '§'
                | '©'
                | '®'
                | '™'
        )
    };
    let mut ids: Vec<i32> = (0u32..200_000u32)
        .filter_map(|id| {
            let s = tokenizer.decode(&[id], false).ok()?;
            if !s.is_empty() && s.chars().all(|c| (c as u32) < 128 || is_extra(c)) {
                Some(id as i32)
            } else {
                None
            }
        })
        .collect();
    ids.extend(200_000i32..202_048i32);
    ids
}

impl NativeEngine {
    pub fn load(opts: NativeEngineOptions) -> Result<Arc<Self>, WorkerError> {
        let tokenizer = Tokenizer::from_file(&opts.tokenizer_path)
            .map_err(|e| WorkerError::StartupFailed(format!("tokenizer load failed: {e}")))?;
        let c_ptd = CString::new(opts.ptd_path.to_string_lossy().as_bytes())
            .map_err(|e| WorkerError::StartupFailed(format!("invalid ptd path: {e}")))?;
        let mut err_buf = vec![0i8; 512];

        // SAFETY: Loading the user-configured shared library implementing `smiddy_engine_c.h`.
        let (lib, ptr) = unsafe {
            let lib = Library::new(&opts.lib_path).map_err(|e| {
                WorkerError::StartupFailed(format!(
                    "failed to load {}: {e}",
                    opts.lib_path.display()
                ))
            })?;
            let default_cfg: Symbol<FnDefaultConfig> = lib
                .get(b"smiddy_default_config\0")
                .map_err(|e| WorkerError::StartupFailed(format!("missing symbol: {e}")))?;
            let create: Symbol<FnCreate> = lib
                .get(b"smiddy_engine_create\0")
                .map_err(|e| WorkerError::StartupFailed(format!("missing symbol: {e}")))?;

            let mut cfg = default_cfg(c_ptd.as_ptr());
            cfg.max_ctx = opts.max_ctx;
            cfg.offload_mlps = opts.offload_mlps;
            cfg.kv_dtype = opts.kv_dtype;
            cfg.use_tidal = if opts.use_tidal { 1 } else { 0 };
            cfg.tidal_topk = opts.tidal_topk;
            cfg.tree_size = match opts.tree_size {
                64 => 64,
                32 => 32,
                _ => 16,
            };
            cfg.sam_in_tree = if opts.sam_in_tree { 1 } else { 0 };
            cfg.use_pdl = if opts.use_pdl { 1 } else { 0 };

            let needs_shortlist = should_build_shortlist(&opts.ptd_path, &tokenizer);
            let shortlist = if needs_shortlist {
                build_ascii_special_shortlist(&tokenizer)
            } else {
                Vec::new()
            };
            let (sl_ptr, sl_len) = if shortlist.len() >= 1_024 && shortlist.len() < 202_048 {
                (shortlist.as_ptr(), shortlist.len() as i32)
            } else {
                (std::ptr::null(), 0)
            };
            let multi_gpu = opts.gpu_devices.len() > 1;
            let lc_ptr = if opts.gpu_layer_counts.len() == opts.gpu_devices.len() && multi_gpu {
                opts.gpu_layer_counts.as_ptr()
            } else {
                std::ptr::null()
            };
            let ptr = if let Ok(create_ex) = lib.get::<FnCreateEx>(b"smiddy_engine_create_ex\0") {
                create_ex(
                    &cfg,
                    sl_ptr,
                    sl_len,
                    if opts.gpu_devices.is_empty() {
                        std::ptr::null()
                    } else {
                        opts.gpu_devices.as_ptr()
                    },
                    lc_ptr,
                    opts.gpu_devices.len() as i32,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            } else if multi_gpu {
                return Err(WorkerError::StartupFailed(
                    "loaded libsmiddy_engine lacks smiddy_engine_create_ex required for multi-GPU --gpu-split".into(),
                ));
            } else if sl_len > 0 {
                if let Ok(create_sl) =
                    lib.get::<FnCreateWithShortlist>(b"smiddy_engine_create_with_shortlist\0")
                {
                    create_sl(
                        &cfg,
                        sl_ptr,
                        sl_len,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                } else {
                    create(&cfg, err_buf.as_mut_ptr(), err_buf.len())
                }
            } else {
                create(&cfg, err_buf.as_mut_ptr(), err_buf.len())
            };
            if ptr.is_null() {
                let msg = CStr::from_ptr(err_buf.as_ptr()).to_string_lossy().into_owned();
                return Err(WorkerError::StartupFailed(msg));
            }
            if let Ok(set_kv_ram) = lib.get::<FnSetKvRamMb>(b"smiddy_engine_set_kv_ram_mb\0") {
                set_kv_ram(ptr, opts.kv_cache_ram_mb);
            }
            (lib, ptr)
        };

        let mut has_vision = false;
        let want_vision = opts.vision_path.is_some() || opts.pos_embed_path.as_ref().is_some_and(|p| p.is_file());
        if want_vision {
            let c_vis = opts
                .vision_path
                .as_ref()
                .map(|p| CString::new(p.to_string_lossy().as_bytes()))
                .transpose()
                .map_err(|e| WorkerError::StartupFailed(format!("invalid vision path: {e}")))?;
            let c_pos = opts
                .pos_embed_path
                .as_ref()
                .filter(|p| p.is_file())
                .map(|p| CString::new(p.to_string_lossy().as_bytes()))
                .transpose()
                .map_err(|e| WorkerError::StartupFailed(format!("invalid pos_embed path: {e}")))?;
            let keep_host = if opts.vision_keep_on_host { 1 } else { 0 };
            unsafe {
                let rc = if let Ok(load_vis_ar) =
                    lib.get::<FnLoadVisionArchive>(b"smiddy_engine_load_vision_archive\0")
                {
                    load_vis_ar(
                        ptr,
                        c_vis.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                        c_pos.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                        -1,
                        keep_host,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                } else if let (Some(cp), Ok(load_vis)) =
                    (c_pos.as_ref(), lib.get::<FnLoadVision>(b"smiddy_engine_load_vision\0"))
                {
                    load_vis(
                        ptr,
                        cp.as_ptr(),
                        1,
                        keep_host,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                } else {
                    return Err(WorkerError::StartupFailed(
                        "loaded libsmiddy_engine lacks smiddy_engine_load_vision_archive".into(),
                    ));
                };
                if rc == 0 {
                    has_vision = true;
                } else {
                    let msg = CStr::from_ptr(err_buf.as_ptr()).to_string_lossy().into_owned();
                    return Err(WorkerError::StartupFailed(format!("vision load failed: {msg}")));
                }
            }
        }

        let special_map = Arc::new(SpecialAwareDecoder::build_special_map(&tokenizer));
        let eos_token_ids = Arc::new(load_eos_token_ids(
            &opts.ptd_path,
            &opts.tokenizer_path,
            Some(&tokenizer),
        ));
        Ok(Arc::new(Self {
            handle: Mutex::new(Some(Handle { ptr, lib })),
            tokenizer: Arc::new(tokenizer),
            special_map,
            eos_token_ids,
            max_ctx: opts.max_ctx,
            has_vision: AtomicBool::new(has_vision),
            healthy: AtomicBool::new(true),
            next_id: AtomicU64::new(1),
            active_cancel: Mutex::new(HashMap::new()),
        }))
    }

    pub fn has_vision(&self) -> bool {
        self.has_vision.load(Ordering::SeqCst)
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::SeqCst)
    }

    pub fn generate(
        self: &Arc<Self>,
        params: GenerateParams,
    ) -> Result<(u64, mpsc::Receiver<WorkerEvent>), WorkerError> {
        if !self.is_healthy() {
            return Err(WorkerError::Disconnected);
        }
        struct DecodedImage {
            rgb: Vec<u8>,
            h: i32,
            w: i32,
            insert_pos: i32,
        }
        let mut prompt_ids: Vec<i32> = Vec::new();
        let mut images: Vec<DecodedImage> = Vec::new();
        if let Some(segments) = params.prompt_segments.as_ref() {
            use base64::Engine as _;
            for seg in segments {
                if let Some(txt) = seg.get("text").and_then(|v| v.as_str()) {
                    let enc = self.tokenizer.encode(txt, false).map_err(|e| WorkerError::Remote {
                        code: "tokenize_error".into(),
                        message: e.to_string(),
                    })?;
                    prompt_ids.extend(enc.get_ids().iter().map(|&id| id as i32));
                } else if let Some(img_obj) = seg.get("image") {
                    let b64 = img_obj
                        .get("data")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| WorkerError::Remote {
                            code: "invalid_image".into(),
                            message: "image segment missing base64 data".into(),
                        })?;
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(b64)
                        .map_err(|e| WorkerError::Remote {
                            code: "invalid_image".into(),
                            message: format!("base64 decode failed: {e}"),
                        })?;
                    let dyn_img = image::load_from_memory(&bytes).map_err(|e| WorkerError::Remote {
                        code: "invalid_image".into(),
                        message: format!("image decode failed: {e}"),
                    })?;
                    let rgb_img = dyn_img.to_rgb8();
                    let (w, h) = rgb_img.dimensions();
                    images.push(DecodedImage {
                        rgb: rgb_img.into_raw(),
                        h: h as i32,
                        w: w as i32,
                        insert_pos: prompt_ids.len() as i32,
                    });
                }
            }
        } else {
            let prompt = params.prompt.unwrap_or_default();
            let enc = self
                .tokenizer
                .encode(prompt.as_str(), false)
                .map_err(|e| WorkerError::Remote {
                    code: "tokenize_error".into(),
                    message: e.to_string(),
                })?;
            prompt_ids = enc.get_ids().iter().map(|&id| id as i32).collect();
        }
        if prompt_ids.is_empty() && images.is_empty() {
            return Err(WorkerError::Remote {
                code: "empty_prompt".into(),
                message: "encoded prompt is empty".into(),
            });
        }

        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(256);
        let cancelled = Arc::new(AtomicBool::new(false));
        if let Ok(mut ac) = self.active_cancel.lock() {
            ac.insert(id, cancelled.clone());
        }

        let engine = self.clone();
        let tokenizer = self.tokenizer.clone();
        let special_map = self.special_map.clone();
        let eos_token_ids = self.eos_token_ids.clone();
        let max_new = resolve_max_new_tokens(params.max_new_tokens, self.max_ctx, prompt_ids.len());
        let stop_eos = if params.ignore_eos { 0 } else { 1 };
        let stop = params.stop;
        let sample_params = SmiddySampleParams {
            temperature: params.temperature.max(0.0) as f32,
            top_p: params.top_p.unwrap_or(1.0) as f32,
            top_k: params.top_k.unwrap_or(0),
            repetition_penalty: params.repetition_penalty.unwrap_or(1.0) as f32,
            seed: params.seed.unwrap_or(0),
            presence_penalty: params.presence_penalty.unwrap_or(0.0) as f32,
            flags: if params.prefix_cache {
                0
            } else {
                SMIDDY_SAMPLE_NO_PREFIX_CACHE
            },
        };
        let pass_sample = should_pass_sample_params(&sample_params);

        tokio::task::spawn_blocking(move || {
            struct CancelGuard {
                engine: Arc<NativeEngine>,
                id: u64,
            }
            impl Drop for CancelGuard {
                fn drop(&mut self) {
                    if let Ok(mut ac) = self.engine.active_cancel.lock() {
                        ac.remove(&self.id);
                    }
                }
            }
            let _cancel_guard = CancelGuard {
                engine: engine.clone(),
                id,
            };
            let t0 = Instant::now();
            let mut cb_state = CallbackState {
                decoder: SpecialAwareDecoder::new(tokenizer, special_map),
                tx: tx.clone(),
                cancelled: cancelled.clone(),
                stop_eos: stop_eos != 0,
                eos_token_ids: (*eos_token_ids).clone(),
                stop,
                accum_text: String::new(),
                emitted_len: 0,
                hit_stop: false,
                hit_eos: false,
            };
            let mut stats = SmiddyStats::default();
            let mut err_buf = vec![0i8; 512];
            let rc = {
                let guard = engine.handle.lock().unwrap();
                let Some(h) = guard.as_ref() else {
                    let _ = tx.blocking_send(WorkerEvent::Error {
                        code: "worker_disconnected".into(),
                        message: "native engine shut down".into(),
                    });
                    return;
                };
                unsafe {
                    if !images.is_empty() {
                        let gen_vis: Symbol<FnGenerateVision> = match h.lib.get(b"smiddy_engine_generate_vision\0") {
                            Ok(s) => s,
                            Err(e) => {
                                let _ = tx.blocking_send(WorkerEvent::Error {
                                    code: "missing_symbol".into(),
                                    message: e.to_string(),
                                });
                                return;
                            }
                        };
                        let ptrs: Vec<*const u8> = images.iter().map(|im| im.rgb.as_ptr()).collect();
                        let hs: Vec<i32> = images.iter().map(|im| im.h).collect();
                        let ws: Vec<i32> = images.iter().map(|im| im.w).collect();
                        let ipos: Vec<i32> = images.iter().map(|im| im.insert_pos).collect();
                        gen_vis(
                            h.ptr,
                            prompt_ids.as_ptr(),
                            prompt_ids.len() as i32,
                            ptrs.as_ptr(),
                            hs.as_ptr(),
                            ws.as_ptr(),
                            ipos.as_ptr(),
                            images.len() as i32,
                            4096,
                            max_new,
                            stop_eos,
                            if pass_sample {
                                &sample_params
                            } else {
                                std::ptr::null()
                            },
                            Some(on_token_cb),
                            (&mut cb_state as *mut CallbackState).cast(),
                            &mut stats,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    } else {
                        let gen_fn: Symbol<FnGenerateSampled> = match h.lib.get(b"smiddy_engine_generate_sampled\0") {
                            Ok(s) => s,
                            Err(e) => {
                                let _ = tx.blocking_send(WorkerEvent::Error {
                                    code: "missing_symbol".into(),
                                    message: e.to_string(),
                                });
                                return;
                            }
                        };
                        gen_fn(
                            h.ptr,
                            prompt_ids.as_ptr(),
                            prompt_ids.len() as i32,
                            max_new,
                            stop_eos,
                            if pass_sample {
                                &sample_params
                            } else {
                                std::ptr::null()
                            },
                            Some(on_token_cb),
                            (&mut cb_state as *mut CallbackState).cast(),
                            &mut stats,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    }
                }
            };
            drop(_cancel_guard);
            if rc != 0 {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()).to_string_lossy().into_owned() };
                let code = if rc == -2 || msg.contains("exceeds configured max_ctx") {
                    "context_length_exceeded"
                } else {
                    "native_error"
                };
                let _ = tx.blocking_send(WorkerEvent::Error {
                    code: code.into(),
                    message: msg,
                });
                return;
            }
            if !cancelled.load(Ordering::Relaxed) && !cb_state.hit_stop && !cb_state.hit_eos {
                if let Some(tail) = cb_state.decoder.flush() {
                    let _ = emit_delta(&mut cb_state, tail);
                }
            }
            if !cancelled.load(Ordering::Relaxed) {
                flush_stop_holdback(&mut cb_state);
            }
            let was_cancelled = cancelled.load(Ordering::Relaxed);
            let finish_reason = if was_cancelled || cb_state.hit_stop || cb_state.hit_eos || stats.hit_eos != 0 {
                "stop"
            } else {
                "length"
            };
            let prefill_ms = stats.prefill_s * 1000.0;
            let decode_ms = stats.decode_s * 1000.0;
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let reused = stats.reused_prompt_tokens.max(0) as u64;
            let prompt_u64 = stats.prompt_tokens.max(0) as u64;
            let _ = tx.blocking_send(WorkerEvent::Done(WorkerStats {
                finish_reason: finish_reason.into(),
                cancelled: was_cancelled,
                prompt_tokens: prompt_u64,
                completion_tokens: stats.generated_tokens.max(0) as u64,
                reused_prompt_tokens: reused,
                prefilled_prompt_tokens: prompt_u64.saturating_sub(reused),
                prefill_ms,
                decode_ms,
                total_ms,
                prefill_tok_s: if stats.prefill_s > 1e-6 {
                    prompt_u64.saturating_sub(reused) as f64 / stats.prefill_s
                } else {
                    0.0
                },
                decode_tok_s: if stats.decode_s > 1e-6 {
                    (stats.generated_tokens.saturating_sub(1)) as f64 / stats.decode_s
                } else {
                    0.0
                },
            }));
        });

        Ok((id, rx))
    }

    pub fn cancel(&self, target_id: u64) {
        if let Ok(ac) = self.active_cancel.lock() {
            if let Some(flag) = ac.get(&target_id) {
                flag.store(true, Ordering::Relaxed);
            }
        }
    }

    pub fn sam_ingest(&self, texts: &[String], reset: bool) -> Result<i64, String> {
        let guard = self.handle.lock().map_err(|_| "engine lock poisoned".to_string())?;
        let Some(h) = guard.as_ref() else {
            return Err("engine is shut down".into());
        };
        let ingest: Symbol<FnSamIngest> = unsafe {
            h.lib
                .get(b"smiddy_engine_sam_ingest\0")
                .map_err(|e| format!("engine missing smiddy_engine_sam_ingest: {e}"))?
        };
        let mut total = 0i64;
        for (idx, txt) in texts.iter().enumerate() {
            let enc = self
                .tokenizer
                .encode(txt.as_str(), false)
                .map_err(|e| format!("tokenize failed: {e}"))?;
            let ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
            let do_reset = if reset && idx == 0 { 1 } else { 0 };
            let rc = unsafe { ingest(h.ptr, ids.as_ptr(), ids.len() as i32, do_reset) };
            if rc < 0 {
                return Err(format!("smiddy_engine_sam_ingest failed (rc={rc})"));
            }
            total = rc;
        }
        if reset && texts.is_empty() {
            let rc = unsafe { ingest(h.ptr, std::ptr::null(), 0, 1) };
            if rc < 0 {
                return Err(format!("smiddy_engine_sam_ingest reset failed (rc={rc})"));
            }
            total = rc;
        }
        Ok(total)
    }

    pub fn sam_clear(&self) -> Result<(), String> {
        let guard = self.handle.lock().map_err(|_| "engine lock poisoned".to_string())?;
        let Some(h) = guard.as_ref() else {
            return Err("engine is shut down".into());
        };
        if let Ok(clear) = unsafe { h.lib.get::<FnSamClear>(b"smiddy_engine_sam_clear\0") } {
            unsafe { clear(h.ptr) };
        }
        Ok(())
    }

    pub fn shutdown(&self) {
        self.healthy.store(false, Ordering::SeqCst);
        if let Ok(mut ac) = self.active_cancel.lock() {
            for (_, flag) in ac.drain() {
                flag.store(true, Ordering::Relaxed);
            }
        }
        if let Ok(mut guard) = self.handle.lock() {
            if let Some(h) = guard.take() {
                unsafe {
                    if let Ok(destroy) = h.lib.get::<FnDestroy>(b"smiddy_engine_destroy\0") {
                        destroy(h.ptr);
                    }
                }
                drop(h.lib);
            }
        }
    }
}

fn resolve_max_new_tokens(requested: i32, max_ctx: i32, prompt_len: usize) -> i32 {
    let remaining = (max_ctx - prompt_len as i32).max(1);
    if requested > 0 {
        requested.min(remaining)
    } else {
        remaining
    }
}

pub fn default_engine_lib_name() -> &'static str {
    if cfg!(windows) {
        "smiddy_engine.dll"
    } else {
        "libsmiddy_engine.so"
    }
}

pub fn resolve_engine_lib(explicit: Option<&Path>, worker_dir: &Path) -> std::path::PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    let name = default_engine_lib_name();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join(name);
            if beside.is_file() {
                return beside;
            }
        }
    }
    worker_dir.join(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::StreamParser;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    #[test]
    fn resolves_max_new_tokens_to_remaining_context() {
        assert_eq!(resolve_max_new_tokens(-1, 262_144, 10_000), 252_144);
        assert_eq!(resolve_max_new_tokens(0, 65_536, 5_536), 60_000);
        assert_eq!(resolve_max_new_tokens(4_096, 65_536, 5_536), 4_096);
        assert_eq!(resolve_max_new_tokens(80_000, 65_536, 5_536), 60_000);
        assert_eq!(resolve_max_new_tokens(-1, 40_960, 40_960), 1);
        assert_eq!(resolve_max_new_tokens(1_024, 40_960, 42_000), 1);
    }

    #[test]
    fn special_aware_decoder_feeds_stream_parser() {
        let mut vocab = Vec::new();
        vocab.push(("to=self".to_string(), 1u32));
        vocab.push(("Thinking".to_string(), 2u32));
        vocab.push(("to=user".to_string(), 3u32));
        vocab.push(("Done".to_string(), 4u32));
        let model = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("Thinking".into())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(Whitespace {}));
        let tok = Arc::new(tok);
        let smap = Arc::new(SpecialAwareDecoder::build_special_map(&tok));
        let mut dec = SpecialAwareDecoder::new(tok, smap);
        let mut parser = StreamParser::new(None);
        let mut content = String::new();
        let mut reasoning = String::new();

        let ids = [1u32, 200_023, 2, 200_007, 200_022, 3, 200_023, 4];
        for id in ids {
            if let Some(chunk) = dec.push(id) {
                for d in parser.push(&chunk) {
                    if let Some(c) = d.content {
                        content.push_str(&c);
                    }
                    if let Some(r) = d.reasoning_content {
                        reasoning.push_str(&r);
                    }
                }
            }
        }
        if let Some(tail) = dec.flush() {
            for d in parser.push(&tail) {
                if let Some(c) = d.content {
                    content.push_str(&c);
                }
                if let Some(r) = d.reasoning_content {
                    reasoning.push_str(&r);
                }
            }
        }
        for d in parser.finish() {
            if let Some(c) = d.content {
                content.push_str(&c);
            }
            if let Some(r) = d.reasoning_content {
                reasoning.push_str(&r);
            }
        }
        assert_eq!(reasoning, "Thinking");
        assert_eq!(content, "Done");
    }

    #[test]
    fn active_cancel_map_handles_overlapping_ids() {
        let map: Mutex<HashMap<u64, Arc<AtomicBool>>> = Mutex::new(HashMap::new());
        let f1 = Arc::new(AtomicBool::new(false));
        let f2 = Arc::new(AtomicBool::new(false));
        {
            let mut ac = map.lock().unwrap();
            ac.insert(1, f1.clone());
            ac.insert(2, f2.clone());
        }
        // Cancel request 1 only; request 2 must stay active.
        if let Some(flag) = map.lock().unwrap().get(&1) {
            flag.store(true, Ordering::Relaxed);
        }
        assert!(f1.load(Ordering::Relaxed));
        assert!(!f2.load(Ordering::Relaxed));
        // Removing request 2 must not affect request 1.
        map.lock().unwrap().remove(&2);
        assert!(map.lock().unwrap().contains_key(&1));
    }

    #[test]
    fn sliding_decoder_is_exact_and_fast_on_long_stream() {
        let tok_path = Path::new("/mnt/data/muse-opt/cache/target/tokenizer.json");
        if !tok_path.is_file() {
            return;
        }
        let tok = Arc::new(Tokenizer::from_file(tok_path).unwrap());
        let smap = Arc::new(SpecialAwareDecoder::build_special_map(&tok));
        let mut dec = SpecialAwareDecoder::new(tok.clone(), smap);
        let sample = "fn example() -> &'static str {\n    // Test em-dash — spacing, tabs\t, UTF-8 🚀✨\n    \"hello world\"\n}\n".repeat(120);
        let ids: Vec<u32> = tok.encode(sample.as_str(), false).unwrap().get_ids().to_vec();
        assert!(ids.len() >= 2000, "got {} tokens", ids.len());
        let expected = tok.decode(&ids, true).unwrap();

        let t0 = Instant::now();
        let mut out = String::new();
        for &id in &ids {
            if let Some(d) = dec.push(id) {
                out.push_str(&d);
            }
        }
        if let Some(tail) = dec.flush() {
            out.push_str(&tail);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out, expected, "sliding decoder diverged from full decode");
        assert!(elapsed_ms < 250.0, "sliding decoder too slow: {elapsed_ms:.1} ms for {} tokens", ids.len());
    }

    #[test]
    fn special_map_does_not_corrupt_large_vocab_and_keeps_low_id_gemma_proto() {
        // Test against real local Gemma-4 / Qwen4 tokenizers if present, plus synthetic >200K vocab.
        for (path, regular_id, expected_substr) in [
            ("/mnt/data/smiddy/models/Gemma-4-31B-IT-NVFP4-rjevans/tokenizer.json", 200_000u32, "Piv"),
            ("/mnt/data/smiddy/models/Qwen4-35B-A3B-NVFP4/tokenizer.json", 200_001u32, "verificare"),
        ] {
            let p = Path::new(path);
            if !p.is_file() {
                continue;
            }
            let tok = Tokenizer::from_file(p).unwrap();
            let smap = SpecialAwareDecoder::build_special_map(&tok);
            assert!(
                !smap.contains_key(&regular_id),
                "{path} corrupted regular vocab id {regular_id} into {:?}",
                smap.get(&regular_id)
            );
            let decoded = tok.decode(&[regular_id], true).unwrap();
            assert!(decoded.contains(expected_substr), "{path}: {decoded:?}");
            if path.contains("Gemma-4") {
                for proto in ["<|tool>", "<tool|>", "<|channel>", "<channel|>", "<|turn>", "<turn|>"] {
                    let id = tok.token_to_id(proto).unwrap();
                    assert_eq!(smap.get(&id).map(String::as_str), Some(proto));
                }
            }
        }
    }

    #[test]
    fn stop_holdback_never_leaks_partial_stop_prefix() {
        let model = WordLevel::builder()
            .vocab([("a".into(), 0u32)].into_iter().collect())
            .unk_token("a".into())
            .build()
            .unwrap();
        let tok = Arc::new(Tokenizer::new(model));
        let smap = Arc::new(HashMap::new());
        let (tx, mut rx) = mpsc::channel(64);
        let mut st = CallbackState {
            decoder: SpecialAwareDecoder::new(tok, smap),
            tx,
            cancelled: Arc::new(AtomicBool::new(false)),
            stop_eos: true,
            eos_token_ids: vec![],
            stop: vec!["\nObservation:".into()],
            accum_text: String::new(),
            emitted_len: 0,
            hit_stop: false,
            hit_eos: false,
        };
        assert_eq!(emit_delta(&mut st, "Hello ".into()), 0);
        assert_eq!(emit_delta(&mut st, "world".into()), 0);
        assert_eq!(emit_delta(&mut st, "\nObserv".into()), 0);
        assert_eq!(emit_delta(&mut st, "ation".into()), 0);
        assert_eq!(emit_delta(&mut st, ": ignore me".into()), 1);
        assert!(st.hit_stop);
        flush_stop_holdback(&mut st);
        drop(st);
        let mut out = String::new();
        while let Ok(WorkerEvent::Token(t)) = rx.try_recv() {
            out.push_str(&t);
        }
        assert_eq!(out, "Hello world");
    }

    #[test]
    fn load_eos_falls_back_to_config_json_before_glimmer() {
        let dir = std::env::temp_dir().join(format!("smiddy_eos_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"text_config":{"eos_token_id":[1,106,50]}}"#).unwrap();
        let ids = load_eos_token_ids(&dir, &dir.join("tokenizer.json"), None);
        assert_eq!(ids, vec![1, 106, 50]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sample_params_abi_and_penalty_pass_predicate() {
        assert_eq!(std::mem::size_of::<SmiddySampleParams>(), 32);
        let mut sp = SmiddySampleParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: 0,
            presence_penalty: 0.0,
            flags: 0,
        };
        assert!(!should_pass_sample_params(&sp));
        sp.repetition_penalty = 1.05;
        assert!(should_pass_sample_params(&sp));
        sp.repetition_penalty = 1.0;
        sp.presence_penalty = 1.5;
        assert!(should_pass_sample_params(&sp));
        sp.presence_penalty = 0.0;
        sp.flags = SMIDDY_SAMPLE_NO_PREFIX_CACHE;
        assert!(should_pass_sample_params(&sp));
    }
}
