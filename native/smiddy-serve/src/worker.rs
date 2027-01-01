use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::{debug, warn};

#[derive(Debug, Error)]
pub enum WorkerError {
    #[error("worker spawn failed: {0}")]
    Spawn(#[from] std::io::Error),
    #[error("worker exited before ready: {0}")]
    StartupFailed(String),
    #[error("worker disconnected")]
    Disconnected,
    #[error("worker error ({code}): {message}")]
    Remote { code: String, message: String },
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkerStats {
    #[serde(default)]
    pub finish_reason: String,
    #[serde(default)]
    pub cancelled: bool,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub reused_prompt_tokens: u64,
    #[serde(default)]
    pub prefilled_prompt_tokens: u64,
    #[serde(default)]
    pub prefill_ms: f64,
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default)]
    pub total_ms: f64,
    #[serde(default)]
    pub prefill_tok_s: f64,
    #[serde(default)]
    pub decode_tok_s: f64,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Token(String),
    Done(WorkerStats),
    Error { code: String, message: String },
}

#[derive(Debug, Clone)]
pub struct GenerateParams {
    pub prompt: Option<String>,
    pub prompt_segments: Option<Vec<Value>>,
    pub session_id: Option<String>,
    pub max_new_tokens: i32,
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<i32>,
    pub repetition_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    pub prefix_cache: bool,
}

#[derive(Debug, Clone, Default)]
pub struct WorkerCapabilities {
    pub supports_image: bool,
    pub supports_video: bool,
    pub supports_audio: bool,
}

enum Pending {
    Stream(mpsc::Sender<WorkerEvent>),
    Control(oneshot::Sender<Result<Value, WorkerError>>),
}

struct Inner {
    write_tx: mpsc::UnboundedSender<String>,
    pending: Mutex<HashMap<u64, Pending>>,
    next_id: AtomicU64,
    healthy: AtomicBool,
    child: Mutex<Option<Child>>,
    pub capabilities: WorkerCapabilities,
}

#[derive(Clone)]
pub struct WorkerClient {
    inner: Option<Arc<Inner>>,
    native: Option<Arc<crate::native_engine::NativeEngine>>,
}

impl WorkerClient {
    pub fn from_native(native: Arc<crate::native_engine::NativeEngine>) -> Self {
        Self {
            inner: None,
            native: Some(native),
        }
    }
    pub async fn spawn(
        worker_bin: &Path,
        args: &[String],
        env: &std::collections::BTreeMap<String, String>,
    ) -> Result<Self, WorkerError> {
        let mut cmd = Command::new(worker_bin);
        cmd.args(args)
            .envs(env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        let mut child = cmd.spawn()?;
        let mut stdin = child.stdin.take().ok_or(WorkerError::Disconnected)?;
        let stdout = child.stdout.take().ok_or(WorkerError::Disconnected)?;
        let mut reader = BufReader::new(stdout).lines();

        // Wait for worker {"ready": true, ...} handshake.
        let mut caps = WorkerCapabilities::default();
        loop {
            let Some(line) = reader.next_line().await? else {
                let status = child.wait().await.ok().map(|s| s.to_string()).unwrap_or_default();
                return Err(WorkerError::StartupFailed(format!("closed stdout ({status})")));
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            debug!("worker startup frame: {trimmed}");
            let val: Value = serde_json::from_str(trimmed)
                .map_err(|e| WorkerError::StartupFailed(format!("invalid ready JSON '{trimmed}': {e}")))?;
            if let Some(err) = val.get("error").and_then(Value::as_str) {
                return Err(WorkerError::StartupFailed(err.to_string()));
            }
            if val.get("ready").and_then(Value::as_bool) == Some(true) {
                caps.supports_image = val.get("supports_image").and_then(Value::as_bool).unwrap_or(false);
                caps.supports_video = val.get("supports_video").and_then(Value::as_bool).unwrap_or(false);
                caps.supports_audio = val.get("supports_audio").and_then(Value::as_bool).unwrap_or(false);
                break;
            }
        }

        let (write_tx, mut write_rx) = mpsc::unbounded_channel::<String>();
        let inner = Arc::new(Inner {
            write_tx,
            pending: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            healthy: AtomicBool::new(true),
            child: Mutex::new(Some(child)),
            capabilities: caps,
        });

        // Writer task
        let w_inner = Arc::clone(&inner);
        tokio::spawn(async move {
            while let Some(mut line) = write_rx.recv().await {
                if !line.ends_with('\n') {
                    line.push('\n');
                }
                if let Err(e) = stdin.write_all(line.as_bytes()).await {
                    warn!("worker stdin write failed: {e}");
                    w_inner.healthy.store(false, Ordering::SeqCst);
                    break;
                }
                if let Err(e) = stdin.flush().await {
                    warn!("worker stdin flush failed: {e}");
                    w_inner.healthy.store(false, Ordering::SeqCst);
                    break;
                }
            }
        });

        // Reader task
        let r_inner = Arc::clone(&inner);
        tokio::spawn(async move {
            while let Ok(Some(line)) = reader.next_line().await {
                if line.trim().is_empty() {
                    continue;
                }
                let val: Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(e) => {
                        warn!("invalid worker JSON frame: {e}");
                        continue;
                    }
                };
                let Some(id) = val.get("request_id").and_then(Value::as_u64) else {
                    debug!("worker frame without request_id: {line}");
                    continue;
                };
                if let Some(tok) = val.get("token").and_then(Value::as_str) {
                    let tx = {
                        let map = r_inner.pending.lock().await;
                        match map.get(&id) {
                            Some(Pending::Stream(tx)) => Some(tx.clone()),
                            _ => None,
                        }
                    };
                    if let Some(tx) = tx {
                        let _ = tx.send(WorkerEvent::Token(tok.to_string())).await;
                    }
                    continue;
                }
                // Terminal frame (done, error, cancelled, opened, closed, reset).
                let entry = { r_inner.pending.lock().await.remove(&id) };
                if let Some(p) = entry {
                    match p {
                        Pending::Stream(tx) => {
                            if let Some(err) = val.get("error").and_then(Value::as_str) {
                                let code = val
                                    .get("code")
                                    .and_then(Value::as_str)
                                    .unwrap_or("internal")
                                    .to_string();
                                let _ = tx.send(WorkerEvent::Error { code, message: err.to_string() }).await;
                            } else {
                                let stats: WorkerStats = serde_json::from_value(val).unwrap_or_default();
                                let _ = tx.send(WorkerEvent::Done(stats)).await;
                            }
                        }
                        Pending::Control(tx) => {
                            if let Some(err) = val.get("error").and_then(Value::as_str) {
                                let code = val
                                    .get("code")
                                    .and_then(Value::as_str)
                                    .unwrap_or("internal")
                                    .to_string();
                                let _ = tx.send(Err(WorkerError::Remote { code, message: err.to_string() }));
                            } else {
                                let _ = tx.send(Ok(val));
                            }
                        }
                    }
                }
            }
            r_inner.healthy.store(false, Ordering::SeqCst);
            let mut map = r_inner.pending.lock().await;
            for (_, p) in map.drain() {
                match p {
                    Pending::Stream(tx) => {
                        let _ = tx
                            .send(WorkerEvent::Error {
                                code: "worker_disconnected".into(),
                                message: "worker exited unexpectedly".into(),
                            })
                            .await;
                    }
                    Pending::Control(tx) => {
                        let _ = tx.send(Err(WorkerError::Disconnected));
                    }
                }
            }
        });

        Ok(Self { inner: Some(inner), native: None })
    }

    pub fn is_healthy(&self) -> bool {
        if let Some(n) = &self.native {
            return n.is_healthy();
        }
        self.inner.as_ref().unwrap().healthy.load(Ordering::SeqCst)
    }

    pub fn capabilities(&self) -> &WorkerCapabilities {
        static TEXT_ONLY: WorkerCapabilities = WorkerCapabilities {
            supports_image: false,
            supports_video: false,
            supports_audio: false,
        };
        static WITH_IMAGE: WorkerCapabilities = WorkerCapabilities {
            supports_image: true,
            supports_video: false,
            supports_audio: false,
        };
        if let Some(i) = &self.inner {
            &i.capabilities
        } else if self.native.as_ref().is_some_and(|n| n.has_vision()) {
            &WITH_IMAGE
        } else {
            &TEXT_ONLY
        }
    }

    pub async fn generate(
        &self,
        params: GenerateParams,
    ) -> Result<(u64, mpsc::Receiver<WorkerEvent>), WorkerError> {
        if let Some(n) = &self.native {
            return n.generate(params);
        }
        let inner = self.inner.as_ref().unwrap();
        if !self.is_healthy() {
            return Err(WorkerError::Disconnected);
        }
        let id = inner.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(256);

        let mut msg = json!({
            "op": "generate",
            "request_id": id,
            "temperature": params.temperature,
            "ignore_eos": params.ignore_eos,
        });
        let obj = msg.as_object_mut().unwrap();
        if let Some(segs) = params.prompt_segments {
            obj.insert("prompt_segments".into(), Value::Array(segs));
        } else if let Some(prompt) = params.prompt {
            obj.insert("prompt".into(), Value::String(prompt));
        }
        if let Some(sid) = params.session_id {
            obj.insert("session_id".into(), Value::String(sid));
        }
        if params.max_new_tokens > 0 {
            obj.insert("max_new_tokens".into(), json!(params.max_new_tokens));
        }
        if let Some(tp) = params.top_p {
            obj.insert("top_p".into(), json!(tp));
        }
        if let Some(tk) = params.top_k {
            obj.insert("top_k".into(), json!(tk));
        }
        if let Some(rp) = params.repetition_penalty {
            obj.insert("repetition_penalty".into(), json!(rp));
        }
        if let Some(pp) = params.presence_penalty {
            obj.insert("presence_penalty".into(), json!(pp));
        }
        if let Some(seed) = params.seed {
            obj.insert("seed".into(), json!(seed));
        }
        if !params.stop.is_empty() {
            obj.insert("stop".into(), json!(params.stop));
        }
        if !params.prefix_cache {
            obj.insert("prefix_cache".into(), json!(false));
        }

        inner.pending.lock().await.insert(id, Pending::Stream(tx));
        if inner.write_tx.send(msg.to_string()).is_err() {
            inner.pending.lock().await.remove(&id);
            return Err(WorkerError::Disconnected);
        }
        Ok((id, rx))
    }

    pub async fn cancel(&self, target_request_id: u64) -> Result<(), WorkerError> {
        if let Some(n) = &self.native {
            n.cancel(target_request_id);
            return Ok(());
        }
        let _ = self
            .control_op(json!({
                "op": "cancel",
                "target_request_id": target_request_id,
            }))
            .await?;
        Ok(())
    }

    pub async fn close_session(&self, session_id: &str) -> Result<bool, WorkerError> {
        if self.native.is_some() {
            return Ok(false);
        }
        let v = self
            .control_op(json!({
                "op": "close",
                "session_id": session_id,
            }))
            .await?;
        Ok(v.get("existed").and_then(Value::as_bool).unwrap_or(false))
    }

    async fn control_op(&self, mut msg: Value) -> Result<Value, WorkerError> {
        let Some(inner) = &self.inner else {
            return Err(WorkerError::Disconnected);
        };
        if !self.is_healthy() {
            return Err(WorkerError::Disconnected);
        }
        let id = inner.next_id.fetch_add(1, Ordering::SeqCst);
        msg.as_object_mut().unwrap().insert("request_id".into(), json!(id));
        let (tx, rx) = oneshot::channel();
        inner.pending.lock().await.insert(id, Pending::Control(tx));
        if inner.write_tx.send(msg.to_string()).is_err() {
            inner.pending.lock().await.remove(&id);
            return Err(WorkerError::Disconnected);
        }
        rx.await.map_err(|_| WorkerError::Disconnected)?
    }

    pub async fn sam_ingest(&self, texts: &[String], reset: bool) -> Result<i64, String> {
        let Some(n) = &self.native else {
            return Err("Repo-SAM ingestion requires --backend native".into());
        };
        let n = Arc::clone(n);
        let texts = texts.to_vec();
        tokio::task::spawn_blocking(move || n.sam_ingest(&texts, reset))
            .await
            .map_err(|e| format!("sam_ingest task failed: {e}"))?
    }

    pub async fn sam_clear(&self) -> Result<(), String> {
        let Some(n) = &self.native else {
            return Err("Repo-SAM clear requires --backend native".into());
        };
        let n = Arc::clone(n);
        tokio::task::spawn_blocking(move || n.sam_clear())
            .await
            .map_err(|e| format!("sam_clear task failed: {e}"))?
    }

    pub async fn shutdown(&self) {
        if let Some(n) = &self.native {
            n.shutdown();
            return;
        }
        let inner = self.inner.as_ref().unwrap();
        inner.healthy.store(false, Ordering::SeqCst);
        if let Some(mut child) = inner.child.lock().await.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
}
