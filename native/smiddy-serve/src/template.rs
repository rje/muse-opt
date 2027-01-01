use minijinja::{Environment, Error as MjError, ErrorKind, Value as MjValue};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;

const CHAT_TEMPLATE: &str = include_str!("../assets/chat_template.jinja");
const CHAT_TEMPLATE_GLIMMER_1_0: &str = include_str!("../assets/chat_template_glimmer_1_0.jinja");
const CHAT_TEMPLATE_GEMMA: &str = r#"{{ bos_token }}{%- for message in messages -%}
{%- if message['role'] == 'system' or message['role'] == 'developer' -%}<|turn>system
{{ message['content'] }}<turn|>
{% elif message['role'] == 'user' -%}<|turn>user
{{ message['content'] }}<turn|>
{% elif message['role'] == 'assistant' -%}<|turn>model
{{ message['content'] }}<turn|>
{% endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|turn>model
{% endif -%}"#;
const CHAT_TEMPLATE_QWEN: &str = r#"{%- for message in messages -%}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{% endif -%}"#;

#[derive(Debug, Error)]
pub enum TemplateError {
    #[error("template render error: {0}")]
    Render(#[from] MjError),
    #[error("invalid message: {0}")]
    InvalidMessage(String),
    #[error("failed to read chat template file: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolFunctionCall {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default = "default_fn_type")]
    pub call_type: String,
    pub function: ToolFunctionCall,
}

fn default_fn_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, alias = "reasoning")]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RenderedPrompt {
    pub prompt: Option<String>,
    pub prompt_segments: Option<Vec<Value>>,
    pub has_images: bool,
}

/// Validate that all media content parts in `messages` are supported by the loaded model.
/// Runs before template rendering so unsupported modalities always return a clear error
/// code even when a client sends remote URLs or non-data URIs.
pub fn validate_media_capabilities(
    messages: &[ChatMessage],
    caps: &crate::worker::WorkerCapabilities,
) -> Result<(), (&'static str, String)> {
    for msg in messages {
        let Some(Value::Array(parts)) = &msg.content else {
            continue;
        };
        for part in parts {
            let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
            match ptype {
                "image_url" | "input_image" | "image" => {
                    if !caps.supports_image {
                        return Err((
                            "image_unsupported",
                            "loaded model does not accept image inputs (restart with --vision if this model supports vision)".into(),
                        ));
                    }
                }
                "video_url" | "input_video" | "video" => {
                    if !caps.supports_video {
                        return Err((
                            "video_unsupported",
                            "loaded model does not accept video inputs".into(),
                        ));
                    }
                }
                "input_audio" | "audio_url" | "audio" => {
                    if !caps.supports_audio {
                        return Err((
                            "audio_unsupported",
                            "loaded model does not accept audio inputs".into(),
                        ));
                    }
                }
                "input_file" | "file" => {
                    return Err((
                        "file_unsupported",
                        "loaded model does not accept file inputs".into(),
                    ));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    Glimmer,
    Qwen4,
    Qwen3,
    Qwen3Coder,
    Gemma4,
}

impl ModelFamily {
    pub fn from_model_id(model_id: &str) -> Self {
        let m = model_id.to_ascii_lowercase();
        if m.contains("qwen4") || m.contains("qwen-4") || m.contains("qwen_4") {
            Self::Qwen4
        } else if m.contains("qwen3-coder") || m.contains("qwen3_coder") || m.contains("qwen3coder") {
            Self::Qwen3Coder
        } else if m.contains("qwen") {
            Self::Qwen3
        } else if m.contains("gemma") {
            Self::Gemma4
        } else {
            Self::Glimmer
        }
    }

    pub fn default_bos_token(self) -> &'static str {
        match self {
            Self::Gemma4 => "<bos>",
            Self::Qwen4 | Self::Qwen3 | Self::Qwen3Coder => "",
            Self::Glimmer => "<|begin_of_text|>",
        }
    }
}

pub fn prompt_starts_in_reasoning(prompt: Option<&str>) -> bool {
    let Some(p) = prompt else {
        return false;
    };
    p.ends_with("<think>")
        || p.ends_with("<|channel>thought\n")
        || p.ends_with("<|channel>thought")
}

pub struct ChatRenderer {
    env: Environment<'static>,
    bos_token: String,
    model_family: ModelFamily,
}

impl Default for ChatRenderer {
    fn default() -> Self {
        Self::new()
    }
}

fn utc_today_ymd() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let z = secs.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

fn default_pinned_date() -> String {
    match std::env::var("SMIDDY_PIN_DATE").or_else(|_| std::env::var("GLIMMER_PIN_DATE")) {
        Ok(v) => {
            let t = v.trim();
            if t.is_empty() || t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("null") {
                String::new()
            } else {
                t.to_string()
            }
        }
        // Pin UTC YYYY-MM-DD once at startup so sessions spanning UTC midnight never bust KV cache.
        Err(_) => utc_today_ymd(),
    }
}

/// Rewrites HuggingFace's `{% generation %}` / `{% endgeneration %}` extension tags
/// (used for `return_assistant_tokens_mask`) into Jinja comments while preserving the
/// exact leading/trailing `-` whitespace-trim markers so `minijinja` can parse them.
fn strip_hf_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(pos) = rest.find("{%") {
        out.push_str(&rest[..pos]);
        let after_open = &rest[pos + 2..];
        if let Some(end_rel) = after_open.find("%}") {
            let inner = &after_open[..end_rel];
            let (lead_dash, inner_l) = match inner.strip_prefix('-') {
                Some(s) => ("-", s),
                None => ("", inner),
            };
            let (trail_dash, inner_lr) = match inner_l.strip_suffix('-') {
                Some(s) => ("-", s),
                None => ("", inner_l),
            };
            let kw = inner_lr.trim();
            if kw == "generation" || kw == "endgeneration" {
                out.push_str("{#");
                out.push_str(lead_dash);
                out.push(' ');
                out.push_str(trail_dash);
                out.push_str("#}");
            } else {
                out.push_str(&rest[pos..pos + 2 + end_rel + 2]);
            }
            rest = &after_open[end_rel + 2..];
        } else {
            out.push_str(&rest[pos..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}

impl ChatRenderer {
    pub fn new() -> Self {
        Self::with_pinned_date(default_pinned_date())
    }

    pub fn with_pinned_date(pinned_date: String) -> Self {
        Self::from_template_str(CHAT_TEMPLATE, pinned_date)
            .expect("embedded chat_template.jinja must parse")
    }

    /// Load a chat template from an explicit file, a sidecar `chat_template.jinja` beside the
    /// tokenizer, or select an embedded template based on `model_id`.
    pub fn from_model_or_path(
        model_id: &str,
        explicit_path: Option<&std::path::Path>,
        tokenizer_path: Option<&std::path::Path>,
    ) -> Result<Self, TemplateError> {
        let pinned = default_pinned_date();
        let family = ModelFamily::from_model_id(model_id);
        let bos_token = load_bos_token(tokenizer_path, family);
        let mut renderer = if let Some(p) = explicit_path {
            let src = std::fs::read_to_string(p)?;
            Self::from_template_str(&src, pinned)?
        } else if let Some(sidecar) = tokenizer_path
            .and_then(|tp| tp.parent())
            .map(|d| d.join("chat_template.jinja"))
            .filter(|p| p.is_file())
        {
            let src = std::fs::read_to_string(sidecar)?;
            Self::from_template_str(&src, pinned)?
        } else {
            let ml = model_id.to_ascii_lowercase();
            let tpl = if ml.contains("gemma") {
                CHAT_TEMPLATE_GEMMA
            } else if ml.contains("qwen") {
                CHAT_TEMPLATE_QWEN
            } else if ml.contains("1.0") || ml.contains("1_0") || ml == "muse-glimmer-30b" {
                CHAT_TEMPLATE_GLIMMER_1_0
            } else {
                CHAT_TEMPLATE
            };
            Self::from_template_str(tpl, pinned)?
        };
        renderer.model_family = family;
        renderer.bos_token = bos_token;
        Ok(renderer)
    }

    pub fn from_template_str(template_src: &str, pinned_date: String) -> Result<Self, TemplateError> {
        let mut env = Environment::new();
        env.add_function("raise_exception", |msg: String| -> Result<MjValue, MjError> {
            Err(MjError::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", move |_fmt: String| -> String {
            pinned_date.clone()
        });
        env.add_test("sameas", |val: MjValue, target: MjValue| -> bool {
            if val.is_none() && target.is_none() {
                return true;
            }
            if val.kind() != target.kind() {
                return false;
            }
            if val.kind() == minijinja::value::ValueKind::Bool {
                return val.is_true() == target.is_true();
            }
            val == target
        });
        env.add_filter(
            "unique",
            |seq: MjValue, kwargs: minijinja::value::Kwargs| -> Result<Vec<MjValue>, MjError> {
                let cs = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(true);
                kwargs.assert_all_used()?;
                let mut seen: Vec<String> = Vec::new();
                let mut out: Vec<MjValue> = Vec::new();
                for item in seq.try_iter()? {
                    let key = if cs {
                        item.to_string()
                    } else {
                        item.to_string().to_lowercase()
                    };
                    if !seen.iter().any(|s| s == &key) {
                        seen.push(key);
                        out.push(item);
                    }
                }
                Ok(out)
            },
        );
        env.add_filter(
            "sort",
            |seq: MjValue, kwargs: minijinja::value::Kwargs| -> Result<Vec<MjValue>, MjError> {
                let cs = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
                let reverse = kwargs.get::<Option<bool>>("reverse")?.unwrap_or(false);
                let attr = kwargs.get::<Option<String>>("attribute")?;
                kwargs.assert_all_used()?;
                let extract_key = |item: &MjValue| -> MjValue {
                    if let Some(ref name) = attr {
                        let mut cur = item.clone();
                        for seg in name.split('.') {
                            cur = cur.get_attr(seg).unwrap_or(MjValue::UNDEFINED);
                        }
                        cur
                    } else {
                        item.clone()
                    }
                };
                let mut items: Vec<MjValue> = seq.try_iter()?.collect();
                items.sort_by(|a, b| {
                    let ka = extract_key(a);
                    let kb = extract_key(b);
                    let ord = if !cs
                        && ka.kind() == minijinja::value::ValueKind::String
                        && kb.kind() == minijinja::value::ValueKind::String
                    {
                        ka.to_string().to_lowercase().cmp(&kb.to_string().to_lowercase())
                    } else {
                        ka.cmp(&kb)
                    };
                    if reverse { ord.reverse() } else { ord }
                });
                Ok(items)
            },
        );
        env.set_unknown_method_callback(|_state, value, method, args| {
            if value.kind() == minijinja::value::ValueKind::Map {
                match method {
                    "get" => {
                        let (key, default): (String, Option<MjValue>) = minijinja::value::from_args(args)?;
                        let found = value.get_attr(&key).ok().filter(|v| !v.is_undefined());
                        return Ok(found.unwrap_or_else(|| default.unwrap_or(MjValue::from(()))));
                    }
                    "items" => {
                        let mut pairs = Vec::new();
                        if let Ok(iter) = value.try_iter() {
                            for k in iter {
                                let v = value.get_item(&k).unwrap_or(MjValue::from(()));
                                pairs.push(MjValue::from(vec![k, v]));
                            }
                        }
                        return Ok(MjValue::from(pairs));
                    }
                    "keys" => {
                        let keys: Vec<MjValue> = value.try_iter().map(|it| it.collect()).unwrap_or_default();
                        return Ok(MjValue::from(keys));
                    }
                    "values" => {
                        let vals: Vec<MjValue> = value
                            .try_iter()
                            .map(|it| it.map(|k| value.get_item(&k).unwrap_or(MjValue::from(()))).collect())
                            .unwrap_or_default();
                        return Ok(MjValue::from(vals));
                    }
                    _ => {}
                }
            }
            if value.kind() == minijinja::value::ValueKind::String {
                if let Some(s) = value.as_str() {
                    match method {
                        "splitlines" => {
                            let lines: Vec<MjValue> = s.lines().map(MjValue::from).collect();
                            return Ok(MjValue::from(lines));
                        }
                        "startswith" => {
                            let (prefix,): (String,) = minijinja::value::from_args(args)?;
                            return Ok(MjValue::from(s.starts_with(&prefix)));
                        }
                        "endswith" => {
                            let (suffix,): (String,) = minijinja::value::from_args(args)?;
                            return Ok(MjValue::from(s.ends_with(&suffix)));
                        }
                        "strip" => {
                            let (chars,): (Option<String>,) = minijinja::value::from_args(args)?;
                            let out = match chars.as_deref() {
                                Some(cs) => s.trim_matches(|c| cs.contains(c)),
                                None => s.trim(),
                            };
                            return Ok(MjValue::from(out));
                        }
                        "lstrip" => {
                            let (chars,): (Option<String>,) = minijinja::value::from_args(args)?;
                            let out = match chars.as_deref() {
                                Some(cs) => s.trim_start_matches(|c| cs.contains(c)),
                                None => s.trim_start(),
                            };
                            return Ok(MjValue::from(out));
                        }
                        "rstrip" => {
                            let (chars,): (Option<String>,) = minijinja::value::from_args(args)?;
                            let out = match chars.as_deref() {
                                Some(cs) => s.trim_end_matches(|c| cs.contains(c)),
                                None => s.trim_end(),
                            };
                            return Ok(MjValue::from(out));
                        }
                        "split" => {
                            let (sep, maxsplit): (Option<String>, Option<usize>) =
                                minijinja::value::from_args(args)?;
                            let parts: Vec<MjValue> = match (sep.as_deref(), maxsplit) {
                                (Some(sp), Some(ms)) => s.splitn(ms + 1, sp).map(MjValue::from).collect(),
                                (Some(sp), None) => s.split(sp).map(MjValue::from).collect(),
                                (None, Some(ms)) => s.splitn(ms + 1, char::is_whitespace).filter(|p| !p.is_empty()).map(MjValue::from).collect(),
                                (None, None) => s.split_whitespace().map(MjValue::from).collect(),
                            };
                            return Ok(MjValue::from(parts));
                        }
                        _ => {}
                    }
                }
            }
            if method == "append" && value.kind() == minijinja::value::ValueKind::Seq {
                let (item,): (MjValue,) = minijinja::value::from_args(args)?;
                let mut seq: Vec<MjValue> = value.try_iter().map(|it| it.collect()).unwrap_or_default();
                seq.push(item);
                return Ok(MjValue::from(seq));
            }
            Err(MjError::new(
                ErrorKind::UnknownMethod,
                format!("{} has no method named {}", value.kind(), method),
            ))
        });
        env.add_template_owned("chat".to_string(), strip_hf_generation_tags(template_src))?;
        Ok(Self {
            env,
            bos_token: ModelFamily::Glimmer.default_bos_token().to_string(),
            model_family: ModelFamily::Glimmer,
        })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Value]>,
        reasoning_effort: Option<&str>,
        chat_template_kwargs: Option<&Map<String, Value>>,
    ) -> Result<RenderedPrompt, TemplateError> {
        let mut norm_messages: Vec<Value> = Vec::with_capacity(messages.len());
        let mut images: Vec<Value> = Vec::new();

        for msg in messages {
            let mut obj = Map::new();
            let norm_role = if self.model_family == ModelFamily::Qwen3Coder && msg.role == "developer" {
                "system".to_string()
            } else {
                msg.role.clone()
            };
            obj.insert("role".into(), Value::String(norm_role));
            if let Some(n) = &msg.name {
                obj.insert("name".into(), Value::String(n.clone()));
            }
            if let Some(rc) = &msg.reasoning_content {
                obj.insert("reasoning_content".into(), Value::String(rc.clone()));
            }
            if let Some(tid) = &msg.tool_call_id {
                obj.insert("tool_call_id".into(), Value::String(tid.clone()));
            }

            // Normalize content (string or array of {type: text|image_url|image}).
            if let Some(content) = &msg.content {
                match content {
                    Value::String(s) => {
                        obj.insert("content".into(), Value::String(s.clone()));
                    }
                    Value::Array(parts) => {
                        let mut out_parts = Vec::with_capacity(parts.len());
                        let mut all_text = true;
                        for part in parts {
                            let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                            match ptype {
                                "text" | "input_text" | "output_text" => {
                                    let txt = part.get("text").and_then(Value::as_str).unwrap_or("");
                                    out_parts.push(json!({"type": "text", "text": txt}));
                                }
                                "image_url" | "input_image" => {
                                    all_text = false;
                                    let url = part
                                        .get("image_url")
                                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                                        .or_else(|| part.get("url").and_then(Value::as_str))
                                        .ok_or_else(|| TemplateError::InvalidMessage("image part missing image_url/url".into()))?;
                                    let (mime, b64) = parse_data_uri(url)?;
                                    images.push(json!({
                                        "encoding": "base64",
                                        "mime_type": mime,
                                        "data": b64,
                                    }));
                                    out_parts.push(json!({"type": "image"}));
                                }
                                "image" => {
                                    all_text = false;
                                    if let Some(url) = part
                                        .get("image_url")
                                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                                        .or_else(|| part.get("url").and_then(Value::as_str))
                                    {
                                        let (mime, b64) = parse_data_uri(url)?;
                                        images.push(json!({
                                            "encoding": "base64",
                                            "mime_type": mime,
                                            "data": b64,
                                        }));
                                    }
                                    out_parts.push(json!({"type": "image"}));
                                }
                                _ => {
                                    return Err(TemplateError::InvalidMessage(format!(
                                        "unsupported content part type '{ptype}'"
                                    )));
                                }
                            }
                        }
                        if all_text && self.model_family == ModelFamily::Qwen3Coder {
                            // Qwen3-Coder's Jinja template concatenates `message.content` with `+`;
                            // flatten text-only content part arrays (Claude Code / Cline / OpenAI SDKs).
                            let joined: String = out_parts
                                .iter()
                                .filter_map(|p| p.get("text").and_then(Value::as_str))
                                .collect::<Vec<_>>()
                                .join("");
                            obj.insert("content".into(), Value::String(joined));
                        } else {
                            obj.insert("content".into(), Value::Array(out_parts));
                        }
                    }
                    Value::Null => {
                        if self.model_family == ModelFamily::Qwen3Coder {
                            obj.insert("content".into(), Value::String(String::new()));
                        } else {
                            obj.insert("content".into(), Value::Null);
                        }
                    }
                    _ => {
                        return Err(TemplateError::InvalidMessage("content must be string or array".into()));
                    }
                }
            } else if self.model_family == ModelFamily::Qwen3Coder {
                obj.insert("content".into(), Value::String(String::new()));
            } else {
                obj.insert("content".into(), Value::Null);
            }

            // Historical tool_calls: chat_template.jinja requires function.arguments as a JSON object!
            if let Some(tcs) = &msg.tool_calls {
                let mut out_tcs = Vec::with_capacity(tcs.len());
                for tc in tcs {
                    let fname = tc.function.name.clone().unwrap_or_default();
                    let args_val = match tc.function.arguments.as_deref() {
                        Some(s) if !s.trim().is_empty() => serde_json::from_str::<Value>(s).map_err(|e| {
                            TemplateError::InvalidMessage(format!("tool_call arguments not valid JSON: {e}"))
                        })?,
                        _ => Value::Object(Map::new()),
                    };
                    if !args_val.is_object() {
                        return Err(TemplateError::InvalidMessage(
                            "tool_call arguments must decode to a JSON object".into(),
                        ));
                    }
                    out_tcs.push(json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": fname,
                            "arguments": args_val,
                        }
                    }));
                }
                obj.insert("tool_calls".into(), Value::Array(out_tcs));
            }
            norm_messages.push(Value::Object(obj));
        }

        let mut ctx = Map::new();
        ctx.insert("bos_token".into(), Value::String(self.bos_token.clone()));
        ctx.insert("messages".into(), Value::Array(norm_messages));
        ctx.insert("add_generation_prompt".into(), Value::Bool(true));
        if let Some(ts) = tools {
            if !ts.is_empty() {
                ctx.insert("tools".into(), Value::Array(ts.to_vec()));
            }
        }
        let explicit_thinking = chat_template_kwargs
            .and_then(|m| m.get("enable_thinking"))
            .and_then(Value::as_bool);
        let explicit_effort = chat_template_kwargs
            .and_then(|m| m.get("reasoning_effort"))
            .and_then(Value::as_str);
        let normalize_qwen4_effort = |raw: &str| -> &'static str {
            match raw.to_ascii_lowercase().as_str() {
                "none" | "off" => "off",
                "minimal" | "low" => "low",
                "xhigh" => "xhigh",
                _ => "high",
            }
        };
        let normalize_glimmer_effort = |raw: &str| -> &'static str {
            match raw.to_ascii_lowercase().as_str() {
                "none" | "off" | "minimal" | "low" => "low",
                "medium" => "medium",
                "xhigh" => "xhigh",
                _ => "high",
            }
        };
        if let Some(eff) = reasoning_effort {
            if !eff.is_empty() && explicit_effort.is_none() {
                let eff_l = eff.to_ascii_lowercase();
                match self.model_family {
                    ModelFamily::Qwen4 => {
                        let mapped = match explicit_thinking {
                            Some(false) => "off",
                            Some(true) if matches!(eff_l.as_str(), "none" | "off") => "high",
                            _ => normalize_qwen4_effort(&eff_l),
                        };
                        ctx.insert("reasoning_effort".into(), Value::String(mapped.into()));
                    }
                    ModelFamily::Qwen3 => {
                        ctx.insert("reasoning_effort".into(), Value::String(eff.to_string()));
                        if explicit_thinking.is_none() {
                            let enable = !matches!(eff_l.as_str(), "none" | "off");
                            ctx.insert("enable_thinking".into(), Value::Bool(enable));
                        }
                    }
                    ModelFamily::Qwen3Coder => {
                        // Qwen3-Coder-Instruct is non-thinking; never inject <think> flags.
                    }
                    ModelFamily::Gemma4 => {
                        ctx.insert("reasoning_effort".into(), Value::String(eff.to_string()));
                        if explicit_thinking.is_none() {
                            let enable = !matches!(eff_l.as_str(), "none" | "off");
                            ctx.insert("enable_thinking".into(), Value::Bool(enable));
                        }
                    }
                    ModelFamily::Glimmer => {
                        let mapped = normalize_glimmer_effort(&eff_l);
                        ctx.insert("reasoning_strength".into(), Value::String(mapped.into()));
                        ctx.insert("reasoning_effort".into(), Value::String(mapped.into()));
                    }
                }
            }
        }
        if let Some(extra) = chat_template_kwargs {
            for (k, v) in extra {
                if k == "reasoning_effort" {
                    if let Some(s) = v.as_str() {
                        match self.model_family {
                            ModelFamily::Qwen4 => {
                                let mapped = normalize_qwen4_effort(s);
                                ctx.insert(k.clone(), Value::String(mapped.into()));
                                continue;
                            }
                            ModelFamily::Glimmer => {
                                let mapped = normalize_glimmer_effort(s);
                                ctx.insert("reasoning_strength".into(), Value::String(mapped.into()));
                                ctx.insert(k.clone(), Value::String(mapped.into()));
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
                ctx.insert(k.clone(), v.clone());
            }
        }

        let tmpl = self.env.get_template("chat")?;
        let rendered = tmpl.render(Value::Object(ctx))?;

        if images.is_empty() {
            return Ok(RenderedPrompt {
                prompt: Some(rendered),
                prompt_segments: None,
                has_images: false,
            });
        }

        // Split rendered prompt on <|patch|> markers to build exact worker prompt_segments.
        let mut segments: Vec<Value> = Vec::new();
        let parts: Vec<&str> = rendered.split("<|patch|>").collect();
        for (i, text) in parts.iter().enumerate() {
            if !text.is_empty() {
                segments.push(json!({"text": text}));
            }
            if i < parts.len() - 1 {
                if i >= images.len() {
                    return Err(TemplateError::InvalidMessage("more <|patch|> placeholders than images".into()));
                }
                segments.push(json!({"image": images[i]}));
            }
        }
        Ok(RenderedPrompt {
            prompt: None,
            prompt_segments: Some(segments),
            has_images: true,
        })
    }
}

fn load_bos_token(tokenizer_path: Option<&std::path::Path>, family: ModelFamily) -> String {
    let Some(cfg_path) = tokenizer_path
        .and_then(|tp| tp.parent())
        .map(|d| d.join("tokenizer_config.json"))
        .filter(|p| p.is_file())
    else {
        return family.default_bos_token().to_string();
    };
    let Ok(txt) = std::fs::read_to_string(&cfg_path) else {
        return family.default_bos_token().to_string();
    };
    let Ok(val) = serde_json::from_str::<Value>(&txt) else {
        return family.default_bos_token().to_string();
    };
    match val.get("bos_token") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(m)) => m
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        Some(Value::Null) => String::new(),
        _ => family.default_bos_token().to_string(),
    }
}

fn parse_data_uri(url: &str) -> Result<(String, String), TemplateError> {
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| TemplateError::InvalidMessage("only data:<mime>;base64,... image_url URIs are supported".into()))?;
    let (meta, data) = rest
        .split_once(',')
        .ok_or_else(|| TemplateError::InvalidMessage("malformed data URI (missing comma)".into()))?;
    let mime = meta
        .strip_suffix(";base64")
        .ok_or_else(|| TemplateError::InvalidMessage("data URI must be base64-encoded".into()))?;
    if mime.is_empty() || data.is_empty() {
        return Err(TemplateError::InvalidMessage("empty mime_type or base64 data in data URI".into()));
    }
    Ok((mime.to_string(), data.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_basic_chat_with_reasoning_effort() {
        let r = ChatRenderer::new();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(Value::String("Hello!".into())),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let out = r.render(&msgs, None, Some("medium"), None).unwrap();
        assert!(!out.has_images);
        let p = out.prompt.unwrap();
        assert!(p.contains("Hello!"), "missing user text: {p}");
        assert!(p.contains("<|start|>assistant"), "missing assistant turn: {p}");
    }

    #[test]
    fn renders_tools_and_tool_call_history() {
        let r = ChatRenderer::new();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Weather in NYC?".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: None,
                name: None,
                reasoning_content: Some("Need to call get_weather".into()),
                tool_calls: Some(vec![ToolCall {
                    index: Some(0),
                    id: Some("call_1".into()),
                    call_type: "function".into(),
                    function: ToolFunctionCall {
                        name: Some("get_weather".into()),
                        arguments: Some(r#"{"city":"NYC"}"#.into()),
                    },
                }]),
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(Value::String("72F sunny".into())),
                name: Some("get_weather".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
            },
        ];
        let out = r.render(&msgs, Some(&tools), Some("low"), None).unwrap();
        let p = out.prompt.unwrap();
        assert!(p.contains("<atem:invoke name=\"get_weather\">"), "{p}");
        assert!(p.contains("<atem:parameter name=\"city\">NYC</atem:parameter>"), "{p}");
        assert!(p.contains("72F sunny"), "{p}");
    }

    #[test]
    fn splits_image_url_into_prompt_segments() {
        let r = ChatRenderer::new();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(json!([
                {"type": "text", "text": "Describe:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                {"type": "text", "text": "please"}
            ])),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let out = r.render(&msgs, None, None, None).unwrap();
        assert!(out.has_images);
        assert!(out.prompt.is_none());
        let segs = out.prompt_segments.unwrap();
        let img_segs: Vec<&Value> = segs.iter().filter(|s| s.get("image").is_some()).collect();
        assert_eq!(img_segs.len(), 1);
        assert_eq!(img_segs[0]["image"]["mime_type"], "image/png");
        assert_eq!(img_segs[0]["image"]["data"], "iVBORw0KGgo=");
    }

    #[test]
    fn renders_multiline_system_message_and_dotted_tool() {
        let r = ChatRenderer::new();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "env.bash",
                "description": "Run shell",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(Value::String("You are a helpful software engineer.\nReasoning strength: medium.\nSolve the bug carefully.".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Fix the issue".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ];
        let out = r.render(&msgs, Some(&tools), Some("xhigh"), None).unwrap();
        let p = out.prompt.unwrap();
        assert!(p.contains("You are a helpful software engineer."), "{p}");
        assert!(p.contains("Reasoning strength: medium."), "{p}");
        assert!(p.contains("[func_name] (e.g., env.bash)"), "{p}");
        assert!(p.contains("Solve the bug carefully."), "{p}");
    }

    #[test]
    fn renders_glimmer_1_5_numeric_reasoning_and_escaping() {
        let r = ChatRenderer::new();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(Value::String("Be precise.".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Check <|eot|> token".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ];
        let out = r.render(&msgs, Some(&tools), Some("xhigh"), None).unwrap();
        let p = out.prompt.unwrap();
        assert!(p.contains("Reasoning strength: 512."), "{p}");
        assert!(p.contains("\"additionalProperties\": false"), "{p}");
        assert!(p.contains("\"commentary\""), "{p}");
        assert!(p.contains("Check < |eot|> token"), "{p}");
        assert!(!p.contains("Check <|eot|> token"), "{p}");
    }

    #[test]
    fn pins_and_overrides_current_date() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(Value::String("hi".into())),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let r_pin = ChatRenderer::with_pinned_date("2026-01-15".into());
        let p_pin = r_pin.render(&msgs, None, None, None).unwrap().prompt.unwrap();
        assert!(p_pin.contains("Current date: 2026-01-15."), "{p_pin}");

        // Per-request override still wins.
        let mut kwargs = Map::new();
        kwargs.insert("current_date".into(), Value::String("2026-06-01".into()));
        let p_ov = r_pin.render(&msgs, None, None, Some(&kwargs)).unwrap().prompt.unwrap();
        assert!(p_ov.contains("Current date: 2026-06-01."), "{p_ov}");

        // Empty pinned date omits the line entirely.
        let r_off = ChatRenderer::with_pinned_date(String::new());
        let p_off = r_off.render(&msgs, None, None, None).unwrap().prompt.unwrap();
        assert!(!p_off.contains("Current date:"), "{p_off}");
    }

    #[test]
    fn renders_glimmer_1_0_template_chat_and_tools() {
        let r = ChatRenderer::from_model_or_path("glimmer_1_0", None, None).unwrap();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Read foo.rs".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: None,
                name: None,
                reasoning_content: Some("Let me inspect foo.rs".into()),
                tool_calls: Some(vec![ToolCall {
                    index: Some(0),
                    id: Some("call_1".into()),
                    call_type: "function".into(),
                    function: ToolFunctionCall {
                        name: Some("read_file".into()),
                        arguments: Some(r#"{"path":"foo.rs"}"#.into()),
                    },
                }]),
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(Value::String("fn main() {}".into())),
                name: Some("read_file".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
            },
        ];
        let out = r.render(&msgs, Some(&tools), Some("medium"), None).unwrap();
        let p = out.prompt.unwrap();
        assert!(p.contains("read_file"), "{p}");
        assert!(p.contains("<atem:invoke name=\"read_file\">"), "{p}");
        assert!(p.contains("<atem:parameter name=\"path\">foo.rs</atem:parameter>"), "{p}");
        assert!(p.contains("fn main() {}"), "{p}");
        assert!(p.contains("<|start|>assistant"), "{p}");
    }

    #[test]
    fn renders_gemma_and_qwen_fallback_templates() {
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Hello!".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(Value::String("Hi there.".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("How are you?".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ];
        let rg = ChatRenderer::from_model_or_path("Gemma-4-31B-IT-NVFP4", None, None).unwrap();
        let pg = rg.render(&msgs, None, None, None).unwrap().prompt.unwrap();
        assert!(pg.starts_with("<bos>"), "{pg}");
        assert!(pg.contains("<|turn>user\nHello!<turn|>\n"), "{pg}");
        assert!(pg.contains("<|turn>model\nHi there.<turn|>\n"), "{pg}");
        assert!(pg.ends_with("<|turn>model\n"), "{pg}");

        let rq = ChatRenderer::from_model_or_path("Qwen3.8-27B-NVFP4", None, None).unwrap();
        let pq = rq.render(&msgs, None, None, None).unwrap().prompt.unwrap();
        assert!(pq.contains("<|im_start|>user\nHello!<|im_end|>\n"), "{pq}");
        assert!(pq.contains("<|im_start|>assistant\nHi there.<|im_end|>\n"), "{pq}");
        assert!(pq.ends_with("<|im_start|>assistant\n"), "{pq}");
    }

    #[test]
    fn strips_hf_generation_tags_and_preserves_trimming() {
        let raw = concat!(
            "{%- for m in messages -%}",
            "<|im_start|>{{ m['role'] }}\n",
            "{% if m['role'] == 'assistant' -%}",
            "{%- generation -%}\n",
            "        {{ m['content'] }}<|im_end|>\n",
            "{%- endgeneration -%}",
            "{%- else -%}{{ m['content'] }}<|im_end|>{% endif %}\n",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}",
        );
        let r = ChatRenderer::from_template_str(raw, "2026-12-30".into()).unwrap();
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Hi".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(Value::String("Hello!".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ];
        let p = r.render(&msgs, None, None, None).unwrap().prompt.unwrap();
        assert!(p.contains("<|im_start|>assistant\nHello!<|im_end|>"), "{p:?}");
        assert!(!p.contains("generation"), "{p:?}");

        // Also validate non-dash variants keep plain comments without trimming errors.
        let stripped = strip_hf_generation_tags("a {% generation %}b{% endgeneration %} c");
        assert_eq!(stripped, "a {# #}b{# #} c");
        let stripped_dash = strip_hf_generation_tags("a {%- generation -%}b{%- endgeneration -%} c");
        assert_eq!(stripped_dash, "a {#- -#}b{#- -#} c");

        // Smoke-test the downloaded Qwen4 template if present on this host.
        let qwen4_tpl = std::path::Path::new("/mnt/data/smiddy/models/Qwen4-35B-A3B-NVFP4/chat_template.jinja");
        if qwen4_tpl.is_file() {
            let rq4 = ChatRenderer::from_model_or_path("qwen4-35b-a3b", Some(qwen4_tpl), None).unwrap();
            let qmsgs = vec![ChatMessage {
                role: "user".into(),
                content: Some(Value::String("What is 2+2?".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            }];
            let pq4 = rq4.render(&qmsgs, None, None, None).unwrap().prompt.unwrap();
            assert!(pq4.contains("What is 2+2?"), "{pq4:?}");
            assert!(pq4.contains("<|im_start|>assistant\n"), "{pq4:?}");
        }
    }

    #[test]
    fn renders_multimodel_tools_and_reasoning_effort() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Run echo ok".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: None,
                name: None,
                reasoning_content: Some("Calling bash".into()),
                tool_calls: Some(vec![ToolCall {
                    index: Some(0),
                    id: Some("call_1".into()),
                    call_type: "function".into(),
                    function: ToolFunctionCall {
                        name: Some("bash".into()),
                        arguments: Some(r#"{"command":"echo ok"}"#.into()),
                    },
                }]),
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(Value::String("ok\n".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
            },
        ];

        for (model_id, tok_path, effort, expect_reasoning_start) in [
            ("qwen4-35b-a3b", "/mnt/data/smiddy/models/Qwen4-35B-A3B-NVFP4/tokenizer.json", "medium", true),
            ("qwen4-35b-a3b", "/mnt/data/smiddy/models/Qwen4-35B-A3B-NVFP4/tokenizer.json", "none", false),
            ("qwen3-30b-a3b", "/mnt/data/smiddy/models/Qwen3-30B-A3B-FP4/tokenizer.json", "high", false),
            ("qwen3-coder-30b-a3b", "/mnt/data/smiddy/models/Qwen3-Coder-30B-A3B-Instruct-NVFP4/tokenizer.json", "high", false),
            ("gemma-4-31b-it", "/mnt/data/smiddy/models/Gemma-4-31B-IT-NVFP4-rjevans/tokenizer.json", "high", true),
            ("gemma-4-31b-it", "/mnt/data/smiddy/models/Gemma-4-31B-IT-NVFP4-rjevans/tokenizer.json", "none", false),
        ] {
            let tp = std::path::Path::new(tok_path);
            if !tp.parent().map(|d| d.join("chat_template.jinja").is_file()).unwrap_or(false) {
                continue;
            }
            let r = ChatRenderer::from_model_or_path(model_id, None, Some(tp)).unwrap();
            let out = r.render(&msgs, Some(&tools), Some(effort), None).unwrap().prompt.unwrap();
            assert!(out.contains("echo ok"), "{model_id} ({effort}): {out}");
            assert_eq!(
                prompt_starts_in_reasoning(Some(&out)),
                expect_reasoning_start,
                "{model_id} ({effort}) tail mismatch: {:?}",
                &out[out.len().saturating_sub(80)..]
            );
            if model_id.starts_with("gemma") {
                assert!(out.starts_with("<bos>"), "gemma missing <bos>: {:?}", &out[..out.len().min(40)]);
            } else {
                assert!(!out.starts_with("<|begin_of_text|>"), "{model_id} got glimmer BOS!");
            }
        }
    }

    #[test]
    fn normalizes_effort_and_flattens_qwen3_coder_multipart_and_null() {
        // Glimmer: "none", "minimal", "HIGH" must normalize instead of raising template error.
        let r_glim = ChatRenderer::new();
        let msg = vec![ChatMessage {
            role: "user".into(),
            content: Some(Value::String("Hi".into())),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        for eff in ["none", "off", "minimal", "HIGH"] {
            let rendered = r_glim.render(&msg, None, Some(eff), None).unwrap();
            assert!(rendered.prompt.unwrap().contains("Hi"));
        }
        let mut kw = Map::new();
        kw.insert("reasoning_effort".into(), json!("minimal"));
        assert!(r_glim.render(&msg, None, None, Some(&kw)).is_ok());

        // Qwen4: "minimal" + enable_thinking=false conflict must not crash template.
        let q4_tpl = std::path::Path::new("/mnt/data/smiddy/models/Qwen4-35B-A3B-NVFP4/chat_template.jinja");
        if q4_tpl.is_file() {
            let r_q4 = ChatRenderer::from_model_or_path("qwen4-35b-a3b", Some(q4_tpl), None).unwrap();
            let mut kw_off = Map::new();
            kw_off.insert("enable_thinking".into(), json!(false));
            let p_off = r_q4.render(&msg, None, Some("medium"), Some(&kw_off)).unwrap().prompt.unwrap();
            assert!(!prompt_starts_in_reasoning(Some(&p_off)), "{p_off}");
            let mut kw_med = Map::new();
            kw_med.insert("reasoning_effort".into(), json!("medium"));
            assert!(r_q4.render(&msg, None, None, Some(&kw_med)).is_ok());
        }

        // Qwen3-Coder: multi-part text arrays, content: null, and developer role must render cleanly.
        let q3c_tpl = std::path::Path::new("/mnt/data/smiddy/models/Qwen3-Coder-30B-A3B-Instruct-NVFP4/chat_template.jinja");
        if q3c_tpl.is_file() {
            let r_q3c = ChatRenderer::from_model_or_path("qwen3-coder-30b-a3b", Some(q3c_tpl), None).unwrap();
            let mp_msgs = vec![
                ChatMessage {
                    role: "developer".into(),
                    content: Some(json!([{"type": "text", "text": "Be terse."}, {"type": "text", "text": " Use bash."}])),
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some(json!([{"type": "text", "text": "Fix "}, {"type": "text", "text": "bug"}])),
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "assistant".into(),
                    content: None,
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some(Value::String("Continue".into())),
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
            ];
            let p_q3c = r_q3c.render(&mp_msgs, None, None, None).unwrap().prompt.unwrap();
            assert!(p_q3c.contains("<|im_start|>system\nBe terse. Use bash.<|im_end|>"), "{p_q3c}");
            assert!(p_q3c.contains("Fix bug"), "{p_q3c}");
        }
    }
}
