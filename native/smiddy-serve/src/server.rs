use crate::hw::WorkerLaunchPlan;
use crate::parser::StreamParser;
use crate::template::{prompt_starts_in_reasoning, ChatMessage, ChatRenderer, ToolCall};
use crate::worker::{GenerateParams, WorkerClient, WorkerEvent, WorkerStats};
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex, Semaphore};
use tower_http::cors::CorsLayer;
use tracing::warn;
use uuid::Uuid;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct DefaultSampling {
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<i32>,
    pub repetition_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
}

impl DefaultSampling {
    pub fn from_model_dir(data_path: &std::path::Path) -> Self {
        let cfg_path = if data_path.is_dir() {
            data_path.join("generation_config.json")
        } else {
            let Some(p) = data_path.parent() else {
                return Self::default();
            };
            p.join("generation_config.json")
        };
        let Ok(raw) = std::fs::read_to_string(cfg_path) else {
            return Self::default();
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            return Self::default();
        };
        let do_sample = val.get("do_sample").and_then(Value::as_bool).unwrap_or(false);
        let temp = val.get("temperature").and_then(Value::as_f64).unwrap_or(0.0);
        if !do_sample || temp <= 0.0 {
            return Self::default();
        }
        let rep = val
            .get("repetition_penalty")
            .and_then(Value::as_f64)
            .filter(|&r| r > 1.0);
        Self {
            temperature: temp,
            top_p: val.get("top_p").and_then(Value::as_f64),
            top_k: val.get("top_k").and_then(Value::as_i64).map(|x| x as i32),
            repetition_penalty: rep,
            presence_penalty: val.get("presence_penalty").and_then(Value::as_f64),
        }
    }

    pub fn resolve(
        &self,
        req_temp: Option<f64>,
        req_top_p: Option<f64>,
        req_top_k: Option<i32>,
        req_rep: Option<f64>,
        req_pres: Option<f64>,
    ) -> (f64, Option<f64>, Option<i32>, Option<f64>, Option<f64>) {
        let temperature = req_temp.unwrap_or(self.temperature).max(0.0);
        let use_defaults = temperature > 0.0;
        let top_p = req_top_p.or(if use_defaults { self.top_p } else { None });
        let top_k = req_top_k.or(if use_defaults { self.top_k } else { None });
        let rep = req_rep.or(if use_defaults { self.repetition_penalty } else { None });
        let pres = req_pres.or(if use_defaults { self.presence_penalty } else { None });
        (temperature, top_p, top_k, rep, pres)
    }
}

#[derive(Clone)]
pub struct AppState {
    pub worker: WorkerClient,
    pub renderer: Arc<ChatRenderer>,
    pub model_id: String,
    pub parser_format: crate::parser::ParserFormat,
    pub plan: WorkerLaunchPlan,
    pub slots: Arc<Semaphore>,
    pub sessions: Arc<Mutex<SessionTable>>,
    pub responses: Arc<Mutex<crate::responses::ResponseStore>>,
    pub default_sampling: DefaultSampling,
}

#[derive(Debug)]
struct SessionEntry {
    last_used: Instant,
    active: bool,
}

#[derive(Debug)]
pub struct SessionTable {
    max_sessions: usize,
    entries: HashMap<String, SessionEntry>,
}

impl SessionTable {
    pub fn new(max_sessions: usize) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            entries: HashMap::new(),
        }
    }

    pub fn active_count(&self) -> usize {
        self.entries.len()
    }

    /// Reserve a session slot, returning an idle LRU session ID to close first if at capacity.
    pub fn acquire(&mut self, sid: &str) -> Result<Option<String>, String> {
        if let Some(entry) = self.entries.get_mut(sid) {
            if entry.active {
                return Err(format!("session '{sid}' is currently busy"));
            }
            entry.active = true;
            entry.last_used = Instant::now();
            return Ok(None);
        }
        let mut evicted = None;
        if self.entries.len() >= self.max_sessions {
            let lru = self
                .entries
                .iter()
                .filter(|(_, e)| !e.active)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone());
            if let Some(key) = lru {
                self.entries.remove(&key);
                evicted = Some(key);
            } else {
                return Err("all sessions are currently busy".into());
            }
        }
        self.entries.insert(
            sid.to_string(),
            SessionEntry {
                last_used: Instant::now(),
                active: true,
            },
        );
        Ok(evicted)
    }

    pub fn release(&mut self, sid: &str) {
        if let Some(entry) = self.entries.get_mut(sid) {
            entry.active = false;
            entry.last_used = Instant::now();
        }
    }

    /// Evict an idle LRU named session when an anonymous request needs a slot at capacity.
    pub fn evict_idle_for_anonymous(&mut self) -> Option<String> {
        if self.entries.len() < self.max_sessions {
            return None;
        }
        let lru = self
            .entries
            .iter()
            .filter(|(_, e)| !e.active)
            .min_by_key(|(_, e)| e.last_used)
            .map(|(k, _)| k.clone());
        if let Some(key) = lru.as_ref() {
            self.entries.remove(key);
        }
        lru
    }

    pub fn remove(&mut self, sid: &str) {
        self.entries.remove(sid);
    }
}

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub repetition_penalty: Option<f64>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<i32>,
    #[serde(default)]
    pub max_completion_tokens: Option<i32>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default)]
    pub prefix_cache: Option<bool>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
}

#[derive(Debug, Serialize)]
struct ApiErrorBody {
    error: ApiErrorDetail,
}

#[derive(Debug, Serialize)]
struct ApiErrorDetail {
    message: String,
    #[serde(rename = "type")]
    err_type: String,
    code: String,
}

pub(crate) fn api_error(status: StatusCode, err_type: &str, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(ApiErrorBody {
            error: ApiErrorDetail {
                message: message.into(),
                err_type: err_type.into(),
                code: code.into(),
            },
        }),
    )
        .into_response()
}

pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn usage_json(stats: &WorkerStats) -> Value {
    json!({
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.completion_tokens,
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": stats.reused_prompt_tokens,
        }
    })
}

pub(crate) fn parse_stops(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

pub(crate) fn resolve_prefix_cache(req_val: Option<bool>, headers: &HeaderMap) -> bool {
    if let Some(v) = req_val {
        return v;
    }
    if let Some(h) = headers
        .get("x-smiddy-prefix-cache")
        .and_then(|v| v.to_str().ok())
    {
        let s = h.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "0" | "false" | "off" | "no") {
            return false;
        }
    }
    true
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(crate::responses::create_response))
        .route(
            "/v1/responses/:id",
            get(crate::responses::get_response).delete(crate::responses::delete_response),
        )
        .route("/v1/sessions/:id", delete(delete_session))
        .route("/v1/sam/ingest", post(sam_ingest))
        .route("/v1/sam", delete(sam_clear))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn health(State(state): State<AppState>) -> impl IntoResponse {
    let sessions = state.sessions.lock().await.active_count();
    let healthy = state.worker.is_healthy();
    let status = if healthy { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    let caps = state.worker.capabilities();
    (
        status,
        Json(json!({
            "status": if healthy { "ok" } else { "unhealthy" },
            "model": state.model_id,
            "arch": state.plan.arch.as_str(),
            "tier": state.plan.tier.as_str(),
            "context": state.plan.context,
            "supports_image": caps.supports_image,
            "supports_video": caps.supports_video,
            "supports_audio": caps.supports_audio,
            "sessions": sessions,
            "max_sessions": state.plan.max_sessions,
        })),
    )
}

async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    let caps = state.worker.capabilities();
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": unix_now(),
            "owned_by": "smiddy",
            "context_length": state.plan.context,
            "capabilities": {
                "image": caps.supports_image,
                "video": caps.supports_video,
                "audio": caps.supports_audio,
            },
        }]
    }))
}

#[derive(Debug, Deserialize)]
pub struct SamIngestRequest {
    pub texts: Vec<String>,
    #[serde(default)]
    pub reset: bool,
}

async fn sam_ingest(
    State(state): State<AppState>,
    Json(req): Json<SamIngestRequest>,
) -> Response {
    let _permit = match state.slots.acquire().await {
        Ok(p) => p,
        Err(_) => return api_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "closing", "server shutting down"),
    };
    match state.worker.sam_ingest(&req.texts, req.reset).await {
        Ok(total_tokens) => (StatusCode::OK, Json(json!({"ok": true, "indexed_tokens": total_tokens}))).into_response(),
        Err(e) => api_error(StatusCode::BAD_REQUEST, "invalid_request_error", "sam_ingest_failed", e),
    }
}

async fn sam_clear(State(state): State<AppState>) -> Response {
    let _permit = match state.slots.acquire().await {
        Ok(p) => p,
        Err(_) => return api_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "closing", "server shutting down"),
    };
    match state.worker.sam_clear().await {
        Ok(()) => (StatusCode::OK, Json(json!({"ok": true, "indexed_tokens": 0}))).into_response(),
        Err(e) => api_error(StatusCode::BAD_REQUEST, "invalid_request_error", "sam_clear_failed", e),
    }
}

async fn delete_session(State(state): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    state.sessions.lock().await.remove(&id);
    match state.worker.close_session(&id).await {
        Ok(existed) => (StatusCode::OK, Json(json!({"deleted": true, "session_id": id, "existed": existed}))).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "close_failed", e.to_string()),
    }
}

pub(crate) struct SessionGuard {
    pub(crate) sessions: Arc<Mutex<SessionTable>>,
    pub(crate) sid: Option<String>,
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        if let Some(sid) = self.sid.take() {
            if let Ok(mut s) = self.sessions.try_lock() {
                s.release(&sid);
            } else {
                let sessions = Arc::clone(&self.sessions);
                tokio::spawn(async move {
                    sessions.lock().await.release(&sid);
                });
            }
        }
    }
}

pub(crate) struct CancelOnDrop {
    pub(crate) worker: WorkerClient,
    pub(crate) request_id: u64,
    pub(crate) armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            let worker = self.worker.clone();
            let rid = self.request_id;
            tokio::spawn(async move {
                let _ = worker.cancel(rid).await;
            });
        }
    }
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if req.messages.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", "empty_messages", "messages must be non-empty");
    }

    if let Err((code, msg)) =
        crate::template::validate_media_capabilities(&req.messages, state.worker.capabilities())
    {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", code, msg);
    }

    let rendered = match state.renderer.render(
        &req.messages,
        req.tools.as_deref(),
        req.reasoning_effort.as_deref(),
        req.chat_template_kwargs.as_ref(),
    ) {
        Ok(r) => r,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", "template_error", e.to_string()),
    };

    if rendered.has_images && !state.worker.capabilities().supports_image {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "image_unsupported",
            "loaded model does not accept image inputs (restart with --vision if this model supports vision)",
        );
    }

    let session_id = req
        .session_id
        .clone()
        .or_else(|| headers.get("x-executorch-session-id").and_then(|h| h.to_str().ok()).map(str::to_string));

    // Queue request through concurrency semaphore.
    let permit = match Arc::clone(&state.slots).acquire_owned().await {
        Ok(p) => p,
        Err(_) => return api_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "shutting_down", "server shutting down"),
    };

    // Acquire session slot and evict LRU idle session if at capacity
    // (including for anonymous requests following a named session).
    let evicted = if let Some(sid) = session_id.as_deref() {
        match state.sessions.lock().await.acquire(sid) {
            Ok(ev) => ev,
            Err(msg) => return api_error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", "session_busy", msg),
        }
    } else {
        state.sessions.lock().await.evict_idle_for_anonymous()
    };
    if let Some(old_sid) = evicted {
        if let Err(e) = state.worker.close_session(&old_sid).await {
            warn!("failed to evict idle session '{old_sid}': {e}");
        }
    }

    let session_guard = SessionGuard {
        sessions: Arc::clone(&state.sessions),
        sid: session_id.clone(),
    };

    let starts_in_reasoning = prompt_starts_in_reasoning(rendered.prompt.as_deref());
    let max_new_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(-1);
    let (temperature, top_p, top_k, repetition_penalty, presence_penalty) = state
        .default_sampling
        .resolve(
            req.temperature,
            req.top_p,
            req.top_k,
            req.repetition_penalty,
            req.presence_penalty,
        );
    let params = GenerateParams {
        prompt: rendered.prompt,
        prompt_segments: rendered.prompt_segments,
        session_id,
        max_new_tokens,
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        presence_penalty,
        seed: req.seed,
        stop: parse_stops(req.stop.as_ref()),
        ignore_eos: req.ignore_eos,
        prefix_cache: resolve_prefix_cache(req.prefix_cache, &headers),
    };

    let (req_id, mut rx) = match state.worker.generate(params).await {
        Ok(pair) => pair,
        Err(e) => {
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "worker_error", e.to_string());
        }
    };

    let cmpl_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let parser_format = state.parser_format;
    let created = unix_now();
    let include_usage = req.stream_options.as_ref().map(|o| o.include_usage).unwrap_or(false);
    let tools = req.tools.clone();

    if req.stream {
        let worker_for_cancel = state.worker.clone();
        let stream = async_stream_sse(
            cmpl_id,
            model,
            parser_format,
            created,
            include_usage,
            tools,
            starts_in_reasoning,
            worker_for_cancel,
            req_id,
            rx,
            permit,
            session_guard,
        );
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }

    // Non-streaming response.
    let mut parser = StreamParser::with_format(parser_format, tools, starts_in_reasoning);
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut stats = WorkerStats::default();
    let mut cancel = CancelOnDrop {
        worker: state.worker.clone(),
        request_id: req_id,
        armed: true,
    };

    while let Some(ev) = rx.recv().await {
        match ev {
            WorkerEvent::Token(tok) => {
                for d in parser.push(&tok) {
                    if let Some(c) = d.content {
                        content.push_str(&c);
                    }
                    if let Some(r) = d.reasoning_content {
                        reasoning.push_str(&r);
                    }
                    tool_calls.extend(d.tool_calls);
                }
            }
            WorkerEvent::Done(st) => {
                stats = st;
                cancel.armed = false;
                break;
            }
            WorkerEvent::Error { code, message } => {
                cancel.armed = false;
                if code == "context_length_exceeded" {
                    return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", &code, message);
                }
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", &code, message);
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
        tool_calls.extend(d.tool_calls);
    }

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if stats.finish_reason == "length" {
        "length"
    } else {
        "stop"
    };

    let mut message = json!({
        "role": "assistant",
        "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
    });
    if !reasoning.is_empty() {
        message.as_object_mut().unwrap().insert("reasoning_content".into(), Value::String(reasoning));
    }
    if !tool_calls.is_empty() {
        message.as_object_mut().unwrap().insert("tool_calls".into(), serde_json::to_value(&tool_calls).unwrap());
    }

    drop(cancel);
    drop(session_guard);
    drop(permit);

    Json(json!({
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": usage_json(&stats),
    }))
    .into_response()
}

#[allow(clippy::too_many_arguments)]
fn async_stream_sse(
    cmpl_id: String,
    model: String,
    parser_format: crate::parser::ParserFormat,
    created: u64,
    include_usage: bool,
    tools: Option<Vec<Value>>,
    starts_in_reasoning: bool,
    worker: WorkerClient,
    req_id: u64,
    mut rx: tokio::sync::mpsc::Receiver<WorkerEvent>,
    permit: tokio::sync::OwnedSemaphorePermit,
    session_guard: SessionGuard,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let (tx, out_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(128);
    tokio::spawn(async move {
        let _permit = permit;
        let _session_guard = session_guard;
        let mut cancel = CancelOnDrop {
            worker,
            request_id: req_id,
            armed: true,
        };
        let mut parser = StreamParser::with_format(parser_format, tools, starts_in_reasoning);
        let emit = |val: Value| {
            let data = serde_json::to_string(&val).unwrap_or_default();
            Event::default().data(data)
        };

        // Initial role chunk.
        let role_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant"},
                "finish_reason": null,
            }]
        });
        if tx.send(Ok(emit(role_chunk))).await.is_err() {
            return;
        }

        let mut finish_stats = WorkerStats::default();
        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Token(tok) => {
                    for d in parser.push(&tok) {
                        let mut delta = Map::new();
                        if let Some(c) = d.content {
                            delta.insert("content".into(), Value::String(c));
                        }
                        if let Some(r) = d.reasoning_content {
                            delta.insert("reasoning_content".into(), Value::String(r));
                        }
                        if !d.tool_calls.is_empty() {
                            delta.insert("tool_calls".into(), serde_json::to_value(&d.tool_calls).unwrap());
                        }
                        if !delta.is_empty() {
                            let chunk = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": null,
                                }]
                            });
                            if tx.send(Ok(emit(chunk))).await.is_err() {
                                return;
                            }
                        }
                    }
                }
                WorkerEvent::Done(st) => {
                    finish_stats = st;
                    cancel.armed = false;
                    break;
                }
                WorkerEvent::Error { code, message } => {
                    cancel.armed = false;
                    let err_chunk = json!({
                        "error": {"message": message, "code": code}
                    });
                    let _ = tx.send(Ok(emit(err_chunk))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            }
        }

        for d in parser.finish() {
            let mut delta = Map::new();
            if let Some(c) = d.content {
                delta.insert("content".into(), Value::String(c));
            }
            if let Some(r) = d.reasoning_content {
                delta.insert("reasoning_content".into(), Value::String(r));
            }
            if !d.tool_calls.is_empty() {
                delta.insert("tool_calls".into(), serde_json::to_value(&d.tool_calls).unwrap());
            }
            if !delta.is_empty() {
                let chunk = json!({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                });
                if tx.send(Ok(emit(chunk))).await.is_err() {
                    return;
                }
            }
        }

        let finish_reason = if parser.has_tool_calls() {
            "tool_calls"
        } else if finish_stats.finish_reason == "length" {
            "length"
        } else {
            "stop"
        };

        let mut final_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
        });
        if include_usage {
            final_chunk.as_object_mut().unwrap().insert("usage".into(), usage_json(&finish_stats));
        }
        let _ = tx.send(Ok(emit(final_chunk))).await;
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });
    tokio_stream::wrappers::ReceiverStream::new(out_rx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sampling_reads_generation_config_including_rep_penalty() {
        let dir = std::env::temp_dir().join(format!("smiddy_samp_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"do_sample":true,"temperature":0.7,"top_p":0.8,"top_k":20,"repetition_penalty":1.05}"#,
        )
        .unwrap();
        let ds = DefaultSampling::from_model_dir(&dir);
        assert_eq!(ds.temperature, 0.7);
        assert_eq!(ds.top_p, Some(0.8));
        assert_eq!(ds.top_k, Some(20));
        assert_eq!(ds.repetition_penalty, Some(1.05));
        assert_eq!(ds.presence_penalty, None);

        // Omitted client params inherit model defaults.
        assert_eq!(
            ds.resolve(None, None, None, None, None),
            (0.7, Some(0.8), Some(20), Some(1.05), None)
        );
        // Explicit greedy T=0 disables sampling defaults unless explicitly requested.
        assert_eq!(
            ds.resolve(Some(0.0), None, None, None, None),
            (0.0, None, None, None, None)
        );
        // Explicit penalty at T=0 is preserved.
        assert_eq!(
            ds.resolve(Some(0.0), None, None, Some(1.1), Some(0.5)),
            (0.0, None, None, Some(1.1), Some(0.5))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_table_acquires_rejects_busy_and_evicts_lru() {
        let mut st = SessionTable::new(2);
        assert_eq!(st.acquire("s1"), Ok(None));
        assert!(st.acquire("s1").is_err());
        assert_eq!(st.acquire("s2"), Ok(None));
        assert!(st.acquire("s3").is_err()); // both busy
        st.release("s1");
        assert_eq!(st.acquire("s3"), Ok(Some("s1".into())));
        assert_eq!(st.active_count(), 2);
        st.release("s2");
        assert_eq!(st.evict_idle_for_anonymous(), Some("s2".into()));
    }

    #[test]
    fn resolve_prefix_cache_respects_body_and_header() {
        let mut h = HeaderMap::new();
        assert!(resolve_prefix_cache(None, &h));
        assert!(!resolve_prefix_cache(Some(false), &h));
        h.insert("x-smiddy-prefix-cache", "0".parse().unwrap());
        assert!(!resolve_prefix_cache(None, &h));
        assert!(resolve_prefix_cache(Some(true), &h));
    }

    #[test]
    fn parse_stops_handles_string_and_array() {
        assert_eq!(parse_stops(Some(&json!("END"))), vec!["END"]);
        assert_eq!(parse_stops(Some(&json!(["A", "B"]))), vec!["A", "B"]);
        assert!(parse_stops(None).is_empty());
    }
}
