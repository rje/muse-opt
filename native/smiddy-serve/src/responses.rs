use crate::parser::StreamParser;
use crate::server::{api_error, unix_now, AppState, CancelOnDrop, SessionGuard};
use crate::template::{prompt_starts_in_reasoning, ChatMessage, ToolCall, ToolFunctionCall};
use crate::worker::{GenerateParams, WorkerClient, WorkerEvent, WorkerStats};
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream::Stream;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct StoredResponse {
    pub response_json: Value,
    pub messages: Vec<ChatMessage>,
}

/// Bounded FIFO/LRU store of prior Responses so `previous_response_id` chains
/// reconstruct exact prompt history and hit the engine's KV prefix cache.
#[derive(Debug)]
pub struct ResponseStore {
    max_entries: usize,
    entries: HashMap<String, StoredResponse>,
    order: VecDeque<String>,
}

impl ResponseStore {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn insert(&mut self, id: String, value: StoredResponse) {
        if self.entries.contains_key(&id) {
            self.order.retain(|k| k != &id);
        }
        while self.entries.len() >= self.max_entries {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        self.order.push_back(id.clone());
        self.entries.insert(id, value);
    }

    pub fn get(&self, id: &str) -> Option<&StoredResponse> {
        self.entries.get(id)
    }

    pub fn remove(&mut self, id: &str) -> bool {
        if self.entries.remove(id).is_some() {
            self.order.retain(|k| k != id);
            true
        } else {
            false
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ReasoningParam {
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateResponseRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: Value,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning: Option<ReasoningParam>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub max_output_tokens: Option<i32>,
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
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default)]
    pub prefix_cache: Option<bool>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
}

/// Normalize flat Responses API function tools into Chat Completions shape.
pub fn normalize_tools(tools: Option<&[Value]>) -> Option<Vec<Value>> {
    let list = tools?;
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        let ttype = t.get("type").and_then(Value::as_str).unwrap_or("");
        if ttype == "function" && t.get("function").is_none() {
            let mut fn_obj = Map::new();
            for key in ["name", "description", "parameters", "strict"] {
                if let Some(v) = t.get(key) {
                    fn_obj.insert(key.to_string(), v.clone());
                }
            }
            out.push(json!({
                "type": "function",
                "function": Value::Object(fn_obj),
            }));
        } else {
            out.push(t.clone());
        }
    }
    Some(out)
}

fn normalize_content_parts(content: Option<&Value>) -> Result<Option<Value>, String> {
    let Some(val) = content else {
        return Ok(None);
    };
    match val {
        Value::String(s) => Ok(Some(Value::String(s.clone()))),
        Value::Array(arr) => {
            let mut parts = Vec::with_capacity(arr.len());
            for part in arr {
                let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "input_text" | "output_text" | "text" => {
                        let txt = part.get("text").and_then(Value::as_str).unwrap_or("");
                        parts.push(json!({"type": "text", "text": txt}));
                    }
                    "input_image" | "image_url" => {
                        let mut norm = Map::new();
                        norm.insert("type".into(), Value::String("input_image".into()));
                        if let Some(iu) = part.get("image_url") {
                            norm.insert("image_url".into(), iu.clone());
                        } else if let Some(u) = part.get("url") {
                            norm.insert("url".into(), u.clone());
                        }
                        parts.push(Value::Object(norm));
                    }
                    "image" | "video_url" | "input_video" | "video"
                    | "input_audio" | "audio_url" | "audio"
                    | "input_file" | "file" => {
                        parts.push(json!({"type": ptype}));
                    }
                    _ => {
                        return Err(format!("unsupported content part type '{ptype}'"));
                    }
                }
            }
            if parts.is_empty() {
                Ok(None)
            } else if parts.len() == 1 && parts[0].get("type").and_then(Value::as_str) == Some("text") {
                Ok(parts[0].get("text").cloned())
            } else {
                Ok(Some(Value::Array(parts)))
            }
        }
        Value::Null => Ok(None),
        other => Ok(Some(Value::String(other.to_string()))),
    }
}

/// Convert Responses API `input` (string or item array) into `ChatMessage` items.
pub fn parse_input_items(input: &Value) -> Result<Vec<ChatMessage>, String> {
    match input {
        Value::String(s) => Ok(vec![ChatMessage {
            role: "user".into(),
            content: Some(Value::String(s.clone())),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }]),
        Value::Array(items) => {
            let mut msgs: Vec<ChatMessage> = Vec::new();
            let mut pending_call_names: HashMap<String, String> = HashMap::new();
            let mut pending_reasoning: Option<String> = None;
            for item in items {
                let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
                match itype {
                    "reasoning" => {
                        let mut parts: Vec<String> = Vec::new();
                        if let Some(arr) = item.get("summary").and_then(Value::as_array) {
                            for s in arr {
                                if let Some(t) = s.get("text").and_then(Value::as_str) {
                                    if !t.is_empty() {
                                        parts.push(t.to_string());
                                    }
                                }
                            }
                        } else if let Some(t) = item.get("text").and_then(Value::as_str) {
                            if !t.is_empty() {
                                parts.push(t.to_string());
                            }
                        }
                        if !parts.is_empty() {
                            let joined = parts.join("\n");
                            match &mut pending_reasoning {
                                Some(prev) => {
                                    prev.push('\n');
                                    prev.push_str(&joined);
                                }
                                None => pending_reasoning = Some(joined),
                            }
                        }
                        continue;
                    }
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let name = item.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                        let args = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".to_string(),
                        };
                        if !call_id.is_empty() && !name.is_empty() {
                            pending_call_names.insert(call_id.clone(), name.clone());
                        }
                        let tc = ToolCall {
                            index: Some(0),
                            id: if call_id.is_empty() { None } else { Some(call_id) },
                            call_type: "function".into(),
                            function: ToolFunctionCall {
                                name: Some(name),
                                arguments: Some(args),
                            },
                        };
                        if let Some(last) = msgs.last_mut().filter(|m| m.role == "assistant" && m.tool_calls.is_some()) {
                            let list = last.tool_calls.as_mut().unwrap();
                            let mut tc2 = tc;
                            tc2.index = Some(list.len());
                            list.push(tc2);
                            if last.reasoning_content.is_none() {
                                last.reasoning_content = pending_reasoning.take();
                            }
                        } else {
                            msgs.push(ChatMessage {
                                role: "assistant".into(),
                                content: None,
                                name: None,
                                reasoning_content: pending_reasoning.take(),
                                tool_calls: Some(vec![tc]),
                                tool_call_id: None,
                            });
                        }
                    }
                    "function_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let output_str = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => String::new(),
                        };
                        let name = pending_call_names.get(&call_id).cloned();
                        msgs.push(ChatMessage {
                            role: "tool".into(),
                            content: Some(Value::String(output_str)),
                            name,
                            reasoning_content: None,
                            tool_calls: None,
                            tool_call_id: if call_id.is_empty() { None } else { Some(call_id) },
                        });
                    }
                    _ => {
                        let role = item
                            .get("role")
                            .and_then(Value::as_str)
                            .ok_or_else(|| format!("unsupported input item without role: {item}"))?;
                        let content = normalize_content_parts(item.get("content"))?;
                        let explicit_rc = item
                            .get("reasoning_content")
                            .or_else(|| item.get("reasoning"))
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        let rc = if role == "assistant" {
                            explicit_rc.or_else(|| pending_reasoning.take())
                        } else {
                            pending_reasoning = None;
                            explicit_rc
                        };
                        msgs.push(ChatMessage {
                            role: role.to_string(),
                            content,
                            name: item.get("name").and_then(Value::as_str).map(str::to_string),
                            reasoning_content: rc,
                            tool_calls: None,
                            tool_call_id: item
                                .get("tool_call_id")
                                .and_then(Value::as_str)
                                .map(str::to_string),
                        });
                    }
                }
            }
            Ok(msgs)
        }
        other => Err(format!("input must be a string or array of items, got {other}")),
    }
}

fn responses_usage_json(stats: &WorkerStats) -> Value {
    json!({
        "input_tokens": stats.prompt_tokens,
        "input_tokens_details": {
            "cached_tokens": stats.reused_prompt_tokens,
        },
        "output_tokens": stats.completion_tokens,
        "output_tokens_details": {
            "reasoning_tokens": 0,
        },
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
    })
}

fn build_output_items(
    reasoning: &str,
    content: &str,
    tool_calls: &[ToolCall],
) -> (Vec<Value>, String) {
    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "id": format!("rs_{}", Uuid::new_v4().simple()),
            "type": "reasoning",
            "status": "completed",
            "summary": [{
                "type": "summary_text",
                "text": reasoning,
            }],
        }));
    }
    if !content.is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "id": format!("msg_{}", Uuid::new_v4().simple()),
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "text": content,
                "annotations": [],
            }],
        }));
    }
    for tc in tool_calls {
        let call_id = tc
            .id
            .clone()
            .unwrap_or_else(|| format!("call_{}", Uuid::new_v4().simple()));
        output.push(json!({
            "id": format!("fc_{}", Uuid::new_v4().simple()),
            "type": "function_call",
            "call_id": call_id,
            "name": tc.function.name.clone().unwrap_or_default(),
            "arguments": tc.function.arguments.clone().unwrap_or_else(|| "{}".into()),
            "status": "completed",
        }));
    }
    (output, content.to_string())
}

fn build_response_object(
    resp_id: &str,
    created: u64,
    model: &str,
    status: &str,
    incomplete_reason: Option<&str>,
    output: Vec<Value>,
    output_text: &str,
    usage: Option<Value>,
    previous_response_id: Option<&str>,
    instructions: Option<&str>,
) -> Value {
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": status,
        "error": Value::Null,
        "incomplete_details": incomplete_reason.map(|r| json!({"reason": r})).unwrap_or(Value::Null),
        "instructions": instructions.map(|s| Value::String(s.to_string())).unwrap_or(Value::Null),
        "model": model,
        "output": output,
        "output_text": output_text,
        "previous_response_id": previous_response_id.map(|s| Value::String(s.to_string())).unwrap_or(Value::Null),
        "usage": usage.unwrap_or(Value::Null),
    })
}

fn assistant_history_message(
    reasoning: &str,
    content: &str,
    tool_calls: &[ToolCall],
) -> ChatMessage {
    ChatMessage {
        role: "assistant".into(),
        content: if content.is_empty() && !tool_calls.is_empty() {
            None
        } else {
            Some(Value::String(content.to_string()))
        },
        name: None,
        reasoning_content: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning.to_string())
        },
        tool_calls: if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls.to_vec())
        },
        tool_call_id: None,
    }
}

pub async fn get_response(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.responses.lock().await.get(&id) {
        Some(entry) => (StatusCode::OK, Json(entry.response_json.clone())).into_response(),
        None => api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            format!("response '{id}' not found"),
        ),
    }
}

pub async fn delete_response(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let deleted = state.responses.lock().await.remove(&id);
    if deleted {
        (
            StatusCode::OK,
            Json(json!({"id": id, "object": "response", "deleted": true})),
        )
            .into_response()
    } else {
        api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            format!("response '{id}' not found"),
        )
    }
}

pub async fn create_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CreateResponseRequest>,
) -> Response {
    let new_msgs = match parse_input_items(&req.input) {
        Ok(m) => m,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_input",
                e,
            )
        }
    };

    let mut messages: Vec<ChatMessage> = if let Some(prev_id) = req.previous_response_id.as_deref() {
        let store = state.responses.lock().await;
        match store.get(prev_id) {
            Some(prev) => prev.messages.clone(),
            None => {
                return api_error(
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    "response_not_found",
                    format!("previous_response_id '{prev_id}' not found"),
                )
            }
        }
    } else {
        Vec::new()
    };

    if let Some(inst) = req.instructions.as_deref() {
        if !inst.is_empty() {
            let sys_msg = ChatMessage {
                role: "system".into(),
                content: Some(Value::String(inst.to_string())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            };
            if messages.first().map(|m| m.role.as_str()) == Some("system") {
                messages[0] = sys_msg;
            } else {
                messages.insert(0, sys_msg);
            }
        }
    }
    messages.extend(new_msgs);

    if messages.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_input",
            "input produced no messages",
        );
    }

    let tools = normalize_tools(req.tools.as_deref());
    let effort = req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_deref())
        .or(req.reasoning_effort.as_deref());

    if let Err((code, msg)) =
        crate::template::validate_media_capabilities(&messages, state.worker.capabilities())
    {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", code, msg);
    }

    let rendered = match state.renderer.render(
        &messages,
        tools.as_deref(),
        effort,
        req.chat_template_kwargs.as_ref(),
    ) {
        Ok(r) => r,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "template_error",
                e.to_string(),
            )
        }
    };

    if rendered.has_images && !state.worker.capabilities().supports_image {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "image_unsupported",
            "loaded model does not accept image inputs (restart with --vision if this model supports vision)",
        );
    }

    let session_id = req.session_id.clone().or_else(|| {
        headers
            .get("x-executorch-session-id")
            .and_then(|h| h.to_str().ok())
            .map(str::to_string)
    });

    let permit = match Arc::clone(&state.slots).acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "shutting_down",
                "server shutting down",
            )
        }
    };

    let evicted = if let Some(sid) = session_id.as_deref() {
        match state.sessions.lock().await.acquire(sid) {
            Ok(ev) => ev,
            Err(msg) => {
                return api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "session_busy",
                    msg,
                )
            }
        }
    } else {
        state.sessions.lock().await.evict_idle_for_anonymous()
    };
    if let Some(old_sid) = evicted {
        let _ = state.worker.close_session(&old_sid).await;
    }

    let session_guard = SessionGuard {
        sessions: Arc::clone(&state.sessions),
        sid: session_id.clone(),
    };

    let starts_in_reasoning = prompt_starts_in_reasoning(rendered.prompt.as_deref());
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
        max_new_tokens: req.max_output_tokens.unwrap_or(-1),
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        presence_penalty,
        seed: req.seed,
        stop: crate::server::parse_stops(req.stop.as_ref()),
        ignore_eos: req.ignore_eos,
        prefix_cache: crate::server::resolve_prefix_cache(req.prefix_cache, &headers),
    };

    let (req_id, mut rx) = match state.worker.generate(params).await {
        Ok(pair) => pair,
        Err(e) => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "worker_error",
                e.to_string(),
            )
        }
    };

    let resp_id = format!("resp_{}", Uuid::new_v4().simple());
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let parser_format = state.parser_format;
    let created = unix_now();
    let should_store = req.store.unwrap_or(true);

    if req.stream {
        let stream = stream_responses_sse(
            resp_id,
            model,
            parser_format,
            created,
            tools,
            starts_in_reasoning,
            req.previous_response_id,
            req.instructions,
            messages,
            should_store,
            state.responses.clone(),
            state.worker.clone(),
            req_id,
            rx,
            permit,
            session_guard,
        );
        return Sse::new(stream).keep_alive(KeepAlive::default()).into_response();
    }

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

    let (status, incomplete_reason) = if stats.finish_reason == "length" && tool_calls.is_empty() {
        ("incomplete", Some("max_output_tokens"))
    } else {
        ("completed", None)
    };
    let (output, output_text) = build_output_items(&reasoning, &content, &tool_calls);
    let resp_json = build_response_object(
        &resp_id,
        created,
        &model,
        status,
        incomplete_reason,
        output,
        &output_text,
        Some(responses_usage_json(&stats)),
        req.previous_response_id.as_deref(),
        req.instructions.as_deref(),
    );

    if should_store {
        messages.push(assistant_history_message(&reasoning, &content, &tool_calls));
        state.responses.lock().await.insert(
            resp_id,
            StoredResponse {
                response_json: resp_json.clone(),
                messages,
            },
        );
    }

    drop(cancel);
    drop(session_guard);
    drop(permit);

    (StatusCode::OK, Json(resp_json)).into_response()
}

#[allow(clippy::too_many_arguments)]
fn stream_responses_sse(
    resp_id: String,
    model: String,
    parser_format: crate::parser::ParserFormat,
    created: u64,
    tools: Option<Vec<Value>>,
    starts_in_reasoning: bool,
    previous_response_id: Option<String>,
    instructions: Option<String>,
    mut messages: Vec<ChatMessage>,
    should_store: bool,
    store: Arc<tokio::sync::Mutex<ResponseStore>>,
    worker: WorkerClient,
    req_id: u64,
    mut rx: mpsc::Receiver<WorkerEvent>,
    permit: tokio::sync::OwnedSemaphorePermit,
    session_guard: SessionGuard,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let (tx, out_rx) = mpsc::channel::<Result<Event, Infallible>>(128);
    tokio::spawn(async move {
        let _permit = permit;
        let _session_guard = session_guard;
        let mut cancel = CancelOnDrop {
            worker,
            request_id: req_id,
            armed: true,
        };
        let mut seq: u64 = 0;
        let send_ev = |tx: &mpsc::Sender<Result<Event, Infallible>>, name: &'static str, mut payload: Value, seq: &mut u64| {
            let cur = *seq;
            *seq += 1;
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("type".into(), Value::String(name.to_string()));
                obj.insert("sequence_number".into(), json!(cur));
            }
            let data = serde_json::to_string(&payload).unwrap_or_default();
            let ev = Event::default().event(name).data(data);
            tx.try_send(Ok(ev))
        };
        let emit = async |name: &'static str, mut payload: Value, seq: &mut u64| -> bool {
            let cur = *seq;
            *seq += 1;
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("type".into(), Value::String(name.to_string()));
                obj.insert("sequence_number".into(), json!(cur));
            }
            let data = serde_json::to_string(&payload).unwrap_or_default();
            tx.send(Ok(Event::default().event(name).data(data))).await.is_ok()
        };
        let _ = send_ev;

        let init_resp = build_response_object(
            &resp_id,
            created,
            &model,
            "in_progress",
            None,
            Vec::new(),
            "",
            None,
            previous_response_id.as_deref(),
            instructions.as_deref(),
        );
        if !emit("response.created", json!({"response": init_resp}), &mut seq).await {
            return;
        }
        if !emit("response.in_progress", json!({"response": init_resp}), &mut seq).await {
            return;
        }

        let mut parser = StreamParser::with_format(parser_format, tools, starts_in_reasoning);
        let mut reasoning = String::new();
        let mut cur_rs_text = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut stats = WorkerStats::default();

        let mut next_output_index: usize = 0;
        let mut rs_item_id: Option<String> = None;
        let mut rs_output_index: usize = 0;
        let mut msg_item_id: Option<String> = None;
        let mut msg_output_index: usize = 0;
        let mut done_items: Vec<Value> = Vec::new();

        let mut deltas = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Token(tok) => {
                    deltas.extend(parser.push(&tok));
                }
                WorkerEvent::Done(st) => {
                    stats = st;
                    cancel.armed = false;
                    deltas.extend(parser.finish());
                }
                WorkerEvent::Error { code, message } => {
                    cancel.armed = false;
                    let _ = emit(
                        "response.failed",
                        json!({"response": { "id": resp_id, "status": "failed", "error": {"code": code, "message": message} }}),
                        &mut seq,
                    )
                    .await;
                    return;
                }
            }

            for d in deltas.drain(..) {
                if let Some(r) = d.reasoning_content {
                    if rs_item_id.is_none() {
                        let id = format!("rs_{}", Uuid::new_v4().simple());
                        rs_output_index = next_output_index;
                        next_output_index += 1;
                        cur_rs_text.clear();
                        let item = json!({
                            "id": id,
                            "type": "reasoning",
                            "status": "in_progress",
                            "summary": [],
                        });
                        if !emit("response.output_item.added", json!({"output_index": rs_output_index, "item": item}), &mut seq).await {
                            return;
                        }
                        rs_item_id = Some(id);
                    }
                    reasoning.push_str(&r);
                    cur_rs_text.push_str(&r);
                    if !emit(
                        "response.reasoning_summary_text.delta",
                        json!({"item_id": rs_item_id.as_deref().unwrap(), "output_index": rs_output_index, "summary_index": 0, "delta": r}),
                        &mut seq,
                    )
                    .await
                    {
                        return;
                    }
                }
                if let Some(c) = d.content {
                    if let Some(rid) = rs_item_id.take() {
                        let rs_block = std::mem::take(&mut cur_rs_text);
                        let item = json!({
                            "id": rid,
                            "type": "reasoning",
                            "status": "completed",
                            "summary": [{"type": "summary_text", "text": rs_block}],
                        });
                        let _ = emit("response.reasoning_summary_text.done", json!({"item_id": rid, "output_index": rs_output_index, "summary_index": 0, "text": rs_block}), &mut seq).await;
                        let _ = emit("response.output_item.done", json!({"output_index": rs_output_index, "item": item}), &mut seq).await;
                        done_items.push(item);
                    }
                    if msg_item_id.is_none() {
                        let id = format!("msg_{}", Uuid::new_v4().simple());
                        msg_output_index = next_output_index;
                        next_output_index += 1;
                        let item = json!({
                            "id": id,
                            "type": "message",
                            "role": "assistant",
                            "status": "in_progress",
                            "content": [],
                        });
                        if !emit("response.output_item.added", json!({"output_index": msg_output_index, "item": item}), &mut seq).await {
                            return;
                        }
                        if !emit("response.content_part.added", json!({"item_id": id, "output_index": msg_output_index, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}), &mut seq).await {
                            return;
                        }
                        msg_item_id = Some(id);
                    }
                    content.push_str(&c);
                    if !emit(
                        "response.output_text.delta",
                        json!({"item_id": msg_item_id.as_deref().unwrap(), "output_index": msg_output_index, "content_index": 0, "delta": c}),
                        &mut seq,
                    )
                    .await
                    {
                        return;
                    }
                }
                for tc in d.tool_calls {
                    tool_calls.push(tc);
                }
            }

            if !cancel.armed {
                break;
            }
        }

        // Close any open reasoning/message items.
        if let Some(rid) = rs_item_id.take() {
            let rs_block = std::mem::take(&mut cur_rs_text);
            let item = json!({
                "id": rid,
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": rs_block}],
            });
            let _ = emit("response.reasoning_summary_text.done", json!({"item_id": rid, "output_index": rs_output_index, "summary_index": 0, "text": rs_block}), &mut seq).await;
            let _ = emit("response.output_item.done", json!({"output_index": rs_output_index, "item": item}), &mut seq).await;
            done_items.push(item);
        }
        if let Some(mid) = msg_item_id.take() {
            let part = json!({"type": "output_text", "text": content, "annotations": []});
            let item = json!({
                "id": mid,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [part.clone()],
            });
            let _ = emit("response.output_text.done", json!({"item_id": mid, "output_index": msg_output_index, "content_index": 0, "text": content}), &mut seq).await;
            let _ = emit("response.content_part.done", json!({"item_id": mid, "output_index": msg_output_index, "content_index": 0, "part": part}), &mut seq).await;
            let _ = emit("response.output_item.done", json!({"output_index": msg_output_index, "item": item}), &mut seq).await;
            done_items.push(item);
        } else if content.is_empty() && tool_calls.is_empty() {
            // Parity with non-streaming `build_output_items`: emit an empty assistant message item.
            let mid = format!("msg_{}", Uuid::new_v4().simple());
            let idx = next_output_index;
            next_output_index += 1;
            let part = json!({"type": "output_text", "text": "", "annotations": []});
            let pending = json!({"id": mid, "type": "message", "role": "assistant", "status": "in_progress", "content": []});
            let done = json!({"id": mid, "type": "message", "role": "assistant", "status": "completed", "content": [part.clone()]});
            let _ = emit("response.output_item.added", json!({"output_index": idx, "item": pending}), &mut seq).await;
            let _ = emit("response.content_part.added", json!({"item_id": mid, "output_index": idx, "content_index": 0, "part": part}), &mut seq).await;
            let _ = emit("response.output_text.done", json!({"item_id": mid, "output_index": idx, "content_index": 0, "text": ""}), &mut seq).await;
            let _ = emit("response.content_part.done", json!({"item_id": mid, "output_index": idx, "content_index": 0, "part": part}), &mut seq).await;
            let _ = emit("response.output_item.done", json!({"output_index": idx, "item": done}), &mut seq).await;
            done_items.push(done);
        }
        for tc in &tool_calls {
            let fc_id = format!("fc_{}", Uuid::new_v4().simple());
            let call_id = tc.id.clone().unwrap_or_else(|| format!("call_{}", Uuid::new_v4().simple()));
            let name = tc.function.name.clone().unwrap_or_default();
            let args = tc.function.arguments.clone().unwrap_or_else(|| "{}".into());
            let idx = next_output_index;
            next_output_index += 1;
            let pending = json!({"id": fc_id, "type": "function_call", "call_id": call_id, "name": name, "arguments": "", "status": "in_progress"});
            let done = json!({"id": fc_id, "type": "function_call", "call_id": call_id, "name": name, "arguments": args, "status": "completed"});
            let _ = emit("response.output_item.added", json!({"output_index": idx, "item": pending}), &mut seq).await;
            let _ = emit("response.function_call_arguments.delta", json!({"item_id": fc_id, "output_index": idx, "delta": args}), &mut seq).await;
            let _ = emit("response.function_call_arguments.done", json!({"item_id": fc_id, "output_index": idx, "arguments": args}), &mut seq).await;
            let _ = emit("response.output_item.done", json!({"output_index": idx, "item": done}), &mut seq).await;
            done_items.push(done);
        }

        let (status, incomplete_reason) = if stats.finish_reason == "length" && tool_calls.is_empty() {
            ("incomplete", Some("max_output_tokens"))
        } else {
            ("completed", None)
        };
        let resp_json = build_response_object(
            &resp_id,
            created,
            &model,
            status,
            incomplete_reason,
            done_items,
            &content,
            Some(responses_usage_json(&stats)),
            previous_response_id.as_deref(),
            instructions.as_deref(),
        );
        if should_store {
            messages.push(assistant_history_message(&reasoning, &content, &tool_calls));
            store.lock().await.insert(
                resp_id,
                StoredResponse {
                    response_json: resp_json.clone(),
                    messages,
                },
            );
        }
        let terminal_event = if status == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        let _ = emit(terminal_event, json!({"response": resp_json}), &mut seq).await;
    });
    tokio_stream::wrappers::ReceiverStream::new(out_rx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_flat_and_nested_tools() {
        let tools = vec![
            json!({"type": "function", "name": "ping", "description": "Ping host", "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}}),
            json!({"type": "function", "function": {"name": "ls", "description": "List files"}}),
        ];
        let norm = normalize_tools(Some(&tools)).unwrap();
        assert_eq!(norm[0]["function"]["name"], "ping");
        assert_eq!(norm[0]["function"]["description"], "Ping host");
        assert_eq!(norm[1]["function"]["name"], "ls");
    }

    #[test]
    fn parses_string_and_tool_roundtrip_input() {
        let m1 = parse_input_items(&json!("Hello")).unwrap();
        assert_eq!(m1.len(), 1);
        assert_eq!(m1[0].role, "user");
        assert_eq!(m1[0].content, Some(json!("Hello")));

        let items = json!([
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Check host"}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "ignored"}]},
            {"type": "function_call", "call_id": "call_1", "name": "ping", "arguments": "{\"host\":\"localhost\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
        ]);
        let m2 = parse_input_items(&items).unwrap();
        assert_eq!(m2.len(), 3);
        assert_eq!(m2[0].role, "user");
        assert_eq!(m2[1].role, "assistant");
        assert_eq!(m2[1].reasoning_content.as_deref(), Some("ignored"));
        assert_eq!(m2[1].tool_calls.as_ref().unwrap()[0].function.name.as_deref(), Some("ping"));
        assert_eq!(m2[2].role, "tool");
        assert_eq!(m2[2].name.as_deref(), Some("ping"));
    }

    #[test]
    fn response_store_evicts_oldest() {
        let mut s = ResponseStore::new(2);
        s.insert("r1".into(), StoredResponse { response_json: json!({"id": "r1"}), messages: vec![] });
        s.insert("r2".into(), StoredResponse { response_json: json!({"id": "r2"}), messages: vec![] });
        s.insert("r3".into(), StoredResponse { response_json: json!({"id": "r3"}), messages: vec![] });
        assert!(s.get("r1").is_none());
        assert!(s.get("r2").is_some());
        assert!(s.get("r3").is_some());
        assert!(s.remove("r2"));
        assert!(s.get("r2").is_none());
    }
}
