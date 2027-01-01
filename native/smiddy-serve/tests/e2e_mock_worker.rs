use axum::body::Body;
use axum::http::{Request, StatusCode};
use smiddy::hw::{build_launch_plan, Arch, GpuInfo, PlanOptions, Tier};
use smiddy::server::{build_router, AppState, SessionTable};
use smiddy::template::ChatRenderer;
use smiddy::worker::WorkerClient;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::{Mutex, Semaphore};
use tower::ServiceExt;

async fn spawn_mock_server_with_caps(max_sessions: u32, supports_image: bool) -> (axum::Router, WorkerClient) {
    let dir = std::env::temp_dir().join(format!("smiddy_mock_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let script_path = dir.join("mock_worker.py");
    let img_flag = if supports_image { "True" } else { "False" };
    let script = format!(r#"#!/usr/bin/env python3
import json, sys, time
print(json.dumps({{"ready": True, "supports_image": {img_flag}, "supports_video": False, "supports_audio": False}}), flush=True)
sessions = set()
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    rid = req.get("request_id")
    if op == "close":
        sid = req.get("session_id")
        existed = sid in sessions
        sessions.discard(sid)
        print(json.dumps({{"request_id": rid, "closed": True, "existed": existed}}), flush=True)
    elif op == "cancel":
        print(json.dumps({{"request_id": rid, "cancelled": True}}), flush=True)
    elif op == "generate":
        sid = req.get("session_id")
        reused = 100 if (sid and sid in sessions) else 0
        if sid:
            sessions.add(sid)
        prompt = req.get("prompt", "")
        segs = req.get("prompt_segments")
        has_img_seg = isinstance(segs, list) and any(isinstance(s, dict) and "image" in s for s in segs)
        if has_img_seg:
            out = "<|start|>assistant to=user<|message|>Saw image!<|eot|>"
        elif "USE_TOOL" in prompt:
            out = (
                "<|start|>assistant to=self<|message|>Calling tool<|eom|>"
                "<|start|>assistant to=ping<|message|>"
                "<atem:function_calls><atem:invoke name=\"ping\">"
                "<atem:parameter name=\"host\">localhost</atem:parameter>"
                "</atem:invoke></atem:function_calls><|eom|>"
            )
        else:
            out = "<|start|>assistant to=self<|message|>ok<|eom|><|start|>assistant to=user<|message|>Hello from mock!<|eot|>"
        for i in range(0, len(out), 7):
            print(json.dumps({{"request_id": rid, "token": out[i:i+7]}}), flush=True)
        print(json.dumps({{
            "request_id": rid,
            "done": True,
            "finish_reason": "stop",
            "cancelled": False,
            "prompt_tokens": 120,
            "completion_tokens": 16,
            "reused_prompt_tokens": reused,
        }}), flush=True)
"#);
    std::fs::write(&script_path, script).unwrap();
    let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script_path, perms).unwrap();

    let worker = WorkerClient::spawn(&script_path, &[], &BTreeMap::new())
        .await
        .expect("mock worker spawn");
    let gpu = GpuInfo {
        name: "Mock GPU".into(),
        compute_cap: 12.0,
        vram_total_mib: 32607,
        pcie_gen_current: Some(5),
        pcie_width_current: Some(16),
        pcie_gen_max: Some(5),
        pcie_width_max: Some(16),
        driver_version: "0".into(),
    };
    let plan = build_launch_plan(PlanOptions {
        gpu: &gpu,
        arch: Arch::Sm120,
        tier: Tier::Vram24Gb,
        context_override: Some(32768),
        max_sessions,
        tiered_256k: false,
        sam_63: false,
        tree_verify_override: None,
        model_path: Path::new("/m/model.pte"),
        data_path: Path::new("/m/aoti_cuda_blob.ptd"),
        tokenizer_path: Path::new("/t/tokenizer.json"),
        worker_dir: Path::new("/w"),
        pos_embed_path: None,
    });
    let state = AppState {
        worker: worker.clone(),
        renderer: Arc::new(ChatRenderer::new()),
        model_id: "glimmer_1_5".into(),
        parser_format: smiddy::parser::ParserFormat::Glimmer,
        plan,
        slots: Arc::new(Semaphore::new(max_sessions as usize)),
        sessions: Arc::new(Mutex::new(SessionTable::new(max_sessions as usize))),
        responses: Arc::new(Mutex::new(smiddy::responses::ResponseStore::new(64))),
        default_sampling: smiddy::server::DefaultSampling::default(),
    };
    (build_router(state), worker)
}

async fn spawn_mock_server(max_sessions: u32) -> (axum::Router, WorkerClient) {
    spawn_mock_server_with_caps(max_sessions, false).await
}

#[tokio::test]
async fn e2e_health_models_nonstream_stream_tools_and_eviction() {
    let (app, worker) = spawn_mock_server(1).await;

    // /health
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["arch"], "sm120");

    // /v1/models
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["data"][0]["id"], "glimmer_1_5");

    // Non-streaming chat completion on session s1
    let req_body = json!({
        "model": "glimmer_1_5",
        "session_id": "s1",
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "Hello from mock!");
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "ok");
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // Same session s1 reuses cached tokens
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-executorch-session-id", "s1")
                .body(Body::from(json!({"messages": [{"role": "user", "content": "Again"}]}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let body = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 100);

    // Session s2 with capacity=1 automatically evicts idle s1 and streams SSE + ATEM tool call
    let req_tool = json!({
        "session_id": "s2",
        "stream": true,
        "stream_options": {"include_usage": true},
        "tools": [{
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}
            }
        }],
        "messages": [{"role": "user", "content": "USE_TOOL"}]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_tool.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = String::from_utf8(axum::body::to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
    let mut reasoning_acc = String::new();
    for line in body.lines() {
        if let Some(payload) = line.strip_prefix("data: ") {
            if payload == "[DONE]" { continue; }
            let cv: Value = serde_json::from_str(payload).unwrap();
            if let Some(r) = cv["choices"][0]["delta"]["reasoning_content"].as_str() {
                reasoning_acc.push_str(r);
            }
        }
    }
    assert_eq!(reasoning_acc, "Calling tool", "{body}");
    assert!(body.contains("\"name\":\"ping\""), "{body}");
    assert!(body.contains("\"finish_reason\":\"tool_calls\""), "{body}");
    assert!(body.contains("\"cached_tokens\":0"), "{body}");
    assert!(body.contains("[DONE]"), "{body}");

    // DELETE /v1/sessions/s2
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/sessions/s2")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["deleted"], true);
    assert_eq!(v["existed"], true);

    // Named session followed by anonymous request (no session_id) must evict idle session cleanly.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(json!({"session_id": "s3", "messages": [{"role": "user", "content": "Hi"}]}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(json!({"messages": [{"role": "user", "content": "Anon"}]}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/sessions/s3")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["existed"], false, "s3 should have been evicted by anonymous request");

    worker.shutdown().await;
}

#[tokio::test]
async fn e2e_responses_nonstream_stream_tools_and_chaining() {
    let (app, worker) = spawn_mock_server(1).await;

    // 1. Non-streaming POST /v1/responses
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(json!({
                    "model": "glimmer_1_5",
                    "instructions": "Be concise.",
                    "reasoning": {"effort": "low"},
                    "input": "Hello"
                }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
    let v: Value = serde_json::from_slice(&body).unwrap();
    let rid = v["id"].as_str().unwrap().to_string();
    assert_eq!(v["object"], "response");
    assert_eq!(v["status"], "completed");
    assert_eq!(v["output_text"], "Hello from mock!");
    assert_eq!(v["output"][0]["type"], "reasoning");
    assert_eq!(v["output"][1]["type"], "message");
    assert_eq!(v["usage"]["input_tokens"], 120);

    // 2. GET /v1/responses/:id
    let resp = app
        .clone()
        .oneshot(Request::builder().uri(format!("/v1/responses/{rid}")).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 3. Chain with previous_response_id
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(json!({
                    "previous_response_id": rid,
                    "input": "Follow up"
                }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v2: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(v2["previous_response_id"], rid);

    // 4. Flat Responses tool schema -> function_call item
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(json!({
                    "input": "USE_TOOL",
                    "tools": [{
                        "type": "function",
                        "name": "ping",
                        "description": "Ping host",
                        "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}
                    }]
                }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let vt: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
    assert!(vt["output"].as_array().unwrap().iter().any(|it| it["type"] == "function_call" && it["name"] == "ping"));

    // 5. Streaming SSE
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(json!({"input": "Hi stream", "stream": true}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = String::from_utf8(axum::body::to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
    assert!(sse.contains("event: response.created"), "{sse}");
    assert!(sse.contains("event: response.output_text.delta"), "{sse}");
    assert!(sse.contains("event: response.completed"), "{sse}");
    assert!(sse.contains("Hello from mock!"), "{sse}");

    // 6. DELETE /v1/responses/:id -> subsequent GET returns 404
    let resp = app
        .clone()
        .oneshot(Request::builder().method("DELETE").uri(format!("/v1/responses/{rid}")).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let resp = app
        .clone()
        .oneshot(Request::builder().uri(format!("/v1/responses/{rid}")).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    worker.shutdown().await;
}

#[tokio::test]
async fn e2e_media_capability_enforcement_and_vision_endpoints() {
    // 1. Text-only server rejects all media modalities on both endpoints.
    let (app_txt, worker_txt) = spawn_mock_server_with_caps(1, false).await;
    let resp = app_txt
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let models: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(models["data"][0]["capabilities"]["image"], false);
    assert_eq!(models["data"][0]["capabilities"]["video"], false);
    assert_eq!(models["data"][0]["capabilities"]["audio"], false);

    let chat_cases = vec![
        (json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}), "image_unsupported"),
        (json!({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}), "video_unsupported"),
        (json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}), "audio_unsupported"),
        (json!({"type": "file", "file": {"file_data": "AAAA"}}), "file_unsupported"),
    ];
    for (part, expected_code) in chat_cases {
        let resp = app_txt
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}, part]}]}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let err: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(err["error"]["code"], expected_code, "{err}");
    }

    let resp_cases = vec![
        (json!({"type": "input_image", "image_url": "https://example.com/a.png"}), "image_unsupported"),
        (json!({"type": "input_video", "video_url": "https://example.com/a.mp4"}), "video_unsupported"),
        (json!({"type": "input_audio", "input_audio": {"data": "AAAA"}}), "audio_unsupported"),
        (json!({"type": "input_file", "file_data": "AAAA"}), "file_unsupported"),
    ];
    for (part, expected_code) in resp_cases {
        let resp = app_txt
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}, part]}]}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let err: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(err["error"]["code"], expected_code, "{err}");
    }
    worker_txt.shutdown().await;

    // 2. Vision-enabled server accepts images on both endpoints and still rejects video/audio.
    let (app_vis, worker_vis) = spawn_mock_server_with_caps(1, true).await;
    let resp = app_vis
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let models: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(models["data"][0]["capabilities"]["image"], true);
    assert_eq!(models["data"][0]["capabilities"]["video"], false);
    assert_eq!(models["data"][0]["capabilities"]["audio"], false);

    let data_uri = "data:image/png;base64,iVBORw0KGgo=";
    let resp = app_vis
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe"}, {"type": "image_url", "image_url": {"url": data_uri}}]}]}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "Saw image!");

    let resp = app_vis
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(json!({"input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Describe"}, {"type": "input_image", "image_url": data_uri}]}]}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let vr: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(vr["output_text"], "Saw image!");

    let resp = app_vis
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(json!({"input": [{"type": "message", "role": "user", "content": [{"type": "input_video", "video_url": "https://example.com/a.mp4"}]}]}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let err: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
    assert_eq!(err["error"]["code"], "video_unsupported", "{err}");

    worker_vis.shutdown().await;
}

#[tokio::test]
async fn e2e_multimodel_parser_binding_and_responses_streaming_parity() {
    let cases = [
        (
            "qwen4-35b-a3b",
            smiddy::parser::ParserFormat::Qwen4,
            "<think>Plan 1</think>Mid<think>Plan 2</think>Final<|im_end|>",
            "stop",
            "Final",
            "Plan 1Plan 2",
        ),
        (
            "gemma-4-31b-it",
            smiddy::parser::ParserFormat::Gemma4,
            "<|channel>thought\nCheck<channel|>Hello<channel|> world<turn|>",
            "length",
            "Hello world",
            "Check",
        ),
        (
            "qwen3-coder-30b-a3b",
            smiddy::parser::ParserFormat::Qwen3Coder,
            "Note <think> stays literal<|im_end|>",
            "stop",
            "Note <think> stays literal",
            "",
        ),
    ];

    for (model_id, parser_format, raw_out, finish_reason, expect_content, expect_reason) in cases {
        let dir = std::env::temp_dir().join(format!("smiddy_mm_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let script_path = dir.join("mock_worker.py");
        let raw_json = serde_json::to_string(raw_out).unwrap();
        let script = format!(
            r#"#!/usr/bin/env python3
import json, sys
print(json.dumps({{"ready": True, "supports_image": False, "supports_video": False, "supports_audio": False}}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    rid = req.get("request_id")
    if op == "generate":
        out = {raw_json}
        for i in range(0, len(out), 5):
            print(json.dumps({{"request_id": rid, "token": out[i:i+5]}}), flush=True)
        print(json.dumps({{
            "request_id": rid,
            "done": True,
            "finish_reason": "{finish_reason}",
            "cancelled": False,
            "prompt_tokens": 10,
            "completion_tokens": 8,
            "reused_prompt_tokens": 0 if req.get("prefix_cache") is False else 4,
        }}), flush=True)
"#
        );
        std::fs::write(&script_path, script).unwrap();
        let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).unwrap();

        let worker = WorkerClient::spawn(&script_path, &[], &BTreeMap::new()).await.unwrap();
        let gpu = GpuInfo {
            name: "Mock GPU".into(),
            compute_cap: 12.0,
            vram_total_mib: 16303,
            pcie_gen_current: Some(5),
            pcie_width_current: Some(16),
            pcie_gen_max: Some(5),
            pcie_width_max: Some(16),
            driver_version: "0".into(),
        };
        let plan = build_launch_plan(PlanOptions {
            gpu: &gpu,
            arch: Arch::Sm120,
            tier: Tier::Vram16Gb,
            context_override: Some(32768),
            max_sessions: 1,
            tiered_256k: false,
            sam_63: false,
            tree_verify_override: None,
            model_path: Path::new("/m/model.pte"),
            data_path: Path::new("/m/model"),
            tokenizer_path: Path::new("/t/tokenizer.json"),
            worker_dir: Path::new("/w"),
            pos_embed_path: None,
        });
        let state = AppState {
            worker: worker.clone(),
            renderer: Arc::new(ChatRenderer::from_model_or_path(model_id, None, None).unwrap()),
            model_id: model_id.into(),
            parser_format,
            plan,
            slots: Arc::new(Semaphore::new(1)),
            sessions: Arc::new(Mutex::new(SessionTable::new(1))),
            responses: Arc::new(Mutex::new(smiddy::responses::ResponseStore::new(16))),
            default_sampling: smiddy::server::DefaultSampling::default(),
        };
        let app = build_router(state);

        // 1. Client sends arbitrary `"model": "gpt-4o"` + header `x-smiddy-prefix-cache: 0`
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-smiddy-prefix-cache", "0")
                    .body(Body::from(
                        json!({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(body["model"], "gpt-4o");
        assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
        let got_content = body["choices"][0]["message"]["content"].as_str().unwrap_or("");
        assert!(got_content.ends_with(expect_content), "{model_id}: got {got_content:?}");
        let got_reason = body["choices"][0]["message"]["reasoning_content"].as_str().unwrap_or("");
        assert_eq!(got_reason, expect_reason, "{model_id}: got reason {got_reason:?}");

        // 2. Streaming `/v1/responses` with `"model": "local"` verifies terminal event & non-duplicated interleaved reasoning.
        let resp_s = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"model": "local", "input": "hi", "stream": true}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_s.status(), StatusCode::OK);
        let sse = String::from_utf8(axum::body::to_bytes(resp_s.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        if finish_reason == "length" {
            assert!(sse.contains("event: response.incomplete"), "{model_id}: {sse}");
            assert!(!sse.contains("event: response.completed"), "{model_id}: {sse}");
        } else {
            assert!(sse.contains("event: response.completed"), "{model_id}: {sse}");
        }
        if model_id == "qwen4-35b-a3b" {
            // Second interleaved reasoning item must contain ONLY "Plan 2", not "Plan 1Plan 2".
            assert!(sse.contains(r#""text":"Plan 1""#), "{sse}");
            assert!(sse.contains(r#""text":"Plan 2""#), "{sse}");
            assert!(!sse.contains(r#""text":"Plan 1Plan 2""#), "duplicated interleaved reasoning: {sse}");
        }

        worker.shutdown().await;
    }
}
