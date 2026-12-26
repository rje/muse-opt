use axum::body::Body;
use axum::http::{Request, StatusCode};
use glimmer_serve::hw::{build_launch_plan, Arch, GpuInfo, PlanOptions, Tier};
use glimmer_serve::server::{build_router, AppState, SessionTable};
use glimmer_serve::template::ChatRenderer;
use glimmer_serve::worker::WorkerClient;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::{Mutex, Semaphore};
use tower::ServiceExt;

async fn spawn_mock_server(max_sessions: u32) -> (axum::Router, WorkerClient) {
    let dir = std::env::temp_dir().join(format!("glimmer_mock_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let script_path = dir.join("mock_worker.py");
    let script = r#"#!/usr/bin/env python3
import json, sys, time
print(json.dumps({"ready": True, "supports_image": False, "supports_video": False}), flush=True)
sessions = set()
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    rid = req.get("request_id")
    if op == "close":
        sid = req.get("session_id")
        existed = sid in sessions
        sessions.discard(sid)
        print(json.dumps({"request_id": rid, "closed": True, "existed": existed}), flush=True)
    elif op == "cancel":
        print(json.dumps({"request_id": rid, "cancelled": True}), flush=True)
    elif op == "generate":
        sid = req.get("session_id")
        reused = 100 if (sid and sid in sessions) else 0
        if sid:
            sessions.add(sid)
        prompt = req.get("prompt", "")
        if "USE_TOOL" in prompt:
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
            print(json.dumps({"request_id": rid, "token": out[i:i+7]}), flush=True)
        print(json.dumps({
            "request_id": rid,
            "done": True,
            "finish_reason": "stop",
            "cancelled": False,
            "prompt_tokens": 120,
            "completion_tokens": 16,
            "reused_prompt_tokens": reused,
        }), flush=True)
"#;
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
        plan,
        slots: Arc::new(Semaphore::new(max_sessions as usize)),
        sessions: Arc::new(Mutex::new(SessionTable::new(max_sessions as usize))),
    };
    (build_router(state), worker)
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
