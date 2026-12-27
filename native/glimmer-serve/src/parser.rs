use crate::template::{ToolCall, ToolFunctionCall};
use regex::Regex;
use serde_json::{Map, Value};
use std::sync::LazyLock;
use uuid::Uuid;

const ASSISTANT_HEADER: &str = "<|start|>assistant";
const CONTROLS: &[&str] = &[
    "<|start|>",
    "<|message|>",
    "<|channel|>",
    "<|constrain|>",
    "<|end|>",
    "<|eom|>",
    "<|eot|>",
];
const FUNC_CALLS_OPEN: &str = "<atem:function_calls>";
const FUNC_CALLS_CLOSE: &str = "</atem:function_calls>";

static HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:<\|start\|>assistant)?\s?to=([a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*)(?: constrain=[a-zA-Z0-9_-]+)?<\|message\|>")
        .unwrap()
});
static INVOKE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)<atem:invoke\s+name="([^"]*)"\s*>(.*?)</atem:invoke>"#).unwrap()
});
static PARAM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>"#).unwrap()
});

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParsedDelta {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// Tracks Markdown code fences so quoted control tags / headers inside code stay literal.
#[derive(Debug, Default)]
struct FenceTracker {
    marker: Option<char>,
    width: usize,
    indent: usize,
    at_line_start: bool,
}

impl FenceTracker {
    fn new() -> Self {
        Self {
            marker: None,
            width: 3,
            indent: 0,
            at_line_start: true,
        }
    }

    fn in_fence(&self) -> bool {
        self.marker.is_some()
    }

    fn update_with_line(&mut self, line: &str) {
        let mut indent = 0usize;
        let mut chars = line.chars().peekable();
        while let Some(&c) = chars.peek() {
            if c == ' ' && indent < 4 {
                indent += 1;
                chars.next();
            } else if c == '\t' && indent < 4 {
                indent += 4 - (indent % 4);
                chars.next();
            } else {
                break;
            }
        }
        if indent <= 3 {
            let rest: String = chars.collect();
            let first = rest.chars().next();
            if let Some(ch @ ('`' | '~')) = first {
                let run = rest.chars().take_while(|&c| c == ch).count();
                if run >= 3 {
                    let suffix = &rest[run..];
                    match self.marker {
                        None => {
                            if ch == '~' || !suffix.contains('`') {
                                self.marker = Some(ch);
                                self.width = run;
                            }
                        }
                        Some(m) if m == ch && run >= self.width && suffix.trim().is_empty() => {
                            self.marker = None;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn feed(&mut self, text: &str, line_buf: &mut String) {
        for ch in text.chars() {
            if ch == '\n' {
                self.update_with_line(line_buf);
                line_buf.clear();
                self.at_line_start = true;
                self.indent = 0;
            } else {
                line_buf.push(ch);
                self.at_line_start = false;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel {
    Content,
    Reasoning,
    ToolBlock,
}

/// Streaming parser for Muse Glimmer's `to=self` / `to=user` / ATEM protocol.
/// Handles arbitrary chunk boundaries (including 1-char splits) without leaking
/// control tags or breaking quoted code fences.
pub struct StreamParser {
    pending: String,
    channel: Channel,
    fences: FenceTracker,
    line_buf: String,
    tool_buf: String,
    next_tool_index: usize,
    tools: Option<Vec<Value>>,
    has_emitted_tool_calls: bool,
}

impl StreamParser {
    pub fn new(tools: Option<Vec<Value>>) -> Self {
        Self {
            pending: String::new(),
            channel: Channel::Content,
            fences: FenceTracker::new(),
            line_buf: String::new(),
            tool_buf: String::new(),
            next_tool_index: 0,
            tools,
            has_emitted_tool_calls: false,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.has_emitted_tool_calls
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ParsedDelta> {
        self.pending.push_str(chunk);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<ParsedDelta> {
        self.drain(true)
    }

    fn drain(&mut self, final_flush: bool) -> Vec<ParsedDelta> {
        let mut out: Vec<ParsedDelta> = Vec::new();
        let mut content_acc = String::new();
        let mut reason_acc = String::new();

        let flush_text = |content_acc: &mut String, reason_acc: &mut String, out: &mut Vec<ParsedDelta>| {
            if !content_acc.is_empty() || !reason_acc.is_empty() {
                out.push(ParsedDelta {
                    content: if content_acc.is_empty() { None } else { Some(std::mem::take(content_acc)) },
                    reasoning_content: if reason_acc.is_empty() { None } else { Some(std::mem::take(reason_acc)) },
                    tool_calls: Vec::new(),
                });
            }
        };

        loop {
            if self.pending.is_empty() {
                break;
            }

            if self.channel == Channel::ToolBlock {
                if let Some(end_idx) = self.pending.find(FUNC_CALLS_CLOSE) {
                    self.tool_buf.push_str(&self.pending[..end_idx]);
                    self.pending.drain(..end_idx + FUNC_CALLS_CLOSE.len());
                    flush_text(&mut content_acc, &mut reason_acc, &mut out);
                    let block = std::mem::take(&mut self.tool_buf);
                    let calls = self.parse_atem_block(&block);
                    if !calls.is_empty() {
                        self.has_emitted_tool_calls = true;
                        out.push(ParsedDelta {
                            content: None,
                            reasoning_content: None,
                            tool_calls: calls,
                        });
                    }
                    self.channel = Channel::Content;
                    continue;
                }
                if final_flush {
                    // Unclosed ATEM block: emit as plain text rather than silently dropping.
                    self.tool_buf.push_str(&self.pending);
                    self.pending.clear();
                    content_acc.push_str(&std::mem::take(&mut self.tool_buf));
                    self.channel = Channel::Content;
                    break;
                }
                // Keep a tail matching a prefix of </atem:function_calls>
                let keep = partial_suffix_len(&self.pending, FUNC_CALLS_CLOSE);
                let emit_end = self.pending.len() - keep;
                if emit_end > 0 {
                    self.tool_buf.push_str(&self.pending[..emit_end]);
                    self.pending.drain(..emit_end);
                }
                break;
            }

            // Inside a Markdown code fence, pass through literally until a newline closes it.
            if self.fences.in_fence() {
                if let Some(nl) = self.pending.find('\n') {
                    let slice = self.pending[..=nl].to_string();
                    self.pending.drain(..=nl);
                    self.fences.feed(&slice, &mut self.line_buf);
                    self.append_text(&slice, &mut content_acc, &mut reason_acc);
                    continue;
                } else if final_flush {
                    let slice = std::mem::take(&mut self.pending);
                    self.fences.feed(&slice, &mut self.line_buf);
                    self.append_text(&slice, &mut content_acc, &mut reason_acc);
                    break;
                } else {
                    break;
                }
            }

            // Look for earliest special token: `<|`, `to=`, or `<atem:function_calls>`.
            let next_ctrl = find_next_trigger(&self.pending);
            match next_ctrl {
                None => {
                    let keep = if final_flush {
                        0
                    } else {
                        partial_trigger_suffix_len(&self.pending)
                    };
                    let emit_end = self.pending.len() - keep;
                    if emit_end > 0 {
                        let slice = self.pending[..emit_end].to_string();
                        self.pending.drain(..emit_end);
                        self.fences.feed(&slice, &mut self.line_buf);
                        self.append_text(&slice, &mut content_acc, &mut reason_acc);
                    }
                    break;
                }
                Some(pos) => {
                    if pos > 0 {
                        let slice = self.pending[..pos].to_string();
                        self.pending.drain(..pos);
                        self.fences.feed(&slice, &mut self.line_buf);
                        self.append_text(&slice, &mut content_acc, &mut reason_acc);
                        continue;
                    }

                    // At index 0: check full header match first.
                    if let Some(m) = HEADER_RE.find(&self.pending) {
                        if m.start() == 0 {
                            let end = m.end();
                            let recipient_is_self = HEADER_RE
                                .captures(&self.pending)
                                .and_then(|c| c.get(1))
                                .map(|g| g.as_str() == "self")
                                .unwrap_or(false);
                            self.pending.drain(..end);
                            self.fences = FenceTracker::new();
                            self.line_buf.clear();
                            self.channel = if recipient_is_self {
                                Channel::Reasoning
                            } else {
                                Channel::Content
                            };
                            continue;
                        }
                    }

                    // Check ATEM function_calls opener (only outside reasoning).
                    if self.channel != Channel::Reasoning && self.pending.starts_with(FUNC_CALLS_OPEN) {
                        self.pending.drain(..FUNC_CALLS_OPEN.len());
                        self.tool_buf.clear();
                        self.channel = Channel::ToolBlock;
                        continue;
                    }

                    // Before stripping standalone `<|start|>`, check if this could still become
                    // a full `<|start|>assistant ... to=...<|message|>` header!
                    if !final_flush && is_potential_prefix(&self.pending) {
                        break;
                    }

                    // Check standalone control tokens.
                    let mut matched_ctrl = false;
                    for ctrl in CONTROLS {
                        if self.pending.starts_with(ctrl) {
                            self.pending.drain(..ctrl.len());
                            if *ctrl == "<|eom|>" || *ctrl == "<|eot|>" {
                                self.channel = Channel::Content;
                                self.fences = FenceTracker::new();
                                self.line_buf.clear();
                            }
                            matched_ctrl = true;
                            break;
                        }
                    }
                    if matched_ctrl {
                        continue;
                    }

                    // Not a valid header/control/ATEM opener -> emit 1 char as literal text.
                    let ch = self.pending.remove(0);
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    self.fences.feed(s, &mut self.line_buf);
                    self.append_text(s, &mut content_acc, &mut reason_acc);
                }
            }
        }

        flush_text(&mut content_acc, &mut reason_acc, &mut out);
        out
    }

    fn append_text(&self, s: &str, content_acc: &mut String, reason_acc: &mut String) {
        match self.channel {
            Channel::Reasoning => reason_acc.push_str(s),
            Channel::Content | Channel::ToolBlock => content_acc.push_str(s),
        }
    }

    fn parse_atem_block(&mut self, block: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for caps in INVOKE_RE.captures_iter(block) {
            let name = caps.get(1).unwrap().as_str().to_string();
            let body = caps.get(2).unwrap().as_str();
            let mut args_map = Map::new();
            for pcaps in PARAM_RE.captures_iter(body) {
                let pname = pcaps.get(1).unwrap().as_str();
                let raw_val = pcaps.get(2).unwrap().as_str();
                let coerced = coerce_param_value(&name, pname, raw_val, self.tools.as_deref());
                args_map.insert(pname.to_string(), coerced);
            }
            let args_json = serde_json::to_string(&Value::Object(args_map)).unwrap_or_else(|_| "{}".into());
            let idx = self.next_tool_index;
            self.next_tool_index += 1;
            calls.push(ToolCall {
                index: Some(idx),
                id: Some(format!("call_{}", Uuid::new_v4().simple())),
                call_type: "function".into(),
                function: ToolFunctionCall {
                    name: Some(name),
                    arguments: Some(args_json),
                },
            });
        }
        calls
    }
}

fn find_next_trigger(s: &str) -> Option<usize> {
    let mut best: Option<usize> = None;
    for pat in ["<", " to=", "to="] {
        if let Some(pos) = s.find(pat) {
            best = Some(best.map_or(pos, |b| b.min(pos)));
        }
    }
    best
}

fn is_potential_prefix(s: &str) -> bool {
    if CONTROLS.iter().any(|c| c.starts_with(s)) {
        return true;
    }
    if ASSISTANT_HEADER.starts_with(s) || FUNC_CALLS_OPEN.starts_with(s) {
        return true;
    }
    // Unfinished `<|start|>assistant ... to=...<|message|>` or `to=...<|message|>`
    let t = s.strip_prefix(ASSISTANT_HEADER).unwrap_or(s);
    let t = t.strip_prefix(' ').or_else(|| t.strip_prefix('\n')).unwrap_or(t);
    if "to=".starts_with(t) {
        return true;
    }
    if let Some(rest) = t.strip_prefix("to=") {
        if rest.is_empty() {
            return true;
        }
        if rest.len() < 128 && !rest.contains('\n') && !rest.contains("<|message|>") {
            return rest.chars().all(|c| {
                c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ' ' | '=' | '<' | '|' | '>')
            });
        }
    }
    false
}

fn partial_trigger_suffix_len(s: &str) -> usize {
    // Hold trailing prefixes of ` to=` / `to=` / `<` so token splits like
    // [" to", "=self", "<|message|>"] don't leak `to=self` before `HEADER_RE` sees `=`.
    let mut keep = partial_suffix_len(s, "to=");
    if s.ends_with(" to") {
        keep = keep.max(3);
    } else if s.ends_with(" t") {
        keep = keep.max(2);
    }
    keep
}

fn partial_suffix_len(s: &str, needle: &str) -> usize {
    let max_k = s.len().min(needle.len() - 1);
    for k in (1..=max_k).rev() {
        if s.ends_with(&needle[..k]) {
            return k;
        }
    }
    0
}

fn coerce_param_value(tool_name: &str, param_name: &str, raw: &str, tools: Option<&[Value]>) -> Value {
    let expected_type = tools.and_then(|ts| {
        ts.iter().find_map(|t| {
            let fn_obj = t.get("function")?;
            if fn_obj.get("name")?.as_str()? == tool_name {
                fn_obj
                    .get("parameters")?
                    .get("properties")?
                    .get(param_name)?
                    .get("type")?
                    .as_str()
                    .map(str::to_string)
            } else {
                None
            }
        })
    });

    match expected_type.as_deref() {
        Some("boolean") => match raw.trim() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("integer") => raw
            .trim()
            .parse::<i64>()
            .map(|n| Value::Number(n.into()))
            .unwrap_or_else(|_| Value::String(raw.to_string())),
        Some("number") => raw
            .trim()
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(raw.to_string())),
        Some("array") | Some("object") => {
            serde_json::from_str::<Value>(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => Value::String(raw.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_all(input: &str, chunk_size: usize, tools: Option<Vec<Value>>) -> (String, String, Vec<ToolCall>) {
        let mut p = StreamParser::new(tools);
        let mut deltas = Vec::new();
        let chars: Vec<char> = input.chars().collect();
        for c in chars.chunks(chunk_size) {
            let s: String = c.iter().collect();
            deltas.extend(p.push(&s));
        }
        deltas.extend(p.finish());
        let mut content = String::new();
        let mut reason = String::new();
        let mut tcs = Vec::new();
        for d in deltas {
            if let Some(c) = d.content {
                content.push_str(&c);
            }
            if let Some(r) = d.reasoning_content {
                reason.push_str(&r);
            }
            tcs.extend(d.tool_calls);
        }
        (content, reason, tcs)
    }

    #[test]
    fn splits_reasoning_and_content_across_1char_chunks() {
        let raw = "<|start|>assistant to=self<|message|>Thinking 1+1=2<|eom|><|start|>assistant to=user<|message|>The answer is 2.<|eot|>";
        let (c_whole, r_whole, _) = collect_all(raw, raw.len(), None);
        let (c_1, r_1, _) = collect_all(raw, 1, None);
        assert_eq!(r_whole, "Thinking 1+1=2");
        assert_eq!(c_whole, "The answer is 2.");
        assert_eq!(r_1, r_whole);
        assert_eq!(c_1, c_whole);
    }

    #[test]
    fn splits_tokenized_leading_to_self_header() {
        let mut p = StreamParser::new(None);
        let mut content = String::new();
        let mut reason = String::new();
        let chunks = [
            " to", "=self", "<|message|>", "We need", " OK.",
            "<|eom|>", "<|start|>", "assistant", " to", "=user", "<|message|>", "OK",
        ];
        for ch in chunks {
            for d in p.push(ch) {
                if let Some(c) = d.content {
                    content.push_str(&c);
                }
                if let Some(r) = d.reasoning_content {
                    reason.push_str(&r);
                }
            }
        }
        for d in p.finish() {
            if let Some(c) = d.content {
                content.push_str(&c);
            }
            if let Some(r) = d.reasoning_content {
                reason.push_str(&r);
            }
        }
        assert_eq!(reason, "We need OK.");
        assert_eq!(content, "OK");
    }

    #[test]
    fn preserves_controls_inside_markdown_code_fence() {
        let raw = "to=user<|message|>Example:\n```\nto=self<|message|><|eom|>\n```\nDone.<|eot|>";
        let (c, r, _) = collect_all(raw, 3, None);
        assert!(r.is_empty());
        assert!(c.contains("to=self<|message|><|eom|>"), "{c}");
        assert!(c.ends_with("Done."), "{c}");
    }

    #[test]
    fn parses_atem_tool_calls_with_schema_coercion() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                        "strict": {"type": "boolean"},
                        "tags": {"type": "array"}
                    }
                }
            }
        })];
        let raw = concat!(
            "<|start|>assistant to=self<|message|>Searching now<|eom|>",
            "<|start|>assistant to=search<|message|>",
            "<atem:function_calls><atem:invoke name=\"search\">",
            "<atem:parameter name=\"query\">rust async</atem:parameter>",
            "<atem:parameter name=\"limit\">5</atem:parameter>",
            "<atem:parameter name=\"strict\">true</atem:parameter>",
            "<atem:parameter name=\"tags\">[\"tokio\",\"axum\"]</atem:parameter>",
            "</atem:invoke></atem:function_calls><|eom|>"
        );
        let (content, reason, tcs) = collect_all(raw, 2, Some(tools));
        assert_eq!(reason, "Searching now");
        assert!(content.is_empty(), "{content}");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name.as_deref(), Some("search"));
        let args: Value = serde_json::from_str(tcs[0].function.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["query"], "rust async");
        assert_eq!(args["limit"], 5);
        assert_eq!(args["strict"], true);
        assert_eq!(args["tags"], serde_json::json!(["tokio", "axum"]));
    }
}
