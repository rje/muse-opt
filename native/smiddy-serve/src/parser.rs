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

const QWEN_THINK_OPEN: &str = "<think>";
const QWEN_THINK_CLOSE: &str = "</think>";
const QWEN_TOOL_OPEN: &str = "<tool_call>";
const QWEN_TOOL_CLOSE: &str = "</tool_call>";
const QWEN_FUNC_OPEN: &str = "<function=";
const QWEN_FUNC_CLOSE: &str = "</function>";
const QWEN_CONTROLS: &[&str] = &["<|im_end|>", "<|endoftext|>", "<|im_start|>"];

const GEMMA_THOUGHT_OPEN: &str = "<|channel>thought";
const GEMMA_THOUGHT_CLOSE: &str = "<channel|>";
const GEMMA_TOOL_OPEN: &str = "<|tool_call>";
const GEMMA_TOOL_CLOSE: &str = "<tool_call|>";
const GEMMA_CONTROLS: &[&str] = &[
    "<turn|>",
    "<eos>",
    "<|turn>",
    "<channel|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|think|>",
    "<|tool>",
    "<tool|>",
];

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
static QWEN4_FN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<function=([^>\n]+)>\s*(.*?)</function>").unwrap()
});
static QWEN4_FN_UNCLOSED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<function=([^>\n]+)>\s*(.*)$").unwrap()
});
static QWEN4_PARAM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<parameter=([^>\n]+)>(.*?)</parameter>").unwrap()
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParserFormat {
    Glimmer,
    Qwen4,
    Qwen3,
    Qwen3Coder,
    Gemma4,
}

impl ParserFormat {
    pub fn from_model_id(model_id: &str) -> Self {
        let m = model_id.to_ascii_lowercase();
        if m.contains("qwen3-coder") || m.contains("qwen3_coder") || m.contains("qwen3coder") {
            Self::Qwen3Coder
        } else if m.contains("qwen4") || m.contains("qwen-4") || m.contains("qwen_4") {
            Self::Qwen4
        } else if m.contains("qwen") {
            Self::Qwen3
        } else if m.contains("gemma") {
            Self::Gemma4
        } else {
            Self::Glimmer
        }
    }
}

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

/// Streaming parser for Glimmer (`to=self`/`to=user`/ATEM), Qwen4 (`<think>` + XML `<tool_call>`),
/// Qwen3 (`<think>` + JSON `<tool_call>`), and Gemma-4 (`<|channel>thought` + `<|tool_call>call:...`).
/// Handles arbitrary chunk boundaries (including 1-char splits) without leaking control tags
/// or breaking quoted Markdown code fences.
pub struct StreamParser {
    format: ParserFormat,
    pending: String,
    channel: Channel,
    trim_leading_nl: u8,
    fences: FenceTracker,
    line_buf: String,
    tool_buf: String,
    bare_func_tool: bool,
    next_tool_index: usize,
    tools: Option<Vec<Value>>,
    has_emitted_tool_calls: bool,
}

impl StreamParser {
    pub fn new(tools: Option<Vec<Value>>) -> Self {
        Self::with_format(ParserFormat::Glimmer, tools, false)
    }

    pub fn new_for_model(model_id: &str, tools: Option<Vec<Value>>, starts_in_reasoning: bool) -> Self {
        Self::with_format(ParserFormat::from_model_id(model_id), tools, starts_in_reasoning)
    }

    pub fn with_format(format: ParserFormat, tools: Option<Vec<Value>>, starts_in_reasoning: bool) -> Self {
        Self {
            format,
            pending: String::new(),
            channel: if starts_in_reasoning {
                Channel::Reasoning
            } else {
                Channel::Content
            },
            trim_leading_nl: 0,
            fences: FenceTracker::new(),
            line_buf: String::new(),
            tool_buf: String::new(),
            bare_func_tool: false,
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
        match self.format {
            ParserFormat::Glimmer => self.drain_glimmer(final_flush),
            ParserFormat::Qwen4 | ParserFormat::Qwen3 | ParserFormat::Qwen3Coder => {
                self.drain_qwen(final_flush)
            }
            ParserFormat::Gemma4 => self.drain_gemma4(final_flush),
        }
    }

    fn drain_qwen(&mut self, final_flush: bool) -> Vec<ParsedDelta> {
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
            if self.pending.is_empty()
                && !(final_flush && self.channel == Channel::ToolBlock && !self.tool_buf.is_empty())
            {
                break;
            }
            if self.trim_leading_nl > 0 {
                if self.pending.starts_with('\n') {
                    self.pending.remove(0);
                    self.trim_leading_nl -= 1;
                    continue;
                }
                if self.pending.starts_with('\r') {
                    self.pending.remove(0);
                    continue;
                }
                self.trim_leading_nl = 0;
            }

            if self.channel == Channel::ToolBlock {
                let close_tag = if self.bare_func_tool { QWEN_FUNC_CLOSE } else { QWEN_TOOL_CLOSE };
                if let Some(end_idx) = self.pending.find(close_tag) {
                    if self.bare_func_tool {
                        self.tool_buf.push_str(&self.pending[..end_idx + close_tag.len()]);
                    } else {
                        self.tool_buf.push_str(&self.pending[..end_idx]);
                    }
                    self.pending.drain(..end_idx + close_tag.len());
                    flush_text(&mut content_acc, &mut reason_acc, &mut out);
                    let block = std::mem::take(&mut self.tool_buf);
                    let calls = self.parse_qwen_tool_block(&block);
                    if !calls.is_empty() {
                        self.has_emitted_tool_calls = true;
                        out.push(ParsedDelta {
                            content: None,
                            reasoning_content: None,
                            tool_calls: calls,
                        });
                    } else if !block.trim().is_empty() {
                        content_acc.push_str(&block);
                    }
                    self.bare_func_tool = false;
                    self.channel = Channel::Content;
                    self.trim_leading_nl = 1;
                    continue;
                }
                if final_flush {
                    self.tool_buf.push_str(&self.pending);
                    self.pending.clear();
                    flush_text(&mut content_acc, &mut reason_acc, &mut out);
                    let raw_block = std::mem::take(&mut self.tool_buf);
                    let cleaned = strip_controls_all(&raw_block, QWEN_CONTROLS);
                    let calls = self.parse_qwen_tool_block(&cleaned);
                    if !calls.is_empty() {
                        self.has_emitted_tool_calls = true;
                        out.push(ParsedDelta {
                            content: None,
                            reasoning_content: None,
                            tool_calls: calls,
                        });
                    } else if !cleaned.trim().is_empty() {
                        content_acc.push_str(&cleaned);
                    }
                    self.bare_func_tool = false;
                    self.channel = Channel::Content;
                    break;
                }
                let keep = partial_suffix_len(&self.pending, close_tag);
                let emit_end = self.pending.len() - keep;
                if emit_end > 0 {
                    self.tool_buf.push_str(&self.pending[..emit_end]);
                    self.pending.drain(..emit_end);
                }
                break;
            }

            if self.channel == Channel::Content && self.fences.in_fence() {
                if let Some(nl) = self.pending.find('\n') {
                    let slice = self.pending[..=nl].to_string();
                    self.pending.drain(..=nl);
                    self.fences.feed(&slice, &mut self.line_buf);
                    content_acc.push_str(&slice);
                    continue;
                } else if final_flush {
                    let slice = strip_controls_all(&std::mem::take(&mut self.pending), QWEN_CONTROLS);
                    self.fences.feed(&slice, &mut self.line_buf);
                    content_acc.push_str(&slice);
                    break;
                } else {
                    break;
                }
            }

            let Some(pos) = self.pending.find('<') else {
                let slice = std::mem::take(&mut self.pending);
                if self.channel == Channel::Content {
                    self.fences.feed(&slice, &mut self.line_buf);
                }
                self.append_text(&slice, &mut content_acc, &mut reason_acc);
                break;
            };
            if pos > 0 {
                let slice = self.pending[..pos].to_string();
                self.pending.drain(..pos);
                if self.channel == Channel::Content {
                    self.fences.feed(&slice, &mut self.line_buf);
                }
                self.append_text(&slice, &mut content_acc, &mut reason_acc);
                continue;
            }

            let allow_think = self.format != ParserFormat::Qwen3Coder;
            let allow_bare_func = matches!(self.format, ParserFormat::Qwen4 | ParserFormat::Qwen3Coder);
            if allow_think && self.channel == Channel::Reasoning && self.pending.starts_with(QWEN_THINK_CLOSE) {
                self.pending.drain(..QWEN_THINK_CLOSE.len());
                self.channel = Channel::Content;
                self.trim_leading_nl = 2;
                self.fences = FenceTracker::new();
                self.line_buf.clear();
                continue;
            }
            if allow_think && self.channel == Channel::Reasoning && self.pending.starts_with(QWEN_THINK_OPEN) {
                self.pending.drain(..QWEN_THINK_OPEN.len());
                self.trim_leading_nl = 1;
                continue;
            }
            if allow_think && self.channel == Channel::Content && self.pending.starts_with(QWEN_THINK_OPEN) {
                self.pending.drain(..QWEN_THINK_OPEN.len());
                self.channel = Channel::Reasoning;
                self.trim_leading_nl = 1;
                continue;
            }
            if self.channel == Channel::Content && self.pending.starts_with(QWEN_TOOL_OPEN) {
                self.pending.drain(..QWEN_TOOL_OPEN.len());
                self.tool_buf.clear();
                self.bare_func_tool = false;
                self.channel = Channel::ToolBlock;
                continue;
            }
            if self.channel == Channel::Content
                && allow_bare_func
                && self.pending.starts_with(QWEN_FUNC_OPEN)
            {
                self.tool_buf.clear();
                self.bare_func_tool = true;
                self.channel = Channel::ToolBlock;
                continue;
            }
            if self.channel == Channel::Content
                && allow_bare_func
                && self.pending.starts_with(QWEN_TOOL_CLOSE)
            {
                self.pending.drain(..QWEN_TOOL_CLOSE.len());
                self.trim_leading_nl = 1;
                continue;
            }
            let mut matched_ctrl = false;
            for ctrl in QWEN_CONTROLS {
                if self.pending.starts_with(ctrl) {
                    self.pending.drain(..ctrl.len());
                    if *ctrl == "<|im_end|>" || *ctrl == "<|endoftext|>" {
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
            if !final_flush && is_potential_qwen_prefix(&self.pending, self.channel, self.format) {
                break;
            }
            let ch = self.pending.remove(0);
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if self.channel == Channel::Content {
                self.fences.feed(s, &mut self.line_buf);
            }
            self.append_text(s, &mut content_acc, &mut reason_acc);
        }

        flush_text(&mut content_acc, &mut reason_acc, &mut out);
        out
    }

    fn drain_gemma4(&mut self, final_flush: bool) -> Vec<ParsedDelta> {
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
            if self.pending.is_empty()
                && !(final_flush && self.channel == Channel::ToolBlock && !self.tool_buf.is_empty())
            {
                break;
            }
            if self.trim_leading_nl > 0 {
                if self.pending.starts_with('\n') {
                    self.pending.remove(0);
                    self.trim_leading_nl -= 1;
                    continue;
                }
                if self.pending.starts_with('\r') {
                    self.pending.remove(0);
                    continue;
                }
                self.trim_leading_nl = 0;
            }

            if self.channel == Channel::ToolBlock {
                if let Some(end_idx) = self.pending.find(GEMMA_TOOL_CLOSE) {
                    self.tool_buf.push_str(&self.pending[..end_idx]);
                    self.pending.drain(..end_idx + GEMMA_TOOL_CLOSE.len());
                    flush_text(&mut content_acc, &mut reason_acc, &mut out);
                    let block = std::mem::take(&mut self.tool_buf);
                    let calls = self.parse_gemma4_tool_block(&block);
                    if !calls.is_empty() {
                        self.has_emitted_tool_calls = true;
                        out.push(ParsedDelta {
                            content: None,
                            reasoning_content: None,
                            tool_calls: calls,
                        });
                    } else if !block.trim().is_empty() {
                        content_acc.push_str(&block);
                    }
                    self.channel = Channel::Content;
                    continue;
                }
                if final_flush {
                    self.tool_buf.push_str(&self.pending);
                    self.pending.clear();
                    flush_text(&mut content_acc, &mut reason_acc, &mut out);
                    let raw_block = std::mem::take(&mut self.tool_buf);
                    let cleaned = strip_controls_all(&raw_block, GEMMA_CONTROLS);
                    let calls = self.parse_gemma4_tool_block(&cleaned);
                    if !calls.is_empty() {
                        self.has_emitted_tool_calls = true;
                        out.push(ParsedDelta {
                            content: None,
                            reasoning_content: None,
                            tool_calls: calls,
                        });
                    } else if !cleaned.trim().is_empty() {
                        content_acc.push_str(&cleaned);
                    }
                    self.channel = Channel::Content;
                    break;
                }
                let keep = partial_suffix_len(&self.pending, GEMMA_TOOL_CLOSE);
                let emit_end = self.pending.len() - keep;
                if emit_end > 0 {
                    self.tool_buf.push_str(&self.pending[..emit_end]);
                    self.pending.drain(..emit_end);
                }
                break;
            }

            if self.channel == Channel::Content && self.fences.in_fence() {
                if let Some(nl) = self.pending.find('\n') {
                    let slice = self.pending[..=nl].to_string();
                    self.pending.drain(..=nl);
                    self.fences.feed(&slice, &mut self.line_buf);
                    content_acc.push_str(&slice);
                    continue;
                } else if final_flush {
                    let slice = strip_controls_all(&std::mem::take(&mut self.pending), GEMMA_CONTROLS);
                    self.fences.feed(&slice, &mut self.line_buf);
                    content_acc.push_str(&slice);
                    break;
                } else {
                    break;
                }
            }

            let Some(pos) = self.pending.find('<') else {
                let slice = std::mem::take(&mut self.pending);
                if self.channel == Channel::Content {
                    self.fences.feed(&slice, &mut self.line_buf);
                }
                self.append_text(&slice, &mut content_acc, &mut reason_acc);
                break;
            };
            if pos > 0 {
                let slice = self.pending[..pos].to_string();
                self.pending.drain(..pos);
                if self.channel == Channel::Content {
                    self.fences.feed(&slice, &mut self.line_buf);
                }
                self.append_text(&slice, &mut content_acc, &mut reason_acc);
                continue;
            }

            if self.channel == Channel::Reasoning && self.pending.starts_with(GEMMA_THOUGHT_CLOSE) {
                self.pending.drain(..GEMMA_THOUGHT_CLOSE.len());
                self.channel = Channel::Content;
                self.trim_leading_nl = 1;
                self.fences = FenceTracker::new();
                self.line_buf.clear();
                continue;
            }
            if self.channel == Channel::Reasoning && self.pending.starts_with(GEMMA_THOUGHT_OPEN) {
                self.pending.drain(..GEMMA_THOUGHT_OPEN.len());
                self.trim_leading_nl = 1;
                continue;
            }
            if self.channel == Channel::Content && self.pending.starts_with(GEMMA_THOUGHT_OPEN) {
                self.pending.drain(..GEMMA_THOUGHT_OPEN.len());
                self.channel = Channel::Reasoning;
                self.trim_leading_nl = 1;
                continue;
            }
            if self.channel == Channel::Content && self.pending.starts_with(GEMMA_TOOL_OPEN) {
                self.pending.drain(..GEMMA_TOOL_OPEN.len());
                self.tool_buf.clear();
                self.channel = Channel::ToolBlock;
                continue;
            }
            let mut matched_ctrl = false;
            for ctrl in GEMMA_CONTROLS {
                if self.pending.starts_with(ctrl) {
                    self.pending.drain(..ctrl.len());
                    if *ctrl == "<turn|>" || *ctrl == "<eos>" {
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
            if !final_flush && is_potential_gemma_prefix(&self.pending, self.channel) {
                break;
            }
            let ch = self.pending.remove(0);
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if self.channel == Channel::Content {
                self.fences.feed(s, &mut self.line_buf);
            }
            self.append_text(s, &mut content_acc, &mut reason_acc);
        }

        flush_text(&mut content_acc, &mut reason_acc, &mut out);
        out
    }

    fn drain_glimmer(&mut self, final_flush: bool) -> Vec<ParsedDelta> {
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
            if self.pending.is_empty()
                && !(final_flush && self.channel == Channel::ToolBlock && !self.tool_buf.is_empty())
            {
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
                    } else if !block.trim().is_empty() {
                        content_acc.push_str(&block);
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

            // Inside a Markdown code fence in Content, pass through literally until a newline closes it.
            // Never suppress control tokens inside Reasoning so an unclosed fence in `to=self`
            // cannot swallow `<|eom|><|start|>assistant to=user<|message|>`.
            if self.channel == Channel::Content && self.fences.in_fence() {
                if let Some(nl) = self.pending.find('\n') {
                    let slice = self.pending[..=nl].to_string();
                    self.pending.drain(..=nl);
                    self.fences.feed(&slice, &mut self.line_buf);
                    self.append_text(&slice, &mut content_acc, &mut reason_acc);
                    continue;
                } else if final_flush {
                    let slice = strip_controls_all(&std::mem::take(&mut self.pending), CONTROLS);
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

    fn push_tool_call(&mut self, name: String, args_val: Value) -> ToolCall {
        let args_json = serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".into());
        let idx = self.next_tool_index;
        self.next_tool_index += 1;
        ToolCall {
            index: Some(idx),
            id: Some(format!("call_{}", Uuid::new_v4().simple())),
            call_type: "function".into(),
            function: ToolFunctionCall {
                name: Some(name),
                arguments: Some(args_json),
            },
        }
    }

    fn parse_qwen_tool_block(&mut self, block: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        let parse_params = |name: &str, body: &str, tools: Option<&[Value]>| -> Map<String, Value> {
            let mut args_map = Map::new();
            for pcaps in QWEN4_PARAM_RE.captures_iter(body) {
                let pname = pcaps.get(1).unwrap().as_str().trim();
                let mut raw_val = pcaps.get(2).unwrap().as_str();
                if let Some(s) = raw_val.strip_prefix("\r\n").or_else(|| raw_val.strip_prefix('\n')) {
                    raw_val = s;
                }
                if let Some(s) = raw_val.strip_suffix("\r\n").or_else(|| raw_val.strip_suffix('\n')) {
                    raw_val = s;
                }
                let coerced = coerce_param_value(name, pname, raw_val, tools);
                args_map.insert(pname.to_string(), coerced);
            }
            // Fallback for an unclosed trailing `<parameter=NAME>VALUE` at EOF (matches qwen3coder_tool_parser.py).
            let last_close = body.rfind("</parameter>").map(|i| i + "</parameter>".len()).unwrap_or(0);
            let tail = &body[last_close..];
            if let Some(pstart) = tail.find("<parameter=") {
                let rest = &tail[pstart + "<parameter=".len()..];
                if let Some(gt) = rest.find('>') {
                    let pname = rest[..gt].trim();
                    let mut raw_val = &rest[gt + 1..];
                    if let Some(s) = raw_val.strip_prefix("\r\n").or_else(|| raw_val.strip_prefix('\n')) {
                        raw_val = s;
                    }
                    if let Some(s) = raw_val.strip_suffix("\r\n").or_else(|| raw_val.strip_suffix('\n')) {
                        raw_val = s;
                    }
                    if !pname.is_empty() && !args_map.contains_key(pname) {
                        let coerced = coerce_param_value(name, pname, raw_val, tools);
                        args_map.insert(pname.to_string(), coerced);
                    }
                }
            }
            args_map
        };
        // Qwen4 / Qwen3-Coder XML syntax: <function=NAME><parameter=P>\nVALUE\n</parameter></function>
        for caps in QWEN4_FN_RE.captures_iter(block) {
            let name = caps.get(1).unwrap().as_str().trim().to_string();
            let body = caps.get(2).unwrap().as_str();
            let args_map = parse_params(&name, body, self.tools.as_deref());
            calls.push(self.push_tool_call(name, Value::Object(args_map)));
        }
        if !calls.is_empty() {
            return calls;
        }
        // Fallback for an unclosed `<function=NAME>...` terminated by EOF.
        if let Some(caps) = QWEN4_FN_UNCLOSED_RE.captures(block) {
            let name = caps.get(1).unwrap().as_str().trim().to_string();
            let body = caps.get(2).unwrap().as_str();
            if !name.is_empty() {
                let args_map = parse_params(&name, body, self.tools.as_deref());
                calls.push(self.push_tool_call(name, Value::Object(args_map)));
                return calls;
            }
        }
        // Qwen3 JSON syntax: {"name": "...", "arguments": {...}}
        let trimmed = block.trim();
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if let Some(obj) = val.as_object() {
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string();
                if !name.is_empty() {
                    let args_val = match obj.get("arguments") {
                        Some(Value::Object(m)) => Value::Object(m.clone()),
                        Some(Value::String(s)) => serde_json::from_str::<Value>(s.trim())
                            .ok()
                            .filter(Value::is_object)
                            .unwrap_or_else(|| Value::Object(Map::new())),
                        _ => Value::Object(Map::new()),
                    };
                    calls.push(self.push_tool_call(name, args_val));
                }
            }
        }
        calls
    }

    fn parse_gemma4_tool_block(&mut self, block: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        let mut rest = block.trim();
        while let Some(pos) = rest.find("call:") {
            rest = &rest[pos + 5..];
            let Some(brace) = rest.find('{') else {
                break;
            };
            let mut raw_name = rest[..brace].trim();
            if let Some(stripped) = raw_name.strip_prefix("default:") {
                raw_name = stripped.trim();
            }
            let name = raw_name.to_string();
            let (args_val, consumed) = parse_gemma4_object(&rest[brace..]);
            rest = &rest[brace + consumed..];
            if !name.is_empty() {
                let mut final_val = args_val;
                if let Value::Object(ref mut map) = final_val {
                    for (k, v) in map.iter_mut() {
                        if let Value::String(s) = v {
                            *v = coerce_param_value(&name, k, s, self.tools.as_deref());
                        }
                    }
                }
                calls.push(self.push_tool_call(name, final_val));
            }
            if consumed == 0 {
                break;
            }
        }
        calls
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
            calls.push(self.push_tool_call(name, Value::Object(args_map)));
        }
        calls
    }
}

fn strip_controls_all(s: &str, controls: &[&str]) -> String {
    let mut out = s.to_string();
    for ctrl in controls {
        if out.contains(ctrl) {
            out = out.replace(ctrl, "");
        }
    }
    out
}

fn is_potential_qwen_prefix(s: &str, channel: Channel, format: ParserFormat) -> bool {
    if QWEN_CONTROLS.iter().any(|c| c.starts_with(s)) {
        return true;
    }
    let allow_think = format != ParserFormat::Qwen3Coder;
    let allow_bare_func = matches!(format, ParserFormat::Qwen4 | ParserFormat::Qwen3Coder);
    match channel {
        Channel::Reasoning => {
            allow_think && (QWEN_THINK_CLOSE.starts_with(s) || QWEN_THINK_OPEN.starts_with(s))
        }
        Channel::Content => {
            (allow_think && QWEN_THINK_OPEN.starts_with(s))
                || QWEN_TOOL_OPEN.starts_with(s)
                || (allow_bare_func
                    && (QWEN_FUNC_OPEN.starts_with(s) || QWEN_TOOL_CLOSE.starts_with(s)))
        }
        Channel::ToolBlock => QWEN_TOOL_CLOSE.starts_with(s) || QWEN_FUNC_CLOSE.starts_with(s),
    }
}

fn is_potential_gemma_prefix(s: &str, channel: Channel) -> bool {
    if GEMMA_CONTROLS.iter().any(|c| c.starts_with(s)) {
        return true;
    }
    match channel {
        Channel::Reasoning => GEMMA_THOUGHT_CLOSE.starts_with(s) || GEMMA_THOUGHT_OPEN.starts_with(s),
        Channel::Content => GEMMA_THOUGHT_OPEN.starts_with(s) || GEMMA_TOOL_OPEN.starts_with(s),
        Channel::ToolBlock => GEMMA_TOOL_CLOSE.starts_with(s),
    }
}

const GEMMA_STR_DELIM: &str = "<|\"|>";

fn skip_ws(s: &str, mut i: usize) -> usize {
    let bytes = s.as_bytes();
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn parse_gemma4_string(s: &str, i: usize) -> Option<(String, usize)> {
    if s[i..].starts_with(GEMMA_STR_DELIM) {
        let start = i + GEMMA_STR_DELIM.len();
        if let Some(end_rel) = s[start..].find(GEMMA_STR_DELIM) {
            return Some((s[start..start + end_rel].to_string(), start + end_rel + GEMMA_STR_DELIM.len()));
        }
        return Some((s[start..].to_string(), s.len()));
    }
    if s[i..].starts_with('"') {
        let mut out = String::new();
        let mut chars = s[i + 1..].char_indices();
        let mut escaped = false;
        while let Some((off, ch)) = chars.next() {
            if escaped {
                match ch {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    other => out.push(other),
                }
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                return Some((out, i + 1 + off + 1));
            } else {
                out.push(ch);
            }
        }
        return Some((out, s.len()));
    }
    None
}

fn parse_gemma4_value(s: &str, mut i: usize) -> (Value, usize) {
    i = skip_ws(s, i);
    if i >= s.len() {
        return (Value::Null, i);
    }
    if let Some((st, next)) = parse_gemma4_string(s, i) {
        return (Value::String(st), next);
    }
    if s[i..].starts_with('{') {
        let (obj, consumed) = parse_gemma4_object(&s[i..]);
        return (obj, i + consumed);
    }
    if s[i..].starts_with('[') {
        let mut arr = Vec::new();
        i += 1;
        loop {
            i = skip_ws(s, i);
            if i >= s.len() {
                break;
            }
            if s[i..].starts_with(']') {
                i += 1;
                break;
            }
            let (v, next) = parse_gemma4_value(s, i);
            arr.push(v);
            i = skip_ws(s, next);
            if i < s.len() && s[i..].starts_with(',') {
                i += 1;
            } else if i < s.len() && s[i..].starts_with(']') {
                i += 1;
                break;
            } else if next == i {
                break;
            }
        }
        return (Value::Array(arr), i);
    }
    let start = i;
    while i < s.len() {
        let b = s.as_bytes()[i];
        if b == b',' || b == b'}' || b == b']' || b.is_ascii_whitespace() {
            break;
        }
        i += 1;
    }
    let tok = &s[start..i];
    let val = match tok {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        "null" | "None" => Value::Null,
        _ => {
            if let Ok(n) = tok.parse::<i64>() {
                Value::Number(n.into())
            } else if let Ok(f) = tok.parse::<f64>() {
                serde_json::Number::from_f64(f)
                    .map(Value::Number)
                    .unwrap_or_else(|| Value::String(tok.to_string()))
            } else {
                Value::String(tok.to_string())
            }
        }
    };
    (val, i)
}

fn parse_gemma4_object(s: &str) -> (Value, usize) {
    let mut map = Map::new();
    let mut i = skip_ws(s, 0);
    if i >= s.len() || !s[i..].starts_with('{') {
        return (Value::Object(map), i);
    }
    i += 1;
    loop {
        i = skip_ws(s, i);
        if i >= s.len() {
            break;
        }
        if s[i..].starts_with('}') {
            i += 1;
            break;
        }
        let (key, after_key) = if let Some((k, next)) = parse_gemma4_string(s, i) {
            (k, next)
        } else {
            let start = i;
            while i < s.len() {
                let b = s.as_bytes()[i];
                if b == b':' || b == b'}' || b.is_ascii_whitespace() {
                    break;
                }
                i += 1;
            }
            (s[start..i].to_string(), i)
        };
        i = skip_ws(s, after_key);
        if i >= s.len() || !s[i..].starts_with(':') {
            break;
        }
        i += 1;
        let (val, next) = parse_gemma4_value(s, i);
        if !key.is_empty() {
            map.insert(key, val);
        }
        i = skip_ws(s, next);
        if i < s.len() && s[i..].starts_with(',') {
            i += 1;
        } else if i < s.len() && s[i..].starts_with('}') {
            i += 1;
            break;
        } else if next == i {
            break;
        }
    }
    (Value::Object(map), i)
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
    let type_val = tools.and_then(|ts| {
        ts.iter().find_map(|t| {
            let fn_obj = t.get("function")?;
            if fn_obj.get("name")?.as_str()? == tool_name {
                fn_obj
                    .get("parameters")?
                    .get("properties")?
                    .get(param_name)?
                    .get("type")
                    .cloned()
            } else {
                None
            }
        })
    });
    let (expected_type, nullable): (Option<String>, bool) = match type_val {
        Some(Value::String(s)) => (Some(s.clone()), s == "null"),
        Some(Value::Array(arr)) => {
            let has_null = arr.iter().any(|v| v.as_str() == Some("null"));
            let primary = arr
                .iter()
                .filter_map(Value::as_str)
                .find(|&t| t != "null")
                .map(str::to_string);
            (primary, has_null)
        }
        _ => (None, false),
    };
    if nullable && raw.trim() == "null" {
        return Value::Null;
    }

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

    fn collect_for(
        format: ParserFormat,
        starts_in_reasoning: bool,
        input: &str,
        chunk_size: usize,
        tools: Option<Vec<Value>>,
    ) -> (String, String, Vec<ToolCall>) {
        let mut p = StreamParser::with_format(format, tools, starts_in_reasoning);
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
    fn model_id_format_detection() {
        assert_eq!(ParserFormat::from_model_id("qwen4-35b-a3b"), ParserFormat::Qwen4);
        assert_eq!(ParserFormat::from_model_id("Qwen4-NVFP4"), ParserFormat::Qwen4);
        assert_eq!(ParserFormat::from_model_id("qwen3-30b-a3b"), ParserFormat::Qwen3);
        assert_eq!(ParserFormat::from_model_id("gemma-4-31b-it"), ParserFormat::Gemma4);
        assert_eq!(ParserFormat::from_model_id("glimmer_1_5"), ParserFormat::Glimmer);
    }

    #[test]
    fn parses_qwen4_prefilled_think_and_xml_tool_call_across_1char_chunks() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"}
                    }
                }
            }
        })];
        let raw = concat!(
            "Need to inspect repo\n</think>\n\n",
            "<tool_call>\n<function=bash>\n",
            "<parameter=command>\npython3 -c '\n  print(1)\n'\n</parameter>\n",
            "<parameter=timeout>\n30\n</parameter>\n",
            "</function>\n</tool_call><|im_end|>"
        );
        let (content, reason, tcs) = collect_for(ParserFormat::Qwen4, true, raw, 1, Some(tools));
        assert_eq!(reason, "Need to inspect repo\n");
        assert!(content.is_empty(), "leaked content: {content:?}");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name.as_deref(), Some("bash"));
        let args: Value = serde_json::from_str(tcs[0].function.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["command"], "python3 -c '\n  print(1)\n'");
        assert_eq!(args["timeout"], 30);
    }

    #[test]
    fn parses_qwen3_think_and_json_tool_call_across_1char_chunks() {
        let raw = "<think>\nChecking 17*23=391\n</think>\n\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"echo 391\"}}\n</tool_call><|im_end|>";
        let (content, reason, tcs) = collect_for(ParserFormat::Qwen3, false, raw, 1, None);
        assert_eq!(reason, "Checking 17*23=391\n");
        assert!(content.is_empty(), "leaked content: {content:?}");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name.as_deref(), Some("bash"));
        let args: Value = serde_json::from_str(tcs[0].function.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["command"], "echo 391");
    }

    #[test]
    fn parses_gemma4_thought_and_tool_call_across_1char_chunks() {
        let raw = concat!(
            "<|channel>thought\nLet's run git diff.<channel|>",
            "<|tool_call>call:bash{command:<|\"|>git diff -- \"a.py\" && echo {ok}<|\"|>,retries:2,dry_run:false}<tool_call|><turn|>"
        );
        let (content, reason, tcs) = collect_for(ParserFormat::Gemma4, false, raw, 1, None);
        assert_eq!(reason, "Let's run git diff.");
        assert!(content.is_empty(), "leaked content: {content:?}");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name.as_deref(), Some("bash"));
        let args: Value = serde_json::from_str(tcs[0].function.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["command"], "git diff -- \"a.py\" && echo {ok}");
        assert_eq!(args["retries"], 2);
        assert_eq!(args["dry_run"], false);

        // starts_in_reasoning=true (after tool_response)
        let raw2 = "Got output.<channel|>Done!<turn|>";
        let (c2, r2, t2) = collect_for(ParserFormat::Gemma4, true, raw2, 2, None);
        assert_eq!(r2, "Got output.");
        assert_eq!(c2, "Done!");
        assert!(t2.is_empty());
    }

    #[test]
    fn preserves_qwen_and_gemma_tags_inside_markdown_fences() {
        let qraw = "<think>ok</think>\nExample:\n```xml\n<tool_call><function=x></function></tool_call>\n```\nEnd.<|im_end|>";
        let (qc, qr, qt) = collect_for(ParserFormat::Qwen4, false, qraw, 2, None);
        assert_eq!(qr, "ok");
        assert!(qt.is_empty());
        assert!(qc.contains("<tool_call><function=x></function></tool_call>"), "{qc}");
        assert!(qc.ends_with("End."), "{qc}");
    }

    #[test]
    fn strips_redundant_qwen_think_open_in_reasoning_mode() {
        let raw = "<think>\nFirst step.\n</think>\nDone.<|im_end|>";
        let (c, r, tcs) = collect_for(ParserFormat::Qwen3, true, raw, 1, None);
        assert_eq!(r, "First step.\n");
        assert_eq!(c, "Done.");
        assert!(tcs.is_empty());
    }

    #[test]
    fn parses_qwen_bare_function_with_and_without_tool_close() {
        let raw_with_close = "Let me check.\n\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call><|im_end|>";
        for chunk in [raw_with_close.len(), 1] {
            let (c, r, tcs) = collect_for(ParserFormat::Qwen4, false, raw_with_close, chunk, None);
            assert!(r.is_empty());
            assert_eq!(c.trim(), "Let me check.", "leaked content: {c:?}");
            assert_eq!(tcs.len(), 1);
            assert_eq!(tcs[0].function.name.as_deref(), Some("bash"));
            let args: Value = serde_json::from_str(tcs[0].function.arguments.as_deref().unwrap()).unwrap();
            assert_eq!(args["command"], "ls -la");
        }

        let raw_no_close = "<function=bash><parameter=command>ls</parameter></function><|im_end|>";
        let (c2, _r2, tcs2) = collect_for(ParserFormat::Qwen4, false, raw_no_close, 1, None);
        assert!(c2.is_empty(), "leaked content: {c2:?}");
        assert_eq!(tcs2.len(), 1);
        assert_eq!(tcs2[0].function.name.as_deref(), Some("bash"));
        let args2: Value = serde_json::from_str(tcs2[0].function.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args2["command"], "ls");

        let fenced = "Example:\n```xml\n<function=bash><parameter=command>ls</parameter></function>\n```\nEnd.<|im_end|>";
        let (cf, _rf, tcsf) = collect_for(ParserFormat::Qwen4, false, fenced, 1, None);
        assert!(tcsf.is_empty());
        assert!(cf.contains("<function=bash><parameter=command>ls</parameter></function>"), "{cf}");
        assert!(cf.ends_with("End."), "{cf}");
    }

    #[test]
    fn gemma4_strips_stray_channel_close_redundant_thought_and_parses_eof_tool() {
        // Reproduces 4/30 SWE-bench stray `<channel|>` leak in Content.
        let raw = "<|channel>thought\nPlan.<channel|>Answer<channel|> done.<|tool_response><turn|>";
        let (c, r, tcs) = collect_for(ParserFormat::Gemma4, false, raw, 1, None);
        assert_eq!(r, "Plan.");
        assert_eq!(c, "Answer done.");
        assert!(tcs.is_empty());

        // Redundant `<|channel>thought` when already in reasoning mode.
        let raw2 = "<|channel>thought\nInner.<channel|>Final<turn|>";
        let (c2, r2, _) = collect_for(ParserFormat::Gemma4, true, raw2, 1, None);
        assert_eq!(r2, "Inner.");
        assert_eq!(c2, "Final");

        // Unclosed `<|tool_call>` terminated by EOF/<|tool_response>.
        let raw3 = "<|tool_call>call:bash{command:<|\"|>pwd<|\"|>}<|tool_response>";
        let (c3, _r3, tcs3) = collect_for(ParserFormat::Gemma4, false, raw3, 1, None);
        assert!(c3.is_empty(), "{c3:?}");
        assert_eq!(tcs3.len(), 1);
        assert_eq!(tcs3[0].function.name.as_deref(), Some("bash"));
    }

    #[test]
    fn qwen3_coder_ignores_think_tags_and_parses_unclosed_eof_tools() {
        assert_eq!(ParserFormat::from_model_id("qwen3-coder-30b-a3b"), ParserFormat::Qwen3Coder);
        assert_eq!(ParserFormat::from_model_id("Qwen3Coder"), ParserFormat::Qwen3Coder);

        // Literal `<think>` in prose must NOT disappear into reasoning_content on non-thinking Qwen3-Coder.
        let raw_prose = "Use <think> tags carefully when testing.<|im_end|>";
        let (c, r, tcs) = collect_for(ParserFormat::Qwen3Coder, false, raw_prose, 1, None);
        assert!(r.is_empty(), "unexpected reasoning: {r:?}");
        assert_eq!(c, "Use <think> tags carefully when testing.");
        assert!(tcs.is_empty());

        // Unclosed `<tool_call>` + `<function=bash>` + `<parameter=command>` at EOF.
        let raw_unclosed = "<tool_call>\n<function=bash>\n<parameter=command>\ngit status\n<|im_end|>";
        let (c2, r2, tcs2) = collect_for(ParserFormat::Qwen3Coder, false, raw_unclosed, 1, None);
        assert!(r2.is_empty());
        assert!(c2.is_empty(), "leaked: {c2:?}");
        assert_eq!(tcs2.len(), 1);
        assert_eq!(tcs2[0].function.name.as_deref(), Some("bash"));
        let args: Value = serde_json::from_str(tcs2[0].function.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["command"], "git status");
    }

    #[test]
    fn glimmer_unclosed_fence_in_reasoning_and_malformed_atem_fallback() {
        // Unclosed ``` inside to=self must NOT swallow `<|eom|><|start|>assistant to=user<|message|>`.
        let raw = "<|start|>assistant to=self<|message|>Draft:\n```py\nx = 1\n<|eom|><|start|>assistant to=user<|message|>Final answer.<|eot|>";
        let (c, r, _) = collect_for(ParserFormat::Glimmer, false, raw, 1, None);
        assert!(r.contains("x = 1"), "{r:?}");
        assert_eq!(c, "Final answer.");

        // Malformed ATEM block must fall back to content instead of vanishing.
        let raw_bad = "<|start|>assistant to=user<|message|><atem:function_calls>broken payload</atem:function_calls><|eot|>";
        let (c2, _r2, tcs2) = collect_for(ParserFormat::Glimmer, false, raw_bad, 1, None);
        assert!(tcs2.is_empty());
        assert_eq!(c2, "broken payload");
    }

    #[test]
    fn qwen_fence_final_flush_strips_controls_and_coerces_nullable_types() {
        let raw = "```txt\nhello\n```<|im_end|>";
        let (c, _r, _) = collect_for(ParserFormat::Qwen4, false, raw, 1, None);
        assert!(!c.contains("<|im_end|>"), "{c:?}");

        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "fn1",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": ["integer", "null"]}
                    }
                }
            }
        })];
        assert_eq!(coerce_param_value("fn1", "limit", "null", Some(&tools)), Value::Null);
        assert_eq!(coerce_param_value("fn1", "limit", "42", Some(&tools)), serde_json::json!(42));
    }
}
