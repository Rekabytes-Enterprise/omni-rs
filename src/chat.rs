//! OpenAI-style chat on top of the model's own chat template.
//!
//! - [`render`] turns `messages` and `tools` from a `/chat/completions` request
//!   into prompt text, following the template stored in the GGUF
//!   (`tokenizer.chat_template`, Qwen style): tools are listed as JSON in the
//!   system turn, every assistant turn carries a `<think>` block, and tool
//!   results go back as `<tool_response>` blocks in a user turn.
//! - [`OutputParser`] splits what the model writes into reasoning (inside
//!   `<think>`), content, and tool calls, while it streams.
//!
//! The model writes tool calls like this:
//!
//! ```text
//! <tool_call>
//! <function=read_file>
//! <parameter=path>
//! src/main.rs
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! Clients send earlier assistant turns back in their own form (often without
//! the reasoning, with arguments re-serialized). To keep the conversation's
//! state reusable, the server remembers the exact text of each answer it gave,
//! keyed by [`signature`], and [`render`] uses that text when the same answer
//! comes back.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Map, Value};

const THINK_END: &str = "</think>";
const TOOL_START: &str = "<tool_call>";
/// Ends thinking that ran too long. Qwen gives this sentence for it in its docs.
pub const THINK_CUT: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n";
/// How every tool call begins, up to the function's name.
pub const CALL_START: &str = "<tool_call>\n<function";

const TOOLS_INTRO: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_RULES: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// Always a JSON object.
    pub arguments: Value,
}

#[derive(Debug)]
pub struct Prompt {
    pub text: String,
    /// Where the generation prompt (`<|im_start|>assistant\n...`) starts in `text`.
    pub answer_start: usize,
    /// With tools: where the tool block ends in `text`, before the client's own system text. Every chat with the
    /// same tools starts with this text, so a server can start chats from its saved state.
    pub setup_end: Option<usize>,
    /// The URL of each picture, by its mark in `text`. The mark is a hash of the URL, so two texts are only the
    /// same if their pictures are.
    pub pictures: HashMap<String, String>,
}

/// Text of a message's `content`: a string, null, or a list of text parts.
pub(crate) fn content_text(content: Option<&Value>, what: &str) -> Result<String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for (i, p) in parts.iter().enumerate() {
                match p.get("text").and_then(Value::as_str) {
                    Some(t) => out.push_str(t),
                    None => bail!("{what}: content part {i} has no text (images and other media aren't supported): {}", short(p)),
                }
            }
            Ok(out)
        }
        Some(other) => bail!("{what}: content must be a string, null or a list of text parts, got {}", short(other)),
    }
}

/// [`content_text`] where a part may also be a picture, which is added to `pictures`.
fn content_with_pictures(content: Option<&Value>, what: &str, pictures: &mut HashMap<String, String>) -> Result<String> {
    let Some(Value::Array(parts)) = content else { return content_text(content, what) };
    let mut out = String::new();
    for p in parts {
        if p.get("type").and_then(Value::as_str) != Some("image_url") {
            out.push_str(&content_text(Some(&json!([p])), what)?);
            continue;
        }
        out.push_str(&format!("<|vision_start|>{}<|vision_end|>", picture_mark(p, what, pictures)?));
    }
    Ok(out)
}

/// The mark that stands for the picture in part `p` of a message. The picture's URL is added to `pictures`.
pub(crate) fn picture_mark(p: &Value, what: &str, pictures: &mut HashMap<String, String>) -> Result<String> {
    let url = p.get("image_url").and_then(|u| u.get("url").unwrap_or(u).as_str()).with_context(|| format!("{what}: a picture has no image_url.url"))?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    url.hash(&mut h);
    let mark = format!("<|image_pad {:016x}|>", h.finish());
    pictures.entry(mark.clone()).or_insert_with(|| url.to_string());
    Ok(mark)
}

fn short(v: &Value) -> String {
    let s = v.to_string();
    if s.len() > 120 {
        let mut end = 120;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}…", &s[..end])
    } else {
        s
    }
}

/// JSON the way the template's `tojson` writes it: `", "` and `": "` between values, keys in their original order, no
/// ASCII escaping.
pub fn py_json(v: &Value) -> String {
    let mut out = String::new();
    write_py_json(v, &mut out);
    out
}

fn write_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Object(m) => {
            out.push('{');
            for (i, (k, val)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                write_py_json(val, out);
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, val) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(val, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// A parameter value as the template writes it: strings as they are, objects
/// and lists as JSON, other values like Python's `str()`.
fn param_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Object(_) | Value::Array(_) => py_json(v),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        Value::Number(n) => n.to_string(),
    }
}

/// The tool calls of an assistant message, with arguments as JSON objects
/// (clients send them as JSON strings).
pub fn message_tool_calls(msg: &Value, what: &str) -> Result<Vec<ToolCall>> {
    let Some(calls) = msg.get("tool_calls") else { return Ok(Vec::new()) };
    let Some(calls) = calls.as_array() else {
        if calls.is_null() {
            return Ok(Vec::new());
        }
        bail!("{what}: tool_calls must be a list");
    };
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let f = c.get("function").unwrap_or(c);
            let name = f.get("name").and_then(Value::as_str).with_context(|| format!("{what}: tool call {i} has no function name"))?;
            let arguments = match f.get("arguments") {
                None | Some(Value::Null) => Value::Object(Map::new()),
                Some(Value::String(s)) if s.trim().is_empty() => Value::Object(Map::new()),
                Some(Value::String(s)) => serde_json::from_str(s).with_context(|| format!("{what}: tool call {i} ({name}) has arguments that aren't valid JSON: {s:?}"))?,
                Some(v) => v.clone(),
            };
            Ok(ToolCall { name: name.to_string(), arguments })
        })
        .collect()
}

/// Identifies an assistant answer by what the client sees of it: its content
/// (trimmed) and its tool calls.
pub fn signature(content: &str, calls: &[ToolCall]) -> String {
    let calls: Vec<Value> = calls.iter().map(|c| json!([c.name, c.arguments])).collect();
    // Clients may send arguments back in a different key order, so sort the keys.
    sorted(&json!({ "c": content.trim(), "t": calls })).to_string()
}

pub(crate) fn sorted(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            Value::Object(keys.into_iter().map(|k| (k.clone(), sorted(&m[k]))).collect())
        }
        Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

/// Builds the prompt for `messages` (+ `tools`), ending with the generation
/// prompt for the next answer. `exact` maps [`signature`]s of earlier answers
/// to the exact text they were fed as.
pub fn render(messages: &[Value], tools: Option<&[Value]>, think: bool, exact: &HashMap<String, String>) -> Result<Prompt> {
    ensure!(!messages.is_empty(), "messages is empty");
    let role = |i: usize| -> Result<&str> { messages[i].get("role").and_then(Value::as_str).with_context(|| format!("message {i} has no role")) };
    let is_sys = |r: &str| r == "system" || r == "developer";

    let mut out = String::new();
    let mut num_sys = 0;
    let mut system = String::new();
    let mut setup_end = None;
    if is_sys(role(0)?) {
        let first = content_text(messages[0].get("content"), "message 0")?.trim().to_string();
        if messages.len() > 1 && is_sys(role(1)?) {
            let second = content_text(messages[1].get("content"), "message 1")?.trim().to_string();
            system = format!("{first}\n{second}");
            num_sys = 2;
        } else {
            system = first;
            num_sys = 1;
        }
    }
    match tools {
        Some(tools) if !tools.is_empty() => {
            out.push_str("<|im_start|>system\n");
            out.push_str(TOOLS_INTRO);
            for t in tools {
                out.push('\n');
                out.push_str(&py_json(t));
            }
            out.push_str("\n</tools>");
            out.push_str(TOOLS_RULES);
            setup_end = Some(out.len());
            if !system.is_empty() {
                out.push_str("\n\n");
                out.push_str(&system);
            }
            out.push_str("<|im_end|>\n");
        }
        _ => {
            if !system.is_empty() {
                out.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
            }
        }
    }

    for (i, msg) in messages.iter().enumerate() {
        let r = role(i)?;
        if i < num_sys || is_sys(r) {
            continue;
        }
        let what = format!("message {i} ({r})");
        let content = content_text(msg.get("content"), &what)?.trim().to_string();
        match r {
            "user" => out.push_str(&format!("<|im_start|>user\n{content}<|im_end|>\n")),
            "assistant" => {
                let calls = message_tool_calls(msg, &what)?;
                if let Some(text) = exact.get(&signature(&content, &calls)) {
                    out.push_str(text);
                    continue;
                }
                let (mut reasoning, mut content) = (String::new(), content);
                if let Some(rc) = msg.get("reasoning_content").and_then(Value::as_str) {
                    reasoning = rc.to_string();
                } else if let Some(end) = content.find(THINK_END) {
                    let before = &content[..end];
                    reasoning = before.rsplit("<think>").next().unwrap_or(before).trim_end_matches('\n').trim_start_matches('\n').to_string();
                    content = content[end + THINK_END.len()..].trim_start_matches('\n').to_string();
                }
                out.push_str(&format!("<|im_start|>assistant\n<think>\n{}\n</think>\n\n{content}", reasoning.trim()));
                for (j, c) in calls.iter().enumerate() {
                    if j == 0 {
                        out.push_str(if content.trim().is_empty() { "" } else { "\n\n" });
                    } else {
                        out.push('\n');
                    }
                    out.push_str(&format!("<tool_call>\n<function={}>\n", c.name));
                    if let Some(args) = c.arguments.as_object() {
                        for (k, v) in args {
                            out.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", param_text(v)));
                        }
                    }
                    out.push_str("</function>\n</tool_call>");
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_tool = i > 0 && role(i - 1)? == "tool";
                if i > 0 && !prev_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str(&format!("\n<tool_response>\n{content}\n</tool_response>"));
                let next_tool = i + 1 < messages.len() && role(i + 1)? == "tool";
                if !next_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            other => bail!("{what}: unknown role {other:?} (expected system, developer, user, assistant or tool)"),
        }
    }
    let answer_start = out.len();
    out.push_str("<|im_start|>assistant\n");
    out.push_str(if think { "<think>\n" } else { "<think>\n\n</think>\n\n" });
    Ok(Prompt { text: out, answer_start, setup_end, pictures: HashMap::new() })
}

/// How long a model thinks before it answers. Qwen4 has no Minimal and Medium, and older models only know on and off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

impl Effort {
    /// From the `reasoning_effort` of a request.
    pub fn from_name(s: &str) -> Self {
        match s {
            "none" | "off" => Self::Off,
            "minimal" => Self::Minimal,
            "low" => Self::Low,
            "medium" => Self::Medium,
            "xhigh" | "max" => Self::XHigh,
            _ => Self::High,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal | Self::Low => "low",
            Self::Medium | Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

/// The system turn that starts every Qwen4 chat: thinking effort, then the tools.
pub fn qwen4_setup(effort: Effort, tools: Option<&[Value]>) -> String {
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {}.", effort.name());
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            let whole = t.get("function").is_some() && t.get("type").and_then(Value::as_str) == Some("function");
            let t = if whole { t.clone() } else { json!({ "type": "function", "function": t.get("function").unwrap_or(t) }) };
            out.push_str(&py_json(&t));
            out.push('\n');
        }
        out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    out.push_str("<|im_end|>\n");
    out
}

/// Puts each run of tool results in the order of the calls they answer. A run
/// with a result that names no known call keeps its order.
pub(crate) fn tool_results_in_order(messages: &[Value]) -> Vec<&Value> {
    let is_tool = |m: &Value| m.get("role").and_then(Value::as_str) == Some("tool");
    let mut out: Vec<&Value> = Vec::with_capacity(messages.len());
    let mut ids: Vec<&str> = Vec::new();
    for run in messages.chunk_by(|a, b| is_tool(a) && is_tool(b)) {
        if is_tool(&run[0]) {
            let place = |m: &Value| m.get("tool_call_id").and_then(Value::as_str).and_then(|id| ids.iter().position(|i| *i == id));
            let mut sorted: Vec<(Option<usize>, &Value)> = run.iter().map(|m| (place(m), m)).collect();
            if sorted.iter().all(|(p, _)| p.is_some()) {
                sorted.sort_by_key(|(p, _)| *p);
            }
            out.extend(sorted.into_iter().map(|(_, m)| m));
        } else {
            if run[0].get("role").and_then(Value::as_str) == Some("assistant") {
                let calls = run[0].get("tool_calls").and_then(Value::as_array);
                ids = calls.into_iter().flatten().filter_map(|c| c.get("id").and_then(Value::as_str)).collect();
            }
            out.extend(run);
        }
    }
    out
}

/// [`render`] for Qwen4, following the template in its GGUF.
pub fn render_qwen4(messages: &[Value], tools: Option<&[Value]>, effort: Effort, exact: &HashMap<String, String>) -> Result<Prompt> {
    ensure!(!messages.is_empty(), "messages is empty");
    let mut out = qwen4_setup(effort, tools);
    let setup_end = tools.is_some_and(|t| !t.is_empty()).then_some(out.len());
    let mut pictures = HashMap::new();
    for (i, msg) in tool_results_in_order(messages).into_iter().enumerate() {
        let r = msg.get("role").and_then(Value::as_str).with_context(|| format!("message {i} has no role"))?;
        let what = format!("message {i} ({r})");
        let content = content_with_pictures(msg.get("content"), &what, &mut pictures)?;
        match r {
            "system" | "developer" => out.push_str(&format!("<|im_start|>system\n{content}<|im_end|>\n")),
            "user" => out.push_str(&format!("<|im_start|>user\n{content}<|im_end|>\n")),
            "tool" => out.push_str(&format!("<|im_start|>tool\n{content}\n<|im_end|>\n")),
            "assistant" => {
                let calls = message_tool_calls(msg, &what)?;
                if let Some(text) = exact.get(&signature(&content, &calls)) {
                    out.push_str(text);
                    continue;
                }
                let reasoning = ["reasoning_content", "reasoning"].iter().find_map(|k| msg.get(*k).and_then(Value::as_str)).unwrap_or("");
                out.push_str(&format!("<|im_start|>assistant\n<think>{}</think>{}", reasoning.trim(), content.trim()));
                for c in &calls {
                    out.push_str(&format!("<tool_call>\n<function={}>\n", c.name));
                    for (k, v) in c.arguments.as_object().with_context(|| format!("{what}: the arguments of {} must be a JSON object", c.name))? {
                        let v = v.as_str().map_or_else(|| py_json(v), str::to_string);
                        out.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
                    }
                    out.push_str("</function>\n</tool_call>");
                }
                out.push_str("<|im_end|>\n");
            }
            other => bail!("{what}: unknown role {other:?} (expected system, developer, user, assistant or tool)"),
        }
    }
    let answer_start = out.len();
    out.push_str("<|im_start|>assistant\n<think>");
    if effort == Effort::Off {
        out.push_str("</think>");
    }
    Ok(Prompt { text: out, answer_start, setup_end, pictures })
}

/// A piece of streamed output.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Reasoning,
    Content,
    Tools,
}

/// Splits streamed model output into reasoning, content and tool calls.
pub struct OutputParser {
    mode: Mode,
    /// Text not yet emitted (it may be the start of a marker), or the tool-call
    /// text once a `<tool_call>` started.
    hold: String,
    content_started: bool,
    pub reasoning: String,
    pub content: String,
}

/// Length of the longest end of `s` that could be the start of `marker`.
pub(crate) fn partial_marker(s: &str, marker: &str) -> usize {
    (1..marker.len().min(s.len() + 1)).rev().find(|&k| s.ends_with(&marker[..k])).unwrap_or(0)
}

impl OutputParser {
    /// `thinking`: the prompt ended inside an open `<think>` block.
    pub fn new(thinking: bool) -> Self {
        Self { mode: if thinking { Mode::Reasoning } else { Mode::Content }, hold: String::new(), content_started: false, reasoning: String::new(), content: String::new() }
    }

    pub fn is_thinking(&self) -> bool {
        self.mode == Mode::Reasoning
    }

    fn emit(&mut self, d: Delta, out: &mut Vec<Delta>) {
        match &d {
            Delta::Reasoning(s) if s.is_empty() => return,
            Delta::Content(s) if s.is_empty() => return,
            Delta::Reasoning(s) => self.reasoning.push_str(s),
            Delta::Content(s) => self.content.push_str(s),
        }
        out.push(d);
    }

    pub fn push(&mut self, text: &str) -> Vec<Delta> {
        let mut out = Vec::new();
        self.hold.push_str(text);
        loop {
            match self.mode {
                Mode::Reasoning => {
                    if let Some(i) = self.hold.find(THINK_END) {
                        let r = self.hold[..i].to_string();
                        self.hold.drain(..i + THINK_END.len());
                        self.emit(Delta::Reasoning(r), &mut out);
                        self.mode = Mode::Content;
                        continue;
                    }
                    let keep = partial_marker(&self.hold, THINK_END);
                    let r: String = self.hold.drain(..self.hold.len() - keep).collect();
                    self.emit(Delta::Reasoning(r), &mut out);
                    break;
                }
                Mode::Content => {
                    if !self.content_started {
                        let trimmed = self.hold.trim_start().len();
                        self.hold.drain(..self.hold.len() - trimmed);
                        if self.hold.is_empty() {
                            break;
                        }
                        self.content_started = true;
                    }
                    if let Some(i) = self.hold.find(TOOL_START) {
                        let c = self.hold[..i].to_string();
                        self.hold.drain(..i);
                        self.emit(Delta::Content(c), &mut out);
                        self.mode = Mode::Tools;
                        break;
                    }
                    let keep = partial_marker(&self.hold, TOOL_START);
                    let c: String = self.hold.drain(..self.hold.len() - keep).collect();
                    self.emit(Delta::Content(c), &mut out);
                    break;
                }
                Mode::Tools => break,
            }
        }
        out
    }

    /// Ends the output: returns the last pieces and the tool calls. Tool-call
    /// text that doesn't parse comes back as content.
    pub fn finish(&mut self, tools: Option<&[Value]>) -> (Vec<Delta>, Vec<ToolCall>) {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.hold);
        match self.mode {
            Mode::Reasoning => self.emit(Delta::Reasoning(rest), &mut out),
            Mode::Content => self.emit(Delta::Content(rest), &mut out),
            Mode::Tools => {
                let calls = parse_tool_calls(&rest, tools);
                if calls.is_empty() {
                    self.emit(Delta::Content(rest), &mut out);
                } else {
                    return (out, calls);
                }
            }
        }
        (out, Vec::new())
    }
}

/// The JSON Schema type(s) of a tool parameter, if the request declared it.
fn param_types(tools: Option<&[Value]>, func: &str, param: &str) -> Vec<String> {
    let Some(tools) = tools else { return Vec::new() };
    let Some(t) = tools.iter().find(|t| t.pointer("/function/name").and_then(Value::as_str) == Some(func)) else { return Vec::new() };
    match t.pointer(&format!("/function/parameters/properties/{}/type", param.replace('~', "~0").replace('/', "~1"))) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(String::from).collect(),
        _ => Vec::new(),
    }
}

/// A parameter's text as a JSON value: a string when the tool declares one, otherwise JSON when it is valid JSON.
fn param_value(text: &str, types: &[String]) -> Value {
    let only_string = !types.is_empty() && types.iter().all(|t| t == "string" || t == "null");
    if !only_string {
        if let Ok(v) = serde_json::from_str::<Value>(text.trim()) {
            if types.is_empty() {
                // Undeclared: only take unambiguous JSON, not plain words.
                if !v.is_string() {
                    return v;
                }
            } else {
                return v;
            }
        }
    }
    Value::String(text.to_string())
}

/// Parses `<tool_call><function=NAME><parameter=P>VALUE</parameter>...` blocks.
/// A block cut short (the answer hit its length limit) keeps what it has.
pub fn parse_tool_calls(text: &str, tools: Option<&[Value]>) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(TOOL_START) {
        let after = &rest[start + TOOL_START.len()..];
        let (block, next) = match after.find("</tool_call>") {
            Some(end) => (&after[..end], &after[end + "</tool_call>".len()..]),
            None => (after, ""),
        };
        rest = next;
        let Some(f) = block.find("<function=") else { continue };
        let fb = &block[f + "<function=".len()..];
        let Some(gt) = fb.find('>') else { continue };
        let name = fb[..gt].trim().to_string();
        if name.is_empty() {
            continue;
        }
        let mut args = Map::new();
        let mut body = &fb[gt + 1..];
        while let Some(p) = body.find("<parameter=") {
            let pb = &body[p + "<parameter=".len()..];
            let Some(gt) = pb.find('>') else { break };
            let pname = pb[..gt].trim().to_string();
            let vb = &pb[gt + 1..];
            let (raw, after_p) = match vb.find("</parameter>") {
                Some(e) => (&vb[..e], &vb[e + "</parameter>".len()..]),
                None => (vb.split("</function>").next().unwrap_or(vb), ""),
            };
            let raw = raw.strip_prefix('\n').unwrap_or(raw);
            let raw = raw.strip_suffix('\n').unwrap_or(raw);
            args.insert(pname.clone(), param_value(raw, &param_types(tools, &name, &pname)));
            body = after_p;
        }
        calls.push(ToolCall { name, arguments: Value::Object(args) });
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msgs(v: Value) -> Vec<Value> {
        v.as_array().unwrap().clone()
    }

    #[test]
    fn setup_end_marks_the_shared_tool_block() {
        let tools = vec![json!({"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}})];
        let chat = |system: &str, user: &str| msgs(json!([{"role": "system", "content": system}, {"role": "user", "content": user}]));
        let a = render(&chat("Workspace: /a", "hi"), Some(&tools), false, &HashMap::new()).unwrap();
        let b = render(&chat("Workspace: /b", "other"), Some(&tools), true, &HashMap::new()).unwrap();
        let (ea, eb) = (a.setup_end.unwrap(), b.setup_end.unwrap());
        // Same tools, different system text and messages: the same setup.
        assert_eq!(&a.text[..ea], &b.text[..eb]);
        assert!(a.text[..ea].ends_with("</IMPORTANT>"), "{:?}", &a.text[..ea]);
        assert!(a.text[ea..].starts_with("\n\nWorkspace: /a"));
        // No tools, no setup.
        assert_eq!(render(&chat("x", "y"), None, false, &HashMap::new()).unwrap().setup_end, None);
    }

    #[test]
    fn renders_plain_chat_like_the_template() {
        let m = msgs(json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": " Hi "},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": [{"type": "text", "text": "Again"}]}
        ]));
        let p = render(&m, None, false, &HashMap::new()).unwrap();
        assert_eq!(
            p.text,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>\n<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(&p.text[p.answer_start..], "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }

    #[test]
    fn renders_tools_calls_and_results() {
        let tools = vec![json!({"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}})];
        let m = msgs(json!([
            {"role": "user", "content": "Read a"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "AAA"},
            {"role": "tool", "tool_call_id": "c2", "content": "BBB"}
        ]));
        let p = render(&m, Some(&tools), true, &HashMap::new()).unwrap();
        assert!(p.text.starts_with("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"read\""));
        assert!(p.text.contains("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call><|im_end|>\n"));
        assert!(p.text.ends_with("<|im_start|>user\n<tool_response>\nAAA\n</tool_response>\n<tool_response>\nBBB\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn exact_text_replaces_a_known_answer() {
        let calls = vec![];
        let mut exact = HashMap::new();
        exact.insert(signature("Hello!", &calls), "<|im_start|>assistant\n<think>\nsay hi\n</think>\n\nHello!<|im_end|>\n".to_string());
        let m = msgs(json!([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!\n"}, {"role": "user", "content": "x"}]));
        let p = render(&m, None, true, &exact).unwrap();
        assert!(p.text.contains("<think>\nsay hi\n</think>"));
    }

    #[test]
    fn signature_ignores_key_order() {
        let a = vec![ToolCall { name: "f".into(), arguments: json!({"a": 1, "b": 2}) }];
        let b = vec![ToolCall { name: "f".into(), arguments: serde_json::from_str("{\"b\": 2, \"a\": 1}").unwrap() }];
        assert_eq!(signature("x", &a), signature(" x ", &b));
    }

    #[test]
    fn parser_splits_reasoning_content_and_tools_across_chunks() {
        let tools = vec![json!({"type": "function", "function": {"name": "edit", "parameters": {"properties": {"path": {"type": "string"}, "line": {"type": "integer"}, "code": {"type": "string"}}}}})];
        let out = "Let me think.</th|ink>\n\nI'll edit it.\n\n<tool|_call>\n<function=edit>\n<parameter=path>\n42\n</parameter>\n<parameter=line>\n7\n</parameter>\n<parameter=code>\nfn a() {\n}\n</parameter>\n</function>\n</tool_call>";
        let mut p = OutputParser::new(true);
        let mut deltas = Vec::new();
        for piece in out.split('|') {
            for ch in piece.chars() {
                deltas.extend(p.push(&ch.to_string()));
            }
        }
        let (rest, calls) = p.finish(Some(&tools));
        deltas.extend(rest);
        assert_eq!(p.reasoning, "Let me think.");
        assert_eq!(p.content, "I'll edit it.\n\n");
        assert!(deltas.iter().all(|d| !matches!(d, Delta::Content(s) if s.contains('<'))));
        assert_eq!(calls, vec![ToolCall { name: "edit".into(), arguments: json!({"path": "42", "line": 7, "code": "fn a() {\n}"}) }]);
    }

    #[test]
    fn parser_without_thinking_and_without_tools() {
        let mut p = OutputParser::new(false);
        let mut d = p.push("\n\nx <");
        assert_eq!(d, vec![Delta::Content("x ".into())], "a lone '<' waits: it may start <tool_call>");
        d.extend(p.push(" y"));
        let (rest, calls) = p.finish(None);
        d.extend(rest);
        assert_eq!(p.content, "x < y");
        assert!(calls.is_empty());
        assert_eq!(d, vec![Delta::Content("x ".into()), Delta::Content("< y".into())]);
    }

    #[test]
    fn cut_thinking_goes_on_as_an_answer() {
        let mut p = OutputParser::new(true);
        // Cut in the middle of what could be the marker.
        p.push("hmm </thi");
        assert!(p.is_thinking());
        p.push(THINK_CUT);
        assert!(!p.is_thinking());
        p.push("The answer.");
        p.finish(None);
        assert_eq!(p.content, "The answer.");
        assert!(p.reasoning.starts_with("hmm </thi") && !p.reasoning.contains(THINK_END));
    }

    #[test]
    fn broken_tool_call_comes_back_as_content() {
        let mut p = OutputParser::new(false);
        p.push("ok <tool_call> nothing");
        let (rest, calls) = p.finish(None);
        assert!(calls.is_empty());
        assert_eq!(rest, vec![Delta::Content("<tool_call> nothing".into())]);
    }

    #[test]
    fn rejects_images() {
        let m = msgs(json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]));
        let e = render(&m, None, false, &HashMap::new()).unwrap_err().to_string();
        assert!(e.contains("images"), "{e}");
    }

    #[test]
    fn pictures_are_part_of_the_text() {
        let chat = |url: &str| msgs(json!([{"role": "user", "content": [{"type": "text", "text": "Look: "}, {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": " ok?"}]}]));
        let p = render_qwen4(&chat("data:a"), None, Effort::Off, &HashMap::new()).unwrap();
        let (mark, url) = p.pictures.iter().next().unwrap();
        assert_eq!(url, "data:a");
        assert!(p.text.contains(&format!("<|im_start|>user\nLook: <|vision_start|>{mark}<|vision_end|> ok?<|im_end|>")), "{}", p.text);
        assert_eq!(p.text, render_qwen4(&chat("data:a"), None, Effort::Off, &HashMap::new()).unwrap().text);
        assert_ne!(p.text, render_qwen4(&chat("data:b"), None, Effort::Off, &HashMap::new()).unwrap().text);
        let other = msgs(json!([{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]));
        assert!(render_qwen4(&other, None, Effort::Off, &HashMap::new()).is_err());
    }

    /// The expected texts come from the template in the GGUF, run by Jinja
    /// (`tools/render_qwen4_template.py`).
    #[test]
    fn qwen4_matches_its_template() {
        let cases: Value = serde_json::from_str(include_str!("../tests/data/qwen4_chats.json")).unwrap();
        for c in cases.as_array().unwrap() {
            let tools = c["tools"].as_array().map(Vec::as_slice);
            let p = render_qwen4(c["messages"].as_array().unwrap(), tools, Effort::from_name(c["effort"].as_str().unwrap()), &HashMap::new()).unwrap();
            assert_eq!(p.text, c["text"].as_str().unwrap(), "{}", c["name"]);
            assert_eq!(p.setup_end.is_some(), tools.is_some());
        }
    }
}
