//! Inkling's chat format, after the template in its GGUF.
//!
//! A chat is a row of messages. Each has a role token, maybe a name, a token for its kind of content, the content and
//! `<|end_message|>`. An answer is several of them: thinking, text and tool calls, then `<|content_model_end_sampling|>`.
//!
//! ```text
//! <|message_model|><|content_thinking|>...<|end_message|>
//! <|message_model|><|content_text|>...<|end_message|>
//! <|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"a"}}<|end_message|>
//! <|content_model_end_sampling|>
//! ```

use std::collections::HashMap;

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Map, Value};

use crate::chat::{content_text, message_tool_calls, partial_marker, picture_mark, signature, sorted, tool_results_in_order, Delta, Effort, Prompt, ToolCall};

const MODEL: &str = "<|message_model|>";
const THINKING: &str = "<|content_thinking|>";
const TEXT: &str = "<|content_text|>";
const PICTURE: &str = "<|content_image|>";
/// The token that a picture's tokens have.
pub const PICTURE_TOKEN: &str = "<|unused_200054|>";
const CALL: &str = "<|content_invoke_tool_json|>";
const END: &str = "<|end_message|>";
/// The token that ends an answer.
pub const STOP: &str = "<|content_model_end_sampling|>";
/// Ends thinking that ran too long, and starts the answer.
pub const THINK_CUT: &str = "<|end_message|><|message_model|><|content_text|>";

/// The number for "Thinking effort level".
fn level(e: Effort) -> &'static str {
    match e {
        Effort::Off => "0",
        Effort::Minimal => "0.1",
        Effort::Low => "0.2",
        Effort::Medium => "0.7",
        Effort::High => "0.9",
        Effort::XHigh => "0.99",
    }
}

/// Says how much to think. It comes before the first message that isn't a system message.
fn effort_message(e: Effort) -> String {
    format!("<|message_system|>{TEXT}Thinking effort level: {}{END}", level(e))
}

/// One user message, up to where its answer starts. `first`: how much to think, if it starts the chat.
pub fn user_turn(message: &str, first: Option<Effort>) -> String {
    format!("{}<|message_user|>{TEXT}{message}{END}{MODEL}", first.map(effort_message).unwrap_or_default())
}

/// What still has to follow an answer that ended after `generated`, by itself or at its length limit.
pub fn close(generated: &str) -> &'static str {
    let whole = |s: &str| s.is_empty() || s.ends_with(END);
    if whole(generated) { STOP } else { "<|end_message|><|content_model_end_sampling|>" }
}

/// Builds the prompt for `messages` (+ `tools`), up to where the next answer starts. `exact` maps [`signature`]s of
/// earlier answers to the exact text they were fed as.
pub fn render(messages: &[Value], tools: Option<&[Value]>, effort: Effort, exact: &HashMap<String, String>) -> Result<Prompt> {
    ensure!(!messages.is_empty(), "messages is empty");
    let mut out = String::new();
    let mut setup_end = None;
    let mut pictures = HashMap::new();
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        let specs: Vec<Value> = tools
            .iter()
            .map(|t| {
                let f = t.get("function").unwrap_or(t);
                let or = |v: Option<&Value>, other: Value| v.filter(|v| !v.is_null()).cloned().unwrap_or(other);
                json!({ "description": or(f.get("description"), json!("")), "name": f.get("name"), "parameters": or(f.get("parameters"), json!({})), "type": or(t.get("type"), json!("function")) })
            })
            .collect();
        out.push_str(&format!("<|message_system|>tool_declare<|content_xml|>{}{END}", sorted(&Value::Array(specs))));
        setup_end = Some(out.len());
    }
    let mut effort = Some(effort_message(effort));
    let names: HashMap<&str, &str> = messages
        .iter()
        .filter_map(|m| m.get("tool_calls")?.as_array())
        .flatten()
        .filter_map(|c| Some((c.get("id")?.as_str()?, c.pointer("/function/name")?.as_str()?)))
        .collect();
    for (i, msg) in tool_results_in_order(messages).into_iter().enumerate() {
        let r = msg.get("role").and_then(Value::as_str).with_context(|| format!("message {i} has no role"))?;
        let what = format!("message {i} ({r})");
        // Each part of a content is a message of its own: its kind, and its text or a picture's mark.
        let parts = match msg.get("content") {
            Some(Value::Array(parts)) => parts
                .iter()
                .map(|p| {
                    if p.get("type").and_then(Value::as_str) != Some("image_url") {
                        return Ok((TEXT, content_text(Some(&json!([p])), &what)?));
                    }
                    ensure!(r == "user" || r == "tool", "{what}: only user and tool messages can have pictures");
                    Ok((PICTURE, picture_mark(p, &what, &mut pictures)?))
                })
                .collect::<Result<Vec<_>>>()?,
            None | Some(Value::Null) => vec![],
            other => vec![(TEXT, content_text(other, &what)?)],
        };
        let texts = |head: &str| parts.iter().map(|(kind, p)| format!("{head}{kind}{p}{END}")).collect::<String>();
        let all = || parts.iter().map(|p| p.1.as_str()).collect::<String>();
        let system = r == "system" || r == "developer";
        if !system {
            out.push_str(&effort.take().unwrap_or_default());
        }
        let field = |k: &str| msg.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
        match r {
            "system" | "developer" => out.push_str(&texts("<|message_system|>")),
            "user" => out.push_str(&texts("<|message_user|>")),
            "tool" => {
                let name = field("name").or_else(|| names.get(field("tool_call_id")?).copied()).unwrap_or("");
                out.push_str(&texts(&format!("<|message_tool|>{name}")));
            }
            "assistant" => {
                let calls = message_tool_calls(msg, &what)?;
                if let Some(text) = exact.get(&signature(&all(), &calls)) {
                    out.push_str(text);
                    continue;
                }
                let reasoning = field("reasoning_content").or(field("reasoning"));
                if let Some(t) = reasoning {
                    out.push_str(&format!("{MODEL}{THINKING}{t}{END}"));
                }
                if !all().is_empty() || (calls.is_empty() && reasoning.is_none()) {
                    out.push_str(&texts(MODEL));
                }
                for c in &calls {
                    let args = c.arguments.as_object().with_context(|| format!("{what}: the arguments of {} must be a JSON object", c.name))?;
                    // Only the outer names are sorted.
                    let mut keys: Vec<&String> = args.keys().collect();
                    keys.sort();
                    let args: Map<String, Value> = keys.into_iter().map(|k| (k.clone(), args[k].clone())).collect();
                    out.push_str(&format!("{MODEL}{}{CALL}{{\"name\":{},\"args\":{}}}{END}", c.name, json!(c.name), Value::Object(args)));
                }
                out.push_str(STOP);
            }
            other => bail!("{what}: unknown role {other:?} (expected system, developer, user, assistant or tool)"),
        }
    }
    out.push_str(&effort.take().unwrap_or_default());
    let answer_start = out.len();
    // The model writes the kind of content itself.
    out.push_str(MODEL);
    Ok(Prompt { text: out, answer_start, setup_end, pictures })
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Part {
    /// Before a message's content: its role and name.
    Head,
    Thinking,
    Text,
    Call,
}

/// Splits an answer into thinking, text and tool calls, while it streams.
pub struct Parser {
    part: Part,
    /// Text that isn't passed on yet: a head, a tool call, or what may be the start of a marker.
    hold: String,
    /// Whether the text so far needs an empty line before more of it.
    gap: bool,
    pub reasoning: String,
    pub content: String,
    calls: Vec<ToolCall>,
}

impl Default for Parser {
    fn default() -> Self {
        Self { part: Part::Head, hold: String::new(), gap: false, reasoning: String::new(), content: String::new(), calls: vec![] }
    }
}

impl Parser {
    pub fn is_thinking(&self) -> bool {
        self.part == Part::Thinking
    }

    fn emit(&mut self, text: String, out: &mut Vec<Delta>) {
        if text.is_empty() {
            return;
        }
        let thinking = self.part == Part::Thinking;
        let all = if thinking { &mut self.reasoning } else { &mut self.content };
        let text = if std::mem::take(&mut self.gap) && !all.is_empty() { format!("\n\n{text}") } else { text };
        all.push_str(&text);
        out.push(if thinking { Delta::Reasoning(text) } else { Delta::Content(text) });
    }

    pub fn push(&mut self, text: &str) -> Vec<Delta> {
        let mut out = vec![];
        self.hold.push_str(text);
        loop {
            if self.part == Part::Head {
                let kinds = [(THINKING, Part::Thinking), (TEXT, Part::Text), (CALL, Part::Call)];
                let Some((at, len, part)) = kinds.iter().filter_map(|(m, p)| Some((self.hold.find(m)?, m.len(), *p))).min_by_key(|k| k.0) else { break };
                self.hold.drain(..at + len);
                (self.part, self.gap) = (part, true);
                continue;
            }
            let end = self.hold.find(END);
            if self.part == Part::Call {
                let Some(end) = end else { break };
                let call: String = self.hold.drain(..end + END.len()).collect();
                self.call(&call[..end], &mut out);
            } else {
                let ready = end.unwrap_or(self.hold.len() - partial_marker(&self.hold, END));
                let text = self.hold.drain(..ready).collect();
                self.emit(text, &mut out);
                if end.is_none() {
                    break;
                }
                self.hold.drain(..END.len());
            }
            self.part = Part::Head;
        }
        out
    }

    /// Takes a tool call. One that can't be read is passed on as text.
    fn call(&mut self, text: &str, out: &mut Vec<Delta>) {
        let read = serde_json::from_str::<Value>(text).ok().and_then(|v| {
            let name = v.get("name")?.as_str().filter(|n| !n.is_empty())?.to_string();
            let arguments = v.get("args").cloned().unwrap_or_else(|| json!({}));
            arguments.is_object().then_some(ToolCall { name, arguments })
        });
        match read {
            Some(c) => self.calls.push(c),
            None => self.emit(text.to_string(), out),
        }
    }

    /// Ends the output: returns the last pieces and the tool calls.
    pub fn finish(&mut self) -> (Vec<Delta>, Vec<ToolCall>) {
        let mut out = vec![];
        let rest = std::mem::take(&mut self.hold);
        match self.part {
            Part::Head => {}
            Part::Call => self.call(&rest, &mut out),
            _ => self.emit(rest, &mut out),
        }
        (out, std::mem::take(&mut self.calls))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_an_answer_in_any_pieces() {
        let text = "<|content_thinking|>I need < the file.<|end_message|><|message_model|><|content_text|>Reading it.<|end_message|><|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a <|b\",\"n\":3}}<|end_message|><|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{}}<|end_message|>";
        for size in [1, 3, 7, text.len()] {
            let mut p = Parser::default();
            let mut out = vec![];
            for piece in text.as_bytes().chunks(size) {
                out.extend(p.push(std::str::from_utf8(piece).unwrap()));
            }
            let (rest, calls) = p.finish();
            assert!(rest.is_empty() && !p.is_thinking());
            let join = |thinking: bool| out.iter().filter_map(|d| match d { Delta::Reasoning(s) if thinking => Some(s.as_str()), Delta::Content(s) if !thinking => Some(s.as_str()), _ => None }).collect::<String>();
            assert_eq!((join(true).as_str(), join(false).as_str()), ("I need < the file.", "Reading it."));
            assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("I need < the file.", "Reading it."));
            assert_eq!(calls, [ToolCall { name: "read".into(), arguments: json!({"path": "a <|b", "n": 3}) }, ToolCall { name: "read".into(), arguments: json!({}) }]);
        }
    }

    #[test]
    fn an_answer_can_stop_anywhere() {
        let run = |s: &str| {
            let mut p = Parser::default();
            p.push(s);
            let calls = p.finish().1;
            (p.reasoning, p.content, calls.len())
        };
        assert_eq!(run("<|content_thinking|>half a th"), ("half a th".into(), "".into(), 0));
        assert_eq!(run("<|content_text|>one<|end_message|><|message_model|><|content_text|>two<|end_me"), ("".into(), "one\n\ntwo<|end_me".into(), 0));
        // A tool call cut short comes back as text.
        assert_eq!(run("read<|content_invoke_tool_json|>{\"name\":\"re"), ("".into(), "{\"name\":\"re".into(), 0));
        assert_eq!(run("<|message_mod"), ("".into(), "".into(), 0));
        let mut p = Parser::default();
        p.push("<|content_thinking|>so long");
        assert!(p.is_thinking());
        p.push(THINK_CUT);
        p.push("The answer.");
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("so long", "The answer."));
        assert_eq!(close("a<|end_message|>"), STOP);
        assert_eq!(close("a"), format!("{END}{STOP}"));
    }

    #[test]
    fn turns_of_a_chat_are_the_same_text_as_the_whole_chat() {
        let user = |s: &str| json!({"role": "user", "content": s});
        let text = |m: &[Value]| render(m, None, Effort::Off, &HashMap::new()).unwrap().text;
        let first = user_turn("Hi", Some(Effort::Off));
        assert_eq!(first, text(&[user("Hi")]));
        let answer = format!("{TEXT}Hello!{END}");
        let whole = text(&[user("Hi"), json!({"role": "assistant", "content": "Hello!"}), user("Bye")]);
        assert_eq!(format!("{first}{answer}{}{}", close(&answer), user_turn("Bye", None)), whole);
    }

    #[test]
    fn known_answers_keep_their_exact_text() {
        let exact = HashMap::from([(signature("Hello!", &[]), "<|message_model|><|content_text|>Hello! <|end_message|><|content_model_end_sampling|>".to_string())]);
        let m = [json!({"role": "user", "content": "Hi"}), json!({"role": "assistant", "content": "Hello!"}), json!({"role": "user", "content": "x"})];
        assert!(render(&m, None, Effort::High, &exact).unwrap().text.contains("Hello! <|end_message|>"));
        assert!(render(&[], None, Effort::High, &exact).is_err());
    }

    /// Against texts that Python's Jinja made from the template in the GGUF (`tools/render_inkling2_template.py`).
    #[test]
    fn matches_the_template() {
        let cases: Value = serde_json::from_str(include_str!("../tests/data/inkling2_chats.json")).unwrap();
        for (i, c) in cases.as_array().unwrap().iter().enumerate() {
            let tools = c["tools"].as_array().map(Vec::as_slice);
            let p = render(c["messages"].as_array().unwrap(), tools, Effort::from_name(c["effort"].as_str().unwrap()), &HashMap::new()).unwrap();
            // The template has one token where the server puts a picture's.
            let text = p.pictures.keys().fold(p.text.clone(), |t, mark| t.replace(mark.as_str(), PICTURE_TOKEN));
            assert_eq!(text, format!("{}<|message_model|>", c["text"].as_str().unwrap()), "case {i}");
            assert_eq!(p.pictures.is_empty(), !c["name"].as_str().unwrap().starts_with("pictures"));
            assert_eq!(&p.text[p.answer_start..], MODEL);
            assert_eq!(p.setup_end.is_some(), tools.is_some());
        }
    }
}
