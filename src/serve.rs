//! `omni serve`: an OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`).
//!
//! One worker thread owns the model, and requests wait in a queue. With several models
//! (NAME=PATH), one is in memory at a time. When a request continues a conversation that the
//! worker keeps, only the new part is read. Most layers keep a running state rather than a
//! cache, so a conversation can only go back to a save point.
//!
//! The HTTP/1.1 server is written by hand: one thread per connection, `Connection: close`.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::rc::Rc;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use omni::inkling_chat;
use omni::chat::{self, Effort, Delta, OutputParser, ToolCall};
use omni::config::ModelConfig;
use omni::gguf::{GgufFile, Header};
use omni::image::{from_data_url, projector, Patches, Picture};
use omni::model::{Model, Parked};
use omni::session::Session;
use omni::settings::{INKLING_TEMPERATURE, MOST_PICTURE_TOKENS, MOST_TEMPERATURE, MOST_THINKING, QUIET_SECS, READ_STEP, SAVE_AFTER_SECS, SAVE_POINTS, SAVE_POINTS_APART};
use omni::tokenizer::Tokenizer;

use crate::{open_static, ram_report, save_hot, setup_gpu, stop_tokens, ExpArgs, GpuArgs, HotList};

/// Prompt tokens read per step by the older models. Between steps the client hears of the progress.
const FEED_STEP: usize = 512;
/// Largest request body accepted.
const MAX_BODY: usize = 64 << 20;
/// Answers remembered for re-use (see `chat::signature`).
const MAX_EXACT: usize = 4096;

/// Tokens to think for in an answer of up to `max_new`, so that room is left to answer.
fn thinking_room(max_new: usize) -> usize {
    MOST_THINKING.min(max_new / 2)
}

pub struct ServeOptions {
    /// `PATH` or `NAME=PATH`, as given on the command line.
    pub models: Vec<String>,
    pub host: String,
    pub port: u16,
    pub name: Option<String>,
    pub max_tokens: usize,
    pub think: bool,
    pub api_key: Option<String>,
    pub keep: Keep,
    /// The files that let models read pictures, one for each kind of model.
    pub images: Vec<PathBuf>,
    pub exp: ExpArgs,
    pub gpu: GpuArgs,
}

/// What a connection asks the worker for.
struct Job {
    /// Index into the model list, or `ANY_MODEL`.
    model: usize,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    effort: Effort,
    max_tokens: usize,
    /// `None` when the request doesn't say.
    temperature: Option<f32>,
    events: Sender<Event>,
}

/// A request that names no model runs on whichever model is loaded.
const ANY_MODEL: usize = usize::MAX;

/// What the worker sends back for a job, in this order. `Loading` comes first when the model has to be swapped, and
/// `Error` can come at any point.
enum Event {
    Loading,
    Start,
    Progress { done: usize, total: usize },
    Delta(Delta),
    /// Still writing, but nothing to pass on yet: a tool call is sent as a whole.
    Writing,
    Done(Finished),
    Error { status: u16, kind: &'static str, message: String },
}

struct Finished {
    finish_reason: &'static str,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    prompt_tokens: usize,
    cached: usize,
    completion_tokens: usize,
}

/// Client-side problem with a request (HTTP 400).
#[derive(Debug)]
struct BadRequest(String);
impl std::fmt::Display for BadRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for BadRequest {}

/// Parses the model arguments into (name, path) pairs and checks the files exist.
fn model_list(specs: &[String], name: Option<&str>) -> Result<Vec<(String, PathBuf)>> {
    if name.is_some() && specs.len() > 1 {
        bail!("--name only applies to a single model; name several models as NAME=PATH");
    }
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    for spec in specs {
        let (n, path) = match spec.split_once('=') {
            Some((n, p)) if !n.is_empty() && !n.contains('/') => (n.to_string(), PathBuf::from(p)),
            _ => {
                let path = PathBuf::from(spec);
                let n = match name {
                    Some(n) => n.to_string(),
                    None => path.file_stem().and_then(|s| s.to_str()).unwrap_or("omni").to_string(),
                };
                (n, path)
            }
        };
        std::fs::metadata(&path).with_context(|| format!("model {n:?}: can't read {}", path.display()))?;
        if out.iter().any(|(o, _)| *o == n) {
            bail!("two models are named {n:?}; name them as NAME=PATH");
        }
        out.push((n, path));
    }
    Ok(out)
}

/// The picture file for each model.
fn picture_files(models: &[(String, PathBuf)], files: &[PathBuf]) -> Result<Vec<Option<PathBuf>>> {
    let kinds = files.iter().map(|f| Ok(projector(&Header::read_path(f)?).map(String::from))).collect::<Result<Vec<_>>>()?;
    let wants = models.iter().map(|(_, p)| Ok(Format::of(&ModelConfig::from_header(&Header::read_path(p)?)?).projector())).collect::<Result<Vec<_>>>()?;
    for (f, k) in files.iter().zip(&kinds) {
        anyhow::ensure!(k.as_deref().is_some_and(|k| wants.contains(&Some(k))), "--images: {} is for none of the models", f.display());
    }
    Ok(wants.iter().map(|w| w.and_then(|w| kinds.iter().position(|k| k.as_deref() == Some(w))).map(|i| files[i].clone())).collect())
}

pub fn serve(o: ServeOptions) -> Result<()> {
    let models = model_list(&o.models, o.name.as_deref())?;
    let names: Vec<String> = models.iter().map(|(n, _)| n.clone()).collect();
    // Claim the port first, so a busy port fails before the model loads.
    let addr = format!("{}:{}", o.host, o.port);
    let listener = TcpListener::bind(&addr).with_context(|| format!("listening on {addr} (is another program using port {}? try --port)", o.port))?;
    let images = picture_files(&models, &o.images)?;
    let can_see = images.iter().map(Option::is_some).collect();
    let (jobs_tx, jobs_rx) = channel::<Job>();
    let (ready_tx, ready_rx) = channel::<Result<()>>();
    let (exp, gpu, ctx, keep) = (o.exp, o.gpu, o.gpu.ctx, o.keep);
    std::thread::Builder::new()
        .name("omni-worker".into())
        .spawn(move || {
            if let Err(e) = worker(&models, exp, gpu, keep, &images, jobs_rx, &ready_tx) {
                // While loading, the main thread reports the error. Later, requests get a 503.
                eprintln!("[serve: the model worker stopped: {e:#}]");
                let _ = ready_tx.send(Err(e));
            }
        })
        .context("starting the model worker thread")?;
    ready_rx.recv().context("the model worker stopped while loading")??;
    eprintln!(
        "[serve: http://{addr}/v1 ready; models {names:?} ({:?} loaded), context {ctx} tokens, answers up to {} tokens, thinking {} by default{}]",
        names[0],
        o.max_tokens,
        if o.think { "on" } else { "off" },
        if o.api_key.is_some() { ", API key required" } else { "" }
    );
    let shared = std::sync::Arc::new(Shared { names, ctx, max_tokens: o.max_tokens, think: o.think, api_key: o.api_key, images: can_see, jobs: std::sync::Mutex::new(jobs_tx) });
    for conn in listener.incoming() {
        let stream = match conn {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[serve: accepting a connection failed: {e}]");
                continue;
            }
        };
        let shared = shared.clone();
        let spawned = std::thread::Builder::new().name("omni-http".into()).spawn(move || {
            let peer = stream.peer_addr().map(|a| a.to_string()).unwrap_or_else(|_| "?".into());
            if let Err(e) = handle(stream, &shared) {
                eprintln!("[serve: connection from {peer}: {e:#}]");
            }
        });
        if let Err(e) = spawned {
            eprintln!("[serve: couldn't start a connection thread: {e}]");
        }
    }
    Ok(())
}

struct Shared {
    names: Vec<String>,
    ctx: usize,
    max_tokens: usize,
    think: bool,
    api_key: Option<String>,
    /// Which models read pictures.
    images: Vec<bool>,
    jobs: std::sync::Mutex<Sender<Job>>,
}


/// How many conversations the worker keeps, and how much RAM their parked states may use.
#[derive(Clone, Copy)]
pub struct Keep {
    pub chats: usize,
    pub park_bytes: usize,
}

/// One conversation the worker keeps.
struct Slot<'m, 'a> {
    sess: Session<'m, 'a>,
    /// The prompt text the session has read, including its answers.
    text: String,
    /// False after a failed or abandoned turn: the slot isn't reused.
    clean: bool,
    /// Its device state while another conversation is on the device.
    parked: Option<Parked>,
    used: Instant,
    /// Its file in the chat directory, once saved.
    file: Option<String>,
    /// The file matches the slot.
    saved: bool,
    /// Places in `text` it can go back to, in order. Not saved to disk.
    marks: Vec<Rc<Mark<'m, 'a>>>,
}

/// A save point: a prompt that is the same up to here goes on from it.
struct Mark<'m, 'a> {
    /// Bytes of the chat's text read so far.
    len: usize,
    sess: Session<'m, 'a>,
    state: Parked,
}

/// A tool block that was read already (see `chat::Prompt::setup_end`). New chats with the same tools start from a
/// copy of it.
struct Setup<'m, 'a> {
    text: String,
    sess: Session<'m, 'a>,
    parked: Option<Parked>,
    saved: bool,
}

/// The conversations the worker keeps. The `active` one is on the device, the others are in RAM.
struct Slots<'m, 'a> {
    list: Vec<Slot<'m, 'a>>,
    active: Option<usize>,
    setup: Option<Setup<'m, 'a>>,
    keep: Keep,
    accel: Option<&'a dyn omni::model::Accel>,
    /// Where chats are saved (`<model>.chats/`), and the model file's size,
    /// which a saved chat must match.
    dir: PathBuf,
    fingerprint: u64,
    dirty: bool,
}

impl<'m, 'a> Slots<'m, 'a> {
    /// The kept conversation that `text` continues (the longest one).
    fn find(&self, text: &str) -> Option<usize> {
        self.list
            .iter()
            .enumerate()
            .filter(|(i, s)| {
                // A slot's state is on the device, parked, or in the session itself (CPU only).
                let reachable = self.accel.is_none() || self.active == Some(*i) || s.parked.is_some();
                s.clean && reachable && !s.text.is_empty() && text.starts_with(&s.text)
            })
            .max_by_key(|(_, s)| s.text.len())
            .map(|(i, _)| i)
    }

    /// The save point furthest into `text`, and the chat it belongs to.
    fn find_mark(&self, text: &str) -> Option<(usize, Rc<Mark<'m, 'a>>)> {
        let mut best: Option<(usize, Rc<Mark<'m, 'a>>)> = None;
        for (i, s) in self.list.iter().enumerate() {
            if !s.clean || (self.active != Some(i) && s.parked.is_none()) {
                continue;
            }
            let same = s.text.bytes().zip(text.bytes()).take_while(|(a, b)| a == b).count();
            if let Some(m) = s.marks.iter().rev().find(|m| m.len <= same) {
                if best.as_ref().is_none_or(|(_, b)| m.len > b.len) {
                    best = Some((i, m.clone()));
                }
            }
        }
        best
    }

    /// Adds a save point to the active chat, which has read `len` bytes of its text. Returns the chat's place in the list: it
    /// moves when an older chat is dropped for the RAM.
    fn mark(&mut self, len: usize) -> Result<usize> {
        let i = self.active.context("no active chat to save a point of")?;
        let (Some(acc), sess) = (self.accel, &self.list[i].sess) else { return Ok(i) };
        if sess.pos() < self.list[i].marks.last().map_or(0, |m| m.sess.pos()) + SAVE_POINTS_APART {
            return Ok(i);
        }
        let Some(state) = acc.mark(sess.st.id).context("making a save point")? else { return Ok(i) };
        let mark = Rc::new(Mark { len, sess: sess.fork(), state });
        let marks = &mut self.list[i].marks;
        marks.push(mark);
        if marks.len() > SAVE_POINTS {
            drop_mark(marks);
        }
        self.trim();
        self.active.context("the chat being read was dropped")
    }

    /// Takes the active chat `i` back to its last save point, after its answer was abandoned.
    fn go_back(&mut self, i: usize) -> Result<()> {
        let slot = &mut self.list[i];
        let (Some(acc), Some(mark)) = (self.accel, slot.marks.last()) else { return Ok(()) };
        let now = acc.park(slot.sess.st.id).context("copying the abandoned chat")?.context("the device holds no chat")?;
        let sess = mark.sess.fork();
        acc.unpark_at(sess.st.id, &now, &mark.state).context("going back to a save point")?;
        slot.text.truncate(mark.len);
        slot.sess = sess;
        slot.clean = true;
        slot.saved = false;
        slot.used = Instant::now();
        self.dirty = true;
        eprintln!("[chat: went back to {} tokens, before the abandoned answer]", self.list[i].sess.pos());
        Ok(())
    }

    /// Copies the active conversation's state to RAM, so that another one can use the device. An unclean slot is
    /// dropped.
    fn park_active(&mut self) -> Result<()> {
        self.copy_active()?;
        self.trim();
        Ok(())
    }

    /// `park_active`, however much RAM that takes.
    fn copy_active(&mut self) -> Result<()> {
        let Some(a) = self.active.take() else { return Ok(()) };
        if !self.list[a].clean {
            self.list.remove(a);
            return Ok(());
        }
        if let Some(acc) = self.accel {
            let t = Instant::now();
            let slot = &mut self.list[a];
            slot.parked = acc.park(slot.sess.st.id).context("parking the current chat")?;
            if let Some(p) = &slot.parked {
                eprintln!("[chat: parked a {}-token chat ({:.0} MB) in {:.2} s]", slot.sess.pos(), p.bytes as f64 / 1e6, t.elapsed().as_secs_f64());
            }
        }
        Ok(())
    }

    /// Frees RAM while over the budget: other chats' save points first, then most of the active chat's, then the
    /// least recently used chats.
    fn trim(&mut self) {
        loop {
            // Chats that branched off each other share save points.
            let marks: HashMap<*const Mark<'m, 'a>, usize> = self.list.iter().flat_map(|s| &s.marks).map(|m| (Rc::as_ptr(m), m.state.bytes)).collect();
            let chats: usize = self.list.iter().filter_map(|s| s.parked.as_ref()).map(|p| p.bytes).sum();
            if chats + marks.values().sum::<usize>() <= self.keep.park_bytes {
                return;
            }
            let idle = self.list.iter().enumerate().filter(|(i, s)| self.active != Some(*i) && !s.marks.is_empty()).min_by_key(|(_, s)| s.used).map(|(i, _)| i);
            if let Some(i) = idle.or(self.active.filter(|&a| self.list[a].marks.len() > 2)) {
                drop_mark(&mut self.list[i].marks);
                continue;
            }
            let lru = self.list.iter().enumerate().filter(|(i, s)| self.active != Some(*i) && s.parked.is_some()).min_by_key(|(_, s)| s.used).map(|(i, _)| i);
            let Some(i) = lru else {
                // Only the active chat is left.
                match self.active {
                    Some(a) if !self.list[a].marks.is_empty() => drop_mark(&mut self.list[a].marks),
                    _ => return,
                }
                continue;
            };
            eprintln!("[chat: dropped a {}-token chat to stay under --park-gb]", self.list[i].sess.pos());
            self.remove(i);
        }
    }

    fn remove(&mut self, i: usize) {
        self.list.remove(i);
        self.dirty = true;
        self.active = match self.active {
            Some(a) if a == i => None,
            Some(a) if a > i => Some(a - 1),
            other => other,
        };
    }

    /// Puts slot `i`'s state on the device.
    fn activate(&mut self, i: usize) -> Result<()> {
        if self.active == Some(i) {
            return Ok(());
        }
        let id = self.list[i].sess.st.id;
        self.park_active()?;
        // park_active may have removed a slot before `i`.
        let i = self.list.iter().position(|s| s.sess.st.id == id).context("the chat to continue was dropped while parking")?;
        if let (Some(acc), Some(p)) = (self.accel, self.list[i].parked.take()) {
            let t = Instant::now();
            acc.unpark(id, &p).context("restoring the chat's state")?;
            eprintln!("[chat: restored a {}-token chat in {:.2} s]", self.list[i].sess.pos(), t.elapsed().as_secs_f64());
        }
        self.active = Some(i);
        Ok(())
    }

    /// Adds a copy of chat `i` as it was at `mark`, and puts it on the device.
    fn branch(&mut self, i: usize, mark: &Mark<'m, 'a>) -> Result<usize> {
        let id = self.list[i].sess.st.id;
        // The chat must outlive the copy, so RAM is only freed after it.
        self.copy_active()?;
        let from = self.list.iter().find(|s| s.sess.st.id == id).context("the chat to go back in was dropped")?;
        let (acc, parked) = (self.accel.context("save points need a device")?, from.parked.as_ref().context("the chat to go back in isn't in RAM")?);
        let sess = mark.sess.fork();
        acc.unpark_at(sess.st.id, parked, &mark.state).context("going back to a save point")?;
        let marks = from.marks.iter().filter(|m| m.len <= mark.len).cloned().collect();
        let text = from.text[..mark.len].to_string();
        self.list.push(Slot { sess, text, clean: true, parked: None, used: Instant::now(), file: None, saved: false, marks });
        self.dirty = true;
        self.active = Some(self.list.len() - 1);
        if self.list.len() > self.keep.chats.max(1) {
            if let Some(i) = self.list.iter().enumerate().filter(|(i, _)| self.active != Some(*i)).min_by_key(|(_, s)| s.used).map(|(i, _)| i) {
                eprintln!("[chat: dropped the least recently used chat ({} tokens) to make room (--chats {})]", self.list[i].sess.pos(), self.keep.chats);
                self.remove(i);
            }
        }
        self.trim();
        self.active.context("no active chat after going back")
    }

    /// Adds a new conversation and puts it on the device, from the saved setup when `from_setup`.
    fn add(&mut self, fresh: Session<'m, 'a>, from_setup: bool) -> Result<usize> {
        self.park_active()?;
        if self.list.len() >= self.keep.chats.max(1) {
            if let Some(i) = self.list.iter().enumerate().min_by_key(|(_, s)| s.used).map(|(i, _)| i) {
                eprintln!("[chat: dropped the least recently used chat ({} tokens) to make room (--chats {})]", self.list[i].sess.pos(), self.keep.chats);
                self.remove(i);
            }
        }
        let (sess, text) = match (&self.setup, from_setup) {
            (Some(s), true) => {
                let sess = s.sess.fork();
                if let (Some(acc), Some(p)) = (self.accel, &s.parked) {
                    acc.unpark(sess.st.id, p).context("starting a chat from the saved setup")?;
                }
                (sess, s.text.clone())
            }
            _ => (fresh, String::new()),
        };
        self.list.push(Slot { sess, text, clean: true, parked: None, used: Instant::now(), file: None, saved: false, marks: Vec::new() });
        self.dirty = true;
        self.active = Some(self.list.len() - 1);
        Ok(self.list.len() - 1)
    }

    /// After a failure the device state may not match any slot, so all are forgotten. The saved setup is a copy
    /// in RAM and stays good.
    fn reset(&mut self) {
        self.list.clear();
        self.active = None;
        self.dirty = true;
    }

    /// Writes changed chats, the saved setup and the answer texts to the chat directory, and deletes the files of
    /// dropped chats. Files are written under a temporary name first, so a crash leaves the old one.
    fn save(&mut self, exact: &HashMap<String, String>) -> Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let t = Instant::now();
        std::fs::create_dir_all(&self.dir).with_context(|| format!("creating {}", self.dir.display()))?;
        let (mut n, mut bytes) = (0usize, 0u64);
        for i in 0..self.list.len() {
            let slot = &self.list[i];
            if slot.saved || !slot.clean || slot.text.is_empty() {
                continue;
            }
            // The active chat's state is on the device: copy it out for the file.
            let copy = match (self.accel, self.active == Some(i)) {
                (Some(acc), true) => acc.park(slot.sess.st.id).context("copying the current chat's state to save it")?,
                _ => None,
            };
            let parked = copy.as_ref().or(slot.parked.as_ref());
            if self.accel.is_some() && parked.is_none() {
                continue;
            }
            let name = slot.file.clone().unwrap_or_else(|| format!("chat-{}.bin", unique()));
            bytes += write_chat(&self.dir.join(&name), self.fingerprint, KIND_CHAT, &slot.text, &slot.sess, parked, self.accel)?;
            let slot = &mut self.list[i];
            slot.file = Some(name);
            slot.saved = true;
            n += 1;
        }
        if let Some(s) = self.setup.as_mut().filter(|s| !s.saved) {
            bytes += write_chat(&self.dir.join(SETUP_FILE), self.fingerprint, KIND_SETUP, &s.text, &s.sess, s.parked.as_ref(), self.accel)?;
            s.saved = true;
        }
        let answers = serde_json::to_vec(exact).context("encoding the answer texts")?;
        write_atomic(&self.dir.join(EXACT_FILE), &answers)?;
        // Files of chats that were dropped.
        let keep: std::collections::HashSet<&str> = self.list.iter().filter_map(|s| s.file.as_deref()).collect();
        for e in std::fs::read_dir(&self.dir).with_context(|| format!("listing {}", self.dir.display()))? {
            let name = e.context("listing the chat directory")?.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("chat-") && (name.ends_with(".bin") || name.ends_with(".tmp")) && !keep.contains(name.as_ref()) {
                let _ = std::fs::remove_file(self.dir.join(name.as_ref()));
            }
        }
        self.dirty = false;
        if n > 0 {
            eprintln!("[chat: saved {n} chats ({:.0} MB) to {} in {:.1} s]", bytes as f64 / 1e6, self.dir.display(), t.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// Loads the newest `--chats` saved chats, the saved setup and the answer texts. A file that doesn't fit this
    /// server is deleted.
    fn load(&mut self, m: &'m Model<'a>, cfg: omni::session::DraftConfig, batch: usize, exact: &mut HashMap<String, String>) {
        let Ok(dir) = std::fs::read_dir(&self.dir) else { return };
        let t = Instant::now();
        let mut files: Vec<(SystemTime, String)> = dir
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let time = e.metadata().and_then(|md| md.modified()).ok()?;
                (name.starts_with("chat-") && name.ends_with(".bin")).then_some((time, name))
            })
            .collect();
        files.sort();
        let skip = files.len().saturating_sub(self.keep.chats.max(1));
        let mut bytes = 0usize;
        for (k, (_, name)) in files.into_iter().enumerate() {
            let path = self.dir.join(&name);
            if k < skip {
                let _ = std::fs::remove_file(&path);
                continue;
            }
            match read_chat(&path, self.fingerprint, m, cfg, batch, self.accel) {
                Ok((KIND_CHAT, text, sess, parked)) => {
                    bytes += parked.as_ref().map_or(0, |p| p.bytes);
                    // Older files first, so the newest one counts as most recently used.
                    self.list.push(Slot { sess, text, clean: true, parked, used: Instant::now(), file: Some(name), saved: true, marks: Vec::new() });
                }
                Ok(_) => eprintln!("[chat: {} isn't a chat file; skipped]", path.display()),
                Err(e) => {
                    eprintln!("[chat: couldn't load {}; deleting it: {e:#}]", path.display());
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
        let setup = self.dir.join(SETUP_FILE);
        if setup.exists() {
            match read_chat(&setup, self.fingerprint, m, cfg, batch, self.accel) {
                Ok((KIND_SETUP, text, sess, parked)) => self.setup = Some(Setup { text, sess, parked, saved: true }),
                Ok(_) => eprintln!("[chat: {} isn't a setup file; skipped]", setup.display()),
                Err(e) => {
                    eprintln!("[chat: couldn't load the saved tool block; deleting it: {e:#}]", );
                    let _ = std::fs::remove_file(&setup);
                }
            }
        }
        if let Ok(b) = std::fs::read(self.dir.join(EXACT_FILE)) {
            match serde_json::from_slice::<HashMap<String, String>>(&b) {
                Ok(map) => *exact = map,
                Err(e) => eprintln!("[chat: couldn't read the saved answer texts: {e}]"),
            }
        }
        if !self.list.is_empty() || self.setup.is_some() {
            eprintln!(
                "[chat: loaded {} saved chats ({:.0} MB){} in {:.1} s]",
                self.list.len(),
                bytes as f64 / 1e6,
                if self.setup.is_some() { " and the tool block" } else { "" },
                t.elapsed().as_secs_f64()
            );
        }
        self.trim();
    }
}

/// Drops the save point that is missed least.
fn drop_mark(marks: &mut Vec<Rc<Mark<'_, '_>>>) {
    let at: Vec<usize> = marks.iter().map(|m| m.sess.pos()).collect();
    marks.remove(least_useful(&at));
}

/// Which of these positions to give up: one close to its neighbours and rather far from the end, because prompts
/// mostly change near the end. The last one stays.
fn least_useful(at: &[usize]) -> usize {
    let end = at.last().copied().unwrap_or(0);
    let cost = |i: usize| (at[i + 1] - if i > 0 { at[i - 1] } else { 0 }) as f64 / (end - at[i] + READ_STEP) as f64;
    (0..at.len().saturating_sub(1)).min_by(|&a, &b| cost(a).total_cmp(&cost(b))).unwrap_or(0)
}

const CHAT_MAGIC: u64 = u64::from_le_bytes(*b"ORNCHAT1");
const CHAT_VERSION: u64 = 1;
const KIND_CHAT: u64 = 0;
const KIND_SETUP: u64 = 1;
const SETUP_FILE: &str = "setup.bin";
const EXACT_FILE: &str = "answers.json";
/// Idle time after which changed chats are saved to disk.
const SAVE_IDLE: Duration = Duration::from_secs(SAVE_AFTER_SECS);

/// A name no other file in the directory has.
fn unique() -> String {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{t:x}{:04}", NEXT_ID.fetch_add(1, Ordering::Relaxed))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))
}

/// Writes one saved chat; returns its size in bytes.
fn write_chat(path: &Path, fingerprint: u64, kind: u64, text: &str, sess: &Session, parked: Option<&Parked>, accel: Option<&dyn omni::model::Accel>) -> Result<u64> {
    let tmp = path.with_extension("tmp");
    let f = std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    let mut bw = std::io::BufWriter::with_capacity(8 << 20, f);
    {
        let mut w = omni::persist::W::new(&mut bw);
        for v in [CHAT_MAGIC, CHAT_VERSION, fingerprint, kind] {
            w.u64(v)?;
        }
        w.str(text)?;
        sess.save(&mut w)?;
        w.bool(parked.is_some())?;
        if let (Some(p), Some(acc)) = (parked, accel) {
            acc.write_parked(p, &mut w)?;
        }
    }
    let f = bw.into_inner().map_err(|e| anyhow::anyhow!("writing {}: {}", tmp.display(), e.error()))?;
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    drop(f);
    std::fs::rename(&tmp, path).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))?;
    Ok(len)
}

/// Reads a saved chat: (kind, text, session, parked device state).
fn read_chat<'m, 'a>(
    path: &Path,
    fingerprint: u64,
    m: &'m Model<'a>,
    cfg: omni::session::DraftConfig,
    batch: usize,
    accel: Option<&dyn omni::model::Accel>,
) -> Result<(u64, String, Session<'m, 'a>, Option<Parked>)> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let len = f.metadata().with_context(|| format!("reading the size of {}", path.display()))?.len();
    let mut br = BufReader::with_capacity(8 << 20, f);
    let mut r = omni::persist::R::new(&mut br, len);
    anyhow::ensure!(r.u64()? == CHAT_MAGIC, "not a saved chat");
    let version = r.u64()?;
    anyhow::ensure!(version == CHAT_VERSION, "saved by another version of the format ({version})");
    anyhow::ensure!(r.u64()? == fingerprint, "saved for another model file");
    let kind = r.u64()?;
    let text = r.string()?;
    let sess = Session::load(m, cfg, batch, &mut r)?;
    let parked = if r.bool()? {
        Some(accel.context("the chat was saved with GPU state, but this server runs on the CPU")?.read_parked(&mut r)?)
    } else {
        anyhow::ensure!(accel.is_none() || sess.pos() == 0, "the chat was saved without its GPU state");
        None
    };
    r.finish()?;
    Ok((kind, text, sess, parked))
}

/// How `run_model` ended.
enum After {
    /// A request asked for another model.
    Switch(Job),
    /// The server is shutting down.
    Stopped,
}

/// Runs the models, one at a time. If a swap fails, the model from before is loaded again.
fn worker(models: &[(String, PathBuf)], exp: ExpArgs, g: GpuArgs, keep: Keep, images: &[Option<PathBuf>], jobs: Receiver<Job>, ready: &Sender<Result<()>>) -> Result<()> {
    // Each file is mapped once and kept, because the engine needs it for the life of the process. Switching away
    // drops its pages from RAM.
    let mut files: Vec<Option<&'static GgufFile>> = vec![None; models.len()];
    let (mut current, mut previous, mut pending) = (0usize, None::<usize>, None::<Job>);
    let mut started = false;
    loop {
        let (name, path) = &models[current];
        let r = (|| -> Result<After> {
            let file = match files[current] {
                Some(f) => f,
                None => {
                    let f = open_static(path).with_context(|| format!("opening {}", path.display()))?;
                    files[current] = Some(f);
                    f
                }
            };
            run_model(path, file, exp, g, keep, images[current].as_deref(), &jobs, current, pending.take(), (!started).then_some(ready))
        })()
        .with_context(|| format!("loading model {name:?}"));
        match r {
            Ok(After::Stopped) => return Ok(()),
            Ok(After::Switch(job)) => {
                started = true;
                if let Some(f) = files[current] {
                    f.release_all();
                }
                eprintln!("[serve: switching from model {name:?} to {:?}]", models[job.model].0);
                // The client may be gone; the swap still goes ahead.
                let _ = job.events.send(Event::Loading);
                previous = Some(current);
                current = job.model;
                pending = Some(job);
            }
            Err(e) => {
                if !started {
                    return Err(e);
                }
                eprintln!("[serve: {e:#}]");
                if let Some(job) = pending.take() {
                    let _ = job.events.send(Event::Error { status: 500, kind: "server_error", message: format!("{e:#}") });
                }
                if let Some(f) = files[current] {
                    f.release_all();
                }
                match previous.take() {
                    Some(p) if p != current => {
                        eprintln!("[serve: loading model {:?} again]", models[p].0);
                        current = p;
                    }
                    _ => return Err(e),
                }
            }
        }
    }
}

/// Loads one model and answers requests until one asks for another model. Every error it returns comes from loading.
/// Its memory is freed on return.
#[allow(clippy::too_many_arguments)]
fn run_model(
    path: &Path,
    file: &'static GgufFile,
    exp: ExpArgs,
    g: GpuArgs,
    keep: Keep,
    images: Option<&Path>,
    jobs: &Receiver<Job>,
    me: usize,
    first: Option<Job>,
    ready: Option<&Sender<Result<()>>>,
) -> Result<After> {
    let t_load = Instant::now();
    let tok = Tokenizer::from_header(&file.header)?;
    let cfg = ModelConfig::from_header(&file.header)?;
    let hot = HotList::for_model(path, file, &g);
    let gpu = setup_gpu(path, file, g, exp.mtp, exp.max_drafts(&cfg), hot.as_ref())?;
    let format = Format::of(&cfg);
    if let (Some(p), Some(gpu)) = (images, &gpu) {
        gpu.open_eyes(p).context("opening the file for pictures (--images)")?;
    }
    let mut m = Model::new(file, exp.options())?;
    m.accel = gpu.as_deref();
    let m = m;
    let stop = stop_tokens(&m, &tok)?;
    let call_start = tok.encode(chat::CALL_START)?;
    let think_cut = tok.encode(format.think_cut())?;
    let (dcfg, batch) = (exp.drafts(&cfg), exp.batch());
    let new_session = || Session::new(&m, dcfg, batch);
    let fingerprint = file.fingerprint();
    let mut slots = Slots { list: Vec::new(), active: None, setup: None, keep, accel: m.accel, dir: path.with_extension("chats"), fingerprint, dirty: false };
    // The exact text of each answer given (see `chat::signature`), for all chats.
    let mut exact: HashMap<String, String> = HashMap::new();
    slots.load(&m, dcfg, batch, &mut exact);
    let save = |slots: &mut Slots, exact: &HashMap<String, String>| {
        // A failure only costs reading the chat again.
        if let Err(e) = slots.save(exact) {
            eprintln!("[chat: couldn't save the chats: {e:#}]");
        }
    };
    match ready {
        Some(r) => r.send(Ok(())).context("the server stopped while the model loaded")?,
        None => eprintln!("[serve: model loaded in {:.1} s]", t_load.elapsed().as_secs_f64()),
    }

    let mut next = first;
    loop {
        let job = match next.take() {
            Some(j) => j,
            None => match jobs.recv_timeout(SAVE_IDLE) {
                Ok(j) => j,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    save(&mut slots, &exact);
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    save(&mut slots, &exact);
                    return Ok(After::Stopped);
                }
            },
        };
        if job.model != me && job.model != ANY_MODEL {
            save(&mut slots, &exact);
            return Ok(After::Switch(job));
        }
        let t0 = Instant::now();
        let r = run_job(&job, &mut slots, &mut exact, &tok, format, &stop, &call_start, &think_cut, &new_session, g.ctx);
        match r {
            Ok(Some(f)) => {
                let secs = t0.elapsed().as_secs_f64();
                let sess = &slots.list[slots.active.context("no active chat after a request")?].sess;
                let mtp = sess.draft_summary().map(|a| format!("; {a}")).unwrap_or_default();
                let ram = ram_report().map(|r| format!("; {r}")).unwrap_or_default();
                eprintln!(
                    "[request: {} prompt tokens ({} reused), {} answer tokens, {}, {secs:.1} s; conversation at {} tokens; {} chats kept{mtp}{ram}]",
                    f.prompt_tokens,
                    f.cached,
                    f.completion_tokens,
                    f.finish_reason,
                    sess.pos(),
                    slots.list.len()
                );
                save_hot(m.accel, hot.as_ref());
                if job.events.send(Event::Done(f)).is_err() {
                    eprintln!("[request: the client left before the end]");
                }
            }
            Ok(None) => eprintln!("[request: the client left]"),
            Err(e) => {
                // A bad request fails before anything changes. Any other failure may leave the device
                // state half updated.
                let bad = e.downcast_ref::<BadRequest>().is_some();
                if !bad {
                    slots.reset();
                }
                let (status, kind) = if bad { (400, "invalid_request_error") } else { (500, "server_error") };
                eprintln!("[request failed: {e:#}]");
                // The client may be gone already.
                let _ = job.events.send(Event::Error { status, kind, message: format!("{e:#}") });
            }
        }
    }
}

/// How a model's chats are written.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Format {
    Older,
    Qwen4,
    Inkling,
}

impl Format {
    pub(super) fn of(cfg: &ModelConfig) -> Self {
        match (&cfg.qwen4, &cfg.inkling) {
            (Some(_), _) => Self::Qwen4,
            (_, Some(_)) => Self::Inkling,
            _ => Self::Older,
        }
    }

    /// What the file that reads pictures for it calls itself.
    fn projector(self) -> Option<&'static str> {
        match self {
            Self::Qwen4 => Some(omni::qwen4::PROJECTOR),
            Self::Inkling => Some(omni::inkling::PROJECTOR),
            Self::Older => None,
        }
    }

    /// The token that a picture's tokens have.
    fn picture_token(self) -> &'static str {
        if self == Self::Inkling { inkling_chat::PICTURE_TOKEN } else { "<|image_pad|>" }
    }

    /// Cuts a picture up for the model, in at most `most` tokens.
    fn patches(self, picture: &[u8], most: usize) -> Result<Patches> {
        if self == Self::Inkling { Picture::open_on_squares(picture)?.squares(most) } else { Picture::open(picture)?.patches(most) }
    }

    /// The temperature to write at, for the one that the request names.
    pub(super) fn temperature(self, named: Option<f32>) -> f32 {
        if self == Self::Inkling { named.unwrap_or(INKLING_TEMPERATURE).min(INKLING_TEMPERATURE) } else { named.unwrap_or(0.0).min(MOST_TEMPERATURE) }
    }

    /// Ends thinking that ran too long.
    fn think_cut(self) -> &'static str {
        if self == Self::Inkling { inkling_chat::THINK_CUT } else { chat::THINK_CUT }
    }

    /// What follows an answer, before the next message.
    pub(super) fn close(self, generated: &str) -> &'static str {
        if self == Self::Inkling { inkling_chat::close(generated) } else { "<|im_end|>\n" }
    }
}

/// Splits an answer into thinking, text and tool calls.
enum Parser {
    Qwen(OutputParser),
    Inkling(inkling_chat::Parser),
}

impl Parser {
    fn new(format: Format, think: bool) -> Self {
        if format == Format::Inkling { Self::Inkling(Default::default()) } else { Self::Qwen(OutputParser::new(think)) }
    }

    fn push(&mut self, text: &str) -> Vec<Delta> {
        match self {
            Self::Qwen(p) => p.push(text),
            Self::Inkling(p) => p.push(text),
        }
    }

    fn is_thinking(&self) -> bool {
        match self {
            Self::Qwen(p) => p.is_thinking(),
            Self::Inkling(p) => p.is_thinking(),
        }
    }

    fn finish(&mut self, tools: Option<&[Value]>) -> (Vec<Delta>, Vec<ToolCall>) {
        match self {
            Self::Qwen(p) => p.finish(tools),
            Self::Inkling(p) => p.finish(),
        }
    }

    fn content(&self) -> &str {
        match self {
            Self::Qwen(p) => &p.content,
            Self::Inkling(p) => &p.content,
        }
    }

    fn reasoning(&self) -> &str {
        match self {
            Self::Qwen(p) => &p.reasoning,
            Self::Inkling(p) => &p.reasoning,
        }
    }
}

/// Tokens to read at once.
#[derive(Default)]
struct Step {
    tokens: Vec<u32>,
    /// The token each picture starts at.
    pictures: Vec<(usize, Patches)>,
    /// The text that the tokens spell.
    spelled: Vec<u8>,
}

/// Cuts a text into steps of up to `size` tokens. A picture stays in one step.
fn steps(tok: &Tokenizer, format: Format, text: &str, pictures: &HashMap<String, String>, size: usize) -> Result<Vec<Step>> {
    let mut out = vec![Step::default()];
    let mut rest = text;
    loop {
        let next = pictures.iter().filter_map(|(mark, url)| Some((rest.find(mark.as_str())?, mark, url))).min_by_key(|m| m.0);
        for id in tok.encode(next.map_or(rest, |(at, ..)| &rest[..at]))? {
            if out.last().is_none_or(|s| s.tokens.len() >= size) {
                out.push(Step::default());
            }
            let step = out.last_mut().context("no step")?;
            step.tokens.push(id);
            step.spelled.extend(tok.token_bytes(id)?);
        }
        let Some((at, mark, url)) = next else { break };
        let pad = tok.token_id(format.picture_token()).context("the model has no token for pictures")?;
        let patches = format.patches(&from_data_url(url)?, MOST_PICTURE_TOKENS.min(size))?;
        if out.last().is_none_or(|s| s.tokens.len() + patches.tokens() > size) {
            out.push(Step::default());
        }
        let step = out.last_mut().context("no step")?;
        let first = step.tokens.len();
        step.tokens.resize(first + patches.tokens(), pad);
        step.pictures.push((first, patches));
        step.spelled.extend(mark.bytes());
        rest = &rest[at + mark.len()..];
    }
    out.retain(|s| !s.tokens.is_empty());
    Ok(out)
}

/// Where a request's conversation comes from.
enum Start<'m, 'a> {
    /// A kept chat that the prompt continues.
    Continue(usize),
    /// A new chat from a save point of a kept one.
    Branch(usize, Rc<Mark<'m, 'a>>),
    /// A new chat from a copy of the saved setup.
    FromSetup,
    /// A new chat from nothing.
    Fresh,
}

/// Runs one request. `Ok(None)`: the client went away.
#[allow(clippy::too_many_arguments)]
fn run_job<'m, 'a>(
    job: &Job,
    slots: &mut Slots<'m, 'a>,
    exact: &mut HashMap<String, String>,
    tok: &Tokenizer,
    format: Format,
    stop: &[u32],
    call_start: &[u32],
    think_cut: &[u32],
    new_session: &dyn Fn() -> Result<Session<'m, 'a>>,
    ctx: usize,
) -> Result<Option<Finished>> {
    let think = job.effort != Effort::Off;
    let (messages, tools) = (&job.messages, job.tools.as_deref());
    let prompt = match format {
        Format::Qwen4 => chat::render_qwen4(messages, tools, job.effort, exact),
        Format::Inkling => inkling_chat::render(messages, tools, job.effort, exact),
        Format::Older => chat::render(messages, tools, think, exact),
    }
    .map_err(|e| BadRequest(format!("{e:#}")))?;

    if !prompt.pictures.is_empty() && !slots.accel.is_some_and(|a| a.can_see()) {
        return Err(BadRequest("this server can't read pictures; start it with --images FILE".into()).into());
    }

    // Pick where to start. Nothing changes until the context check has passed.
    let setup_text = prompt.setup_end.map(|b| &prompt.text[..b]);
    let start = match slots.find(&prompt.text) {
        Some(i) => Start::Continue(i),
        None => match (&slots.setup, setup_text) {
            (Some(s), Some(t)) if s.text == t => Start::FromSetup,
            _ => Start::Fresh,
        },
    };
    let from = match &start {
        Start::Continue(i) => slots.list[*i].text.len(),
        Start::FromSetup => slots.setup.as_ref().map_or(0, |s| s.text.len()),
        _ => 0,
    };
    let start = match slots.find_mark(&prompt.text) {
        Some((i, m)) if m.len > from => Start::Branch(i, m),
        _ => start,
    };
    let (base_text, cached) = match &start {
        Start::Branch(_, m) => (m.len, m.sess.pos()),
        Start::Continue(i) => (slots.list[*i].text.len(), slots.list[*i].sess.pos()),
        Start::FromSetup => {
            let s = slots.setup.as_ref().context("the saved setup disappeared")?;
            (s.text.len(), s.sess.pos())
        }
        Start::Fresh => (0, 0),
    };
    // A tool block that isn't read yet is read on its own, then its state is saved.
    let feed_step = if format == Format::Older { FEED_STEP } else { READ_STEP };
    let encode = |text: &str| steps(tok, format, text, &prompt.pictures, feed_step).map_err(|e| BadRequest(format!("{e:#}")));
    let parts: Vec<Vec<Step>> = match (&start, prompt.setup_end) {
        (Start::Fresh | Start::Branch(..), Some(b)) if b > base_text => {
            vec![encode(&prompt.text[base_text..b])?, encode(&prompt.text[b..])?]
        }
        _ => vec![encode(&prompt.text[base_text..])?],
    };
    let n_new: usize = parts.iter().flatten().map(|s| s.tokens.len()).sum();
    let prompt_tokens = cached + n_new;
    // Room for the prompt, at least one answer token, and the closing <|im_end|>\n.
    if prompt_tokens + 3 > ctx {
        return Err(BadRequest(format!(
            "context_length_exceeded: the prompt is {prompt_tokens} tokens, but the server's context is {ctx} tokens (--ctx). Shorten or compact the conversation."
        ))
        .into());
    }
    let max_new = job.max_tokens.min(ctx - prompt_tokens - 2);
    if job.events.send(Event::Start).is_err() {
        return Ok(None);
    }

    let mut i = match start {
        Start::Continue(i) => {
            slots.activate(i)?;
            slots.mark(base_text)?
        }
        Start::Branch(i, m) => {
            let i = slots.branch(i, &m)?;
            eprintln!("[chat: went back to a save point ({cached} tokens not read again)]");
            i
        }
        Start::FromSetup => {
            let i = slots.add(new_session()?, true)?;
            eprintln!("[chat: new chat from the saved setup ({cached} tokens not read again)]");
            i
        }
        Start::Fresh => slots.add(new_session()?, false)?,
    };
    slots.list[i].used = Instant::now();

    slots.list[i].clean = false;
    let t_read = Instant::now();
    let mut done = 0usize;
    // Bytes of the prompt read, while the tokens spell out its text.
    let mut read = Some(base_text);
    // If the client leaves during a long read, the read goes on and the chat is kept, because the client usually
    // asks again with the same prompt.
    let mut gone = false;
    for (k, part) in parts.iter().enumerate() {
        for Step { tokens, pictures, spelled } in part {
            let at = cached + done;
            slots.list[i].sess.feed_pictures(tokens, pictures).with_context(|| format!("reading prompt tokens {at}..{} of {prompt_tokens}", at + tokens.len()))?;
            done += tokens.len();
            read = read.filter(|&r| prompt.text.as_bytes()[r..].starts_with(spelled)).map(|r| r + spelled.len());
            if let Some(r) = read.filter(|&r| prompt.text.is_char_boundary(r)) {
                i = slots.mark(r)?;
            }
            if !gone && job.events.send(Event::Progress { done, total: n_new }).is_err() {
                gone = true;
                eprintln!("[request: the client left at {done} of {n_new} new tokens; reading the rest so its retry can go on from there]");
            }
            // The log shows long reads moving.
            if n_new > READ_STEP && done % READ_STEP < feed_step && done < n_new {
                let secs = t_read.elapsed().as_secs_f64();
                eprintln!("[reading the prompt: {done} of {n_new} new tokens, {:.1} tokens/s]", done as f64 / secs.max(1e-9));
            }
        }
        if parts.len() == 2 && k == 0 {
            // Save the tool block's state for later chats with the same tools.
            let end = prompt.setup_end.context("a split prompt has no tool block")?;
            let s = &slots.list[i].sess;
            let parked = match slots.accel {
                Some(acc) => acc.park(s.st.id).context("saving the tool block's state")?,
                None => None,
            };
            let mb = parked.as_ref().map_or(0.0, |p| p.bytes as f64 / 1e6);
            slots.setup = Some(Setup { text: prompt.text[..end].to_string(), sess: s.fork(), parked, saved: false });
            slots.dirty = true;
            eprintln!("[chat: saved the tool block ({} tokens, {mb:.0} MB) for new chats]", s.pos());
        }
    }
    let slot = &mut slots.list[i];
    slot.text = prompt.text.clone();
    let read_secs = t_read.elapsed().as_secs_f64();
    if gone {
        // The state ends right after the generation prompt, matching the text.
        slot.clean = true;
        slot.saved = false;
        slot.used = Instant::now();
        slots.dirty = true;
        eprintln!("[request: read {n_new} new tokens in {read_secs:.1} s for a client that left; the chat is kept for its retry]");
        return Ok(None);
    }

    slot.sess.set_temperature(format.temperature(job.temperature));
    // After a list of tools, rounding can tip the model into another format here.
    slot.sess.set_phrase(if format == Format::Qwen4 && prompt.setup_end.is_some() { call_start } else { &[] });
    let t_gen = Instant::now();
    let mut parser = Parser::new(format, think);
    let mut generated = String::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut n = 0;
    let mut stopped = false;
    let mut stop_fed = false;
    let mut told = Instant::now();
    while n < max_new {
        let step = slot.sess.next(stop, max_new - n).with_context(|| format!("generating answer token {}", n + 1))?;
        for &id in &step.tokens {
            pending.extend(tok.token_bytes(id)?);
            n += 1;
        }
        // Pass on whole UTF-8 characters only, as one can span several tokens. Bytes that can never be valid
        // become U+FFFD.
        let ready = match std::str::from_utf8(&pending) {
            Ok(_) => pending.len(),
            Err(e) if e.error_len().is_some() => pending.len(),
            Err(e) => e.valid_up_to(),
        };
        let text = String::from_utf8_lossy(&pending[..ready]).into_owned();
        pending.drain(..ready);
        generated.push_str(&text);
        let mut news: Vec<Event> = parser.push(&text).into_iter().map(Event::Delta).collect();
        // Without this the client gives up during a long tool call, and the server doesn't see that it left.
        if news.is_empty() && told.elapsed().as_secs() >= QUIET_SECS {
            news.push(Event::Writing);
        }
        for e in news {
            told = Instant::now();
            if job.events.send(e).is_err() {
                eprintln!("[request: the client left after {n} answer tokens]");
                slots.go_back(i)?;
                return Ok(None);
            }
        }
        if step.stopped {
            stopped = true;
            stop_fed = step.stop_fed;
            break;
        }
        if format != Format::Older && parser.is_thinking() && pending.is_empty() && n >= thinking_room(max_new) && n + think_cut.len() < max_new {
            slot.sess.feed(think_cut).context("ending the thinking")?;
            n += think_cut.len();
            generated.push_str(format.think_cut());
            eprintln!("[request: thinking ended at its limit, after {n} tokens]");
            for d in parser.push(format.think_cut()) {
                if job.events.send(Event::Delta(d)).is_err() {
                    slots.go_back(i)?;
                    return Ok(None);
                }
            }
        }
    }
    if !pending.is_empty() {
        let text = String::from_utf8_lossy(&pending).into_owned();
        generated.push_str(&text);
        for d in parser.push(&text) {
            if job.events.send(Event::Delta(d)).is_err() {
                slots.go_back(i)?;
                return Ok(None);
            }
        }
    }
    let (rest, tool_calls) = parser.finish(job.tools.as_deref());
    for d in rest {
        if job.events.send(Event::Delta(d)).is_err() {
            slots.go_back(i)?;
            return Ok(None);
        }
    }
    let gen_secs = t_gen.elapsed().as_secs_f64();

    // Close the turn so that the next request can continue from here. An accepted guess may have added the token that
    // stops the answer already.
    let close = format.close(&generated);
    let rest = tok.encode(close)?.split_off(usize::from(stop_fed));
    if !rest.is_empty() {
        slot.sess.feed(&rest).context("closing the answer's turn")?;
    }
    let answer_text = format!("{}{generated}{close}", &prompt.text[prompt.answer_start..]);
    slot.text.push_str(&generated);
    slot.text.push_str(close);
    let content = parser.content().trim().to_string();
    if exact.len() >= MAX_EXACT {
        exact.clear();
    }
    exact.insert(chat::signature(&content, &tool_calls), answer_text);
    slot.clean = true;
    slot.saved = false;
    slot.used = Instant::now();
    slots.dirty = true;

    eprintln!(
        "[read {n_new} new tokens in {read_secs:.1} s ({:.1} tokens/s); wrote {n} tokens in {gen_secs:.1} s ({:.2} tokens/s)]",
        n_new as f64 / read_secs.max(1e-9),
        n as f64 / gen_secs.max(1e-9)
    );
    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if stopped {
        "stop"
    } else {
        "length"
    };
    Ok(Some(Finished { finish_reason, content, reasoning: parser.reasoning().trim().to_string(), tool_calls, prompt_tokens, cached, completion_tokens: n }))
}


struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

fn read_request(stream: &TcpStream) -> Result<Option<Request>> {
    let mut r = BufReader::new(stream);
    let mut line = String::new();
    if r.read_line(&mut line).context("reading the request line")? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().context("empty request line")?.to_string();
    let target = parts.next().context("request line has no path")?;
    let path = target.split('?').next().unwrap_or(target).to_string();
    let mut headers = Vec::new();
    let mut header_bytes = 0;
    loop {
        let mut h = String::new();
        let n = r.read_line(&mut h).context("reading request headers")?;
        header_bytes += n;
        if header_bytes > 64 << 10 {
            bail!("request headers are over 64 KB");
        }
        let h = h.trim_end();
        if n == 0 || h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let mut req = Request { method, path, headers, body: Vec::new() };
    if req.header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) {
        bail!("chunked request bodies aren't supported; send Content-Length");
    }
    let len: usize = match req.header("content-length") {
        Some(v) => v.parse().with_context(|| format!("bad Content-Length {v:?}"))?,
        None => 0,
    };
    if len > MAX_BODY {
        bail!("request body is {len} bytes, over the {MAX_BODY} byte limit");
    }
    if req.header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
        let mut w = stream;
        w.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").context("answering Expect: 100-continue")?;
    }
    req.body.resize(len, 0);
    r.read_exact(&mut req.body).with_context(|| format!("reading the {len}-byte request body"))?;
    Ok(Some(req))
}

const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn send_json(mut s: &TcpStream, status: u16, body: &Value) -> Result<()> {
    let body = body.to_string();
    write!(s, "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{CORS}Connection: close\r\n\r\n{body}", status_text(status), body.len()).context("writing the response")?;
    s.flush().context("sending the response")
}

fn error_body(kind: &str, message: &str) -> Value {
    let code = ["context_length_exceeded", "model_not_found"].into_iter().find(|c| message.starts_with(c));
    json!({ "error": { "message": message, "type": kind, "code": code } })
}

fn handle(stream: TcpStream, sh: &Shared) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(60))).context("setting the read timeout")?;
    let Some(req) = read_request(&stream)? else { return Ok(()) };
    if req.method == "OPTIONS" {
        let mut s = &stream;
        write!(s, "HTTP/1.1 204 No Content\r\n{CORS}Content-Length: 0\r\nConnection: close\r\n\r\n").context("answering OPTIONS")?;
        return Ok(());
    }
    if let Some(key) = &sh.api_key {
        let ok = req.header("authorization").and_then(|v| v.strip_prefix("Bearer ")).is_some_and(|v| v.trim() == key);
        if !ok {
            return send_json(&stream, 401, &error_body("authentication_error", "missing or wrong API key (Authorization: Bearer ...)"));
        }
    }
    let path = req.path.trim_end_matches('/');
    let path = path.strip_prefix("/v1").unwrap_or(path);
    match (req.method.as_str(), path) {
        ("GET", "" | "/health") => send_json(&stream, 200, &json!({ "status": "ok" })),
        ("GET", "/models") => {
            // These two follow OpenRouter's /models, which clients use to see what a model supports.
            let data: Vec<Value> = sh
                .names
                .iter()
                .zip(&sh.images)
                .map(|(n, images)| {
                    json!({
                        "id": n, "object": "model", "created": 0, "owned_by": "omni", "context_length": sh.ctx,
                        "supported_parameters": ["tools", "tool_choice", "reasoning", "reasoning_effort", "max_tokens", "temperature", "stream"],
                        "architecture": { "input_modalities": if *images { &["text", "image"][..] } else { &["text"] }, "output_modalities": ["text"] }
                    })
                })
                .collect();
            send_json(&stream, 200, &json!({ "object": "list", "data": data }))
        }
        ("POST", "/chat/completions") => chat_completions(&stream, &req, sh),
        _ => send_json(&stream, 404, &error_body("invalid_request_error", &format!("no route for {} {}", req.method, req.path))),
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn new_id(prefix: &str) -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("{prefix}{secs:x}{:04}", NEXT_ID.fetch_add(1, Ordering::Relaxed))
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn tool_calls_json(calls: &[ToolCall], ids: &[String], with_index: bool) -> Value {
    Value::Array(
        calls
            .iter()
            .zip(ids)
            .enumerate()
            .map(|(i, (c, id))| {
                let mut v = json!({ "id": id, "type": "function", "function": { "name": c.name, "arguments": c.arguments.to_string() } });
                if with_index {
                    v["index"] = json!(i);
                }
                v
            })
            .collect(),
    )
}

fn usage_json(f: &Finished) -> Value {
    json!({
        "prompt_tokens": f.prompt_tokens,
        "completion_tokens": f.completion_tokens,
        "total_tokens": f.prompt_tokens + f.completion_tokens,
        "prompt_tokens_details": { "cached_tokens": f.cached }
    })
}

fn chat_completions(stream: &TcpStream, req: &Request, sh: &Shared) -> Result<()> {
    let body: Value = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => return send_json(stream, 400, &error_body("invalid_request_error", &format!("the body isn't valid JSON: {e}"))),
    };
    let Some(messages) = body.get("messages").and_then(Value::as_array).cloned() else {
        return send_json(stream, 400, &error_body("invalid_request_error", "messages must be a list"));
    };
    let tool_choice_none = body.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools = body.get("tools").and_then(Value::as_array).filter(|t| !t.is_empty() && !tool_choice_none).cloned();
    let think = body.pointer("/chat_template_kwargs/enable_thinking").or_else(|| body.get("enable_thinking")).and_then(Value::as_bool);
    let named = body.get("reasoning_effort").and_then(Value::as_str).map(Effort::from_name);
    let effort = match (think, named) {
        (Some(false), _) => Effort::Off,
        (Some(true), None | Some(Effort::Off)) => Effort::High,
        (_, Some(e)) => e,
        (None, None) if sh.think => Effort::High,
        (None, None) => Effort::Off,
    };
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(sh.max_tokens)
        .max(1);
    let temperature = match body.get("temperature").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match v.as_f64().filter(|t| (0.0..=2.0).contains(t)) {
            Some(t) => Some(t as f32),
            None => return send_json(stream, 400, &error_body("invalid_request_error", "temperature must be a number from 0 to 2")),
        },
    };
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false);
    // With one model any name is accepted; with several, the name picks one.
    let requested = body.get("model").and_then(Value::as_str);
    let index = match requested {
        _ if sh.names.len() == 1 => 0,
        None => ANY_MODEL,
        Some(r) => match sh.names.iter().position(|n| n == r) {
            Some(i) => i,
            None => {
                let msg = format!("model_not_found: no model named {r:?}; this server has {:?}", sh.names);
                return send_json(stream, 404, &error_body("invalid_request_error", &msg));
            }
        },
    };
    let model = requested.unwrap_or(&sh.names[0]).to_string();

    let (tx, rx) = channel();
    let job = Job { model: index, messages, tools, effort, max_tokens, temperature, events: tx };
    let sent = sh.jobs.lock().map_err(|_| anyhow::anyhow!("the job queue lock is poisoned"))?.send(job);
    if sent.is_err() {
        return send_json(stream, 503, &error_body("server_error", "the model worker has stopped; see the server log"));
    }
    let id = new_id("chatcmpl-");
    let created = now_secs();

    let first = match rx.recv() {
        Ok(e) => e,
        Err(_) => return send_json(stream, 500, &error_body("server_error", "the model worker dropped the request; see the server log")),
    };
    if let Event::Error { status, kind, message } = &first {
        return send_json(stream, *status, &error_body(kind, message));
    }

    if !streaming {
        let mut ev = Some(first);
        loop {
            match ev.take().or_else(|| rx.recv().ok()) {
                Some(Event::Done(f)) => {
                    let ids: Vec<String> = f.tool_calls.iter().map(|_| new_id("call_")).collect();
                    let mut msg = json!({ "role": "assistant", "content": if f.content.is_empty() && !f.tool_calls.is_empty() { Value::Null } else { json!(f.content) } });
                    if !f.reasoning.is_empty() {
                        msg["reasoning_content"] = json!(f.reasoning);
                    }
                    if !f.tool_calls.is_empty() {
                        msg["tool_calls"] = tool_calls_json(&f.tool_calls, &ids, false);
                    }
                    let body = json!({
                        "id": id, "object": "chat.completion", "created": created, "model": model,
                        "choices": [{ "index": 0, "message": msg, "finish_reason": f.finish_reason }],
                        "usage": usage_json(&f)
                    });
                    return send_json(stream, 200, &body);
                }
                Some(Event::Error { status, kind, message }) => return send_json(stream, status, &error_body(kind, &message)),
                Some(_) => {}
                None => return send_json(stream, 500, &error_body("server_error", "the model worker dropped the request; see the server log")),
            }
        }
    }

    let s = stream;
    sse(s, &format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{CORS}Connection: close\r\n\r\n"))?;
    let chunk = |delta: Value, finish: Value| json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] });
    let send = |v: &Value| sse(s, &format!("data: {v}\n\n"));
    send(&chunk(json!({ "role": "assistant", "content": "" }), Value::Null))?;
    let mut ev = Some(first);
    loop {
        match ev.take().or_else(|| rx.recv().ok()) {
            Some(Event::Start) => {}
            // SSE comments, so the client sees the server is busy.
            Some(Event::Loading) => sse(s, ": loading the model\n\n")?,
            Some(Event::Progress { done, total }) => {
                // An SSE comment: keeps the connection alive while a long prompt is read.
                sse(s, &format!(": reading prompt {done}/{total}\n\n"))?;
            }
            Some(Event::Writing) => sse(s, ": writing a tool call\n\n")?,
            Some(Event::Delta(Delta::Reasoning(t))) => send(&chunk(json!({ "reasoning_content": t }), Value::Null))?,
            Some(Event::Delta(Delta::Content(t))) => send(&chunk(json!({ "content": t }), Value::Null))?,
            Some(Event::Done(f)) => {
                if !f.tool_calls.is_empty() {
                    let ids: Vec<String> = f.tool_calls.iter().map(|_| new_id("call_")).collect();
                    send(&chunk(json!({ "tool_calls": tool_calls_json(&f.tool_calls, &ids, true) }), Value::Null))?;
                }
                let mut last = chunk(json!({}), json!(f.finish_reason));
                last["usage"] = usage_json(&f);
                send(&last)?;
                if include_usage {
                    send(&json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": usage_json(&f) }))?;
                }
                break;
            }
            Some(Event::Error { kind, message, .. }) => {
                send(&error_body(kind, &message))?;
                break;
            }
            None => {
                send(&error_body("server_error", "the model worker dropped the request; see the server log"))?;
                break;
            }
        }
    }
    sse(s, "data: [DONE]\n\n")
}

fn sse(mut s: &TcpStream, text: &str) -> Result<()> {
    s.write_all(text.as_bytes()).context("streaming to the client")?;
    s.flush().context("streaming to the client")
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::ensure;

    #[test]
    fn thinking_leaves_room_for_the_answer() {
        assert_eq!(thinking_room(32768), 16384);
        assert_eq!(thinking_room(60000), 16384);
        assert_eq!(thinking_room(4096), 2048);
    }

    #[test]
    fn each_model_has_its_own_temperature() {
        let at = |f: Format| [None, Some(0.0), Some(0.3), Some(2.0)].map(|t| f.temperature(t));
        assert_eq!(at(Format::Qwen4), [0.0, 0.0, 0.3, MOST_TEMPERATURE]);
        assert_eq!(at(Format::Inkling), [INKLING_TEMPERATURE, 0.0, 0.3, INKLING_TEMPERATURE]);
    }

    /// A device that checks which chat is on it. A chat takes 60 bytes of RAM and a save point 40.
    #[derive(Default)]
    struct OneChat(std::sync::Mutex<Option<u64>>);

    impl omni::model::Accel for OneChat {
        fn matvec(&self, _: &str, _: &[f32]) -> Option<Result<Vec<f32>>> {
            None
        }
        fn run_model(&self, seq: u64, pos0: usize, _: &[u32]) -> Result<Vec<f32>> {
            let mut on = self.0.lock().unwrap();
            ensure!(pos0 == 0 || *on == Some(seq), "chat {seq} isn't on the device, {on:?} is");
            *on = Some(seq);
            // The answer always ends at once.
            let mut scores = vec![0.0; STOP as usize + 1];
            scores[STOP as usize] = 1.0;
            Ok(scores)
        }
        fn park(&self, seq: u64) -> Result<Option<Parked>> {
            ensure!(*self.0.lock().unwrap() == Some(seq), "chat {seq} isn't on the device");
            Ok(Some(Parked { bytes: 60, data: Box::new(()) }))
        }
        fn unpark(&self, seq: u64, _: &Parked) -> Result<()> {
            *self.0.lock().unwrap() = Some(seq);
            Ok(())
        }
        fn mark(&self, seq: u64) -> Result<Option<Parked>> {
            ensure!(*self.0.lock().unwrap() == Some(seq), "chat {seq} isn't on the device");
            Ok(Some(Parked { bytes: 40, data: Box::new(()) }))
        }
    }

    const STOP: u32 = 257;

    /// Has a token for each byte, and the two around a message.
    fn byte_tokenizer() -> Tokenizer {
        use omni::gguf::Value as V;
        let mut odd = 255;
        let bytes = (0..=255u32).map(|b| {
            let plain = matches!(b, 33..=126 | 161..=172 | 174..=255);
            odd += u32::from(!plain);
            char::from_u32(if plain { b } else { odd }).unwrap().to_string()
        });
        let tokens: Vec<V> = bytes.chain(["<|im_start|>".into(), "<|im_end|>".into()]).map(V::Str).collect();
        let types = (0..=STOP).map(|i| V::U32(if i < 256 { 1 } else { 3 })).collect();
        let metadata = [("model", V::Str("gpt2".into())), ("tokens", V::Array(tokens)), ("token_type", V::Array(types)), ("merges", V::Array(vec![]))];
        let metadata = metadata.into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), v)).collect();
        Tokenizer::from_header(&Header { version: 3, metadata, tensors: vec![], data_offsets: vec![] }).unwrap()
    }

    /// RAM can run out while a chat is read, and then an older one is dropped from the list in front of it.
    #[test]
    fn reading_goes_on_when_an_older_chat_is_dropped() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny_qwen4.gguf");
        let file = GgufFile::open(&path).unwrap();
        let device = OneChat::default();
        let mut m = Model::new(&file, Default::default()).unwrap();
        m.accel = Some(&device);
        let tok = byte_tokenizer();
        let drafts = omni::session::DraftConfig { mtp: false, mtp_min: 0.0, mtp_depth: 1, mtp_min_p: 0.0, lookup: 0, lookup_min: 0.0 };
        let new_session = || Session::new(&m, drafts, 1);
        // How many short chats come first, and which of them the long text goes to, if not to a new chat.
        for (short, goes_on) in [(1, None), (2, None), (3, None), (3, Some(1)), (3, Some(2))] {
            let keep = Keep { chats: 4, park_bytes: 60 * short + 5 };
            let mut slots = Slots { list: Vec::new(), active: None, setup: None, keep, accel: m.accel, dir: PathBuf::new(), fingerprint: 0, dirty: false };
            let mut exact = HashMap::new();
            let mut ask = |texts: &[&str]| {
                let user = |t: &&str| json!({ "role": "user", "content": t });
                let mut messages: Vec<Value> = texts.iter().flat_map(|t| [user(t), json!({ "role": "assistant", "content": "" })]).collect();
                messages.pop();
                let (events, _seen) = std::sync::mpsc::channel();
                let job = Job { model: 0, messages, tools: None, effort: Effort::Off, max_tokens: 8, temperature: None, events };
                run_job(&job, &mut slots, &mut exact, &tok, Format::Qwen4, &[STOP], &[], &[], &new_session, 1 << 20).unwrap().unwrap();
                let chat = &slots.list[slots.active.unwrap()];
                assert!(texts.iter().all(|t| chat.text.contains(t)), "{short} chats, then {goes_on:?}: another chat was read");
                assert!(slots.list.iter().all(|s| s.clean), "{short} chats, then {goes_on:?}: a chat was left half read");
                slots.list.len()
            };
            let names: Vec<String> = (0..short).map(|i| format!("short chat {i}")).collect();
            for n in &names {
                ask(&[n]);
            }
            let long = "a long text ".repeat(3 * READ_STEP / 12);
            let left = match goes_on {
                None => ask(&[&long]),
                Some(i) => ask(&[&names[i], &long]),
            };
            assert!(left < short + usize::from(goes_on.is_none()), "no chat was dropped, so this tests nothing");
        }
    }

    #[test]
    fn model_list_names_and_checks() {
        let dir = std::env::temp_dir().join(format!("omni-serve-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("A-Q4.gguf");
        let b = dir.join("b.gguf");
        std::fs::write(&a, b"").unwrap();
        std::fs::write(&b, b"").unwrap();
        let (a_s, b_s) = (a.display().to_string(), b.display().to_string());

        let one = model_list(&[a_s.clone()], None).unwrap();
        assert_eq!(one, vec![("A-Q4".to_string(), a.clone())]);
        let one = model_list(&[a_s.clone()], Some("x")).unwrap();
        assert_eq!(one[0].0, "x");

        let two = model_list(&[format!("first={a_s}"), format!("second={b_s}")], None).unwrap();
        assert_eq!(two, vec![("first".to_string(), a.clone()), ("second".to_string(), b.clone())]);

        assert!(model_list(&[a_s.clone(), b_s.clone()], Some("x")).is_err(), "--name with two models");
        assert!(model_list(&[format!("m={a_s}"), format!("m={b_s}")], None).is_err(), "duplicate names");
        assert!(model_list(&[format!("m={}", dir.join("missing.gguf").display())], None).is_err(), "missing file");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Save points of a long prompt stay close together near its end and further apart before.
    #[test]
    fn save_points_spread_out() {
        let mut at: Vec<usize> = Vec::new();
        for p in (4096..=131072).step_by(4096) {
            at.push(p);
            if at.len() > SAVE_POINTS {
                at.remove(least_useful(&at));
            }
        }
        let gaps: Vec<usize> = at.windows(2).map(|w| w[1] - w[0]).collect();
        assert_eq!((at.len(), at.last()), (SAVE_POINTS, Some(&131072)));
        assert!(at[0] <= 65536 && gaps[SAVE_POINTS - 2] <= 8192, "{at:?}");
        // Going back anywhere rereads at most as much again as follows it, or two steps.
        assert!(at.windows(2).all(|w| w[1] - w[0] <= (131072 - w[0]).max(8192)), "{at:?}");
        assert_eq!(least_useful(&[700]), 0);
        println!("{at:?}");
    }
}
