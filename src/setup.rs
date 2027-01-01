//! `omni setup` and `omni start`, for people who don't want to know Omni's options.
//!
//! `setup` checks the PC, downloads the models that the user picks, tests them and adds Omni to coding tools. `start` picks the options of
//! `omni serve` for this PC.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use omni::settings::{BEST_RAM_GB, DRIVER, FULL_VRAM_GB, INKLING_MTP, INKLING_NAME, LEAST_RAM_GB, LEAST_VRAM_GB, LONGEST_ANSWER, LONGEST_TEXT, MODEL_NAME, PORT, SMALL_CARD_TEXT};
use serde_json::{json, Value};

use crate::protect::{self, Power, ProtectArgs};

/// A model that `setup` can download.
struct Kit {
    /// What apps call it.
    name: &'static str,
    title: &'static str,
    folder: &'static str,
    /// Its folder's key in `config.json`.
    key: &'static str,
    /// A fixed version of the files, so that their sums stay right.
    source: &'static str,
    /// The first one is the file that `omni serve` opens.
    parts: &'static [Part],
    /// The one of them that reads pictures.
    images: &'static str,
}

/// The first one is loaded first.
const KITS: [Kit; 2] = [
    Kit {
        name: MODEL_NAME,
        title: "Qwen4-35B-A3B",
        folder: "qwen4-35b-a3b",
        key: "models",
        source: "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd686ae33d406931faf76db98fc6cb9c06",
        parts: &QWEN4,
        images: QWEN4_IMAGES,
    },
    Kit {
        name: INKLING_NAME,
        title: "Inkling 2 Mini",
        folder: "inkling-2-mini",
        key: "inkling",
        source: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1",
        parts: &INKLING,
        images: INKLING_IMAGES,
    },
];

impl Kit {
    fn bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.bytes).sum()
    }

    fn is_in(&self, dir: &Path) -> bool {
        self.parts.iter().all(|p| size(&dir.join(p.name)) == p.bytes)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, clap::ValueEnum)]
enum Choice {
    Qwen4,
    Inkling,
    Both,
}

impl Choice {
    fn kits(self) -> Vec<&'static Kit> {
        let all: Vec<&'static Kit> = KITS.iter().collect();
        match self {
            Self::Qwen4 => all[..1].to_vec(),
            Self::Inkling => all[1..].to_vec(),
            Self::Both => all,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "" | "1" => Some(Self::Qwen4),
            "2" => Some(Self::Inkling),
            "3" => Some(Self::Both),
            _ => None,
        }
    }
}

struct Part {
    name: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const QWEN4: [Part; 5] = [
    Part { name: "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", bytes: 10_948_032, sha256: "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c" },
    Part { name: "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", bytes: 27_989_660_224, sha256: "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634" },
    Part { name: "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", bytes: 4_897_230_240, sha256: "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7" },
    Part { name: "mtp-Qwen4-35B-A3B-Q4_0.gguf", bytes: 1_087_188_640, sha256: "a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57" },
    Part { name: QWEN4_IMAGES, bytes: 614_194_208, sha256: "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491" },
];
const QWEN4_IMAGES: &str = "mmproj-Qwen4-35B-A3B-Q8_0.gguf";

const INKLING: [Part; 3] = [
    Part { name: "Inkling-2-Mini-UD-Q4_K_M.gguf", bytes: 16_610_544_608, sha256: "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae" },
    Part { name: INKLING_MTP, bytes: 635_801_416, sha256: "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2" },
    Part { name: INKLING_IMAGES, bytes: 639_348_160, sha256: "3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f" },
];
const INKLING_IMAGES: &str = "mmproj-F16.gguf";
/// Where INKLING_MTP comes from: only the model's maker has it.
const INKLING_MAKER: &str = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c";

/// Disk space to leave free, for saved chats.
const SPARE_DISK: u64 = 5_000_000_000;

#[derive(clap::Args)]
pub struct SetupArgs {
    /// The model to install, instead of the question. With --yes, it is Qwen4 when this isn't given.
    #[arg(long, value_enum)]
    model: Option<Choice>,
    /// Folder for the model files. Files that are already there aren't downloaded again.
    #[arg(long, value_name = "FOLDER")]
    dir: Option<PathBuf>,
    /// Say yes to every question.
    #[arg(long)]
    yes: bool,
}

#[derive(clap::Args)]
pub struct StartArgs {
    #[arg(long, default_value_t = PORT)]
    port: u16,
    /// Address to listen on. 0.0.0.0 lets other devices connect; set --api-key too.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Require this key as "Authorization: Bearer KEY".
    #[arg(long)]
    api_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
struct Card {
    name: String,
    driver: u32,
    bytes: u64,
}

/// `serve` options for this PC.
#[derive(Debug, PartialEq)]
struct Sizes {
    vram_gb: f64,
    ctx: usize,
    stream_gb: u32,
    /// What won't be as good as on a larger PC.
    warnings: Vec<String>,
}

/// Picks the sizes, or says why the PC can't run the model. docs/benchmark.md has the speeds with less memory.
fn sizes(card: &Card, ram: u64) -> Result<Sizes> {
    let (vram, ram_gb) = (card.bytes as f64 / 1e9, ram as f64 / 1e9);
    ensure!(card.driver >= DRIVER, "The NVIDIA driver is version {}. Omni needs {DRIVER} or newer. Update the driver, then try again.", card.driver);
    ensure!(vram >= LEAST_VRAM_GB as f64, "The {} has {vram:.1} GB of memory. Omni needs a card with {LEAST_VRAM_GB} GB or more.", card.name);
    ensure!(sold_ram(ram) >= LEAST_RAM_GB, "This PC has {} GB of RAM. Omni needs {LEAST_RAM_GB} GB or more, and {BEST_RAM_GB} GB is best.", sold_ram(ram));
    let mut warnings = vec![];
    let small_card = vram < FULL_VRAM_GB as f64;
    if small_card {
        warnings.push(format!("The card has less than {FULL_VRAM_GB} GB, so chats can be {SMALL_CARD_TEXT} tokens long instead of {LONGEST_TEXT}."));
    }
    let low_ram = ram_gb < 23.0;
    if low_ram {
        warnings.push(format!("With {} GB of RAM, Omni often reads from the SSD. Expect less than half the speed, and close other big programs.", sold_ram(ram)));
    }
    // The rest is for CUDA and for reading pictures.
    let vram_gb = ((vram - 0.38) * 100.0).floor() / 100.0;
    Ok(Sizes { vram_gb, ctx: if small_card { SMALL_CARD_TEXT } else { LONGEST_TEXT }, stream_gb: if low_ram { 4 } else { 8 }, warnings })
}

/// Reads a line of `nvidia-smi --query-gpu=name,driver_version,memory.total`.
fn parse_card(line: &str) -> Option<Card> {
    let mut f = line.rsplitn(3, ',').map(str::trim);
    let mib: u64 = f.next()?.parse().ok()?;
    let driver = f.next()?.split('.').next()?.parse().ok()?;
    Some(Card { name: f.next()?.to_string(), driver, bytes: mib << 20 })
}

fn card() -> Result<Card> {
    let out = Command::new("nvidia-smi").args(["--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]).output();
    let text = out.ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
    // The engine uses the first card.
    text.as_deref().and_then(|t| parse_card(t.lines().next()?)).context("No working NVIDIA card found. Omni needs one, with its driver installed (`nvidia-smi` must work).")
}

fn ram() -> Result<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").context("reading /proc/meminfo")?;
    let kib = info.lines().find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
    Ok(kib.context("no MemTotal in /proc/meminfo")? * 1024)
}

/// RAM as it is sold: Linux keeps a part for itself, so 32 GB shows as 31.
fn sold_ram(bytes: u64) -> u64 {
    bytes.div_ceil(2 << 30) * 2
}

fn free_disk(dir: &Path) -> Result<u64> {
    let path = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes())?;
    // SAFETY: statvfs only writes the struct it is given, and the path ends in a NUL.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    ensure!(unsafe { libc::statvfs(path.as_ptr(), &mut s) } == 0, "asking for the free space of {}: {}", dir.display(), std::io::Error::last_os_error());
    Ok(s.f_bavail * s.f_frsize)
}

fn home() -> Result<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from).context("HOME isn't set")
}

/// The folder for everything of Omni. `install.sh` uses it too.
fn omni_dir() -> Result<PathBuf> {
    Ok(home()?.join(".omni"))
}

/// Remembers the folder that `setup` used.
fn note() -> Result<PathBuf> {
    Ok(omni_dir()?.join("config.json"))
}

/// What `note` holds.
fn noted() -> Result<Value> {
    match std::fs::read_to_string(note()?) {
        Ok(text) => serde_json::from_str(&text).with_context(|| format!("reading {}", note().unwrap_or_default().display())),
        Err(_) => Ok(json!({})),
    }
}

fn model_dir(k: &Kit) -> Result<PathBuf> {
    match noted()?[k.key].as_str() {
        Some(d) => Ok(d.into()),
        None => Ok(omni_dir()?.join("models").join(k.folder)),
    }
}

/// The models on this PC, with their folders.
fn installed() -> Result<Vec<(&'static Kit, PathBuf)>> {
    let all = KITS.iter().map(|k| Ok((k, model_dir(k)?))).collect::<Result<Vec<_>>>()?;
    Ok(all.into_iter().filter(|(k, d)| k.is_in(d)).collect())
}

fn write_json(path: &Path, v: &Value) -> Result<()> {
    std::fs::create_dir_all(path.parent().context("a file without a folder")?)?;
    let new = path.with_extension("json.new");
    std::fs::write(&new, format!("{v:#}\n")).with_context(|| format!("writing {}", new.display()))?;
    if path.exists() {
        std::fs::set_permissions(&new, std::fs::metadata(path)?.permissions())?;
    }
    std::fs::rename(&new, path).with_context(|| format!("replacing {}", path.display()))
}

fn ask(question: &str, yes: bool) -> Result<bool> {
    if yes {
        return Ok(true);
    }
    ensure!(std::io::stdin().is_terminal(), "`omni setup` asks questions. Run it in a terminal, or add --yes.");
    print!("{question} [Y/n] ");
    std::io::stdout().flush()?;
    let mut s = String::new();
    // Nothing at all is Ctrl+D, which isn't a yes.
    let read = std::io::stdin().read_line(&mut s)?;
    Ok(read > 0 && matches!(s.trim().to_lowercase().as_str(), "" | "y" | "yes"))
}

/// Asks which models to install.
fn choose() -> Result<Choice> {
    ensure!(std::io::stdin().is_terminal(), "`omni setup` asks questions. Run it in a terminal, or add --yes.");
    println!("Which model do you want?\n");
    for (i, k) in KITS.iter().enumerate() {
        let note = if k.is_in(&model_dir(k)?) { "installed" } else { "" };
        println!("  {}  {:<16}{:>8}  {note}", i + 1, k.title, gb(k.bytes()));
    }
    println!("  3  {:<16}{:>8}\n", "Both", gb(KITS.iter().map(Kit::bytes).sum()));
    loop {
        print!("Type 1, 2 or 3 [1] ");
        std::io::stdout().flush()?;
        let mut s = String::new();
        ensure!(std::io::stdin().read_line(&mut s)? > 0, "No model was chosen.");
        if let Some(c) = Choice::parse(&s) {
            println!();
            return Ok(c);
        }
    }
}

fn size(p: &Path) -> u64 {
    std::fs::metadata(p).map_or(0, |m| m.len())
}

fn partial(dir: &Path, p: &Part) -> PathBuf {
    dir.join(format!("{}.part", p.name))
}

/// Bytes that are still to come.
fn missing(k: &Kit, dir: &Path) -> u64 {
    k.parts.iter().filter(|p| size(&dir.join(p.name)) != p.bytes).map(|p| p.bytes.saturating_sub(size(&partial(dir, p)))).sum()
}

fn is_right(path: &Path, p: &Part) -> Result<bool> {
    let out = Command::new("sha256sum").arg("--").arg(path).output().context("running sha256sum")?;
    ensure!(out.status.success(), "reading {}: {}", path.display(), String::from_utf8_lossy(&out.stderr).trim());
    // A name with odd characters makes the line start with a backslash.
    Ok(String::from_utf8_lossy(&out.stdout).trim_start_matches('\\').starts_with(p.sha256))
}

fn download(dir: &Path, k: &Kit, p: &Part) -> Result<()> {
    let part = partial(dir, p);
    for attempt in 0.. {
        if size(&part) >= p.bytes {
            break;
        }
        let before = size(&part);
        let ok = Command::new("curl")
            .args(["--fail", "--location", "--progress-bar", "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "60", "--continue-at", "-", "--output"])
            .arg(&part)
            .arg(format!("{}/{}", if p.name == INKLING_MTP { INKLING_MAKER } else { k.source }, p.name))
            .status()
            .context("running curl")?
            .success();
        if !ok {
            // Tries that got further don't count against the limit.
            ensure!(attempt < 5 || size(&part) > before, "The download stopped. Run `omni setup` again to go on from here.");
            println!("  The connection broke. Trying again in 5 seconds.");
            std::thread::sleep(Duration::from_secs(5));
        }
    }
    if !is_right(&part, p)? {
        std::fs::remove_file(&part).ok();
        bail!("{} was damaged on the way, so it was deleted. Run `omni setup` again.", p.name);
    }
    std::fs::rename(&part, dir.join(p.name)).with_context(|| format!("naming {}", p.name))
}

fn gb(bytes: u64) -> String {
    if bytes < 100_000_000 { format!("{} MB", bytes.div_ceil(1_000_000)) } else { format!("{:.1} GB", bytes as f64 / 1e9) }
}

pub fn setup(a: SetupArgs) -> Result<()> {
    let (card, ram) = (card()?, ram()?);
    println!("Card   {}, {:.0} GB", card.name, card.bytes as f64 / (1u64 << 30) as f64);
    println!("RAM    {} GB", sold_ram(ram));
    let sizes = sizes(&card, ram)?;

    println!();
    for w in &sizes.warnings {
        println!("Note: {w}\n");
    }

    let choice = match a.model {
        Some(c) => c,
        None if a.yes => Choice::Qwen4,
        None => choose()?,
    };
    let given = a.dir.map(std::path::absolute).transpose()?;
    let kits = choice.kits().into_iter().map(|k| Ok((k, given.clone().map_or_else(|| model_dir(k), Ok)?))).collect::<Result<Vec<_>>>()?;
    let mut needs = 0;
    for (k, dir) in &kits {
        std::fs::create_dir_all(dir).with_context(|| format!("making the folder {}", dir.display()))?;
        let (more, free) = (missing(k, dir), free_disk(dir)?);
        needs += more;
        println!("Disk   {} free in {}", gb(free), dir.display());
        // The folders are mostly on the same disk, so it must have room for all so far.
        ensure!(more == 0 || free >= needs + SPARE_DISK, "The download needs {}, plus 5 GB for chats. Free some space, or use another disk: omni setup --dir FOLDER", gb(needs));
    }
    let titles = kits.iter().map(|(k, _)| k.title).collect::<Vec<_>>().join(" and ");
    if needs > 0 && !ask(&format!("Download {titles} ({})?", gb(needs)), a.yes)? {
        println!("Nothing was downloaded.");
        return Ok(());
    }
    for (k, dir) in &kits {
        for (i, p) in k.parts.iter().enumerate() {
            let (path, of) = (dir.join(p.name), format!("file {} of {}: {}", i + 1, k.parts.len(), p.name));
            if size(&path) == p.bytes {
                println!("Checking {of}");
                ensure!(is_right(&path, p)?, "{} is damaged. Delete it and run `omni setup` again.", path.display());
            } else {
                ensure!(!path.exists(), "{} isn't the file Omni expects. Move it away and run `omni setup` again.", path.display());
                println!("Downloading {of} ({})", gb(p.bytes));
                download(dir, k, p)?;
            }
        }
        // The other model's folder stays noted.
        let mut v = noted()?;
        v[k.key] = json!(dir);
        write_json(&note()?, &v)?;
    }

    limit_power(a.yes)?;
    let mut link = None;
    for (k, _) in &kits {
        println!("\nStarting {} for a test. This can take a minute.", k.title);
        let (speed, l) = test(k)?;
        println!("It works. It answered 17 + 25 = 42 at {speed:.0} tokens per second.");
        link = l.or(link);
    }
    if let Some(link) = link {
        println!("{}", about_link(link));
    }
    connect(&sizes, a.yes)?;
    // The installer's folder is often only in PATH after the next login.
    let found = std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d.join("omni").exists()));
    let command = if found { "omni".into() } else { std::env::current_exe()?.display().to_string() };
    println!("\nOmni is ready. Start it with:\n\n  {command} start\n");
    let names: Vec<&str> = installed()?.iter().map(|(k, _)| k.name).collect();
    if names.len() > 1 {
        println!("Pick the model in your app: {}. Omni changes to it by itself, which takes up to half a minute.\n", names.join(" or "));
    }
    Ok(())
}

/// Offers to limit the card's power before the first test loads it.
fn limit_power(yes: bool) -> Result<()> {
    let Some(p) = Power::read() else { return Ok(()) };
    if p.is_limited() {
        println!("\nThe card's power is already limited to {:.0} W.", p.now());
        return Ok(());
    }
    if yes {
        println!("\nThe card can use its full power. To limit it, run: omni protect");
        return Ok(());
    }
    let (watts, clock) = p.suggested();
    println!("\nOmni can keep the card busy for hours. The card that Omni was made on shut off under that load until its power was limited.");
    if ask(&format!("Limit the card from {:.0} W to {watts} W, and to {clock} MHz?", p.now()), false)? {
        if let Err(e) = protect::protect(ProtectArgs::default()) {
            println!("{e:#}\nSetup goes on without it. To try again later: omni protect");
        }
    }
    Ok(())
}

/// PCIe generation and lanes in use, then the most that the card and the PC support.
type Link = [u32; 4];

fn parse_link(line: &str) -> Option<Link> {
    let f: Vec<u32> = line.split(',').map(|x| x.trim().parse().ok()).collect::<Option<_>>()?;
    f.try_into().ok()
}

fn about_link([gen, lanes, best_gen, best_lanes]: Link) -> String {
    let mut s = format!("The card's link to the PC is PCIe {gen}.0 x{lanes}.");
    if gen < best_gen || lanes < best_lanes {
        s += &format!(" It could be {best_gen}.0 x{best_lanes}, which is faster. Check that the card sits firmly in the main slot, without an extension cable.");
    }
    s
}

/// Stops the test server however the test ends.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        self.0.kill().ok();
        self.0.wait().ok();
    }
}

fn curl_json(args: &[&str]) -> Option<Value> {
    let out = Command::new("curl").args(["--silent", "--fail", "--noproxy", "*", "--max-time", "120"]).args(args).output().ok()?;
    out.status.success().then(|| serde_json::from_slice(&out.stdout).ok())?
}

/// Asks the model a question. Gives its writing speed, and the card's link while it writes:
/// a card at rest slows its link down.
fn test(k: &Kit) -> Result<(f64, Option<Link>)> {
    let port = std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let log = std::env::temp_dir().join(format!("omni-setup-{}.log", std::process::id()));
    let file = std::fs::File::create(&log)?;
    let child = Command::new(std::env::current_exe()?).args(["start", "--port", &port.to_string()]).stdin(Stdio::null()).stdout(file.try_clone()?).stderr(file).spawn();
    let mut server = Server(child.context("starting the server")?);
    let failed = |what: &str| {
        let text = std::fs::read_to_string(&log).unwrap_or_default();
        let last: Vec<&str> = text.lines().rev().take(8).collect();
        anyhow::anyhow!("{what}\n{}\nThe whole log is in {}", last.into_iter().rev().collect::<Vec<_>>().join("\n"), log.display())
    };
    let url = format!("http://127.0.0.1:{port}/v1");
    let start = Instant::now();
    while curl_json(&[&format!("{url}/models")]).is_none() {
        if server.0.try_wait()?.is_some() {
            return Err(failed("The model didn't start:"));
        }
        if start.elapsed() > Duration::from_secs(600) {
            return Err(failed("The model didn't start in 10 minutes:"));
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    let chat = |question: &str, limit: usize| {
        let body = json!({ "model": k.name, "messages": [{ "role": "user", "content": question }], "max_tokens": limit, "temperature": 0, "reasoning_effort": "none" });
        curl_json(&["-H", "Content-Type: application/json", "-d", &body.to_string(), &format!("{url}/chat/completions")])
    };
    let sum = chat("What is 17 + 25? Reply with the number only.", 300).ok_or_else(|| failed("The model didn't answer:"))?;
    if !sum["choices"][0]["message"]["content"].as_str().unwrap_or("").contains("42") {
        return Err(failed("The model gave a wrong answer to 17 + 25, so something is wrong with this setup:"));
    }
    // The first answer is slow, because the experts it needs come from the disk.
    chat("Write a Python class for a queue.", 200).ok_or_else(|| failed("The model stopped answering:"))?;
    let start = Instant::now();
    let link = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(1));
        parse_link(&protect::query("pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max")?)
    });
    let code = chat("Write a Python class for a stack, with push, pop and peek.", 200).ok_or_else(|| failed("The model stopped answering:"))?;
    let speed = code["usage"]["completion_tokens"].as_f64().unwrap_or(0.0) / start.elapsed().as_secs_f64();
    std::fs::remove_file(&log).ok();
    Ok((speed, link.join().ok().flatten()))
}

/// Offers to add Omni to the coding tools that this PC has.
fn connect(s: &Sizes, yes: bool) -> Result<()> {
    let home = home()?;
    let url = format!("http://127.0.0.1:{PORT}/v1");
    let kits = installed()?;
    let input = json!(["text", "image"]);
    let title = |k: &Kit| if k.name == MODEL_NAME { "Omni Qwen4 35B".to_string() } else { format!("Omni {}", k.title) };
    let levels = |k: &Kit| {
        if k.name == MODEL_NAME {
            json!({ "off": "none", "minimal": null, "low": "low", "medium": "medium", "high": null, "max": "max" })
        } else {
            json!({ "off": "none", "minimal": "minimal", "low": "low", "medium": "medium", "high": "high", "max": "max" })
        }
    };
    let for_pi = |k: &Kit| {
        json!({
            "id": k.name, "name": title(k), "reasoning": true, "input": input, "thinkingLevelMap": levels(k),
            "contextWindow": s.ctx, "maxTokens": LONGEST_ANSWER, "compat": { "supportsReasoningEffort": true }
        })
    };
    let for_opencode = |k: &Kit| {
        json!({
            "name": title(k), "attachment": true, "tool_call": true, "modalities": { "input": input, "output": ["text"] },
            "limit": { "context": s.ctx, "output": LONGEST_ANSWER }
        })
    };
    let pi = json!({ "name": "Omni", "baseUrl": url, "api": "openai-completions", "apiKey": "none", "models": kits.iter().map(|(k, _)| for_pi(k)).collect::<Vec<_>>() });
    let opencode = json!({
        "npm": "@ai-sdk/openai-compatible", "name": "Omni", "options": { "baseURL": url },
        "models": kits.iter().map(|(k, _)| (k.name.to_string(), for_opencode(k))).collect::<serde_json::Map<_, _>>()
    });
    let tools = [
        ("Pi", home.join(".pi/agent"), "models.json", "providers", pi),
        ("OpenCode", home.join(".config/opencode"), "opencode.json", "provider", opencode),
    ];
    for (tool, dir, file, key, entry) in tools {
        if !dir.is_dir() {
            continue;
        }
        let commented = dir.join(format!("{file}c"));
        let path = if commented.exists() { commented } else { dir.join(file) };
        let old = std::fs::read_to_string(&path).unwrap_or_else(|_| "{}".into());
        // A file with comments isn't JSON, and writing it back would lose them.
        let new = serde_json::from_str(&old).ok().and_then(|v| with_entry(v, key, &entry));
        match new {
            Some(None) => println!("{tool} already has Omni."),
            Some(Some(v)) => {
                if ask(&format!("Add Omni to {tool}?"), yes)? {
                    if path.exists() {
                        std::fs::copy(&path, path.with_extension("before-omni"))?;
                    }
                    write_json(&path, &v)?;
                    println!("Added to {}", path.display());
                }
            }
            None => println!("To use Omni in {tool}, add this under \"{key}\" in {}:\n\n\"omni\": {entry:#}\n", path.display()),
        }
    }
    Ok(())
}

/// The settings with Omni added under `key`, or with the models that its entry there lacks: `Some(None)` when nothing is
/// missing, `None` when they don't have the expected form.
fn with_entry(mut settings: Value, key: &str, entry: &Value) -> Option<Option<Value>> {
    let list = settings.as_object_mut()?.entry(key).or_insert_with(|| json!({})).as_object_mut()?;
    if let Some(old) = list.get_mut("omni") {
        let mut added = false;
        match (&mut old["models"], &entry["models"]) {
            (Value::Array(old), Value::Array(new)) => {
                for m in new {
                    if !old.iter().any(|o| o["id"] == m["id"]) {
                        old.push(m.clone());
                        added = true;
                    }
                }
            }
            (Value::Object(old), Value::Object(new)) => {
                for (name, m) in new {
                    if !old.contains_key(name) {
                        old.insert(name.clone(), m.clone());
                        added = true;
                    }
                }
            }
            _ => {}
        }
        return Some(added.then_some(settings));
    }
    list.insert("omni".into(), entry.clone());
    Some(Some(settings))
}

/// The arguments of `omni serve` for this PC.
pub fn start(a: StartArgs) -> Result<Vec<String>> {
    let kits = installed()?;
    ensure!(!kits.is_empty(), "The model isn't installed yet. Run `omni setup` first.");
    let s = sizes(&card()?, ram()?)?;
    let file = |dir: &Path, name: &str| dir.join(name).to_str().map(String::from).context("the model folder's name isn't UTF-8");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(4);
    let mut args: Vec<String> = ["omni", "serve", "--gpu", "--kv8", "--park-gb", "2", "--mtp", "--mtp-depth", "2"].map(String::from).into();
    for (k, dir) in &kits {
        args.push(format!("{}={}", k.name, file(dir, k.parts[0].name)?));
        args.push(format!("--images={}", file(dir, k.images)?));
    }
    args.extend([format!("--host={}", a.host), format!("--port={}", a.port), format!("--threads={threads}")]);
    args.extend([format!("--vram-gb={}", s.vram_gb), format!("--ctx={}", s.ctx), format!("--stream-gb={}", s.stream_gb)]);
    args.extend(a.api_key.map(|k| format!("--api-key={k}")));
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_sizes_for_the_pc() {
        let card = |line: &str| parse_card(line).unwrap();
        let ti = card("NVIDIA GeForce RTX 3060 Ti, 580.196.07, 8192");
        assert_eq!(ti, Card { name: "NVIDIA GeForce RTX 3060 Ti".into(), driver: 580, bytes: 8192 << 20 });
        assert_eq!(sizes(&ti, 33_000_000_000).unwrap(), Sizes { vram_gb: 8.2, ctx: 131072, stream_gb: 8, warnings: vec![] });
        let six = sizes(&card("RTX 2060, 550.54, 6144"), 33_000_000_000).unwrap();
        assert_eq!((six.vram_gb, six.ctx, six.warnings.len()), (6.06, 65536, 1));
        let little = sizes(&ti, 16_600_000_000).unwrap();
        assert_eq!((little.stream_gb, little.warnings.len()), (4, 1));
        assert!(sizes(&ti, 8_000_000_000).is_err());
        assert!(sizes(&card("GTX 1650, 580.1, 4096"), 33_000_000_000).is_err());
        assert!(sizes(&card("RTX 3060 Ti, 535.183.01, 8192"), 33_000_000_000).unwrap_err().to_string().contains("driver"));
        assert!(parse_card("[N/A]").is_none());
    }

    #[test]
    fn tells_when_the_link_is_slow() {
        assert_eq!(about_link(parse_link("4, 16, 4, 16").unwrap()), "The card's link to the PC is PCIe 4.0 x16.");
        assert!(about_link(parse_link("3, 4, 4, 16").unwrap()).contains("could be 4.0 x16"));
        assert_eq!(parse_link("[N/A], 16, 4, 16"), None);
    }

    #[test]
    fn adds_omni_to_settings_once() {
        let entry = json!({ "name": "Omni" });
        let old = json!({ "theme": "dark", "providers": { "mine": { "x": 1 } } });
        let new = with_entry(old, "providers", &entry).unwrap().unwrap();
        assert_eq!(new, json!({ "theme": "dark", "providers": { "mine": { "x": 1 }, "omni": { "name": "Omni" } } }));
        assert_eq!(with_entry(new, "providers", &entry), Some(None));
        assert_eq!(with_entry(json!({}), "providers", &entry).unwrap().unwrap()["providers"]["omni"], entry);
        assert_eq!(with_entry(json!([]), "providers", &entry), None);
        // A second model joins the first one, whose settings stay as the user left them.
        let list = |models: Value| json!({ "providers": { "omni": { "name": "Mine", "models": models } } });
        let both = json!({ "models": [{ "id": "a", "x": 1 }, { "id": "b" }] });
        let new = with_entry(list(json!([{ "id": "a", "x": 2 }])), "providers", &both).unwrap().unwrap();
        assert_eq!(new, list(json!([{ "id": "a", "x": 2 }, { "id": "b" }])));
        assert_eq!(with_entry(new, "providers", &both), Some(None));
        let new = with_entry(list(json!({ "a": 2 })), "providers", &json!({ "models": { "a": 1, "b": 3 } })).unwrap().unwrap();
        assert_eq!(new, list(json!({ "a": 2, "b": 3 })));
    }

    #[test]
    fn a_choice_names_its_models() {
        let names = |s: &str| Choice::parse(s).map(|c| c.kits().iter().map(|k| k.name).collect::<Vec<_>>());
        assert_eq!(names("\n").unwrap(), [MODEL_NAME]);
        assert_eq!(names(" 2 ").unwrap(), [INKLING_NAME]);
        assert_eq!(names("3").unwrap(), [MODEL_NAME, INKLING_NAME]);
        assert!(names("4").is_none() && names("qwen").is_none());
    }
}
