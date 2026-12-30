//! `omni protect`: less power for the card, at every start of the PC. The RTX 3060 Ti
//! that Omni was made on dropped off the bus under load at full power.

use std::path::Path;
use std::process::Command;

use anyhow::{ensure, Context, Result};
use omni::settings::{CLOCK_SHARE, POWER_SHARE};

const SERVICE: &str = "omni-card-limit.service";

#[derive(clap::Args, Default)]
pub struct ProtectArgs {
    /// Power limit in watts. Default: a share of the card's normal limit that keeps most of the speed.
    #[arg(long, conflicts_with = "off")]
    watts: Option<u32>,
    /// Remove the limits.
    #[arg(long)]
    off: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Power {
    now: f64,
    normal: f64,
    least: f64,
    most: f64,
    /// The highest clock, in MHz.
    clock: u32,
}

impl Power {
    /// `None` for cards that don't let their limit be changed, as in many laptops.
    pub fn read() -> Option<Self> {
        parse(&query("power.limit,power.default_limit,power.min_limit,power.max_limit,clocks.max.graphics")?)
    }

    pub fn is_limited(&self) -> bool {
        self.now < self.normal - 1.0
    }

    pub fn now(&self) -> f64 {
        self.now
    }

    /// The power limit in watts and the highest clock in MHz.
    pub fn suggested(&self) -> (u32, u32) {
        let watts = (self.normal * POWER_SHARE).max(self.least).round() as u32;
        (watts, (self.clock as f64 * CLOCK_SHARE).round() as u32)
    }
}

fn parse(line: &str) -> Option<Power> {
    let f: Vec<f64> = line.split(',').map(|x| x.trim().parse().ok()).collect::<Option<_>>()?;
    let [now, normal, least, most, clock] = f[..] else { return None };
    (least < normal).then_some(Power { now, normal, least, most, clock: clock as u32 })
}

/// Asks `nvidia-smi` about the first card.
pub fn query(fields: &str) -> Option<String> {
    let out = Command::new("nvidia-smi").args(["--id=0", &format!("--query-gpu={fields}"), "--format=csv,noheader,nounits"]).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn unit(smi: &str, watts: u32, clock: u32) -> String {
    format!(
        "[Unit]
Description=Limit the graphics card to {watts} W and {clock} MHz for Omni

[Service]
Type=oneshot
RemainAfterExit=yes
# The driver may need a moment after the PC starts.
ExecStartPre=/bin/sh -c 'for i in $(seq 30); do {smi} -L >/dev/null 2>&1 && exit 0; sleep 2; done; exit 1'
# Without this, the driver forgets the limits when nothing uses the card.
ExecStart={smi} --id=0 -pm 1
ExecStart={smi} --id=0 -pl {watts}
ExecStart={smi} --id=0 -lgc 210,{clock}

[Install]
WantedBy=multi-user.target
"
    )
}

fn as_root(script: &str) -> Result<()> {
    println!("This changes the system, so it may ask for your password.");
    let ok = Command::new("sudo").args(["sh", "-ec", script]).status().context("running sudo")?.success();
    ensure!(ok, "The card's limits weren't changed.");
    Ok(())
}

pub fn protect(a: ProtectArgs) -> Result<()> {
    let p = Power::read().context("This card doesn't let its power limit be changed.")?;
    ensure!(Path::new("/run/systemd/system").exists(), "`omni protect` needs a Linux with systemd.");
    if a.off {
        let normal = p.normal;
        as_root(&format!("systemctl disable --now {SERVICE} 2>/dev/null || true; rm -f /etc/systemd/system/{SERVICE}; systemctl daemon-reload; nvidia-smi --id=0 -pl {normal}; nvidia-smi --id=0 -rgc"))?;
        println!("The card is back to {normal:.0} W.");
        return Ok(());
    }
    let (suggested, clock) = p.suggested();
    let watts = a.watts.unwrap_or(suggested);
    ensure!((p.least..=p.most).contains(&(watts as f64)), "This card allows {:.0} to {:.0} W.", p.least, p.most);
    let smi = String::from_utf8(Command::new("sh").args(["-c", "command -v nvidia-smi"]).output()?.stdout)?;
    let unit = unit(smi.trim(), watts, clock);
    as_root(&format!("cat >/etc/systemd/system/{SERVICE} <<'END'\n{unit}END\nsystemctl daemon-reload; systemctl enable {SERVICE}; systemctl restart {SERVICE}"))?;
    let now = Power::read().context("reading the new limit")?.now;
    ensure!((now - watts as f64).abs() < 1.0, "The card still says {now:.0} W. See: systemctl status {SERVICE}");
    println!("The card is limited to {watts} W and {clock} MHz, also after the PC starts again. To undo it: omni protect --off");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggests_limits_for_the_card() {
        let ti = parse("200.00, 200.00, 100.00, 200.00, 2100").unwrap();
        assert_eq!((ti.suggested(), ti.is_limited()), ((140, 1600), false));
        assert!(parse("140.00, 200.00, 100.00, 200.00, 2100").unwrap().is_limited());
        // The share would be below what this card allows.
        assert_eq!(parse("130, 130, 100, 130, 2100").unwrap().suggested().0, 100);
        assert_eq!(parse("[N/A], [N/A], [N/A], [N/A], 2100"), None);
    }
}
