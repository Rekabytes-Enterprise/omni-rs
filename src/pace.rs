//! Decides how many tokens to guess ahead, from measured costs.
//!
//! A pass that checks one more token takes longer, mostly for the experts of
//! that token. A guess pays when the tokens it is likely to add are worth more
//! than the time it takes, at the current writing speed.

/// What to do with a guess.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    /// Don't check it, and guess no further.
    Drop,
    /// Check it, and guess no further.
    Last,
    /// Check it, and guess the token after it.
    More,
}

/// Bins of the MTP block's confidence.
const BINS: usize = 10;
/// Guesses a bin counts as having seen, right as often as their confidence says.
const PRIOR: f64 = 3.0;
/// How much of its past each average keeps per pass.
const KEEP: f64 = 0.98;
/// How fast a pause ends: the share of doubt lost per token.
const RETRY: f64 = 0.03;

#[derive(Debug, Clone)]
pub struct Pace {
    /// Per bin: guesses that turned out right, and all that were checked.
    bins: [(f64, f64); BINS],
    /// Average chance of a first guess and of a further one.
    chance: [f64; 2],
    /// Milliseconds per guess.
    guess: f64,
    /// Sums over passes for a line through (tokens, milliseconds):
    /// weight, tokens, time, tokens squared, tokens x time.
    line: [f64; 5],
    /// Recent tokens written and the milliseconds they took.
    speed: (f64, f64),
    /// This pass's guesses: their confidence, and the chance that all are right.
    confidence: Vec<f32>,
    reach: f64,
    /// Passes without a guess.
    pub idle: u64,
}

impl Default for Pace {
    fn default() -> Self {
        // Measured on rkb: 28 ms for one token, 45 for three.
        let mut line = [0.0; 5];
        for (n, ms) in [(1.0, 28.0), (3.0, 45.0)] {
            add(&mut line, n, ms, 4.0);
        }
        Self { bins: [(0.0, 0.0); BINS], chance: [0.8, 0.7], guess: 3.0, line, speed: (30.0, 30.0 * 25.0), confidence: vec![], reach: 1.0, idle: 0 }
    }
}

fn add(line: &mut [f64; 5], n: f64, ms: f64, weight: f64) {
    for (s, v) in line.iter_mut().zip([1.0, n, ms, n * n, n * ms]) {
        *s += weight * v;
    }
}

fn bin(p: f32) -> usize {
    ((p * BINS as f32) as usize).min(BINS - 1)
}

impl Pace {
    /// Milliseconds a pass takes for its first token and for each further one.
    fn costs(&self) -> (f64, f64) {
        let [w, n, t, nn, nt] = self.line;
        let slope = ((w * nt - n * t) / (w * nn - n * n).max(1e-9)).clamp(1.0, 40.0);
        ((t - slope * n) / w + slope, slope)
    }

    /// Tokens written per millisecond.
    fn rate(&self) -> f64 {
        self.speed.0 / self.speed.1
    }

    /// The chance that a guess of this confidence is right.
    fn chance_of(&self, p: f32) -> f64 {
        let (right, all) = self.bins[bin(p)];
        (PRIOR * p as f64 + right) / (PRIOR + all)
    }

    /// Whether making a guess is likely to pay.
    fn try_one(&self, chance: f64) -> bool {
        self.reach * chance > (self.costs().1 + self.guess) * self.rate()
    }

    /// Starts a pass. False if it should run without guesses.
    pub fn start(&mut self) -> bool {
        self.confidence.clear();
        self.reach = 1.0;
        let go = self.try_one(self.chance[0]);
        if !go {
            self.idle += 1;
            // Text changes, so doubt fades until a guess is tried again.
            self.chance.iter_mut().for_each(|c| *c += (1.0 - *c) * RETRY);
        }
        go
    }

    /// Judges a guess by the MTP block's confidence in it.
    pub fn judge(&mut self, p: f32) -> Verdict {
        let chance = self.chance_of(p);
        let mean = &mut self.chance[self.confidence.len().min(1)];
        *mean += (chance - *mean) * 0.1;
        if self.reach * chance <= self.costs().1 * self.rate() {
            // Nobody checks it, so let the evidence fade until one is checked again.
            let b = &mut self.bins[bin(p)];
            *b = (b.0 * KEEP, b.1 * KEEP);
            return Verdict::Drop;
        }
        self.reach *= chance;
        self.confidence.push(p);
        if self.try_one(self.chance[1]) { Verdict::More } else { Verdict::Last }
    }

    /// Notes how the pass went: `right` of its guesses were accepted, making
    /// `made` guesses took `guessing` ms, and checking them `checking` ms.
    pub fn done(&mut self, right: usize, made: usize, guessing: f64, checking: f64) {
        // Guesses after a wrong one say nothing.
        for (i, &p) in self.confidence.iter().take(right + 1).enumerate() {
            let b = &mut self.bins[bin(p)];
            *b = (b.0 * KEEP + (i < right) as u8 as f64, b.1 * KEEP + 1.0);
        }
        if made > 0 {
            self.guess += ((guessing / made as f64).min(3.0 * self.guess) - self.guess) * 0.05;
        }
        let n = 1.0 + self.confidence.len() as f64;
        let (one, more) = self.costs();
        // A pass that something held up shouldn't count for much.
        let ms = checking.min(2.0 * (one + more * (n - 1.0)));
        // The first figures stay as a faint anchor, for when every pass is alike.
        let anchor = Self::default().line.map(|v| v * 0.25 * (1.0 - KEEP));
        self.line.iter_mut().zip(anchor).for_each(|(s, a)| *s = *s * KEEP + a);
        add(&mut self.line, n, ms, 1.0);
        self.speed = (self.speed.0 * KEEP + 1.0 + right as f64, self.speed.1 * KEEP + guessing.min(100.0) + ms);
    }

    pub fn summary(&self) -> String {
        let (one, more) = self.costs();
        format!("{} passes without a guess; a pass takes {one:.1} ms and {more:.1} per guess it checks, a guess {:.1} ms", self.idle, self.guess)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes with guesses of confidence `p`, right with chance `truth`. Returns
    /// guesses per pass over the last 300 passes.
    fn play(pace: &mut Pace, p: f32, truth: f64, more: f64) -> f64 {
        let (mut seed, mut count) = (1u32, 0);
        for i in 0..600 {
            let (mut kept, mut made) = (0, 0);
            if pace.start() {
                while made < 3 {
                    made += 1;
                    match pace.judge(p) {
                        Verdict::Drop => break,
                        Verdict::Last => {
                            kept += 1;
                            break;
                        }
                        Verdict::More => kept += 1,
                    }
                }
            }
            let mut right = 0;
            while right < kept {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if (seed >> 8) as f64 / (1u32 << 24) as f64 >= truth {
                    break;
                }
                right += 1;
            }
            pace.done(right, made, 3.0 * made as f64, 25.0 + more * kept as f64);
            count += if i >= 300 { kept } else { 0 };
        }
        count as f64 / 300.0
    }

    #[test]
    fn good_guesses_go_deep_and_bad_ones_stop() {
        assert!(play(&mut Pace::default(), 0.97, 0.97, 7.0) > 2.5);
        // Sure of itself, but wrong most of the time.
        let mut p = Pace::default();
        let bad = play(&mut p, 0.9, 0.2, 7.0);
        assert!(bad < 0.25, "{bad}");
        // Better text brings the guesses back.
        assert!(play(&mut p, 0.97, 0.97, 7.0) > 2.0);
    }

    #[test]
    fn costly_checks_make_fewer_guesses() {
        let deep = play(&mut Pace::default(), 0.7, 0.7, 3.0);
        let shallow = play(&mut Pace::default(), 0.7, 0.7, 14.0);
        assert!(deep > shallow + 0.5, "{deep} and {shallow}");
    }

    #[test]
    fn learns_the_costs() {
        let mut p = Pace::default();
        for i in 0..400 {
            p.start();
            (0..i % 3).for_each(|_| assert_ne!(p.judge(0.99), Verdict::Drop));
            let n = p.confidence.len();
            p.done(n, n, 2.0 * n as f64, 20.0 + 5.0 * n as f64);
        }
        let (one, more) = p.costs();
        assert!((one - 20.0).abs() < 1.0 && (more - 5.0).abs() < 0.5 && (p.guess - 2.0).abs() < 0.3, "{one} {more} {}", p.guess);
    }
}
