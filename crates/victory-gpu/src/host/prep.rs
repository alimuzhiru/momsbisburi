//! The submitting thread's preparing split finer than the frame line's
//! "preparing per frame" does it, and what stands around it
//! (`VICTORY_PREP_BREAKDOWN=1`; off by default, then nothing here reads a
//! clock).
//!
//! Why: in the opening and in the house (runs ct-base-a, hs-base-a,
//! 2026-11-28) the submitting thread worked 60-66 ms of a 64-69 ms frame.
//! The draws are not translated there: with `VICTORY_THIN=1` the list calls
//! are translated by eight threads of ours (220-280 ms of processor time a
//! frame, all of them), and the submitting thread only prepares what they
//! made. Of its preparing the refreshes, the write-watch asking and the copies
//! in the card's memory are copies; what is left, some 15-25 ms, is spread
//! over the planning of steps done on the card (5-6 ms), the walk over the
//! lists' steps that is not a refresh (about 6 ms), the title's bytes under
//! flights' writes (2-6 ms) and the sending (2 ms), none of it split further.
//! This says where inside those it goes, and whether the threads that
//! translate would be next in the way once the submitting thread does less:
//! how long it stood at a submission whose lists were still being translated,
//! and how far behind the title's submit call the translations were done.
//!
//! The clocks: one reading where the kind of step changes in the walk over
//! the lists' steps (not two a step), a few a submission elsewhere. With
//! the switch on, some 0.5-1 ms a frame more on the submitting thread.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Whether the finer split is kept (`VICTORY_PREP_BREAKDOWN=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PREP_BREAKDOWN"))
}

/// The steps done on the card planned (`card_steps`): the flights' ranges
/// copied out of the line and the steps looked at against them; what each
/// step does; the plan; what holds the bytes read (the flights' writers,
/// the host copies, the pages mapped, where a fill goes); our list (its
/// refreshes, the copies recorded); the slots pointed at our buffer.
pub(crate) const PLAN_LOOK: usize = 0;
pub(crate) const PLAN_DOES: usize = 1;
pub(crate) const PLAN_PLAN: usize = 2;
pub(crate) const PLAN_HOLD: usize = 3;
pub(crate) const PLAN_LIST: usize = 4;
pub(crate) const PLAN_SLOTS: usize = 5;
/// The walk over the lists' steps (`HostList::run_deferred`), by kind: in
/// the order of [`step_kind`].
pub(crate) const STEPS: usize = 6;
const KINDS: usize = 9;
/// The lists' preludes (and the uploads decided for them).
pub(crate) const PRELUDES: usize = STEPS + KINDS;
/// After the walk: the fills left, the last flush, the asking's end.
pub(crate) const LAST: usize = PRELUDES + 1;
/// What shaders may write: the views they pick, the declared ranges.
pub(crate) const DECLARED: usize = LAST + 1;
/// The copies in the card's memory (`Host::card_before`): what changed on
/// their CPU side; those whose bytes from before are made whole; the sends
/// taken out of the CPU sides; the list that sends and hashes; the rest
/// (the compare after the lists, the plan).
pub(crate) const CARD_DIRTY: usize = DECLARED + 1;
pub(crate) const CARD_WHOLE: usize = CARD_DIRTY + 1;
pub(crate) const CARD_TAKE: usize = CARD_WHOLE + 1;
pub(crate) const CARD_LIST: usize = CARD_TAKE + 1;
pub(crate) const CARD_REST: usize = CARD_LIST + 1;
const N: usize = CARD_REST + 1;

/// Since the last frame line: nanoseconds, and how many (steps of a kind,
/// steps planned, else calls).
static NS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static COUNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) fn add(i: usize, ns: u64, count: u64) {
    NS[i].fetch_add(ns, Ordering::Relaxed);
    COUNT[i].fetch_add(count, Ordering::Relaxed);
}

/// Laps of one piece of work, each counted into its part. Without the
/// switch no clock is read.
pub(crate) struct Laps(Option<Instant>);

impl Laps {
    pub(crate) fn begin() -> Laps {
        Laps(on().then(Instant::now))
    }

    /// What came since the last lap was part `i`.
    pub(crate) fn lap(&mut self, i: usize) {
        self.lap_of(i, 1);
    }

    /// As [`Laps::lap`], of `count` things.
    pub(crate) fn lap_of(&mut self, i: usize, count: u64) {
        if let Some(at) = &mut self.0 {
            let now = Instant::now();
            add(i, (now - *at).as_nanos() as u64, count);
            *at = now;
        }
    }
}

/// The kind of a step for the walk's split: a title's buffer copy, a fill of
/// upload memory, a copy at its place in a list, a refresh noted, a step of
/// ours that may write title memory, one on host memory, a range given to
/// shaders (with its copy's refresh first), a texture, a plane.
pub(super) fn step_kind(step: &super::Step) -> usize {
    use super::Step;
    match step {
        Step::Copy(..) => 0,
        Step::Fill(..) => 1,
        Step::Placed(..) => 2,
        Step::Refresh(..) => 3,
        Step::Run(..) => 4,
        Step::Host(..) => 5,
        Step::GpuWrite(..) => 6,
        Step::Texture(..) => 7,
        Step::Plane(..) => 8,
    }
}

/// The walk's clock: read where the kind of step changes, the time since
/// counted for the kind before.
pub(crate) struct Walk {
    at: Option<Instant>,
    kind: usize,
    counts: [u64; KINDS],
}

impl Walk {
    pub(crate) fn begin() -> Walk {
        Walk {
            at: on().then(Instant::now),
            kind: 0,
            counts: [0; KINDS],
        }
    }

    pub(crate) fn enter(&mut self, kind: usize) {
        let Some(at) = &mut self.at else { return };
        self.counts[kind] += 1;
        if kind != self.kind {
            let now = Instant::now();
            NS[STEPS + self.kind].fetch_add((now - *at).as_nanos() as u64, Ordering::Relaxed);
            (*at, self.kind) = (now, kind);
        }
    }
}

impl Drop for Walk {
    fn drop(&mut self) {
        let Some(at) = self.at else { return };
        NS[STEPS + self.kind].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
        for (i, n) in self.counts.iter().enumerate() {
            COUNT[STEPS + i].fetch_add(*n, Ordering::Relaxed);
        }
    }
}

/// The time-stamp counter's ticks a millisecond, from two readings of it
/// and of the clock (the last frame line's and now).
fn ticks_per_ms() -> f64 {
    static LAST: std::sync::Mutex<Option<(u64, Instant)>> = std::sync::Mutex::new(None);
    // SAFETY: reads the counter.
    let ticks = unsafe { std::arch::x86_64::_rdtsc() };
    let now = Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let rate = match *last {
        Some((t, i)) if now > i => ticks.saturating_sub(t) as f64 / ((now - i).as_secs_f64() * 1e3),
        _ => 0.0,
    };
    *last = Some((ticks, now));
    rate
}

/// The frame line's part (with the switch).
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let rate = ticks_per_ms();
    let ms: [f64; N] = std::array::from_fn(|i| NS[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
    let n: [f64; N] = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let s = |i: usize| format!("{:.2} ({:.0})", ms[i], n[i]);
    let [busy, cycles, empty, translating, other] = crate::queue::serve_split();
    let ran = if rate > 0.0 { cycles / rate / frames } else { 0.0 };
    let [late, lag, longest, spent, of] = crate::list::thin::lag_split();
    tracing::info!(
        "the submitting thread's preparing split finer, per frame, ms (how many) (VICTORY_PREP_BREAKDOWN=1): steps done on \
         the card planned: looking at flights {}, what each step does {} steps, the plan {}, what holds their bytes {}, our \
         list {}, the slots {}; the lists' steps by kind: title buffer copies {}, fills {}, copies at their place {}, refreshes \
         noted {}, steps of ours that may write title memory {}, steps of ours on host memory {}, ranges given to shaders \
         (their copy's refresh first) {}, textures {}, planes {}; the lists' preludes {}; the last fills and flush {}; what \
         shaders may write gathered {}; copies in the card's memory: what changed {}, their bytes from before made whole {}, \
         the sends taken {}, the list {}, the rest {}. The submitting thread: worked {:.1} ms, of it on a processor {:.1} \
         (the rest waiting inside, or not given one); stood {:.1} ms with nothing in the line, {:.1} at a submission whose \
         lists were being translated, {:.1} at waits of the title's queues. Lists translated: {:.1} of {:.1} not done when \
         the title submitted them, {:.2} ms behind its submit call in all, the most {:.2} ms; the longest translation of one \
         list {:.2} ms",
        s(PLAN_LOOK),
        s(PLAN_DOES),
        s(PLAN_PLAN),
        s(PLAN_HOLD),
        s(PLAN_LIST),
        s(PLAN_SLOTS),
        s(STEPS),
        s(STEPS + 1),
        s(STEPS + 2),
        s(STEPS + 3),
        s(STEPS + 4),
        s(STEPS + 5),
        s(STEPS + 6),
        s(STEPS + 7),
        s(STEPS + 8),
        s(PRELUDES),
        s(LAST),
        s(DECLARED),
        s(CARD_DIRTY),
        s(CARD_WHOLE),
        s(CARD_TAKE),
        s(CARD_LIST),
        s(CARD_REST),
        busy / frames,
        ran,
        empty / frames,
        translating / frames,
        other / frames,
        late / frames,
        of / frames,
        lag / frames,
        longest,
        spent,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_counter_runs_at_some_rate() {
        let _ = ticks_per_ms();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let rate = ticks_per_ms();
        // Some hundreds of thousands to millions of ticks a millisecond.
        assert!(rate > 1e5 && rate < 1e8, "{rate}");
    }

    #[test]
    fn laps_without_the_switch_read_no_clock() {
        let mut laps = Laps(None);
        laps.lap(PLAN_LOOK);
        let walk = Walk {
            at: None,
            kind: 0,
            counts: [0; KINDS],
        };
        drop(walk);
    }
}
