//! Finer timers of the submitting thread's preparing, beside the split of
//! [`super::submit_split_line`]: what the planning of steps done on the card,
//! the copies in the card's memory and the refreshes are made of, and what the
//! switches of 2026-11-27 did (`VICTORY_ASK_BESIDE`, `VICTORY_STEPS_ONE_WALK`,
//! `VICTORY_SEND_WIDE`). A few clock reads a submission, and two around each
//! refresh on the threads that do them; one line with the frame-rate line.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `card_steps`: the walk that finds whether flights are in the way (ns).
pub(super) const STEPS_WALK: usize = 0;
/// `card_steps`: choosing and recording the steps, the slots among them (ns).
pub(super) const STEPS_TAKE: usize = 1;
/// `card_steps`: the slots that show the buffer between (ns).
pub(super) const STEPS_SLOTS: usize = 2;
/// The walk of `late_blocked` after `card_steps` (ns).
pub(super) const LATE_BLOCKED: usize = 3;
/// Those walks left out (`VICTORY_STEPS_ONE_WALK`): how many.
pub(super) const ONE_WALK: usize = 4;
/// The writes shaders may make, declared (ns).
pub(super) const DECLARE: usize = 5;
/// `card_before` in all (ns).
pub(super) const CARD_BEFORE: usize = 6;
/// `card_before`: what changed on the CPU sides (`shadow::card_dirty`, ns).
pub(super) const CARD_DIRTY: usize = 7;
/// `card_before`: taking the bytes out of the CPU sides (`send::take`, ns).
pub(super) const CARD_TAKE: usize = 8;
/// `card_before`: recording and sending the list that brings them up (ns).
pub(super) const CARD_LIST: usize = 9;
/// The copies at their place told to their host copies (ns).
pub(super) const PLACED: usize = 10;
/// Refreshes found to copy nothing, on all threads: ns, how many.
pub(super) const NOTHING_NEW: usize = 11;
pub(super) const NOTHING_NEW_N: usize = 12;
/// Refreshes done, on all threads: ns, how many.
pub(super) const UPDATE: usize = 13;
pub(super) const UPDATE_N: usize = 14;
/// Textures brought up to date with the refreshes, on all threads: ns, how many.
pub(super) const TEXTURES: usize = 15;
pub(super) const TEXTURES_N: usize = 16;
/// The refreshes in front of the steps, as long as they took (ns).
pub(super) const REFRESH_WALL: usize = 17;
/// `VICTORY_ASK_BESIDE`: askings made beside the planning and used, those
/// made again (a wait for flights came between), the submitting thread's
/// wait for them (ns), the asking's own time on its thread (ns).
pub(super) const ASK_USED: usize = 18;
pub(super) const ASK_AGAIN: usize = 19;
pub(super) const ASK_WAIT: usize = 20;
pub(super) const ASK_TIME: usize = 21;
/// `VICTORY_SEND_WIDE`: pieces of runs copied on the threads.
pub(super) const SEND_PIECES: usize = 22;
/// `VICTORY_SLOTS_BESIDE`: submissions whose slots were written beside the
/// preparing, and the wait for them (ns).
pub(super) const SLOTS_BESIDE: usize = 23;
pub(super) const SLOTS_WAIT: usize = 24;
/// `VICTORY_CARD_ONE_SEND`: lists sent with the submission's.
pub(super) const ONE_SEND: usize = 25;
/// `card_steps`'s choosing: the walk over what the steps do and the plan;
/// what holds their bytes (writers, the ops); the list recorded (ns).
pub(super) const STEPS_CHOOSE: usize = 26;
pub(super) const STEPS_HOLD: usize = 27;
pub(super) const STEPS_RECORD: usize = 28;
/// Refreshes in front of the steps: calls, and those done on this thread
/// alone (`VICTORY_REFRESH_INLINE`).
pub(super) const FRONT_CALLS: usize = 29;
pub(super) const FRONT_INLINE: usize = 30;
/// `VICTORY_SEND_BESIDE`: sends taken out beside the recording, and the
/// wait for them (ns).
pub(super) const SEND_BESIDE: usize = 31;
pub(super) const SEND_WAIT: usize = 32;
/// `VICTORY_PRELUDE_BESIDE`: preludes recorded beside, the wait for them (ns).
pub(super) const PRELUDES_BESIDE: usize = 33;
pub(super) const PRELUDES_WAIT: usize = 34;
const N: usize = 35;

static FINE: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(super) fn add(i: usize, v: u64) {
    FINE[i].fetch_add(v, Relaxed);
}

/// Nanoseconds since `started` into `i`.
pub(super) fn since(i: usize, started: std::time::Instant) {
    FINE[i].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// The line, per frame.
pub(super) fn line(frames: f64) {
    static WIDE_BEFORE: AtomicU64 = AtomicU64::new(0);
    let wide_now = crate::shadow::CARD_DIRTY_WIDE.load(Relaxed);
    let dirty_wide = wide_now.saturating_sub(WIDE_BEFORE.swap(wide_now, Relaxed)) as f64;
    static AWAKE_BEFORE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let awake: [f64; 2] = std::array::from_fn(|i| {
        let now = crate::shadow::WAITED_AWAKE[i].load(Relaxed);
        now.saturating_sub(AWAKE_BEFORE[i].swap(now, Relaxed)) as f64
    });
    static BUSY_BEFORE: AtomicU64 = AtomicU64::new(0);
    let busy_now = crate::shadow::CARD_DIRTY_BUSY.load(Relaxed);
    let busy = busy_now.saturating_sub(BUSY_BEFORE.swap(busy_now, Relaxed)) as f64;
    static PREJOINED_BEFORE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let prejoined: [f64; 3] = std::array::from_fn(|i| {
        let now = crate::shadow::PREJOINED[i].load(Relaxed);
        now.saturating_sub(PREJOINED_BEFORE[i].swap(now, Relaxed)) as f64
    });
    let v: [f64; N] = std::array::from_fn(|i| FINE[i].swap(0, Relaxed) as f64 / frames);
    let ms = |i: usize| v[i] / 1e6;
    tracing::info!(
        "preparing in detail per frame: planning steps on the card: the walk {:.2} ms, choosing and recording {:.2} (the slots {:.2}); \
         the walk after it {:.2} ms, {:.1} of them left out (VICTORY_STEPS_ONE_WALK); writes declared {:.2} ms; copies in the card's \
         memory {:.2} ms: what changed {:.2}, taken out {:.2} ({:.0} pieces on the threads, VICTORY_SEND_WIDE), the list {:.2}; \
         copies at their place told {:.2} ms; refreshes in front {:.2} ms as long as they took, on all threads {:.2} ms finding \
         {:.0} copy nothing, {:.2} ms doing {:.0}, {:.2} ms bringing {:.0} textures up to date; the asking beside the planning \
         (VICTORY_ASK_BESIDE): {:.1} used, {:.1} made again, {:.2} ms waited for, {:.2} ms on its thread; slots written beside \
         (VICTORY_SLOTS_BESIDE) {:.1}, {:.2} ms waited for; lists bringing what changed up sent with the submission's \
         (VICTORY_CARD_ONE_SEND) {:.1}; what changed taken on the threads (VICTORY_CARD_DIRTY_WIDE) {:.1}; choosing in parts: \
         what the steps do and the plan {:.2} ms, what holds their bytes {:.2}, the list {:.2}; refreshes in front {:.1} times, {:.1} \
         of them on this thread alone (VICTORY_REFRESH_INLINE); what changed joined beside (VICTORY_CARD_PREJOIN) in {:.1} copies, \
         {:.0} ranges, {:.2} ms on its thread; copies whose ranges another thread held, taken last {:.1}; waits for the kept \
         threads' last pieces made awake (VICTORY_WIDE_WAIT_US) {:.1}, {:.1} of them ending awake; sends taken out beside the \
         list (VICTORY_SEND_BESIDE) {:.1}, {:.2} ms waited for; preludes recorded beside (VICTORY_PRELUDE_BESIDE) {:.1}, \
         {:.2} ms waited for",
        ms(STEPS_WALK),
        ms(STEPS_TAKE),
        ms(STEPS_SLOTS),
        ms(LATE_BLOCKED),
        v[ONE_WALK],
        ms(DECLARE),
        ms(CARD_BEFORE),
        ms(CARD_DIRTY),
        ms(CARD_TAKE),
        v[SEND_PIECES],
        ms(CARD_LIST),
        ms(PLACED),
        ms(REFRESH_WALL),
        ms(NOTHING_NEW),
        v[NOTHING_NEW_N],
        ms(UPDATE),
        v[UPDATE_N],
        ms(TEXTURES),
        v[TEXTURES_N],
        v[ASK_USED],
        v[ASK_AGAIN],
        ms(ASK_WAIT),
        ms(ASK_TIME),
        v[SLOTS_BESIDE],
        ms(SLOTS_WAIT),
        v[ONE_SEND],
        dirty_wide / frames,
        ms(STEPS_CHOOSE),
        ms(STEPS_HOLD),
        ms(STEPS_RECORD),
        v[FRONT_CALLS],
        v[FRONT_INLINE],
        prejoined[0] / frames,
        prejoined[1] / frames,
        prejoined[2] / 1000.0 / frames,
        busy / frames,
        awake[0] / frames,
        awake[1] / frames,
        v[SEND_BESIDE],
        ms(SEND_WAIT),
        v[PRELUDES_BESIDE],
        ms(PRELUDES_WAIT),
    );
}
