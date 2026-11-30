//! Where the submitting thread stands inside its work (`VICTORY_SUBMIT_WAITS=1`;
//! off by default, then every place below is one cached load and nothing
//! reads a clock).
//!
//! Why: in the new-game opening (runs ng-par2-a, ng-par2diag-a, 2026-11-28)
//! the thread that prepares and sends submissions (`victory-submit`) worked
//! 52-57 ms a frame and ran on a processor for only 32-39 of them, with a
//! fast core of its own (`VICTORY_SUBMIT_CORE=1`) or without: some 20 ms a
//! frame it is blocked inside its work, not waiting for a processor. This
//! names that time: each lock it waits for, each wait for threads it handed
//! work to, each call of the kernel's or the driver's that may block, timed
//! by name, with the processor time the thread had meanwhile (a call that
//! spins, or works in the kernel, is on a processor; one that sleeps is
//! not). Only the submitting thread counts ([`mark`]); others go uncounted.
//!
//! Locks are timed only when they are taken already (`try_lock` first), so
//! with the switch on an uncontended lock costs nothing more; every timed
//! wait costs two clock readings and two cycle counts (about 1 us).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The submission lock (`Host::submitted`): held by a title thread's settle
/// (a blocking fence wait, a present) while flights land.
pub(crate) const SUBMISSION_LOCK: usize = 0;
/// The line of flights (`host::line`).
pub(crate) const LINE_LOCK: usize = 1;
/// The threads kept for refreshes and copies (`shadow::wide`): the part after
/// this thread found no job left, until the others are done.
pub(crate) const WIDE_HELPERS: usize = 2;
/// The same for the threads of the title's bytes under flights' writes
/// (`land::each_under`), of landing (`land::each`), of descriptors
/// (`land::each_view`).
pub(crate) const UNDER_HELPERS: usize = 3;
pub(crate) const LAND_HELPERS: usize = 4;
pub(crate) const VIEW_HELPERS: usize = 5;
/// A pool's turn: another thread's batch was running on it.
pub(crate) const POOL_TURN: usize = 6;
/// Landings waited for (`host::relay_wait`): a settle, lists in the air.
pub(crate) const LANDINGS: usize = 7;
/// The heaps' records (`descriptor`'s rounds) waited for.
pub(crate) const HEAPS: usize = 8;
/// The write watch's locks: pages being asked about, the journal, the guards.
pub(crate) const WATCH_LOCKS: usize = 9;
/// Calls of the kernel: `GetWriteWatch`, `VirtualProtect`, reads and writes
/// of title memory through the kernel, `VirtualQuery`.
pub(crate) const GET_WRITE_WATCH: usize = 10;
pub(crate) const PROTECT: usize = 11;
pub(crate) const KERNEL_COPY: usize = 12;
pub(crate) const QUERY: usize = 13;
/// Calls of the driver: lists given to the queue and the fence signalled;
/// our lists reset and closed (preludes, the card copies' list, steps done
/// on the card); resources made or mapped.
pub(crate) const EXECUTE: usize = 14;
pub(crate) const LIST_RESET: usize = 15;
pub(crate) const RESOURCES: usize = 16;
/// Waits for the host's fence (`WaitForSingleObject`).
pub(crate) const FENCE: usize = 17;
/// Translations of the title's lists waited for (`list::thin`).
pub(crate) const TRANSLATIONS: usize = 18;
/// Other locks of host lists and copies (states, twins, deferred steps, a
/// copy's own lock).
pub(crate) const OTHER_LOCKS: usize = 19;
const N: usize = 20;

const NAMES: [&str; N] = [
    "the submission lock",
    "the line of flights' lock",
    "the refresh and copy helpers to finish",
    "the helpers of title bytes under flights to finish",
    "the landing helpers to finish",
    "the descriptor helpers to finish",
    "a helper pool's turn",
    "landings (settles, lists in the air)",
    "the heaps' records",
    "the write watch's locks",
    "GetWriteWatch",
    "VirtualProtect",
    "title memory read or written through the kernel",
    "VirtualQuery",
    "ExecuteCommandLists and Signal",
    "our lists reset and closed",
    "resources made or mapped",
    "the host fence",
    "translations of the title's lists",
    "other locks",
];

/// Since the last line, per kind: how many, nanoseconds, processor cycles.
static COUNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static NS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static CYCLES: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
/// Bytes shaders were declared to write per kind of title memory, since the
/// last line ([`declared`]): left on the card (write-combined), copied back
/// from write-combined memory, copied back from other (cacheable) memory.
pub(crate) const BACK_LEFT: usize = 0;
pub(crate) const BACK_WC: usize = 1;
pub(crate) const BACK_CACHED: usize = 2;
static BACK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `bytes` declared written by shaders, of `kind` (with the switch; any
/// thread: the declarations are made while lists are translated).
pub(crate) fn declared(kind: usize, bytes: u64) {
    if on() {
        BACK[kind].fetch_add(bytes, Relaxed);
    }
}

/// The submitting thread's whole work since the last line ([`worked`]):
/// nanoseconds, cycles.
static WORKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the waits are counted (`VICTORY_SUBMIT_WAITS=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SUBMIT_WAITS"))
}

thread_local! {
    /// This thread is the one whose waits are counted.
    static MINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread is the submitting thread (`queue::behind`).
pub(crate) fn mark() {
    MINE.set(true);
}

/// Whether the calling thread is the submitting thread (marked or not counted).
pub(crate) fn submitting_thread() -> bool {
    MINE.get()
}

fn counted() -> bool {
    on() && MINE.get()
}

/// The calling thread's processor cycles so far (kernel and user mode).
pub(crate) fn thread_cycles() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
        fn GetCurrentThread() -> *mut std::ffi::c_void;
    }
    let mut cycles = 0;
    // SAFETY: this thread's own pseudo handle and a place for the count.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    cycles
}

/// A wait of one kind, counted when dropped (nothing without the switch, or
/// on another thread).
pub(crate) struct Wait(Option<(usize, Instant, u64)>);

impl Wait {
    pub(crate) fn end(self) {}
}

impl Drop for Wait {
    fn drop(&mut self) {
        if let Some((kind, began, cycles)) = self.0.take() {
            COUNT[kind].fetch_add(1, Relaxed);
            NS[kind].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
            CYCLES[kind].fetch_add(thread_cycles().saturating_sub(cycles), Relaxed);
        }
    }
}

/// Begins a wait of `kind`.
pub(crate) fn begin(kind: usize) -> Wait {
    Wait(counted().then(|| (kind, Instant::now(), thread_cycles())))
}

/// `f`, counted as a wait of `kind`.
pub(crate) fn timed<T>(kind: usize, f: impl FnOnce() -> T) -> T {
    let _wait = begin(kind);
    f()
}

/// `mutex` locked; the time counted as `kind` only if it was taken.
pub(crate) fn lock<T>(mutex: &std::sync::Mutex<T>, kind: usize) -> std::sync::MutexGuard<'_, T> {
    match mutex.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let _wait = begin(kind);
            mutex.lock().unwrap_or_else(|e| e.into_inner())
        }
    }
}

/// The submitting thread's whole piece of work (`queue::behind`'s step):
/// its time and cycles, for the share no named wait explains.
pub(crate) fn worked(ns: u64, cycles: u64) {
    if on() {
        WORKED[0].fetch_add(ns, Relaxed);
        WORKED[1].fetch_add(cycles, Relaxed);
    }
}

/// The time-stamp counter's ticks a millisecond (thread cycles are counted
/// in them), from the last line's reading and this one.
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

/// The frame line's part (with the switch): per frame, each kind that
/// happened, ms waited (ms of it on a processor, how many), the largest
/// first; then the whole work and what no named wait explains.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let rate = ticks_per_ms();
    let cpu = |cycles: u64| if rate > 0.0 { cycles as f64 / rate / frames } else { 0.0 };
    let mut kinds: Vec<(usize, f64, f64, f64)> = (0..N)
        .map(|i| {
            let n = COUNT[i].swap(0, Relaxed) as f64 / frames;
            let ms = NS[i].swap(0, Relaxed) as f64 / 1e6 / frames;
            (i, ms, cpu(CYCLES[i].swap(0, Relaxed)), n)
        })
        .filter(|k| k.3 > 0.0)
        .collect();
    kinds.sort_by(|a, b| b.1.total_cmp(&a.1));
    let worked = WORKED[0].swap(0, Relaxed) as f64 / 1e6 / frames;
    let ran = cpu(WORKED[1].swap(0, Relaxed));
    let blocked: f64 = kinds.iter().map(|k| (k.1 - k.2).max(0.0)).sum();
    let named: String = kinds
        .iter()
        .map(|&(i, ms, on, n)| format!("{} {ms:.2} ({on:.2} on a processor, {n:.0})", NAMES[i]))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::info!(
        "where the submitting thread stood inside its work, per frame, ms (of it on a processor, how many) \
         (VICTORY_SUBMIT_WAITS=1): {named}. It worked {worked:.1} ms, {ran:.1} on a processor; blocked in the waits named \
         {blocked:.1}, blocked elsewhere or not given a processor {:.1}",
        (worked - ran - blocked).max(0.0)
    );
    let [left, wc, cached] = std::array::from_fn(|i| BACK[i].swap(0, Relaxed) as f64 / 1e6 / frames);
    tracing::info!(
        "declared written by shaders per frame, MB (VICTORY_SUBMIT_WAITS=1): {left:.1} in write-combined copies left on          the card (VICTORY_WC_NO_BACK), {wc:.1} in write-combined copies copied back (under VICTORY_WC_NO_BACK_MIN_KB,          or not in the card's memory), {cached:.1} in other title memory, which the title's CPU may read (copied back)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_count_only_on_the_marked_thread() {
        // (The switch is read from the environment: off in tests.)
        let wait = begin(FENCE);
        assert!(wait.0.is_none() || MINE.get());
        let m = std::sync::Mutex::new(1);
        assert_eq!(*lock(&m, OTHER_LOCKS), 1);
        assert!(thread_cycles() > 0);
    }
}
