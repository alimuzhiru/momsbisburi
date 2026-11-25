//! An in-process sampling profiler (diagnostics builds; off unless
//! `VICTORY_PROFILE` is set). Windows' own profilers need an elevated
//! prompt; this one needs nothing.
//!
//! * `VICTORY_PROFILE=<dir>`: where the reports go (created if missing).
//! * `VICTORY_PROFILE_HZ` (default 1000): samples per second per thread.
//! * `VICTORY_PROFILE_FROM` (seconds, default 0): start that long after
//!   the title starts.
//! * `VICTORY_PROFILE_SECONDS`: stop after that long (default: never).
//! * `VICTORY_PROFILE_EVERY` (seconds, default 10): rewrite the reports.
//! * `VICTORY_PROFILE_DEPTH` (default 96, at most 128): frames per sample.
//! * `VICTORY_PROFILE_TOP` (default 60): rows per table.
//! * `VICTORY_PROFILE_CALLS` = `hle` (default), `all`, `off`: count and
//!   time each call the title makes to an import bound to our runtime
//!   (`all`: to the host's too).
//!
//! The sampler is in `sampler`, attribution and reports in `report`, the
//! call counters in `calls`.

mod calls;
mod modules;
mod report;
mod sampler;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub(crate) use calls::Wrapper;
pub use calls::{CallSite, sites as call_sites, wrapper_address};
pub(crate) use modules::note_title_image;
pub use modules::{Kind, name_image};
pub use report::{Analysis, CallRow, EntryRow, ThreadRow};

/// What to sample and where to write.
#[derive(Debug, Clone)]
pub struct Options {
    pub out: PathBuf,
    pub hz: u32,
    /// Delay before sampling starts.
    pub from: Duration,
    /// How long to sample; `None` until the process ends.
    pub seconds: Option<Duration>,
    /// How often the reports are rewritten.
    pub every: Duration,
    pub depth: usize,
    pub top: usize,
}

impl Options {
    pub fn new(out: PathBuf) -> Options {
        Options {
            out,
            hz: 1000,
            from: Duration::ZERO,
            seconds: None,
            every: Duration::from_secs(10),
            depth: 96,
            top: 60,
        }
    }

    /// From the `VICTORY_PROFILE*` variables; `None` if profiling is off.
    pub fn from_env() -> Option<Options> {
        let out = std::env::var_os("VICTORY_PROFILE")?;
        let number = |name: &str| -> Option<f64> {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
        };
        let mut o = Options::new(out.into());
        if let Some(hz) = number("VICTORY_PROFILE_HZ") {
            o.hz = (hz as u32).clamp(10, 10_000);
        }
        if let Some(s) = number("VICTORY_PROFILE_FROM") {
            o.from = Duration::from_secs_f64(s);
        }
        o.seconds = number("VICTORY_PROFILE_SECONDS")
            .filter(|s| *s > 0.0)
            .map(Duration::from_secs_f64);
        if let Some(s) = number("VICTORY_PROFILE_EVERY").filter(|s| *s >= 1.0) {
            o.every = Duration::from_secs_f64(s);
        }
        if let Some(d) = number("VICTORY_PROFILE_DEPTH") {
            o.depth = (d as usize).clamp(1, sampler::MAX_DEPTH);
        }
        if let Some(t) = number("VICTORY_PROFILE_TOP") {
            o.top = (t as usize).max(5);
        }
        Some(o)
    }
}

/// Per-thread totals.
#[derive(Debug, Clone, Default)]
pub(crate) struct ThreadStats {
    pub name: String,
    /// By state: running, in the kernel, waiting.
    pub samples: [u64; 3],
    /// CPU cycles used while sampled (`QueryThreadCycleTime`).
    pub cycles: u64,
    pub suspends: u64,
    /// `rdtsc` ticks the thread spent suspended by us.
    pub suspended_ticks: u64,
    pub ended: bool,
}

/// What the sampler has seen so far.
#[derive(Default)]
pub(crate) struct Agg {
    stacks: Vec<Arc<[u64]>>,
    index: HashMap<Arc<[u64]>, u32>,
    counts: HashMap<(u32, u32, u8), u32>,
    threads: HashMap<u32, ThreadStats>,
    ticks: u64,
    /// `rdtsc` ticks the samplers spent in their ticks.
    sampler_ticks: u64,
    /// CPU cycles the samplers used.
    sampler_cycles: u64,
}

impl Agg {
    fn intern(&mut self, frames: &[u64]) -> u32 {
        if let Some(&id) = self.index.get(frames) {
            return id;
        }
        let id = self.stacks.len() as u32;
        let stack: Arc<[u64]> = frames.into();
        self.stacks.push(stack.clone());
        self.index.insert(stack, id);
        id
    }

    fn thread(&mut self, tid: u32) -> &mut ThreadStats {
        self.threads.entry(tid).or_default()
    }

    fn record(&mut self, tid: u32, stack: u32, state: u8, cycles: u64, suspended: u64) {
        *self.counts.entry((tid, stack, state)).or_default() += 1;
        let t = self.thread(tid);
        t.samples[state as usize] += 1;
        t.cycles += cycles;
        if suspended != 0 {
            t.suspends += 1;
            t.suspended_ticks += suspended;
        }
    }
}

/// A copy of [`Agg`] for a report.
pub(crate) struct Snapshot {
    stacks: Vec<Arc<[u64]>>,
    counts: Vec<((u32, u32, u8), u32)>,
    threads: Vec<(u32, ThreadStats)>,
    ticks: u64,
    sampler_ticks: u64,
    sampler_cycles: u64,
}

/// State shared by the samplers and the report writer.
pub(crate) struct Shared {
    opts: Options,
    agg: Mutex<Agg>,
    stop: AtomicBool,
    running: AtomicUsize,
    faults: AtomicU32,
    overruns: AtomicU64,
    tsc_hz: f64,
    begin: Instant,
    end: Option<Instant>,
    /// Each call site's counters when sampling began.
    calls_base: Vec<(&'static CallSite, u64, u64)>,
}

/// The session samplers replace themselves into after a fault.
static CURRENT: Mutex<Option<Arc<Shared>>> = Mutex::new(None);
/// Thread ids of every sampler started.
static SAMPLERS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

fn is_sampler(tid: u32) -> bool {
    SAMPLERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&tid)
}

fn spawn_sampler(shared: &Arc<Shared>) {
    shared.running.fetch_add(1, Ordering::SeqCst);
    let mine = shared.clone();
    let shared = shared.clone();
    let started = std::thread::Builder::new()
        .name("victory-profiler".into())
        .spawn(move || {
            // SAFETY: plain query.
            let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            SAMPLERS.lock().unwrap_or_else(|e| e.into_inner()).push(me);
            sampler::Sampler::new(shared.clone()).run();
            if shared.end.is_some_and(|end| Instant::now() >= end) {
                shared.stop.store(true, Ordering::SeqCst);
            }
            shared.running.fetch_sub(1, Ordering::SeqCst);
        });
    if started.is_err() {
        mine.running.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A sampler faulted and is ending: count it and start another.
fn sampler_faulted() {
    let Some(shared) = CURRENT.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
        return;
    };
    let faults = shared.faults.fetch_add(1, Ordering::SeqCst) + 1;
    if faults <= 16 && !shared.stop.load(Ordering::SeqCst) {
        spawn_sampler(&shared);
    }
    shared.running.fetch_sub(1, Ordering::SeqCst);
}

/// `rdtsc` ticks per second, against the performance counter.
fn tsc_hz() -> f64 {
    let (t0, c0) = (Instant::now(), rdtsc());
    std::thread::sleep(Duration::from_millis(50));
    let (t1, c1) = (Instant::now(), rdtsc());
    (c1 - c0) as f64 / (t1 - t0).as_secs_f64()
}

fn rdtsc() -> u64 {
    // SAFETY: `rdtsc` is available on every x86-64 CPU.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// A running profile.
pub struct Session {
    shared: Arc<Shared>,
    reporter: Option<std::thread::JoinHandle<Option<Analysis>>>,
}

/// Starts sampling now (ignoring `opts.from`).
pub fn start(opts: Options) -> Session {
    sampler::install_guard();
    modules::watch_dlls();
    let _ = std::fs::create_dir_all(&opts.out);
    let tsc_hz = tsc_hz();
    let begin = Instant::now();
    let calls_base = calls::sites()
        .into_iter()
        .map(|s| (s, s.calls(), s.ticks()))
        .collect();
    let shared = Arc::new(Shared {
        end: opts.seconds.map(|s| begin + s),
        opts,
        agg: Mutex::new(Agg::default()),
        stop: AtomicBool::new(false),
        running: AtomicUsize::new(0),
        faults: AtomicU32::new(0),
        overruns: AtomicU64::new(0),
        tsc_hz,
        begin,
        calls_base,
    });
    *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) = Some(shared.clone());
    spawn_sampler(&shared);
    let for_reporter = shared.clone();
    let reporter = std::thread::Builder::new()
        .name("victory-profile-report".into())
        .spawn(move || report_loop(&for_reporter))
        .ok();
    Session { shared, reporter }
}

impl Session {
    /// Stops sampling, writes the final reports and returns what they say.
    pub fn stop(mut self) -> Option<Analysis> {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.reporter.take()?.join().ok().flatten()
    }

    /// Faults the samplers recovered from.
    pub fn faults(&self) -> u32 {
        self.shared.faults.load(Ordering::SeqCst)
    }
}

/// Rewrites the reports every `every` until sampling ends, then once more.
fn report_loop(shared: &Arc<Shared>) -> Option<Analysis> {
    // SAFETY: plain query.
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    sampler::REPORTER_TID.store(me, Ordering::SeqCst);
    let mut symbols = report::Symbols::new();
    let mut last = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(50));
        let done = shared.stop.load(Ordering::SeqCst) && shared.running.load(Ordering::SeqCst) == 0;
        if !done && last.elapsed() < shared.opts.every {
            continue;
        }
        last = Instant::now();
        let snapshot = {
            let agg = shared.agg.lock().unwrap_or_else(|e| e.into_inner());
            Snapshot {
                stacks: agg.stacks.clone(),
                counts: agg.counts.iter().map(|(k, v)| (*k, *v)).collect(),
                threads: agg.threads.iter().map(|(k, v)| (*k, v.clone())).collect(),
                ticks: agg.ticks,
                sampler_ticks: agg.sampler_ticks,
                sampler_cycles: agg.sampler_cycles,
            }
        };
        let analysis = report::analyze(shared, &snapshot, &mut symbols);
        if let Err(e) = report::write(&analysis, &shared.opts) {
            eprintln!("VIctory: writing the profile failed: {e}");
        }
        if done {
            eprintln!(
                "VIctory: profile written to {} ({} samples)",
                shared.opts.out.display(),
                analysis.total_samples
            );
            return Some(analysis);
        }
    }
}

/// Reads the `VICTORY_PROFILE*` variables and, if set, profiles from
/// `VICTORY_PROFILE_FROM` seconds from now.
pub fn start_from_env() {
    let Some(opts) = Options::from_env() else {
        return;
    };
    eprintln!(
        "VIctory: profiling at {} Hz into {} from {:.1} s{}",
        opts.hz,
        opts.out.display(),
        opts.from.as_secs_f64(),
        opts.seconds
            .map(|s| format!(" for {:.1} s", s.as_secs_f64()))
            .unwrap_or_default()
    );
    std::thread::spawn(move || {
        std::thread::sleep(opts.from);
        // Runs until its end, or the process's; the reporter writes as it goes.
        std::mem::forget(start(opts));
    });
}

#[cfg(test)]
mod tests;
