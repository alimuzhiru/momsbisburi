//! Synthetic programs under the profiler: threads spinning in known
//! functions, sleeping, and hammering the heap and locks while sampled.

use super::modules::Modules;
use super::*;
use std::sync::atomic::AtomicBool;

/// One profile at a time: sessions share process-wide state.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Ends the test process if `f` takes longer than `limit` (a deadlock).
fn within<T>(limit: Duration, f: impl FnOnce() -> T) -> T {
    let done = Arc::new(AtomicBool::new(false));
    let flag = done.clone();
    std::thread::spawn(move || {
        let start = Instant::now();
        while !flag.load(Ordering::SeqCst) {
            if start.elapsed() > limit {
                eprintln!("profile test hung for {limit:?}: deadlock");
                std::process::abort();
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    });
    let out = f();
    done.store(true, Ordering::SeqCst);
    out
}

#[inline(never)]
fn spin_alpha(stop: &AtomicBool) -> u64 {
    let mut x = 1u64;
    while !stop.load(Ordering::Relaxed) {
        for _ in 0..1000 {
            x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
        }
    }
    x
}

#[inline(never)]
fn inner_beta(stop: &AtomicBool) -> u64 {
    let mut x = 7u64;
    while !stop.load(Ordering::Relaxed) {
        for _ in 0..1000 {
            x = std::hint::black_box(x.rotate_left(5) ^ 0x9E37_79B9);
        }
    }
    x
}

#[inline(never)]
fn outer_beta(stop: &AtomicBool) -> u64 {
    std::hint::black_box(inner_beta(stop)) + 1
}

fn tid() -> u32 {
    // SAFETY: plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

fn spawn(
    name: &str,
    stop: &Arc<AtomicBool>,
    f: impl FnOnce(&AtomicBool) + Send + 'static,
) -> (u32, std::thread::JoinHandle<()>) {
    let (tx, rx) = std::sync::mpsc::channel();
    let stop = stop.clone();
    let handle = std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            tx.send(tid()).unwrap();
            f(&stop);
        })
        .unwrap();
    (rx.recv().unwrap(), handle)
}

fn share(rows: &[(String, u64)], pattern: &str) -> f64 {
    let total: u64 = rows.iter().map(|r| r.1).sum();
    let hit: u64 = rows
        .iter()
        .filter(|r| r.0.contains(pattern))
        .map(|r| r.1)
        .sum();
    hit as f64 / total.max(1) as f64
}

#[test]
fn samples_land_in_the_functions_that_run() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let (alpha, a) = spawn("spin-alpha", &stop, |s| {
        std::hint::black_box(spin_alpha(s));
    });
    let (beta, b) = spawn("spin-beta", &stop, |s| {
        std::hint::black_box(outer_beta(s));
    });
    let (sleeper, c) = spawn("sleeper", &stop, |s| {
        while !s.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(20));
        }
    });
    let mut opts = Options::new(dir.path().to_owned());
    opts.every = Duration::from_millis(500);
    let analysis = within(Duration::from_secs(60), || {
        let session = start(opts);
        std::thread::sleep(Duration::from_millis(1500));
        let analysis = session.stop().expect("a report");
        stop.store(true, Ordering::SeqCst);
        for t in [a, b, c] {
            t.join().unwrap();
        }
        analysis
    });
    let row = |tid: u32| {
        analysis
            .threads
            .iter()
            .find(|t| t.tid == tid)
            .unwrap()
            .clone()
    };
    let (ra, rb, rs) = (row(alpha), row(beta), row(sleeper));
    eprintln!(
        "{} ticks in {:.2} s; sampler {:.1}% of a core, {:.0} us/tick",
        analysis.ticks,
        analysis.seconds,
        analysis.sampler_core * 100.0,
        analysis.sampler_us_per_tick
    );
    assert!(analysis.ticks > 300, "{} ticks", analysis.ticks);
    assert_eq!(ra.name, "spin-alpha");
    assert!(ra.cpu_samples() > 200, "{ra:?}");
    // Innermost frames: the spinning function or (unoptimised) the core
    // helpers it calls, never the other thread's.
    assert!(
        share(&ra.top_self, "spin_alpha") > 0.05,
        "{:?}",
        ra.top_self
    );
    assert_eq!(share(&ra.top_self, "beta"), 0.0, "{:?}", ra.top_self);
    assert!(
        share(&rb.top_self, "inner_beta") > 0.05,
        "{:?}",
        rb.top_self
    );
    assert_eq!(share(&rb.top_self, "alpha"), 0.0, "{:?}", rb.top_self);
    // Inclusive: each spinner is on (nearly) every stack of its thread, and
    // outer_beta on every inner_beta stack.
    let incl = |name: &str| {
        analysis
            .inclusive_ours
            .iter()
            .find(|r| r.0.ends_with(name))
            .map_or(0, |r| r.1)
    };
    let most = |n: u64, of: u64| n as f64 >= 0.95 * of as f64;
    assert!(
        most(incl("spin_alpha"), ra.cpu_samples()),
        "{:?}",
        &analysis.inclusive_ours[..10]
    );
    assert!(most(incl("inner_beta"), rb.cpu_samples()));
    assert!(most(incl("outer_beta"), rb.cpu_samples()));
    // The sleeper waits in the kernel nearly all the time.
    assert!(rs.samples[2] > 200, "{rs:?}");
    assert!(rs.cpu_samples() * 10 < rs.samples[2], "{rs:?}");
    assert_eq!(analysis.faults, 0);
    for file in [
        "summary.txt",
        "flat.txt",
        "inclusive.txt",
        "title.txt",
        "threads.txt",
        "calls.txt",
        "stacks-cpu.collapsed",
        "stacks-all.collapsed",
    ] {
        assert!(dir.path().join(file).is_file(), "{file}");
    }
    let collapsed = std::fs::read_to_string(dir.path().join("stacks-cpu.collapsed")).unwrap();
    let line = collapsed
        .lines()
        .find(|l| l.contains("inner_beta"))
        .expect("a stack through inner_beta");
    assert!(line.starts_with(&format!("spin-beta ({beta})")), "{line}");
    let outer = line.find("outer_beta").unwrap();
    assert!(
        outer < line.find("inner_beta").unwrap(),
        "root first: {line}"
    );
    let summary = std::fs::read_to_string(dir.path().join("summary.txt")).unwrap();
    assert!(summary.contains("spin-alpha"), "{summary}");
    eprintln!("{summary}");
}

/// Threads that allocate, take locks and start and end other threads,
/// sampled fast: every suspend is matched by a resume and nothing
/// deadlocks (the test would abort).
#[test]
fn heavy_sampling_never_deadlocks() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let lock = Arc::new(Mutex::new(Vec::<u64>::new()));
    let mut workers = Vec::new();
    for i in 0..4 {
        let lock = lock.clone();
        workers.push(spawn(&format!("heap-{i}"), &stop, move |s| {
            let mut n = 0u64;
            while !s.load(Ordering::Relaxed) {
                let v: Vec<u64> = (0..(n % 512)).collect();
                let mut g = lock.lock().unwrap();
                g.push(v.len() as u64);
                if g.len() > 1000 {
                    g.clear();
                }
                drop(g);
                n += 1;
            }
        }));
    }
    workers.push(spawn("churn", &stop, |s| {
        while !s.load(Ordering::Relaxed) {
            let t = std::thread::spawn(|| std::hint::black_box((0..1000u64).sum::<u64>()));
            t.join().unwrap();
        }
    }));
    let mut opts = Options::new(dir.path().to_owned());
    opts.hz = 5000;
    opts.every = Duration::from_millis(300);
    let analysis = within(Duration::from_secs(60), || {
        let session = start(opts);
        // The test thread uses the heap and the loader too meanwhile.
        let until = Instant::now() + Duration::from_secs(2);
        while Instant::now() < until {
            let v: Vec<String> = (0..100).map(|i| i.to_string()).collect();
            std::hint::black_box(v);
            let _ = Modules::snapshot();
        }
        let analysis = session.stop().expect("a report");
        stop.store(true, Ordering::SeqCst);
        for (_, w) in workers {
            w.join().unwrap();
        }
        analysis
    });
    eprintln!(
        "{} ticks in {:.2} s ({} samples); sampler {:.1}% of a core, {:.0} us/tick",
        analysis.ticks,
        analysis.seconds,
        analysis.total_samples,
        analysis.sampler_core * 100.0,
        analysis.sampler_us_per_tick
    );
    assert!(analysis.ticks > 500);
    assert!(
        analysis
            .threads
            .iter()
            .filter(|t| t.name.starts_with("heap-"))
            .count()
            == 4
    );
    assert_eq!(analysis.faults, 0);
}

/// A walk that faults: the suspended thread is resumed, a new sampler
/// takes over, and sampling goes on.
#[test]
fn a_faulting_walk_is_recovered() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let progress = Arc::new(AtomicU64::new(0));
    let seen = progress.clone();
    let (_, spinner) = spawn("spinner", &stop, move |s| {
        while !s.load(Ordering::Relaxed) {
            seen.fetch_add(1, Ordering::Relaxed);
        }
    });
    let analysis = within(Duration::from_secs(60), || {
        let session = start(Options::new(dir.path().to_owned()));
        std::thread::sleep(Duration::from_millis(300));
        let ticks = |s: &Session| s.shared.agg.lock().unwrap().ticks;
        sampler::INJECT_FAULT.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + Duration::from_secs(10);
        while session.faults() == 0 {
            assert!(Instant::now() < deadline, "no fault seen");
            std::thread::sleep(Duration::from_millis(5));
        }
        let (at_fault, progress_at_fault) = (ticks(&session), progress.load(Ordering::Relaxed));
        std::thread::sleep(Duration::from_millis(500));
        // The spinner was resumed, and a sampler is ticking again.
        assert!(progress.load(Ordering::Relaxed) > progress_at_fault);
        assert!(ticks(&session) > at_fault + 100, "sampling stopped");
        let analysis = session.stop().expect("a report");
        stop.store(true, Ordering::SeqCst);
        spinner.join().unwrap();
        analysis
    });
    assert_eq!(analysis.faults, 1);
    assert!(
        analysis
            .threads
            .iter()
            .any(|t| t.name == "spinner" && t.cpu_samples() > 300)
    );
}

/// What sampling costs the sampled threads at 1 kHz (run by hand:
/// `cargo test -p victory-loader --features diagnostics --release -- --ignored overhead --nocapture`).
/// Each busy thread reads the time stamp counter in a loop and adds up the
/// gaps longer than 2 us (time it did not run): with the profiler on, the
/// extra gap time is what the suspensions took from it. A machine busy
/// with other work shows gaps of its own, so the baseline is measured too.
#[test]
#[ignore]
fn overhead() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let hz = tsc_hz();
    let gaps = |threads: usize| -> f64 {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                std::thread::spawn(move || {
                    let limit = (hz * 2e-6) as u64;
                    let end = rdtsc() + (hz * 1.5) as u64;
                    let (mut last, mut lost) = (rdtsc(), 0u64);
                    while last < end {
                        let now = rdtsc();
                        if now - last > limit {
                            lost += now - last;
                        }
                        last = now;
                    }
                    lost as f64 / (hz * 1.5)
                })
            })
            .collect();
        let total: f64 = handles.into_iter().map(|h| h.join().unwrap()).sum();
        total / threads as f64
    };
    for n in [1, 4, 8, cores / 2] {
        let base = gaps(n);
        let dir = tempfile::tempdir().unwrap();
        let session = start(Options::new(dir.path().to_owned()));
        let profiled = gaps(n);
        let a = session.stop().unwrap();
        eprintln!(
            "{n:>2} busy threads: each lost {:.2}% of its time alone, {:.2}% profiled; \
             sampler busy {:.1}% / CPU {:.1}% of a core, {:.0} us/tick, {} ticks/s",
            base * 100.0,
            profiled * 100.0,
            a.sampler_core * 100.0,
            a.sampler_cpu * 100.0,
            a.sampler_us_per_tick,
            (a.ticks as f64 / a.seconds) as u64
        );
    }
}
