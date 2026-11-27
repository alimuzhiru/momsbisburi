//! `victory warm`: host pipelines made ahead of a run (`known_pipelines`), in
//! processes of their own, one at a time with threads (the driver keeps on
//! disk what one process makes at a time): a compiler that crashes or hangs
//! costs its process's unfinished pipelines a second try, one by one.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use victory_hle::known_pipelines as known;

/// Pipelines a process makes per thread before another takes its place: the compiler's
/// and the translations' memory goes with it.
const AT_ONCE: usize = 40;
/// A pipeline that takes longer is taken for one the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// As the runs count one that takes long.
const SLOW_MS: f64 = 1000.0;

fn folder() -> Result<PathBuf> {
    let cfg = victory_core::Config::load()?;
    Ok(cfg.cache_subdir("shaders")?.with_file_name("pipelines"))
}

pub fn run(
    jobs: Option<usize>,
    limit: Option<usize>,
    again: bool,
    used: bool,
    these: Option<String>,
    threads: Option<usize>,
) -> Result<()> {
    let dir = folder()?;
    if let Some(these) = these {
        return make(&dir, &these, threads.unwrap_or(1));
    }
    let began = Instant::now();
    victory_hle::known_pipelines::use_translations(dir.with_file_name("shaders"));
    let fingerprint = known::fingerprint();
    // Every known shader's static samplers listed first, in one order: each
    // process below, and every run, gives them the same places in the
    // card's table, which the driver's cache keys pipelines by.
    let states = known::note_samplers(&dir);
    println!("{states} static sampler states listed ({:.0} s)", began.elapsed().as_secs_f64());
    let done_file = dir.join("warm-done.txt");
    let bad_file = dir.join("warm-bad.txt");
    let keys = known::keys(&dir);
    let listed = std::fs::read_to_string(&done_file).unwrap_or_default();
    let mut done: HashSet<&str> = HashSet::new();
    for line in listed.lines() {
        if let Some((of, key)) = line.split_once(' ')
            && of == fingerprint
        {
            done.insert(key);
        }
    }
    let bad = std::fs::read_to_string(&bad_file).unwrap_or_default();
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let early = std::fs::read_to_string(dir.join("early-pipelines.txt")).unwrap_or_default();
    let early: HashSet<&str> = early.lines().collect();
    let slow = std::fs::read_to_string(dir.join("slow-pipelines.txt")).unwrap_or_default();
    let slow = slow_times(&slow);
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            (again || !done.contains(key)) && !bad.contains(key) && (!used || early.contains(key))
        })
        .collect();
    all.sort_by_key(|&n| order(keys[n].as_str(), &early, &slow));
    all.truncate(limit.unwrap_or(usize::MAX));
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let jobs = jobs.unwrap_or(cores * 2 / 3).max(1);
    println!(
        "{} pipelines known, {} made before ({fingerprint}), {} bad; {} to make, one process at a time with {jobs} threads",
        keys.len(),
        done.len(),
        bad.len(),
        all.len()
    );
    // One process at a time, its `jobs` threads making pipelines at once:
    // the driver keeps on disk what one process makes, not what several
    // make at once (`known::make`).
    let chunks: Vec<&[usize]> = all.chunks(AT_ONCE * jobs).collect();
    let state = Mutex::new((Vec::<f64>::new(), 0usize, 0usize));
    let done_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&done_file)?);
    // (Read back by the runs: these are made beside the others, not before.)
    let slow_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(dir.join("slow-pipelines.txt"))?);
    let bad_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&bad_file)?);
    let each = |n: usize, ms: f64, there: bool| {
        if ms >= SLOW_MS {
            let _ = writeln!(lock(&slow_out), "\n{} {ms:.0}", keys[n]);
        }
        let mut state = lock(&state);
        state.0.push(ms);
        state.1 += usize::from(!there);
        let count = state.0.len();
        if count % 1000 == 0 {
            println!("{count} of {}, {:.0} s", all.len(), began.elapsed().as_secs_f64());
        }
        drop(state);
        let _ = writeln!(lock(&done_out), "{fingerprint} {}", keys[n]);
    };
    for chunk in chunks {
        let mut rest: Vec<usize> = chunk.to_vec();
        // After a process ended badly: one thread, in order, until the one
        // it ends at is found; then all of them again.
        let mut threads = jobs;
        while !rest.is_empty() {
            let (made, ended) = child(&rest, threads, &each);
            rest.retain(|n| !made.contains(n));
            let Some(why) = ended else { break };
            if threads > 1 {
                threads = 1;
                continue;
            }
            if let Some((&n, after)) = rest.split_first() {
                // The one it was at.
                println!("pipeline {n} {}: {why}", keys[n]);
                let _ = writeln!(lock(&bad_out), "{} {why}", keys[n]);
                lock(&state).2 += 1;
                rest = after.to_vec();
            }
            threads = jobs;
        }
    }
    let (mut times, refused, crashed) = state.into_inner().unwrap_or_else(|e| e.into_inner());
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times.get((times.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    println!(
        "{} made in {:.0} s ({refused} have no host pipeline, {crashed} ended their process); ms each: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}, sum {:.0} s",
        times.len(),
        began.elapsed().as_secs_f64(),
        at(0.5),
        at(0.9),
        at(0.99),
        times.last().copied().unwrap_or(0.0),
        times.iter().sum::<f64>() / 1e3
    );
    Ok(())
}

/// The longest each pipeline in `slow-pipelines.txt` took, in ms (lines
/// `<key> <ms>`; a key may be there more than once, blank lines between).
fn slow_times(listed: &str) -> HashMap<&str, u64> {
    let mut slow: HashMap<&str, u64> = HashMap::new();
    for (key, ms) in listed.lines().filter_map(|l| l.split_once(' ')) {
        let Ok(ms) = ms.trim().parse::<f64>() else { continue };
        let ms = ms.max(0.0) as u64;
        let known = slow.entry(key).or_insert(0);
        *known = (*known).max(ms);
    }
    slow
}

/// Where a pipeline goes in the queue: those earlier runs drew with first,
/// then those known to take long, then the rest by key; the slowest first
/// within the first two, so that no long one is left for the end.
fn order<'a>(key: &'a str, early: &HashSet<&str>, slow: &HashMap<&str, u64>) -> (u8, std::cmp::Reverse<u64>, &'a str) {
    let ms = slow.get(key).copied();
    let tier = if early.contains(key) {
        0
    } else if ms.is_some() {
        1
    } else {
        2
    };
    (tier, std::cmp::Reverse(ms.unwrap_or(0)), key)
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Has a process make `these` with `threads` threads; those it made, and
/// how it ended if not well.
fn child(these: &[usize], threads: usize, each: &impl Fn(usize, f64, bool)) -> (HashSet<usize>, Option<String>) {
    let list: Vec<String> = these.iter().map(usize::to_string).collect();
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        const IDLE_PRIORITY_CLASS: u32 = 0x40;
        Command::new(exe)
            .args(["warm", "--threads", &threads.to_string(), "--these", &list.join(",")])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(IDLE_PRIORITY_CLASS)
            .spawn()
    });
    let all = || these.iter().copied().collect();
    let Ok(mut process) = spawned else { return (all(), None) };
    let Some(out) = process.stdout.take() else { return (all(), None) };
    let process = Mutex::new(process);
    let (heard, over) = (Mutex::new(Instant::now()), AtomicBool::new(false));
    let hung = AtomicBool::new(false);
    let mut made = HashSet::new();
    std::thread::scope(|s| {
        s.spawn(|| {
            while !over.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                if lock(&heard).elapsed() > LONGEST {
                    hung.store(true, Ordering::Relaxed);
                    let _ = lock(&process).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            *lock(&heard) = Instant::now();
            let mut words = line.split(' ');
            if words.next() == Some("made")
                && let (Some(n), Some(ms), Some(there)) = (words.next(), words.next(), words.next())
                && let (Ok(n), Ok(ms)) = (n.parse(), ms.parse())
            {
                made.insert(n);
                each(n, ms, there == "1");
            }
        }
        over.store(true, Ordering::Relaxed);
    });
    let status = lock(&process).wait();
    let well = status.as_ref().is_ok_and(|s| s.success());
    if well {
        return (all(), None);
    }
    let why = if hung.load(Ordering::Relaxed) {
        format!("hung for {} s", LONGEST.as_secs())
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("{s}"))
    };
    (made, Some(why))
}

/// What such a process does.
fn make(dir: &Path, these: &str, threads: usize) -> Result<()> {
    let these: Vec<usize> = these.split(',').map(|n| n.parse().context("--these")).collect::<Result<_>>()?;
    let cfg = victory_core::Config::load()?;
    victory_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let out = Mutex::new(std::io::stdout());
    known::make(dir, &these, threads, |n, came| {
        let mut out = lock(&out);
        let told = match came {
            None => writeln!(out, "at {n}"),
            Some((ms, there)) => writeln!(out, "made {n} {ms:.2} {}", u8::from(there)),
        };
        if told.and_then(|()| out.flush()).is_err() {
            // Whoever asked is gone.
            std::process::exit(1);
        }
    });
    // Without what a run's end does (nothing to save, the host's threads).
    let _ = lock(&out).flush();
    std::process::exit(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawn_then_slow_then_the_rest() {
        let listed = "\nbb 1200\n\ncc 4000.4\nbb 2500\ndd x\n";
        let slow = slow_times(listed);
        assert_eq!(slow.get("bb"), Some(&2500));
        assert_eq!(slow.get("cc"), Some(&4000));
        assert!(!slow.contains_key("dd"));
        let early: HashSet<&str> = ["ee", "bb"].into_iter().collect();
        let mut keys = vec!["aa", "bb", "cc", "dd", "ee", "ff"];
        keys.sort_by_key(|k| order(k, &early, &slow));
        // Drawn (the slow one first), known slow, then by key.
        assert_eq!(keys, ["bb", "ee", "cc", "aa", "dd", "ff"]);
    }
}
