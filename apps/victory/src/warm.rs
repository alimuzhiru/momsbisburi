//! `victory warm`: host pipelines made ahead of a run (`known_pipelines`), in
//! one process of their own at a time with threads (the driver keeps on disk
//! what one process makes at a time). That process lives for the whole warm
//! and is fed one pipeline at a time as its threads take them, so that no
//! thread waits for another's last one; a compiler that crashes or hangs
//! costs the pipelines it was making a second try, one by one, in a process
//! of their own, which names the bad one.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use victory_hle::known_pipelines as known;

/// A pipeline that takes longer is taken for one the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// As the runs count one that takes long.
const SLOW_MS: f64 = 1000.0;

fn folder() -> Result<PathBuf> {
    let cfg = victory_core::Config::load()?;
    Ok(cfg.cache_subdir("shaders")?.with_file_name("pipelines"))
}

/// How the warm's processes are given the processor (`--priority`).
fn class(priority: Option<&str>) -> Result<u32> {
    const IDLE_PRIORITY_CLASS: u32 = 0x40;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x4000;
    const NORMAL_PRIORITY_CLASS: u32 = 0x20;
    Ok(match priority.unwrap_or("idle") {
        "idle" => IDLE_PRIORITY_CLASS,
        "below" => BELOW_NORMAL_PRIORITY_CLASS,
        "normal" => NORMAL_PRIORITY_CLASS,
        other => anyhow::bail!("--priority {other}: idle, below or normal"),
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    jobs: Option<usize>,
    limit: Option<usize>,
    again: bool,
    used: bool,
    these: Option<String>,
    threads: Option<usize>,
    serve: bool,
    priority: Option<String>,
) -> Result<()> {
    let dir = folder()?;
    if let Some(these) = these {
        return make(&dir, &these, threads.unwrap_or(1));
    }
    if serve {
        return served(&dir, threads.unwrap_or(1));
    }
    let class = class(priority.as_deref())?;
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
    let jobs = jobs.unwrap_or(cores.saturating_sub(2)).max(1);
    println!(
        "{} pipelines known, {} made before ({fingerprint}), {} bad; {} to make, in one process with {jobs} threads",
        keys.len(),
        done.len(),
        bad.len(),
        all.len()
    );
    // One process, its `jobs` threads making pipelines at once and fed as
    // they take them: the driver keeps on disk what one process makes, not
    // what several make at once (`known::make`). Those known to take long
    // are spread over the warm, at most half the threads on them at once
    // (the first of them right away), so that the last ones are not a few
    // long compiles with the other threads idle, and the long ones do not
    // take every thread while the many quick ones wait.
    let mut queue = Queue::default();
    for &n in &all {
        let long = slow.get(keys[n].as_str()).is_some_and(|&ms| ms as f64 >= SLOW_MS);
        if long { &mut queue.long } else { &mut queue.quick }.push_back(n);
    }
    let long_at_once = (jobs / 2).max(1);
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
            let s = began.elapsed().as_secs_f64();
            println!("{count} of {}, {s:.0} s, {:.1} a second", all.len(), count as f64 / s.max(1e-3));
        }
        drop(state);
        let _ = writeln!(lock(&done_out), "{fingerprint} {}", keys[n]);
    };
    let mut fruitless = 0;
    while !queue.is_empty() {
        let Some((why, at)) = serve_child(&mut queue, jobs, long_at_once, class, &each) else { break };
        if at.is_empty() {
            // Ended before making any: not a pipeline's doing.
            fruitless += 1;
            anyhow::ensure!(fruitless < 3, "the warm's process ended three times with nothing begun: {why}");
            continue;
        }
        fruitless = 0;
        // Those it was making, one by one in a process of their own, in
        // the order begun: the one that process ends at is the bad one.
        let mut rest = at;
        while !rest.is_empty() {
            let (made, ended) = child(&rest, 1, class, &each);
            rest.retain(|n| !made.contains(n));
            let Some(why) = ended else { break };
            if let Some((&n, after)) = rest.split_first() {
                // The one it was at.
                println!("pipeline {n} {}: {why}", keys[n]);
                let _ = writeln!(lock(&bad_out), "{} {why}", keys[n]);
                lock(&state).2 += 1;
                rest = after.to_vec();
            }
        }
    }
    let (mut times, refused, crashed) = state.into_inner().unwrap_or_else(|e| e.into_inner());
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times.get((times.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    let took = began.elapsed().as_secs_f64();
    println!(
        "{} made in {took:.0} s, {:.1} a second ({refused} have no host pipeline, {crashed} ended their process); ms each: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}, sum {:.0} s",
        times.len(),
        times.len() as f64 / took.max(1e-3),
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

/// What is left to make: those known to take long and the rest, each in
/// the order given.
#[derive(Default)]
struct Queue {
    long: VecDeque<usize>,
    quick: VecDeque<usize>,
}

impl Queue {
    fn is_empty(&self) -> bool {
        self.long.is_empty() && self.quick.is_empty()
    }

    /// The next to give a process with `long` of the long ones in hand: a
    /// long one while fewer than `most` are, else a quick one while any are.
    fn take(&mut self, long: usize, most: usize) -> Option<(usize, bool)> {
        if long < most
            && let Some(n) = self.long.pop_front()
        {
            return Some((n, true));
        }
        if let Some(n) = self.quick.pop_front() {
            return Some((n, false));
        }
        self.long.pop_front().map(|n| (n, true))
    }

    fn give_back(&mut self, n: usize, long: bool) {
        if long { &mut self.long } else { &mut self.quick }.push_front(n);
    }
}

/// What the parent knows of the process it feeds.
struct Feed<'a> {
    queue: &'a mut Queue,
    input: Option<std::process::ChildStdin>,
    /// Sent, not yet begun, in the order sent; whether long.
    sent: VecDeque<(usize, bool)>,
    /// Begun, not yet made: since when, whether long.
    making: HashMap<usize, (Instant, bool)>,
    /// Long ones sent or begun.
    long: usize,
}

impl Feed<'_> {
    /// Sends the process what its threads take next, up to `ahead` waiting
    /// in its input; the input is closed once all are sent.
    fn top_up(&mut self, ahead: usize, long_at_once: usize) {
        while self.sent.len() < ahead {
            let Some(input) = self.input.as_mut() else { return };
            let Some((n, long)) = self.queue.take(self.long, long_at_once) else { break };
            if writeln!(input, "{n}").and_then(|()| input.flush()).is_err() {
                self.queue.give_back(n, long);
                self.input = None;
                return;
            }
            self.long += usize::from(long);
            self.sent.push_back((n, long));
        }
        if self.queue.is_empty() {
            // Its threads end after the last.
            self.input = None;
        }
    }
}

/// Has one process make what is in `queue` with `threads` threads, fed as
/// they take them. `None` once it made them all; else how it ended and the
/// pipelines it was making then (in the order it began them); those it had
/// not begun are back in `queue`.
fn serve_child(
    queue: &mut Queue,
    threads: usize,
    long_at_once: usize,
    class: u32,
    each: &impl Fn(usize, f64, bool),
) -> Option<(String, Vec<usize>)> {
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        Command::new(exe)
            .args(["warm", "--serve", "--threads", &threads.to_string()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(class)
            .spawn()
    });
    let mut process = match spawned {
        Ok(p) => p,
        Err(e) => return Some((e.to_string(), Vec::new())),
    };
    let (Some(input), Some(out)) = (process.stdin.take(), process.stdout.take()) else {
        let _ = process.kill();
        return Some(("no pipes to its process".into(), Vec::new()));
    };
    let feed = Mutex::new(Feed { queue, input: Some(input), sent: VecDeque::new(), making: HashMap::new(), long: 0 });
    // As many waiting in its input as it has threads: a thread that is done
    // finds the next there.
    let ahead = threads;
    lock(&feed).top_up(ahead, long_at_once);
    let process = Mutex::new(process);
    let (heard, over) = (Mutex::new(Instant::now()), AtomicBool::new(false));
    let hung = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            while !over.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                let stuck = lock(&feed).making.values().any(|(since, _)| since.elapsed() > LONGEST);
                if stuck || lock(&heard).elapsed() > LONGEST {
                    hung.store(true, Ordering::Relaxed);
                    let _ = lock(&process).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            *lock(&heard) = Instant::now();
            let mut words = line.split(' ');
            match words.next() {
                Some("at") => {
                    let Some(Ok(n)) = words.next().map(str::parse::<usize>) else { continue };
                    let mut feed = lock(&feed);
                    if let Some(at) = feed.sent.iter().position(|&(m, _)| m == n)
                        && let Some((_, long)) = feed.sent.remove(at)
                    {
                        feed.making.insert(n, (Instant::now(), long));
                    }
                    feed.top_up(ahead, long_at_once);
                }
                Some("made") => {
                    let (Some(n), Some(ms), Some(there)) = (words.next(), words.next(), words.next()) else { continue };
                    let (Ok(n), Ok(ms)) = (n.parse::<usize>(), ms.parse::<f64>()) else { continue };
                    {
                        let mut feed = lock(&feed);
                        if let Some((_, long)) = feed.making.remove(&n) {
                            feed.long -= usize::from(long);
                        }
                        // A long one done: another may take its place.
                        feed.top_up(ahead, long_at_once);
                    }
                    each(n, ms, there == "1");
                }
                _ => {}
            }
        }
        over.store(true, Ordering::Relaxed);
    });
    let status = lock(&process).wait();
    let feed = feed.into_inner().unwrap_or_else(|e| e.into_inner());
    let Feed { queue, mut sent, making, .. } = feed;
    // Not begun: back to the queue, in their order.
    while let Some((n, long)) = sent.pop_back() {
        queue.give_back(n, long);
    }
    let mut at: Vec<(usize, Instant)> = making.iter().map(|(&n, &(since, _))| (n, since)).collect();
    at.sort_by_key(|&(_, since)| since);
    let at: Vec<usize> = at.into_iter().map(|(n, _)| n).collect();
    let well = status.as_ref().is_ok_and(|s| s.success());
    if well && at.is_empty() {
        return None;
    }
    let why = if hung.load(Ordering::Relaxed) {
        format!("hung for {} s", LONGEST.as_secs())
    } else if well {
        "ended before making all it began".into()
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("{s}"))
    };
    Some((why, at))
}

/// Has a process make `these` with `threads` threads; those it made, and
/// how it ended if not well.
fn child(these: &[usize], threads: usize, class: u32, each: &impl Fn(usize, f64, bool)) -> (HashSet<usize>, Option<String>) {
    let list: Vec<String> = these.iter().map(usize::to_string).collect();
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        Command::new(exe)
            .args(["warm", "--threads", &threads.to_string(), "--these", &list.join(",")])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(class)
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

/// Tells the parent of a pipeline begun (`at`) or made.
fn tell(out: &Mutex<std::io::Stdout>, n: usize, came: Option<(f64, bool)>) {
    let mut out = lock(out);
    let told = match came {
        None => writeln!(out, "at {n}"),
        Some((ms, there)) => writeln!(out, "made {n} {ms:.2} {}", u8::from(there)),
    };
    if told.and_then(|()| out.flush()).is_err() {
        // Whoever asked is gone.
        std::process::exit(1);
    }
}

/// What the process `serve_child` feeds does: the pipelines numbered in
/// its input, one a line, until the input is closed; its static sampler
/// prelude before anything else (`known::serve`).
fn served(dir: &Path, threads: usize) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    victory_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let out = Mutex::new(std::io::stdout());
    let next = || {
        loop {
            let mut line = String::new();
            match std::io::stdin().read_line(&mut line) {
                Ok(0) | Err(_) => return None,
                Ok(_) => {
                    if let Ok(n) = line.trim().parse() {
                        return Some(n);
                    }
                }
            }
        }
    };
    known::serve(dir, threads, next, |n, came| tell(&out, n, came));
    // Without what a run's end does (nothing to save, the host's threads).
    let _ = lock(&out).flush();
    std::process::exit(0)
}

/// What a `--these` process does (the one-by-one tries).
fn make(dir: &Path, these: &str, threads: usize) -> Result<()> {
    let these: Vec<usize> = these.split(',').map(|n| n.parse().context("--these")).collect::<Result<_>>()?;
    let cfg = victory_core::Config::load()?;
    victory_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let out = Mutex::new(std::io::stdout());
    known::make(dir, &these, threads, |n, came| tell(&out, n, came));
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

    #[test]
    fn long_ones_take_at_most_their_share() {
        let mut q = Queue { long: [1, 2, 3].into(), quick: [10, 11].into() };
        // Two long ones at most: long, long, then quick ones while any.
        let mut long = 0;
        let mut got = Vec::new();
        while let Some((n, is_long)) = q.take(long, 2) {
            long += usize::from(is_long);
            got.push(n);
        }
        assert_eq!(got, [1, 2, 10, 11, 3]);
        q.give_back(3, true);
        q.give_back(11, false);
        assert_eq!(q.take(0, 2), Some((3, true)));
        assert_eq!(q.take(2, 2), Some((11, false)));
        assert!(q.is_empty());
    }
}
