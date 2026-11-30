//! `victory prepare`: what can be made before the title first starts, so
//! that its first start does not spend minutes translating and compiling:
//!
//! 1. every shader container in the game's files (the engine's shader
//!    archive, whose records are deflate-packed, and the executable's and
//!    libraries' own) translated into the run's shader cache, as `translate
//!    --warm all` does;
//! 2. the host pipeline of every compute program made, so that the driver's
//!    cache on disk has it (a compute pipeline needs no draw state, so it is
//!    known from its container alone), in processes of their own as `warm`
//!    makes them;
//! 3. what `warm --used` does: the graphics pipelines earlier runs drew with
//!    (`VICTORY_PIPELINE_BOOK=1`), and those of shader lists taken in
//!    (`victory pipelines import`, or `pipelines\*.vplist` beside this
//!    program, taken in once): their shaders' containers are taken from the
//!    game's own files, by their hashes, as step 1 found them.
//!
//! It goes on where it was stopped: translations already in the cache are
//! found there, and the compute pipelines made are listed in
//! `pipelines/prepare-done.txt` by the fingerprint `warm` keys its list by
//! (translator, settings, driver). Nothing here changes a translation.
//!
//! Its lines for a front end (stdout):
//!
//! ```text
//! prepare: step <n>/3 <name>
//! prepare: <done> of <total>          (at least once a second while a step runs)
//! prepare: step <n>/3 done: <summary>
//! prepare: done: <summary>
//! ```

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use victory_shader::{Container, DxilProgram, FourCC, HwStage, ShaderKind, native_programs};

use crate::shader::{MAX_FILE, sources};
use crate::warm::{child, folder, lock};

/// Compute pipelines a process makes before another takes its place.
const AT_ONCE: usize = 60;
const COMPUTE_FILE: &str = "prepare-compute.bin";
const DONE_FILE: &str = "prepare-done.txt";
const BAD_FILE: &str = "prepare-bad.txt";

pub struct Options {
    pub paths: Vec<PathBuf>,
    pub jobs: Option<usize>,
    pub all_files: bool,
    pub idle: bool,
    /// Make the pipelines made before again too.
    pub again: bool,
    pub hashes: Option<PathBuf>,
}

pub fn run(o: Options, compute_these: Option<String>) -> Result<()> {
    if let Some(these) = compute_these {
        return make_compute(&these);
    }
    victory_hle::runtime::lower_priority(o.idle);
    let began = Instant::now();
    let cfg = victory_core::Config::load()?;
    let shaders = cfg.cache_subdir("shaders")?;
    victory_hle::modules::d3d12x::use_shader_cache(shaders.clone());
    let paths = crate::default_paths(o.paths)?;
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let threads = o.jobs.unwrap_or((cores * 2 / 3).max(2)).max(1);

    // Step 1: translations.
    say("step 1/3 translating shaders");
    let found = find(&paths, o.all_files, threads)?;
    say(&format!(
        "found {} shaders ({} compute) in {} files, {:.0} s",
        found.owners.len(),
        found.owners.values().filter(|w| w.compute).count(),
        found.files.len(),
        began.elapsed().as_secs_f64()
    ));
    if let Some(file) = &o.hashes {
        let mut text = String::new();
        for (hash, w) in &found.owners {
            text += &format!("{} {}\n", &hash.to_hex()[..16], if w.compute { "compute" } else { "other" });
        }
        std::fs::write(file, text)?;
    }
    let step = Instant::now();
    // What was translated now, by the entries the cache gained (the translator's
    // own count cannot tell one thread's from another's).
    let before = entries(&shaders);
    let (counts, compute, why_not) = translate_all(&found, threads);
    let failed = counts[2];
    let new = entries(&shaders).saturating_sub(before).min(counts[0] + counts[1]);
    let there = counts[0] + counts[1] - new;
    say(&format!(
        "step 1/3 done: {} shaders: {new} translated now, {there} in the cache already, {failed} do not translate; {:.0} s",
        new + there + failed,
        step.elapsed().as_secs_f64()
    ));
    for (n, why) in why_not.iter().take(8) {
        println!("  {n:>5}  {why}");
    }

    // Step 2: compute pipelines.
    say("step 2/3 building compute shaders");
    let step = Instant::now();
    let (made, of, bad, ms) = build_compute(compute, threads, o.again)?;
    say(&format!(
        "step 2/3 done: {made} of {of} compute pipelines built, {bad} could not be built; {:.0} s ({ms})",
        step.elapsed().as_secs_f64()
    ));

    // Step 3: the graphics pipelines earlier runs drew with.
    say("step 3/3 building recorded pipelines");
    let step = Instant::now();
    // A shader list shipped beside this program (`pipelines\starter.vplist`),
    // once; then the containers the recorded pipelines name, from the game's
    // own files.
    let dir = folder()?;
    let (listed, to_build) = crate::pipelist::import_starters(&dir);
    if listed > 0 || to_build > 0 {
        say(&format!("took in a shader list beside this program: {listed} pipelines, {to_build} to build"));
    }
    let (filled, absent) = fill_shaders(&found)?;
    if filled > 0 || absent > 0 {
        say(&format!(
            "{filled} shaders of recorded pipelines taken from the game's files{}",
            if absent > 0 { format!(", {absent} not in this game's files (their pipelines are left out)") } else { String::new() }
        ));
    }
    let done = AtomicUsize::new(0);
    let total = AtomicUsize::new(0);
    let (warmed, to_warm) = ticking(&done, &total, || {
        crate::warm::build(Some(threads), None, o.again, true, &|n, of| {
            total.store(of, Ordering::Relaxed);
            done.store(n, Ordering::Relaxed);
        })
    })?;
    say(&format!(
        "step 3/3 done: {warmed} of {to_warm} recorded pipelines built{}; {:.0} s",
        if to_warm == 0 { " (none recorded that are not built yet: play once with VICTORY_PIPELINE_BOOK=1)" } else { "" },
        step.elapsed().as_secs_f64()
    ));
    say(&format!(
        "done: {} shaders in the cache ({new} new, {failed} do not translate), {made} compute and {warmed} recorded pipelines built; {:.0} s",
        new + there,
        began.elapsed().as_secs_f64()
    ));
    Ok(())
}

/// Puts the containers the recorded pipelines name that the cache's
/// `known-shaders.bin` does not hold (a shader list taken in) there, from
/// the game's own files as step 1 found them: how many were put there, and
/// how many are not in this game's files.
fn fill_shaders(found: &Found) -> Result<(usize, usize)> {
    let dir = folder()?;
    let missing = victory_hle::known_pipelines::missing_shaders(&dir);
    let mut by_file: HashMap<usize, Vec<(usize, u8)>> = HashMap::new();
    let mut absent = 0;
    for (stage, hash) in &missing {
        match found.owners.get(&blake3::Hash::from_bytes(*hash)) {
            Some(w) => by_file.entry(w.file).or_default().push((w.source, *stage)),
            None => absent += 1,
        }
    }
    let mut files: Vec<(usize, Vec<(usize, u8)>)> = by_file.into_iter().collect();
    files.sort_unstable();
    let mut added = 0;
    for (file, mut wanted) in files {
        let Ok(data) = std::fs::read(&found.files[file]) else { continue };
        let jobs = sources(&data);
        wanted.sort_unstable();
        let mut batch = Vec::new();
        for (source, stage) in wanted {
            if let Some(bytes) = jobs.get(source).and_then(|j| j.bytes()) {
                batch.push((stage, bytes.into_owned()));
            }
            if batch.len() >= 512 {
                victory_hle::known_pipelines::add_shaders(&dir, &batch)?;
                added += std::mem::take(&mut batch).len();
            }
        }
        victory_hle::known_pipelines::add_shaders(&dir, &batch)?;
        added += batch.len();
    }
    Ok((added, absent))
}

/// Files in the shader cache's folder: one per translation.
fn entries(dir: &Path) -> usize {
    walkdir::WalkDir::new(dir).into_iter().filter_map(Result::ok).filter(|e| e.file_type().is_file()).count()
}

fn say(line: &str) {
    println!("prepare: {line}");
    let _ = std::io::stdout().flush();
}

/// Runs `f` while a thread says `<done> of <total>` once a second.
fn ticking<R>(done: &AtomicUsize, total: &AtomicUsize, f: impl FnOnce() -> R) -> R {
    ticking_in(done, total, "", f)
}

/// [`ticking`], with `unit` after the total (`" files"`: not the step's count).
fn ticking_in<R>(done: &AtomicUsize, total: &AtomicUsize, unit: &str, f: impl FnOnce() -> R) -> R {
    let over = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut last = Instant::now();
            while !over.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(100));
                if last.elapsed() >= Duration::from_secs(1) {
                    last = Instant::now();
                    say(&format!("{} of {}{unit}", done.load(Ordering::Relaxed), total.load(Ordering::Relaxed)));
                }
            }
        });
        let r = f();
        over.store(true, Ordering::Relaxed);
        say(&format!("{} of {}{unit}", done.load(Ordering::Relaxed), total.load(Ordering::Relaxed)));
        r
    })
}

/// Where each distinct container is first found.
struct Owner {
    file: usize,
    source: usize,
    compute: bool,
}

struct Found {
    files: Vec<PathBuf>,
    owners: HashMap<blake3::Hash, Owner>,
}

/// The files worth reading: the executable's and libraries' own containers
/// and the shader archives (`*shader*`; the engine's SGD5 records are found
/// inside whatever holds them). Without one there (another title), every
/// file, as `translate` reads them.
fn candidates(paths: &[PathBuf], all: bool) -> Vec<PathBuf> {
    let mut every = Vec::new();
    let mut picked = Vec::new();
    for root in paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name.ends_with(".exe") || name.ends_with(".dll") || name.contains("shader") {
                picked.push(entry.path().to_owned());
            }
            every.push(entry.path().to_owned());
        }
    }
    if all || !picked.iter().any(|p| p.file_name().is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().contains("shader"))) {
        every
    } else {
        picked
    }
}

fn find(paths: &[PathBuf], all: bool, threads: usize) -> Result<Found> {
    let files = candidates(paths, all);
    let read_done = AtomicUsize::new(0);
    let read_total = AtomicUsize::new(files.len());
    let owners = Mutex::new(HashMap::new());
    ticking_in(&read_done, &read_total, " files read", || {
        for (file, path) in files.iter().enumerate() {
            let Ok(data) = std::fs::read(path) else {
                read_done.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let jobs = sources(&data);
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(jobs.len()) {
                    s.spawn(|| {
                        loop {
                            let source = next.fetch_add(1, Ordering::Relaxed);
                            let Some(job) = jobs.get(source) else { break };
                            let Some(bytes) = job.bytes() else { continue };
                            let hash = blake3::hash(&bytes);
                            if lock(&owners).contains_key(&hash) {
                                continue;
                            }
                            let compute = is_compute(&bytes);
                            lock(&owners).entry(hash).or_insert(Owner { file, source, compute });
                        }
                    });
                }
            });
            read_done.fetch_add(1, Ordering::Relaxed);
        }
    });
    let owners = owners.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok(Found { files, owners })
}

/// Whether a container is a compute program: by its DXIL program's kind,
/// else by its native programs' stage.
fn is_compute(bytes: &[u8]) -> bool {
    let Ok(container) = Container::parse(bytes) else { return false };
    let Some(part) = container.part(FourCC::DXIL).or(container.part(FourCC::ACCC)) else { return false };
    if let Ok(p) = DxilProgram::parse(part.data) {
        return p.kind == ShaderKind::Compute;
    }
    native_programs(part.data).is_ok_and(|v| !v.is_empty() && v.iter().all(|n| n.stage == HwStage::Cs))
}

/// Translates every container found into the cache: how many now, how many
/// were there, how many do not translate; and the compute containers that
/// translate.
fn translate_all(found: &Found, threads: usize) -> ([usize; 3], Vec<(blake3::Hash, Vec<u8>)>, Vec<(usize, String)>) {
    let mut by_file: Vec<Vec<usize>> = vec![Vec::new(); found.files.len()];
    for w in found.owners.values() {
        by_file[w.file].push(w.source);
    }
    let done = AtomicUsize::new(0);
    let total = AtomicUsize::new(found.owners.len());
    let counts = [const { AtomicUsize::new(0) }; 3];
    let why_not = Mutex::new(HashMap::<String, usize>::new());
    let compute = Mutex::new(Vec::new());
    ticking(&done, &total, || {
        for (file, wanted) in by_file.iter_mut().enumerate() {
            if wanted.is_empty() {
                continue;
            }
            wanted.sort_unstable();
            let wanted = &*wanted;
            let Ok(data) = std::fs::read(&found.files[file]) else {
                done.fetch_add(wanted.len(), Ordering::Relaxed);
                counts[2].fetch_add(wanted.len(), Ordering::Relaxed);
                continue;
            };
            let jobs = sources(&data);
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(wanted.len()) {
                    s.spawn(|| {
                        while let Some(&source) = wanted.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let bytes = jobs.get(source).and_then(|j| j.bytes());
                            let which = match &bytes {
                                Some(bytes) => match victory_hle::modules::d3d12x::precompile(bytes) {
                                    Ok(false) => 0,
                                    Ok(true) => 1,
                                    Err(why) => {
                                        *lock(&why_not).entry(why).or_default() += 1;
                                        2
                                    }
                                },
                                None => 2,
                            };
                            counts[which].fetch_add(1, Ordering::Relaxed);
                            done.fetch_add(1, Ordering::Relaxed);
                            if which < 2
                                && let Some(bytes) = bytes
                            {
                                let hash = blake3::hash(&bytes);
                                if found.owners.get(&hash).is_some_and(|w| w.compute) {
                                    lock(&compute).push((hash, bytes.into_owned()));
                                }
                            }
                        }
                    });
                }
            });
        }
    });
    let mut compute = compute.into_inner().unwrap_or_else(|e| e.into_inner());
    compute.sort_by_key(|(h, _)| *h.as_bytes());
    let mut why_not: Vec<(usize, String)> =
        why_not.into_inner().unwrap_or_else(|e| e.into_inner()).into_iter().map(|(w, n)| (n, w)).collect();
    why_not.sort_by(|a, b| b.cmp(a));
    (counts.map(|c| c.into_inner()), compute, why_not)
}

/// Makes the compute pipelines not made before for this fingerprint, in
/// processes of ours (`--compute-these`): how many were made, of how many,
/// and how many could not be.
fn build_compute(compute: Vec<(blake3::Hash, Vec<u8>)>, threads: usize, again: bool) -> Result<(usize, usize, usize, String)> {
    let dir = folder()?;
    std::fs::create_dir_all(&dir)?;
    let fingerprint = victory_hle::known_pipelines::fingerprint();
    let listed = std::fs::read_to_string(dir.join(DONE_FILE)).unwrap_or_default();
    let done_before: HashSet<&str> =
        listed.lines().filter_map(|l| l.split_once(' ')).filter(|(of, _)| *of == fingerprint).map(|(_, h)| h).collect();
    let bad = std::fs::read_to_string(dir.join(BAD_FILE)).unwrap_or_default();
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let todo: Vec<(blake3::Hash, Vec<u8>)> = compute
        .into_iter()
        .filter(|(h, _)| {
            let hex = h.to_hex();
            (again || !done_before.contains(hex.as_str())) && !bad.contains(hex.as_str())
        })
        .collect();
    // The containers for the processes, by number.
    {
        let mut out = std::io::BufWriter::new(std::fs::File::create(dir.join(COMPUTE_FILE))?);
        for (hash, bytes) in &todo {
            out.write_all(hash.as_bytes())?;
            out.write_all(&(bytes.len() as u32).to_le_bytes())?;
            out.write_all(bytes)?;
        }
        out.flush()?;
    }
    let all: Vec<usize> = (0..todo.len()).collect();
    let chunks: Vec<&[usize]> = all.chunks(AT_ONCE).collect();
    let next = AtomicUsize::new(0);
    let made = AtomicUsize::new(0);
    let refused = AtomicUsize::new(0);
    let times = Mutex::new(Vec::<f64>::new());
    let total = AtomicUsize::new(todo.len());
    let done_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(dir.join(DONE_FILE))?);
    let bad_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(dir.join(BAD_FILE))?);
    let processes = threads.min(chunks.len());
    ticking(&made, &total, || {
        std::thread::scope(|s| {
            for _ in 0..processes {
                s.spawn(|| {
                    while let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let mut rest = chunk;
                        while !rest.is_empty() {
                            let list: Vec<String> = rest.iter().map(usize::to_string).collect();
                            let args = ["prepare".to_owned(), "--compute-these".to_owned(), list.join(",")];
                            let (n, ended) = child(&args, rest.len(), |n, ms, there| {
                                lock(&times).push(ms);
                                made.fetch_add(1, Ordering::Relaxed);
                                if !there {
                                    refused.fetch_add(1, Ordering::Relaxed);
                                }
                                if let Some((hash, _)) = todo.get(n) {
                                    let _ = writeln!(lock(&done_out), "{fingerprint} {}", hash.to_hex());
                                }
                            });
                            rest = &rest[n.min(rest.len())..];
                            match (ended, rest.split_first()) {
                                (Some(why), Some((&n, after))) => {
                                    if let Some((hash, _)) = todo.get(n) {
                                        println!("compute pipeline {}: {why}", &hash.to_hex()[..16]);
                                        let _ = writeln!(lock(&bad_out), "{} {why}", hash.to_hex());
                                    }
                                    refused.fetch_add(1, Ordering::Relaxed);
                                    made.fetch_add(1, Ordering::Relaxed);
                                    rest = after;
                                }
                                _ => break,
                            }
                        }
                    }
                });
            }
        });
    });
    let _ = std::fs::remove_file(dir.join(COMPUTE_FILE));
    let refused = refused.into_inner();
    let mut times = times.into_inner().unwrap_or_else(|e| e.into_inner());
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times.get((times.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    let ms = format!(
        "ms each: median {:.0}, p90 {:.0}, most {:.0}, sum {:.0} s",
        at(0.5),
        at(0.9),
        times.last().copied().unwrap_or(0.0),
        times.iter().sum::<f64>() / 1e3
    );
    Ok((made.into_inner().saturating_sub(refused), todo.len(), refused, ms))
}

/// What such a process does: makes the compute pipelines numbered `these`
/// in `prepare-compute.bin`, saying `made <n> <ms> <0|1>` for each.
fn make_compute(these: &str) -> Result<()> {
    let these: Vec<usize> = these.split(',').map(|n| n.parse().context("--compute-these")).collect::<Result<_>>()?;
    let cfg = victory_core::Config::load()?;
    victory_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let containers = read_compute(&folder()?.join(COMPUTE_FILE))?;
    let mut out = std::io::stdout();
    for n in these {
        let Some(bytes) = containers.get(n) else { continue };
        let _ = writeln!(out, "at {n}");
        let (ms, there) = victory_hle::known_pipelines::make_compute(bytes);
        let told = writeln!(out, "made {n} {ms:.2} {}", u8::from(there));
        if told.and_then(|()| out.flush()).is_err() {
            // Whoever asked is gone.
            std::process::exit(1);
        }
    }
    let _ = out.flush();
    std::process::exit(0)
}

fn read_compute(path: &Path) -> Result<Vec<Vec<u8>>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path).with_context(|| path.display().to_string())?.read_to_end(&mut bytes)?;
    let mut all = Vec::new();
    let mut at = 0;
    while let Some(head) = bytes.get(at..at + 36) {
        let len = u32::from_le_bytes([head[32], head[33], head[34], head[35]]) as usize;
        let Some(body) = bytes.get(at + 36..at + 36 + len) else { break };
        all.push(body.to_vec());
        at += 36 + len;
    }
    Ok(all)
}
