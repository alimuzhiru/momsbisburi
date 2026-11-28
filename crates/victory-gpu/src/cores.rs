//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    cpu_set_infos().iter().map(|s| (s.id, s.class)).collect()
}

/// A processor set of group 0: its id, efficiency class (higher is faster),
/// physical core and logical processor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpuSet {
    pub(crate) id: u32,
    pub(crate) class: u8,
    pub(crate) core: u8,
    pub(crate) logical: u8,
}

/// The system's processor sets of group 0 ([`CpuSet`]).
fn cpu_set_infos() -> Vec<CpuSet> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push(CpuSet { id: set.Id, class: set.EfficiencyClass, core: set.CoreIndex, logical: set.LogicalProcessorIndex });
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`VICTORY_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal). A frame's timeline in the first gameplay area (run timeline,
/// 2026-11-26) had such threads woken and not running yet for 4-11 ms of its
/// chain: the listing threads up to 5.4 ms at a time, while the title's own
/// workers held every processor.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

/// `VICTORY_SUBMIT_CORE`: 0 (the default) nothing; 1: one physical fast
/// core for the submitting thread alone (it runs on one of its logical
/// processors, the other stays idle): every other thread of ours and of the
/// title is kept off it; 2: as 1, but only our threads are kept off (the
/// title's may use it); 3: as 1, and a second whole core for the relay's
/// thread (the copy-back and landing).
///
/// The submitting thread is the frame's critical path, ~98% busy; on the
/// i7-14700F our helpers and the title's workers all compete for the 16
/// logical processors of the 8 fast cores, so it often shares its physical
/// core with a busy sibling.
fn submit_core() -> u32 {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("VICTORY_SUBMIT_CORE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(3))
}

/// What [`submit_core`] chose.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The submitting thread's logical processor, and its whole core.
    pub(crate) submit: u32,
    pub(crate) submit_core: (u8, Vec<u32>),
    /// With 3: the relay's, and its whole core.
    pub(crate) relay: Option<u32>,
    pub(crate) relay_core: Option<(u8, Vec<u32>)>,
    /// The fast sets left for our other threads.
    pub(crate) others_fast: Vec<u32>,
    /// With 1 and 3: every set but the cores kept, for the process's other
    /// threads (the title's too).
    pub(crate) process: Option<Vec<u32>>,
}

/// The cores of the fastest class with two logical processors (or one where
/// none has two), the highest core index first (core 0 takes most of the
/// system's interrupts): each core's index and its set ids, in order of
/// logical processor.
fn fast_cores(sets: &[CpuSet]) -> Vec<(u8, Vec<u32>)> {
    let best = sets.iter().map(|s| s.class).max().unwrap_or(0);
    let mut cores: Vec<(u8, Vec<(u8, u32)>)> = Vec::new();
    for s in sets.iter().filter(|s| s.class == best) {
        match cores.iter_mut().find(|c| c.0 == s.core) {
            Some(c) => c.1.push((s.logical, s.id)),
            None => cores.push((s.core, vec![(s.logical, s.id)])),
        }
    }
    let most = cores.iter().map(|c| c.1.len()).max().unwrap_or(0);
    let mut cores: Vec<(u8, Vec<u32>)> = cores
        .into_iter()
        .filter(|c| c.1.len() == most)
        .map(|(core, mut ids)| {
            ids.sort_unstable();
            (core, ids.into_iter().map(|(_, id)| id).collect())
        })
        .collect();
    cores.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    cores
}

/// The plan for `mode` ([`submit_core`]) on `sets`; `None` if there are
/// not enough fast cores to keep some (at least two must be left).
pub(crate) fn plan(sets: &[CpuSet], mode: u32) -> Option<Plan> {
    if mode == 0 {
        return None;
    }
    let cores = fast_cores(sets);
    let kept = if mode == 3 { 2 } else { 1 };
    let all_fast: usize = cores.len();
    if all_fast < kept + 2 {
        return None;
    }
    let submit_core = cores[0].clone();
    let relay_core = (mode == 3).then(|| cores[1].clone());
    let reserved: Vec<u32> = submit_core.1.iter().chain(relay_core.iter().flat_map(|c| c.1.iter())).copied().collect();
    let best = sets.iter().map(|s| s.class).max().unwrap_or(0);
    let others_fast: Vec<u32> = sets.iter().filter(|s| s.class == best && !reserved.contains(&s.id)).map(|s| s.id).collect();
    let process = (mode != 2).then(|| sets.iter().filter(|s| !reserved.contains(&s.id)).map(|s| s.id).collect());
    Some(Plan {
        submit: submit_core.1[0],
        relay: relay_core.as_ref().map(|c| c.1[0]),
        submit_core,
        relay_core,
        others_fast,
        process,
    })
}

/// [`plan`] for this machine, made (and the process's default sets set)
/// once: early in startup ([`reserve_cores`]) or at the first thread that
/// asks.
fn the_plan() -> Option<&'static Plan> {
    static PLAN: std::sync::OnceLock<Option<Plan>> = std::sync::OnceLock::new();
    PLAN.get_or_init(|| {
        let mode = submit_core();
        if mode == 0 {
            return None;
        }
        let sets = cpu_set_infos();
        let Some(plan) = plan(&sets, mode) else {
            tracing::warn!(mode, sets = sets.len(), "VICTORY_SUBMIT_CORE: not enough fast cores to keep any; nothing kept");
            return None;
        };
        let mut process_set = None;
        if let Some(ids) = &plan.process {
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessDefaultCpuSets};
            // SAFETY: this process and a list of the system's own set ids.
            process_set = Some(unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), ids.as_ptr(), ids.len() as u32) } != 0);
        }
        tracing::info!(
            mode,
            submit_core = plan.submit_core.0,
            submit_core_sets = ?plan.submit_core.1,
            submit_set = plan.submit,
            relay_core = ?plan.relay_core.as_ref().map(|c| c.0),
            relay_core_sets = ?plan.relay_core.as_ref().map(|c| c.1.clone()),
            relay_set = ?plan.relay,
            others_fast = plan.others_fast.len(),
            process_sets = ?plan.process.as_ref().map(Vec::len),
            process_set,
            of = sets.len(),
            "VICTORY_SUBMIT_CORE: cores kept"
        );
        Some(plan)
    })
    .as_ref()
}

/// Early in startup, before the title's threads: with `VICTORY_SUBMIT_CORE`
/// 1 or 3, the process's default processor sets leave the kept cores out
/// (threads without sets of their own, the title's, run elsewhere).
pub fn reserve_cores() {
    let _ = the_plan();
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if let Some(plan) = the_plan() {
        let alone = match what {
            "victory-submit" => Some(plan.submit),
            "victory-relay" => plan.relay,
            _ => None,
        };
        let ids: Vec<u32> = match alone {
            Some(id) => vec![id],
            None if stage() < from => return,
            None => plan.others_fast.clone(),
        };
        // SAFETY: our own thread and a list of the system's own set ids.
        let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), ids.len() as u32) } != 0;
        tracing::info!(what, sets = ?ids, ok, "the thread's processor sets (VICTORY_SUBMIT_CORE)");
        return;
    }
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        (fast_of(&sets), sets.len())
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An i7-14700F as the system lists it: 8 fast cores with two logical
    /// processors each (sets 256-271, class 1), 12 slow ones (272-283).
    fn i7_14700f() -> Vec<CpuSet> {
        let mut sets = Vec::new();
        for core in 0..8u8 {
            for l in 0..2u8 {
                sets.push(CpuSet { id: 256 + u32::from(core) * 2 + u32::from(l), class: 1, core, logical: core * 2 + l });
            }
        }
        for e in 0..12u8 {
            sets.push(CpuSet { id: 272 + u32::from(e), class: 0, core: 8 + e, logical: 16 + e });
        }
        sets
    }

    #[test]
    fn the_submitting_thread_gets_the_last_fast_core_whole() {
        let sets = i7_14700f();
        assert_eq!(plan(&sets, 0), None);
        let p = plan(&sets, 1).unwrap();
        assert_eq!(p.submit_core, (7, vec![270, 271]));
        assert_eq!(p.submit, 270);
        assert_eq!(p.relay, None);
        assert_eq!(p.others_fast, (256..270).collect::<Vec<_>>());
        let process = p.process.unwrap();
        assert_eq!(process.len(), 26);
        assert!(!process.contains(&270) && !process.contains(&271) && process.contains(&283));
        // 2: the title's threads keep every set.
        assert_eq!(plan(&sets, 2).unwrap().process, None);
        // 3: the relay gets the core before it.
        let p = plan(&sets, 3).unwrap();
        assert_eq!(p.relay_core, Some((6, vec![268, 269])));
        assert_eq!(p.relay, Some(268));
        assert_eq!(p.others_fast, (256..268).collect::<Vec<_>>());
        assert_eq!(p.process.unwrap().len(), 24);
    }

    #[test]
    fn without_enough_fast_cores_nothing_is_kept() {
        // Two fast cores and slow ones: keeping one leaves one.
        let sets: Vec<CpuSet> = i7_14700f().into_iter().filter(|s| s.class == 0 || s.core < 2).collect();
        assert_eq!(plan(&sets, 1), None);
        // All alike: the cores of the one class are the fast ones.
        let alike: Vec<CpuSet> = i7_14700f().into_iter().map(|s| CpuSet { class: 0, ..s }).collect();
        let p = plan(&alike, 1).unwrap();
        assert_eq!(p.submit_core, (7, vec![270, 271]));
        assert!(fast_cores(&[]).is_empty());
    }

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }
}
