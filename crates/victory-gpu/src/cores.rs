//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    cpu_cores().into_iter().map(|(id, class, _)| (id, class)).collect()
}

/// [`cpu_sets`], each with the index of its core (two sets of one core are
/// its two hardware threads).
fn cpu_cores() -> Vec<(u32, u8, u8)> {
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
            sets.push((set.Id, set.EfficiencyClass, set.CoreIndex));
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

/// A core of its own for the thread that prepares and sends submissions
/// (`VICTORY_SUBMIT_CORE=1`; off by default): it is kept on both hardware
/// threads of one fast core, and every other thread of the process off them
/// (ours by [`ask`], the title's and the driver's by the process's default
/// sets). Off: it shares the fast cores with the threads of ours asked there.
///
/// Why: in the opening and the house (runs ct-base-a, hs-base-a) that thread
/// worked 60-66 ms of a 64-69 ms frame and every frame waited for it, while
/// eight threads of ours translated list calls (220-280 ms a frame, all of
/// them), six helped it with refreshes and others landed flights and read
/// the heaps' records: more busy threads than the eight fast cores have
/// hardware threads. A fast core shared with another busy thread gives each
/// of the two some 60-70% of what it does alone; what this costs is a core
/// less for everything else. The frame line's split
/// (`VICTORY_PREP_BREAKDOWN=1`) says how much of its working time the thread
/// was on a processor.
///
/// The sets reserved and those left to the rest; `None` without the switch,
/// or where there are not two cores to choose from.
fn submit_core() -> Option<&'static (Vec<u32>, Vec<u32>)> {
    static CORE: std::sync::OnceLock<Option<(Vec<u32>, Vec<u32>)>> = std::sync::OnceLock::new();
    CORE.get_or_init(|| {
        if !crate::switch::on("VICTORY_SUBMIT_CORE") {
            return None;
        }
        let (own, rest) = core_apart(&cpu_cores())?;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessDefaultCpuSets};
        // SAFETY: our own process and a list of the system's own set ids.
        let ok = unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), rest.as_ptr(), rest.len() as u32) };
        if ok == 0 {
            tracing::warn!(error = %std::io::Error::last_os_error(), "the process's threads could not be kept off the submitting thread's core (VICTORY_SUBMIT_CORE)");
        }
        tracing::info!(core = ?own, rest = rest.len(), "a core of its own for the submitting thread (VICTORY_SUBMIT_CORE=1)");
        Some((own, rest))
    })
    .as_ref()
}

/// Of `sets` (id, class, core): the sets of the fast core with the highest
/// index (not the first, which takes the system's interrupts), and all the
/// others; `None` if there is one core.
fn core_apart(sets: &[(u32, u8, u8)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let best = sets.iter().map(|s| s.1).max()?;
    let core = sets.iter().filter(|s| s.1 == best).map(|s| s.2).max()?;
    let (own, rest): (Vec<&(u32, u8, u8)>, Vec<&(u32, u8, u8)>) = sets.iter().partition(|s| s.2 == core && s.1 == best);
    if rest.is_empty() {
        return None;
    }
    Some((own.iter().map(|s| s.0).collect(), rest.iter().map(|s| s.0).collect()))
}

/// [`keep_on_fast_cores`] for the thread that prepares and sends
/// submissions: with `VICTORY_SUBMIT_CORE=1` the core of its own
/// ([`submit_core`]).
pub(crate) fn keep_submitting_thread(what: &str) {
    let Some((own, _)) = submit_core() else {
        keep_on_fast_cores(what);
        return;
    };
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), own.as_ptr(), own.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on its own core");
    }
}

/// `VICTORY_PRIORITY_TIERS=<submit>,<helpers>,<many>` (local tuning; each -2 to 2): the submitting
/// thread, the threads that work for it or that a frame waits for one by one (`from` 1 and 2), and
/// those whose work is ahead of the frame (`from` 3: lists translated, some landing threads). With
/// `VICTORY_HELPER_PRIORITY` all of them ran at one priority, the eight list translators beside the
/// submitting thread and its helpers, and those were woken and not running yet while holding the
/// write watch's journal. Takes the place of `VICTORY_HELPER_PRIORITY` where given.
fn priority_tiers() -> Option<[i32; 3]> {
    static TIERS: std::sync::OnceLock<Option<[i32; 3]>> = std::sync::OnceLock::new();
    *TIERS.get_or_init(|| {
        let v = std::env::var("VICTORY_PRIORITY_TIERS").ok()?;
        let p: Vec<i32> = v.split(',').filter_map(|s| s.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2)).collect();
        (p.len() == 3).then(|| [p[0], p[1], p[2]])
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if let Some(tiers) = priority_tiers() {
        let priority = if what == "victory-submit" { tiers[0] } else if from <= 2 { tiers[1] } else { tiers[2] };
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::info!(what, priority, set, "the thread's priority (VICTORY_PRIORITY_TIERS)");
    } else if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        let mut fast = fast_of(&sets);
        // Not the submitting thread's own core (`VICTORY_SUBMIT_CORE=1`).
        if let Some((own, _)) = submit_core() {
            fast.retain(|id| !own.contains(id));
        }
        (fast, sets.len())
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

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn the_submitting_thread_gets_the_last_fast_core_whole() {
        // Two fast cores of two hardware threads, two slow ones.
        let sets = [(256, 1, 0), (257, 1, 0), (258, 1, 1), (259, 1, 1), (260, 0, 2), (261, 0, 3)];
        assert_eq!(core_apart(&sets), Some((vec![258, 259], vec![256, 257, 260, 261])));
        // All alike: the last core.
        assert_eq!(core_apart(&[(1, 0, 0), (2, 0, 1)]), Some((vec![2], vec![1])));
        assert_eq!(core_apart(&[(1, 0, 0)]), None);
        assert_eq!(core_apart(&[]), None);
    }
}
