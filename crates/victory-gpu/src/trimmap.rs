//! (zerocopy) `VICTORY_TRIM_MAPPED`: keeps big file mappings that are not ours out of the
//! working set.
//!
//! Measured (runs nep2SLM, fps, water; `resident line` and a look at the process from outside):
//! of a 19-25 GB working set, 9-18 GB is two views of the display driver's shader cache files
//! (`%LOCALAPPDATA%\NVIDIA\DXCache\*.nvph`, 16 GiB and 8 GiB, mapped whole by the driver,
//! read-write). They are file pages: clean or written back to their file, never charged to
//! commit, and the driver touches a small part of them again once a pipeline is in its own
//! memory. Left alone they stay in the working set and push the PC out of free memory (the
//! runs show 0.5-2 GB free).
//!
//! The switch takes such pages out of the working set every few seconds with `VirtualUnlock`
//! on ranges that are not locked (documented: it "removes such pages from the working set").
//! They go to the standby list (or are written back first, if dirty): still cached, free for
//! any other use, and soft-faulted back in microseconds if the driver reads them again. Nothing
//! of the title's or ours is touched: only mapped views of a driver's shader cache file
//! (a `DXCache`, `DxcCache` or `ShaderCache` folder) outside the title's ranges, of
//! `VICTORY_TRIM_MAPPED_MIN_MB` (64) or more.
//!
//! Measured (runs zcBase / zcTrim2, play settings, Series S, 120-540 s): working set median
//! 18.6 -> 13.3 GB (max 22.1 -> 17.1), the PC's free memory median 2.9 -> 8.3 GB (min 0.4 ->
//! 4.3), frame time median 78.7 -> 82.0 ms (p90 114 -> 120: within run-to-run noise), VRAM
//! unchanged.
//!
//! `VICTORY_TRIM_MAPPED`: 0 (unset) off; N > 0 the period in seconds (1 = every second).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery, VirtualUnlock,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetMappedFileNameW, K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

fn period_s() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("VICTORY_TRIM_MAPPED").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

fn min_bytes() -> usize {
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("VICTORY_TRIM_MAPPED_MIN_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64) << 20
    })
}

/// Trims so far, working-set bytes they took out (sum of before - after), the last pass's.
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn working_set() -> u64 {
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.WorkingSetSize as u64
}

/// The file behind the mapped view at `at`, if any.
fn file_of(at: usize) -> Option<String> {
    let mut name = [0u16; 512];
    // SAFETY: our own process, a buffer of the given length.
    let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), at as *const _, name.as_mut_ptr(), name.len() as u32) };
    (n > 0).then(|| String::from_utf16_lossy(&name[..n as usize]))
}

/// Mapped allocations backed by a named file, of [`min_bytes`] or more, outside title memory:
/// (base, committed bytes, file).
fn candidates() -> Vec<(usize, usize, String)> {
    let titles = crate::titlemem::snapshot();
    let in_title = |a: usize| titles.iter().any(|&(b, len, _)| a >= b && a < b + len);
    let mut found: Vec<(usize, usize)> = Vec::new();
    let mut a = 0usize;
    loop {
        // SAFETY: plain data the call fills in.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of any address is allowed.
        if unsafe { VirtualQuery(a as *const _, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        // Title memory lies below 2^40 (xmem's address ranges): skip it fast.
        if m.State == MEM_COMMIT && m.Type == MEM_MAPPED && (m.AllocationBase as usize) >= 1 << 40 {
            let base = m.AllocationBase as usize;
            match found.last_mut() {
                Some(l) if l.0 == base => l.1 += m.RegionSize,
                _ => found.push((base, m.RegionSize)),
            }
        }
        let next = m.BaseAddress as usize + m.RegionSize;
        if next <= a || next >= 0x7fff_ffff_0000 {
            break;
        }
        a = next;
    }
    found
        .into_iter()
        .filter(|&(base, len)| len >= min_bytes() && !in_title(base))
        .filter_map(|(base, len)| file_of(base).map(|f| (base, len, f)))
        // Only display drivers' shader caches (NVIDIA `DXCache`, AMD `DxcCache`, Intel
        // `ShaderCache`): our own pipeline library is a mapped file too, and once saved its old
        // view shows as a deleted file (`\$Extend\$Deleted\...`, run zcTrim2), so a name
        // test that excludes ours is not enough.
        .filter(|(_, _, f)| {
            let f = f.to_ascii_lowercase();
            ["\\dxcache\\", "\\dxccache\\", "shadercache"].iter().any(|k| f.contains(k))
        })
        .collect()
}

/// Starts the trimming thread once, if the switch is on.
pub(crate) fn start() {
    if period_s() == 0 {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("trim-mapped".into()).spawn(|| {
            let mut list: Vec<(usize, usize, String)> = Vec::new();
            let mut pass = 0u64;
            loop {
                // New views come as the driver opens more cache files: look again now and then.
                if pass.is_multiple_of(30u64.div_ceil(period_s()).max(1)) {
                    let fresh = candidates();
                    for c in &fresh {
                        if !list.iter().any(|l| l.0 == c.0) {
                            tracing::info!(
                                base = format_args!("{:#x}", c.0),
                                mb = c.1 >> 20,
                                file = %c.2,
                                "a big file mapping not ours: kept out of the working set (VICTORY_TRIM_MAPPED)"
                            );
                        }
                    }
                    list = fresh;
                }
                let before = working_set();
                for &(base, len, _) in &list {
                    // SAFETY: a mapped view we only ask Windows to take out of the working set;
                    // its pages stay valid and fault back in on use. It fails with
                    // ERROR_NOT_LOCKED on unlocked pages, which is the point.
                    unsafe { VirtualUnlock(base as *const _, len) };
                }
                let took = before.saturating_sub(working_set());
                STATS[0].fetch_add(1, Relaxed);
                STATS[1].fetch_add(took, Relaxed);
                STATS[2].store(took, Relaxed);
                pass += 1;
                std::thread::sleep(std::time::Duration::from_secs(period_s()));
            }
        });
    });
}

/// The ram line's part, empty with the switch off.
pub(crate) fn line() -> String {
    if period_s() == 0 {
        return String::new();
    }
    format!(
        "; driver file mappings trimmed (VICTORY_TRIM_MAPPED): {} passes, {} MB taken out of the working set in all, {} MB at the last",
        STATS[0].load(Relaxed),
        STATS[1].load(Relaxed) >> 20,
        STATS[2].load(Relaxed) >> 20
    )
}
