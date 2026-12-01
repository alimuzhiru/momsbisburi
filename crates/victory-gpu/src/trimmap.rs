//! `VICTORY_TRIM_MAPPED`: keeps the display driver's shader cache file views
//! out of the working set.
//!
//! Measured on play-nep (runs nep2SLM, fps, water; the resident line and a
//! look at the process from outside): of a 19-25 GB working set, 9-18 GB was
//! two views of the driver's shader cache files
//! (`%LOCALAPPDATA%\NVIDIA\DXCache\*.nvph`, 16 GiB and 8 GiB, mapped whole by
//! the driver, read-write). They are file pages: clean or written back to
//! their file, never charged to commit, and the driver touches a small part
//! of them again once a pipeline is in its own memory. Left alone they stay
//! in the working set and push the PC out of free memory. The more pipelines
//! `victory warm` has put in that cache, the bigger they are.
//!
//! The switch takes such pages out of the working set every few seconds with
//! `VirtualUnlock` on ranges that are not locked (documented: it "removes
//! such pages from the working set"). They go to the standby list (or are
//! written back first, if dirty): still cached, free for any other use, and
//! soft-faulted back in microseconds if the driver reads them again. Nothing
//! of the title's or ours is touched: only committed mapped views
//!
//! - allocated at or above 2^40, where title memory never is (the console's
//!   addresses are below it; `xmem` keeps them there);
//! - backed by a named file in a driver's shader cache folder (`DXCache`,
//!   `DxcCache` or `ShaderCache`): our own pipeline library is a mapped file
//!   too, and once saved its old view shows as a deleted file
//!   (`\$Extend\$Deleted\...`), so a test that only excludes its name is not
//!   enough;
//! - not the pipeline library's current view;
//! - of `VICTORY_TRIM_MAPPED_MIN_MB` (64) or more.
//!
//! Measured on play-nep (runs zcBase / zcTrim2, play settings, Series S,
//! 120-540 s): working set median 18.6 -> 13.3 GB (max 22.1 -> 17.1), the
//! PC's free memory median 2.9 -> 8.3 GB (min 0.4 -> 4.3), frame time median
//! 78.7 -> 82.0 ms (p90 114 -> 120: within run-to-run noise), VRAM unchanged.
//!
//! `VICTORY_TRIM_MAPPED`: 0 (unset) off; N > 0 the period in seconds (1 =
//! every second).
//!
//! Ported from play-nep 56cf4395 and e29df130 (alimuzoo22).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery, VirtualUnlock,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetMappedFileNameW, K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Title memory lies below this (the console's 40-bit addresses).
const TITLE_END: usize = 1 << 40;

fn period_s() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| parse_period(std::env::var("VICTORY_TRIM_MAPPED").ok().as_deref()))
}

/// The period in seconds a value of `VICTORY_TRIM_MAPPED` asks for; 0 off.
fn parse_period(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

fn min_bytes() -> usize {
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("VICTORY_TRIM_MAPPED_MIN_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            << 20
    })
}

/// Trims so far, working-set bytes they took out (sum of before - after),
/// the last pass's.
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
    let n = unsafe {
        K32GetMappedFileNameW(GetCurrentProcess(), at as *const _, name.as_mut_ptr(), name.len() as u32)
    };
    (n > 0).then(|| String::from_utf16_lossy(&name[..n as usize]))
}

/// Whether `file` (a mapped file's device path) is a display driver's shader
/// cache: NVIDIA `DXCache`, AMD `DxcCache`, Intel `ShaderCache`.
fn driver_cache(file: &str) -> bool {
    let f = file.to_ascii_lowercase();
    ["\\dxcache\\", "\\dxccache\\", "shadercache"].iter().any(|k| f.contains(k))
}

/// Mapped allocations backed by a driver's shader cache file, of
/// [`min_bytes`] or more, outside title memory and not our library's view:
/// (base, committed bytes, file).
fn candidates() -> Vec<(usize, usize, String)> {
    let ours = crate::pipeline::library_view();
    let mut found: Vec<(usize, usize)> = Vec::new();
    let mut a = 0usize;
    loop {
        // SAFETY: plain data the call fills in.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of any address is allowed.
        if unsafe { VirtualQuery(a as *const _, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        // Title memory lies below 2^40 (xmem's address ranges): skip it.
        if m.State == MEM_COMMIT && m.Type == MEM_MAPPED && (m.AllocationBase as usize) >= TITLE_END {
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
        .filter(|&(base, len)| len >= min_bytes() && !ours.is_some_and(|(at, n)| base < at + n.max(1) && at < base + len))
        .filter_map(|(base, len)| file_of(base).map(|f| (base, len, f)))
        .filter(|(_, _, f)| driver_cache(f))
        .collect()
}

/// Starts the trimming thread once, if the switch is on. Called by the
/// host's once-a-second sweep.
pub(crate) fn start() {
    if period_s() == 0 {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-trim-mapped".into()).spawn(|| {
            let mut list: Vec<(usize, usize, String)> = Vec::new();
            let mut pass = 0u64;
            let every = 30u64.div_ceil(period_s()).max(1);
            let told_every = 60u64.div_ceil(period_s()).max(1);
            loop {
                // New views come as the driver opens more cache files: look
                // again now and then.
                if pass.is_multiple_of(every) {
                    let fresh = candidates();
                    for c in &fresh {
                        if !list.iter().any(|l| l.0 == c.0) {
                            tracing::info!(
                                base = format_args!("{:#x}", c.0),
                                mb = c.1 >> 20,
                                file = %c.2,
                                "a driver shader cache file mapping: kept out of the working set (VICTORY_TRIM_MAPPED)"
                            );
                        }
                    }
                    list = fresh;
                }
                let before = working_set();
                for &(base, len, _) in &list {
                    // SAFETY: a mapped view we only ask Windows to take out
                    // of the working set; its pages stay valid and fault back
                    // in on use. It fails with ERROR_NOT_LOCKED on unlocked
                    // pages, which is the point. If the driver unmapped the
                    // view since, the call fails on the free range and does
                    // nothing.
                    unsafe { VirtualUnlock(base as *const _, len) };
                }
                let took = before.saturating_sub(working_set());
                STATS[0].fetch_add(1, Relaxed);
                STATS[1].fetch_add(took, Relaxed);
                STATS[2].store(took, Relaxed);
                pass += 1;
                if pass.is_multiple_of(told_every) {
                    tracing::info!("{}", line());
                }
                std::thread::sleep(std::time::Duration::from_secs(period_s()));
            }
        });
    });
}

/// The driver's shader cache views out of the working set now, whatever
/// `VICTORY_TRIM_MAPPED` says (`VICTORY_MEM_GOVERNOR_FREE_MB`, short of free
/// RAM): the working-set bytes that took out. The views are looked for
/// again at most every 30 s.
pub(crate) fn trim_now() -> u64 {
    static LIST: std::sync::Mutex<(u64, Vec<(usize, usize)>)> = std::sync::Mutex::new((0, Vec::new()));
    let mut list = LIST.lock().unwrap_or_else(|e| e.into_inner());
    let now = crate::host::now_ms();
    if list.0 == 0 || now >= list.0 + 30_000 {
        list.1 = candidates().into_iter().map(|(base, len, _)| (base, len)).collect();
        list.0 = now.max(1);
    }
    let before = working_set();
    for &(base, len) in &list.1 {
        // SAFETY: as in [`start`]'s thread.
        unsafe { VirtualUnlock(base as *const _, len) };
    }
    let took = before.saturating_sub(working_set());
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(took, Relaxed);
    STATS[2].store(took, Relaxed);
    took
}

/// What the trimming did so far, for the log.
fn line() -> String {
    format!(
        "driver file mappings trimmed (VICTORY_TRIM_MAPPED): {} passes, {} MB taken out of the working set in all, {} MB at the last; working set now {} MB",
        STATS[0].load(Relaxed),
        STATS[1].load(Relaxed) >> 20,
        STATS[2].load(Relaxed) >> 20,
        working_set() >> 20
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_unless_a_period_is_given() {
        assert_eq!(parse_period(None), 0);
        assert_eq!(parse_period(Some("")), 0);
        assert_eq!(parse_period(Some("0")), 0);
        assert_eq!(parse_period(Some("x")), 0);
        assert_eq!(parse_period(Some(" 2 ")), 2);
    }

    #[test]
    fn only_driver_shader_caches() {
        assert!(driver_cache(r"\Device\HarddiskVolume3\Users\a\AppData\Local\NVIDIA\DXCache\abc.nvph"));
        assert!(driver_cache(r"\Device\HarddiskVolume3\Users\a\AppData\Local\AMD\DxcCache\x.parc"));
        assert!(driver_cache(r"\Device\HarddiskVolume3\Users\a\AppData\LocalLow\Intel\ShaderCache\y"));
        assert!(!driver_cache(r"\Device\HarddiskVolume4\Gta cc\cache-fox\pipelines\host-pipelines.bin"));
        assert!(!driver_cache(r"\Device\HarddiskVolume4\$Extend\$Deleted\0012345"));
    }

    #[test]
    fn our_own_views_are_not_candidates() {
        // A view of a file of ours, above 2^40 or not: never listed.
        let dir = std::env::temp_dir().join(format!("victory-trimmap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("not-a-driver-cache.bin");
        std::fs::write(&path, vec![1u8; 1 << 20]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile};
        // SAFETY: a read-only mapping of a file we just wrote.
        let (mapping, view) = unsafe {
            let mapping = CreateFileMappingW(file.as_raw_handle(), std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null());
            assert!(!mapping.is_null());
            (mapping, MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0))
        };
        assert!(!view.Value.is_null());
        assert!(file_of(view.Value as usize).is_some_and(|f| f.ends_with("not-a-driver-cache.bin")));
        assert!(!candidates().iter().any(|c| c.0 == view.Value as usize));
        // SAFETY: the view and mapping made above.
        unsafe {
            UnmapViewOfFile(view);
            windows_sys::Win32::Foundation::CloseHandle(mapping);
        }
        drop(file);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
