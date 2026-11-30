//! One line every 10 s with the PC's and the card's memory side by side
//! (`VICTORY_MEM_LINE`: on unless `=0`; `=<s>` another period). Logging
//! only: nothing is changed by it.
//!
//! Before, the numbers were spread over lines of their own at their own
//! periods (the census every 30 s and only with `VICTORY_MEMORY_CENSUS`,
//! the texture queue's room line, the governor's lines only when it acts,
//! `VICTORY_TRIM_MAPPED`'s once a minute), and no line said the PC's free
//! memory and the process's private bytes at all: a 41-minute play log
//! (2026-11-30 15:09) could not tell when free RAM ran low or how much of
//! the card stood in holes of the texture blocks.
//!
//! The line: RAM (the process's private bytes and working set, the
//! system's commit and its limit as it stands, the free physical memory);
//! the card (the budget our lines weigh against, in use, how far over the
//! budget, the PC's memory shared with the card in use); the texture blocks
//! (their bytes, what textures hold, the holes: free now and resting, the
//! longest hole, the blocks under a quarter used and what holds them); the
//! render targets (held now, the most they held, the room the texture queue
//! keeps for them) and the other rooms kept (card copies of title buffers,
//! the headroom); and what the governor freed.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

const MB: u64 = 1 << 20;

/// The period in seconds, 0 off.
fn period_s() -> u64 {
    static S: OnceLock<u64> = OnceLock::new();
    *S.get_or_init(|| parse_period(std::env::var("VICTORY_MEM_LINE").ok().as_deref()))
}

/// `VICTORY_MEM_LINE`: unset or `1` every 10 s, `0` off, `n` every n s.
fn parse_period(value: Option<&str>) -> u64 {
    match value.map(str::trim) {
        None | Some("") | Some("1") => 10,
        Some(v) => v.parse().unwrap_or(10),
    }
}

/// The process's private bytes and working set; the system's commit, its
/// limit as it stands, and the free physical memory (bytes).
pub(crate) fn ram() -> Option<[u64; 5]> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data the calls fill in, sized as they ask.
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut m) == 0 {
            return None;
        }
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        let (private, working) = if K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) != 0 {
            (c.PrivateUsage as u64, c.WorkingSetSize as u64)
        } else {
            (0, 0)
        };
        Some([private, working, m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile), m.ullTotalPageFile, m.ullAvailPhys])
    }
}

/// The holes of the texture blocks at the last line (bytes free and
/// resting), for the overlay.
static HOLES: AtomicU64 = AtomicU64::new(0);

/// The texture blocks' holes at the last line, in bytes; 0 before.
#[allow(dead_code)]
pub(crate) fn holes() -> u64 {
    HOLES.load(Relaxed)
}

/// Once a second, from the host's sweep.
pub(crate) fn tick() {
    let period = period_s();
    if period == 0 {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + period * 1000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let mb = |b: u64| b / MB;
    let ram = ram().unwrap_or_default();
    let card = crate::host::host().and_then(|h| h.video_memory());
    let [budget, used, _, shared] = card.unwrap_or_default();
    let h = crate::pool::holes();
    HOLES.store(h.free + h.resting, Relaxed);
    let targets = crate::resource::targets_held();
    tracing::info!(
        "memory (VICTORY_MEM_LINE, every {period} s): RAM private {} MB, working set {} MB, commit {} of {} MB, free {} MB, mirrors by pages {} MB (VICTORY_MIRROR_PACK); \
         card budget {} MB, in use {} MB (over the budget by {} MB), the PC's shared with the card in use {} MB; \
         texture blocks {} MB in {}: textures {} MB, holes {} MB free + {} MB resting (longest {} MB), {} blocks under a quarter used \
         holding {} MB, {} draining, moved by VICTORY_TEXTURE_DEFRAG {} MB ({} textures, {} blocks drained); render targets hold {} MB (the most {} MB), room kept for them {} MB (VICTORY_TARGETS_BY_PEAK={}); \
         room kept for card copies of title buffers {} MB; headroom {} MB (VICTORY_VRAM_ADAPT={}); governor: free-RAM steps freed {} MB (VICTORY_MEM_GOVERNOR_FREE_MB), the process's commit fell {} MB while a level acted",
        mb(ram[0]),
        mb(ram[1]),
        mb(ram[2]),
        mb(ram[3]),
        mb(ram[4]),
        mb(crate::mirrorpack::held_bytes()),
        mb(budget),
        mb(used),
        mb(used.saturating_sub(budget)),
        mb(shared),
        mb(h.bytes),
        h.blocks,
        mb(h.held),
        mb(h.free),
        mb(h.resting),
        mb(h.longest),
        h.thin,
        mb(h.thin_held),
        h.draining,
        mb(crate::resource::DEFRAGGED[3].load(Relaxed)),
        crate::resource::DEFRAGGED[2].load(Relaxed),
        crate::resource::DEFRAGGED[1].load(Relaxed),
        mb(targets),
        mb(crate::resource::targets_peak()),
        mb(crate::resource::targets_room_kept()),
        u8::from(crate::resource::targets_by_peak()),
        mb(crate::shadow::card_room_kept()),
        mb(crate::vram::headroom()),
        u8::from(crate::vram::adapt_on()),
        mb(crate::governor::freed()),
        mb(crate::governor::commit_fell()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn on_every_ten_seconds_unless_off() {
        assert_eq!(parse_period(None), 10);
        assert_eq!(parse_period(Some("1")), 10);
        assert_eq!(parse_period(Some("")), 10);
        assert_eq!(parse_period(Some("0")), 0);
        assert_eq!(parse_period(Some(" 30 ")), 30);
        assert_eq!(parse_period(Some("x")), 10);
    }
}
