//! The write watch's kernel askings, cheaper (branch fox-wwb, 2026-11-29).
//!
//! Measured outside the game (a 1.5 GB write-watched reservation, every page
//! committed and touched): a `GetWriteWatch` call costs about 2-3 us plus
//! ~1 us per MB of committed range it walks, and, apart from both, about
//! 0.3 us per 1,000 entries of the answer room it is given, found or not (a
//! 1 MB range asked with room for 131,072 answers: 39 us; with 1,024: 6 us).
//! [`crate::watch`] gives every asking room for all of its pages: a 1 GB
//! joined run 262,144 entries. A call with less room than written pages
//! reports (and resets) only the pages it has room for; the rest stay
//! written for the next call.
//!
//! Switches (all off by default):
//! - `VICTORY_WW_COUNT=1`: a line a second of the kernel askings by where
//!   they are made, the submitting thread apart, by size, and how the
//!   submitting thread's `writes` were answered.
//! - `VICTORY_WW_BUF=<entries>`: the answer room of one call, at most; an
//!   asking whose room fills asks on from the page after the last answer.
//! - `VICTORY_WW_BATCH=1`: a submission's one asking (`ask_once`) in one pass
//!   with one hold of the pages: its ranges joined within one of the title's
//!   write-watched reservations (`title_memory_watched`), never across two
//!   (no refused call halved), ranges alone asked in the same pass, ranges of
//!   view memory read-only by our hand not asked of the kernel (it would
//!   refuse: left to `writes`, which goes to the guards as before).
//!   `VICTORY_WW_GAP_KB` (default 8192): the most walked between two ranges
//!   joined.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{OnceLock, RwLock};

fn flag(name: &str) -> bool {
    crate::switch::on(name)
}

/// `VICTORY_WW_COUNT=1`.
pub(crate) fn counting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_WW_COUNT"))
}

/// `VICTORY_WW_BATCH=1`.
pub(crate) fn batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_WW_BATCH"))
}

/// `VICTORY_WW_BUF`: the answer room of a call, in entries (0: all the
/// range's pages, as before).
pub(crate) fn room() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_WW_BUF").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `VICTORY_WW_GAP_KB`, in 64 KiB pages.
pub(crate) fn gap_pages() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let kb: usize = std::env::var("VICTORY_WW_GAP_KB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8192);
        kb / 64
    })
}

/// Where a kernel asking is made.
pub(crate) const ONCE_AHEAD: u8 = 0;
pub(crate) const ONCE_REST: u8 = 1;
pub(crate) const FLUSH_AHEAD: u8 = 2;
pub(crate) const WRITES: u8 = 3;
pub(crate) const BATCH: u8 = 4;
const SITES: usize = 5;
const SITE_NAMES: [&str; SITES] =
    ["one asking, joined runs", "one asking, ranges alone", "a flush's joined runs", "a refresh's own (writes)", "one asking in one pass (WW_BATCH)"];

thread_local! {
    static SITE: std::cell::Cell<u8> = const { std::cell::Cell::new(WRITES) };
}

/// The calling thread's site now.
pub(crate) fn site() -> u8 {
    SITE.get()
}

/// The site of the calling thread's askings until dropped.
pub(crate) struct Site(u8);

impl Site {
    pub(crate) fn set(site: u8) -> Site {
        Site(SITE.replace(site))
    }
}

impl Drop for Site {
    fn drop(&mut self) {
        SITE.set(self.0);
    }
}

/// Per site and thread (submitting, other): calls, refused, ns, KiB walked,
/// 4 KiB pages found, extra calls because the room filled.
const PER: usize = 6;
static CALLS: [AtomicU64; SITES * 2 * PER] = [const { AtomicU64::new(0) }; SITES * 2 * PER];
/// By range: < 1 MB, < 8, < 64, < 256, < 1024, more: calls, ns.
const CLASSES: usize = 6;
static SIZES: [AtomicU64; CLASSES * 2] = [const { AtomicU64::new(0) }; CLASSES * 2];
/// The submitting thread's `writes`: answered from the submission's asking,
/// by bits, by the kernel, by the guards, not watched; then `ask_once`
/// calls, one askings ended early (`ask_once_end` with it standing),
/// ranges `WW_BATCH` left to the guards unasked, runs it cut at a
/// reservation's end.
const EVENTS: usize = 9;
static EVENT: [AtomicU64; EVENTS] = [const { AtomicU64::new(0) }; EVENTS];
pub(crate) const W_AHEAD: usize = 0;
pub(crate) const W_BITS: usize = 1;
pub(crate) const W_KERNEL: usize = 2;
pub(crate) const W_GUARDS: usize = 3;
pub(crate) const W_NONE: usize = 4;
pub(crate) const ONCE: usize = 5;
pub(crate) const ENDED: usize = 6;
pub(crate) const SKIPPED: usize = 7;
pub(crate) const CUT: usize = 8;

/// One kernel call made: `pages` 64 KiB pages walked, `found` 4 KiB pages,
/// `ns`, refused or not; `more`: a call of the same asking after its room
/// filled.
pub(crate) fn called(pages: usize, found: usize, ns: u64, refused: bool, more: bool) {
    if !counting() {
        return;
    }
    let mine = crate::waits::submitting_thread();
    let base = (SITE.get() as usize * 2 + usize::from(!mine)) * PER;
    CALLS[base].fetch_add(1, Relaxed);
    CALLS[base + 1].fetch_add(u64::from(refused), Relaxed);
    CALLS[base + 2].fetch_add(ns, Relaxed);
    CALLS[base + 3].fetch_add((pages * 64) as u64, Relaxed);
    CALLS[base + 4].fetch_add(found as u64, Relaxed);
    CALLS[base + 5].fetch_add(u64::from(more), Relaxed);
    let mb = pages / 16;
    let class = match mb {
        0 => 0,
        1..8 => 1,
        8..64 => 2,
        64..256 => 3,
        256..1024 => 4,
        _ => 5,
    };
    SIZES[class * 2].fetch_add(1, Relaxed);
    SIZES[class * 2 + 1].fetch_add(ns, Relaxed);
}

/// One more of `what` ([`EVENT`]); the `writes` ways only on the
/// submitting thread.
pub(crate) fn event(what: usize) {
    if counting() && (what > W_NONE || crate::waits::submitting_thread()) {
        EVENT[what].fetch_add(1, Relaxed);
    }
}

/// The line (with the switch), per frame.
pub(crate) fn line(frames: f64) {
    if !counting() || frames <= 0.0 {
        return;
    }
    let take = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / frames;
    let mut sites = Vec::new();
    for s in 0..SITES {
        for t in 0..2 {
            let base = (s * 2 + t) * PER;
            let [n, refused, ns, kb, found, more] = std::array::from_fn(|i| take(&CALLS[base + i]));
            if n > 0.0 {
                sites.push(format!(
                    "{} ({}): {n:.1} calls ({refused:.1} refused, {more:.1} after a full room) {:.2} ms over {:.0} MB, {found:.0} pages found",
                    SITE_NAMES[s],
                    if t == 0 { "submitting thread" } else { "other threads" },
                    ns / 1e6,
                    kb / 1024.0
                ));
            }
        }
    }
    let sizes: Vec<String> = ["<1", "1-8", "8-64", "64-256", "256-1024", ">=1024"]
        .iter()
        .enumerate()
        .map(|(c, name)| format!("{name} MB {:.1} ({:.2} ms)", take(&SIZES[c * 2]), take(&SIZES[c * 2 + 1]) / 1e6))
        .collect();
    let e: [f64; EVENTS] = std::array::from_fn(|i| take(&EVENT[i]));
    tracing::info!(
        "the write watch's kernel askings per frame (VICTORY_WW_COUNT=1, room {}, batch {}): {}; by range {}; the submitting \
         thread's refreshes answered from the submission's asking {:.0}, by bits {:.0}, by the kernel {:.0}, by the guards {:.0}, \
         not watched {:.0}; {:.1} submissions' askings, {:.1} of them ended early, {:.1} ranges left to the guards unasked, {:.1} \
         runs cut at a reservation's end",
        room(),
        batch(),
        sites.join("; "),
        sizes.join(", "),
        e[W_AHEAD],
        e[W_BITS],
        e[W_KERNEL],
        e[W_GUARDS],
        e[W_NONE],
        e[ONCE],
        e[ENDED],
        e[SKIPPED],
        e[CUT]
    );
}

/// The title's write-watched reservations: start -> end (bytes).
static WATCHED: RwLock<std::collections::BTreeMap<usize, usize>> = RwLock::new(std::collections::BTreeMap::new());

/// The runtime reserved `[at, at + len)` with write watching for the title.
pub fn title_memory_watched(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    WATCHED.write().unwrap_or_else(|e| e.into_inner()).insert(at, at.saturating_add(len));
}

/// The title freed `[at, at + len)` (`len` 0: the allocation at `at`): the
/// reservations that begin there are forgotten. (One forgotten too soon
/// only joins less; one kept too long costs a refused call, halved.)
pub(crate) fn freed(at: usize, len: usize) {
    let mut w = WATCHED.write().unwrap_or_else(|e| e.into_inner());
    if w.is_empty() {
        return;
    }
    let gone: Vec<usize> = if len == 0 { w.get(&at).map(|_| at).into_iter().collect() } else { w.range(at..at.saturating_add(len)).map(|(&s, _)| s).collect() };
    for s in gone {
        w.remove(&s);
    }
}

/// The reservation holding the byte `at`: its (start, end), if known.
pub(crate) fn reservation(at: usize) -> Option<(usize, usize)> {
    let w = WATCHED.read().unwrap_or_else(|e| e.into_inner());
    w.range(..=at).next_back().filter(|(_, end)| at < **end).map(|(&s, &e)| (s, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ww_reservations_are_found_and_forgotten() {
        title_memory_watched(0x7000_0000_0000, 0x10_0000);
        title_memory_watched(0x7000_0010_0000, 0x10_0000);
        assert_eq!(reservation(0x7000_0000_0000), Some((0x7000_0000_0000, 0x7000_0010_0000)));
        assert_eq!(reservation(0x7000_000f_ffff), Some((0x7000_0000_0000, 0x7000_0010_0000)));
        assert_eq!(reservation(0x7000_0010_0000), Some((0x7000_0010_0000, 0x7000_0020_0000)));
        assert_eq!(reservation(0x7000_0020_0000), None);
        freed(0x7000_0000_0000, 0);
        assert_eq!(reservation(0x7000_0000_0000), None);
        freed(0x7000_0010_0000, 0x10_0000);
        assert_eq!(reservation(0x7000_0010_0000), None);
    }
}
