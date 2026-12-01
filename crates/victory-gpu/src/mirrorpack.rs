//! `VICTORY_MIRROR_PACK=<seconds>` (off by default): the mirrors of copies in
//! card memory the CPU maps (`VICTORY_BAR_MIRROR`, `crate::shadow`) are kept
//! a 64 KiB page at a time, and a page no refresh and no placed copy touched
//! for that many seconds is packed (deflate, fastest level) or, when it is
//! all zeros, given back to the system.
//!
//! Why: a mirror is the copy's whole size again in the PC's memory, for the
//! rest of the copy's life (1.8 GB in the Series S house with ray tracing,
//! run rtg3-h-r1080ez-tog), while refreshes go through ~10 MB of it a frame.
//! The rest is what the title wrote once (vertices, indices) and never again.
//!
//! What stays exact: a packed page is unpacked, byte for byte, before a
//! refresh or a placed copy reads or writes it; nothing is compared against
//! anything but the mirror's own bytes. A page never written is not
//! committed and reads zeros, as a mirror made of zeros did; a refresh of a
//! page whose title bytes are all zeros writes nothing (the plain mirror
//! wrote nothing there either) and commits nothing.
//!
//! What it costs: the packing on a thread of its own, below normal
//! priority, at most `VICTORY_MIRROR_PACK_MBS` (128) MB of pages a second;
//! and an unpack (~50 us) on the thread that refreshes a packed page. With
//! the memory governor short of RAM (`VICTORY_MEM_GOVERNOR`, level 1 and
//! up) pages go after 5 s.
//!
//! The page lock is a bit in the page's state, held by a refresh, a placed
//! copy or the packer for one page at a time; refreshes of one copy run on
//! several threads, each on pages of its own.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::Acquire, Ordering::Release};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The unit packed: the title's page, the refreshes' unit.
pub(crate) const PAGE: usize = 64 << 10;

/// Page states (low two bits), and flags.
const ZERO: u8 = 0;
const RAW: u8 = 1;
const PACKED: u8 = 2;
/// Raw and tried: it did not pack small enough (cleared on its next use).
const FLAT: u8 = 0x40;
const LOCK: u8 = 0x80;

/// Packed at most to this (else the page stays as it is).
const PACKED_MOST: usize = PAGE * 3 / 4;

/// `VICTORY_MIRROR_PACK=<seconds>`: how long a page stays untouched before it
/// is packed; `None` (unset, 0): mirrors are one plain block, as before.
pub(crate) fn cold_s() -> Option<u32> {
    static S: OnceLock<Option<u32>> = OnceLock::new();
    *S.get_or_init(|| {
        let s = std::env::var("VICTORY_MIRROR_PACK").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|&s| s > 0);
        if let Some(s) = s {
            tracing::info!(seconds = s, mbs = budget_mbs(), "mirrors of copies in card memory the CPU maps are packed a page at a time after so many seconds untouched (VICTORY_MIRROR_PACK)");
        }
        s
    })
}

fn budget_mbs() -> u64 {
    static M: OnceLock<u64> = OnceLock::new();
    *M.get_or_init(|| std::env::var("VICTORY_MIRROR_PACK_MBS").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&m| m > 0).unwrap_or(128))
}

fn now_s() -> u32 {
    (crate::host::now_ms() / 1000) as u32
}

/// Bytes of pages committed (plain), of packed data, pages packed, and since
/// the last line: pages packed, unpacked, found flat, given back as zeros,
/// and the time packing and unpacking took (ns).
static RAW_BYTES: AtomicU64 = AtomicU64::new(0);
static PACKED_BYTES: AtomicU64 = AtomicU64::new(0);
static PACKED_PAGES: AtomicU64 = AtomicU64::new(0);
static ALL_PAGES: AtomicU64 = AtomicU64::new(0);
static SINCE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const S_PACKED: usize = 0;
const S_UNPACKED: usize = 1;
const S_FLAT: usize = 2;
const S_ZEROED: usize = 3;
const S_PACK_NS: usize = 4;
const S_UNPACK_NS: usize = 5;

struct Slot {
    state: AtomicU8,
    /// When it was last used (seconds, [`now_s`]).
    used: AtomicU32,
    /// The packed bytes, while `PACKED` (read and written under the lock).
    packed: UnsafeCell<Option<Box<[u8]>>>,
}

/// A mirror kept a page at a time: a reservation of whole pages, laid so
/// that each of the title's 64 KiB pages the copy covers is one page of it
/// (the copy starts `lead` bytes into its first).
pub(crate) struct Paged {
    base: usize,
    lead: usize,
    slots: Box<[Slot]>,
}

// SAFETY: a page's bytes and packed data are touched only under its lock.
unsafe impl Send for Paged {}
// SAFETY: as above.
unsafe impl Sync for Paged {}

/// Every mirror kept by pages, for the packer.
static ALL: Mutex<Vec<Weak<Paged>>> = Mutex::new(Vec::new());

impl Paged {
    /// The mirror of a copy of title memory `[start, start + len)`; `None`
    /// when no address space is left.
    pub(crate) fn new(start: u64, len: usize) -> Option<Arc<Paged>> {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
        let lead = start as usize % PAGE;
        let n = (lead + len).div_ceil(PAGE).max(1);
        // SAFETY: a fresh reservation.
        let base = unsafe { VirtualAlloc(std::ptr::null(), n * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        if base == 0 {
            return None;
        }
        let now = now_s();
        let slots = (0..n).map(|_| Slot { state: AtomicU8::new(ZERO), used: AtomicU32::new(now), packed: UnsafeCell::new(None) }).collect();
        ALL_PAGES.fetch_add(n as u64, Relaxed);
        let paged = Arc::new(Paged { base, lead, slots });
        {
            let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
            all.retain(|w| w.strong_count() > 0);
            all.push(Arc::downgrade(&paged));
        }
        start_packer();
        Some(paged)
    }

    /// The page that offset `at` of the copy lies in.
    pub(crate) fn slot_of(&self, at: usize) -> usize {
        (self.lead + at) / PAGE
    }

    /// Where offset `at` of the copy is kept (committed only while its page
    /// is held raw).
    pub(crate) fn at(&self, at: usize) -> *mut u8 {
        (self.base + self.lead + at) as *mut u8
    }

    fn page_at(&self, slot: usize) -> *mut u8 {
        (self.base + slot * PAGE) as *mut u8
    }

    /// Page `slot`, locked until the guard goes.
    pub(crate) fn hold(&self, slot: usize) -> Held<'_> {
        let s = &self.slots[slot];
        let mut spins = 0u32;
        loop {
            let was = s.state.load(Relaxed);
            if was & LOCK == 0 && s.state.compare_exchange_weak(was, was | LOCK, Acquire, Relaxed).is_ok() {
                return Held { paged: self, slot, state: was };
            }
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    fn commit(&self, slot: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a page of our reservation; it reads zeros once committed.
        let ok = !unsafe { VirtualAlloc(self.page_at(slot).cast(), PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null();
        if ok {
            RAW_BYTES.fetch_add(PAGE as u64, Relaxed);
        }
        ok
    }

    fn decommit(&self, slot: usize) {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        // SAFETY: a committed page of our reservation that nothing holds.
        unsafe { VirtualFree(self.page_at(slot).cast(), PAGE, MEM_DECOMMIT) };
        RAW_BYTES.fetch_sub(PAGE as u64, Relaxed);
    }

    /// The packer's look at page `slot`: packed, or given back if all zeros,
    /// when raw and untouched since `before`. The page's input bytes, if it
    /// was looked at.
    fn pack(&self, slot: usize, before: u32, out: &mut [u8]) -> usize {
        let s = &self.slots[slot];
        let was = s.state.load(Relaxed);
        if was & (LOCK | FLAT) != 0 || was & 3 != RAW || s.used.load(Relaxed) > before {
            return 0;
        }
        if s.state.compare_exchange(was, was | LOCK, Acquire, Relaxed).is_err() {
            return 0;
        }
        let started = std::time::Instant::now();
        // SAFETY: a committed page (raw), held.
        let page = unsafe { std::slice::from_raw_parts(self.page_at(slot), PAGE) };
        let next = if zeros(page) {
            self.decommit(slot);
            SINCE[S_ZEROED].fetch_add(1, Relaxed);
            ZERO
        } else {
            let config = zlib_rs::DeflateConfig { window_bits: -15, ..zlib_rs::DeflateConfig::new(1) };
            let (packed, rc) = zlib_rs::compress_slice(&mut out[..PACKED_MOST], page, config);
            if rc == zlib_rs::ReturnCode::Ok && packed.len() < PACKED_MOST {
                let packed: Box<[u8]> = packed.to_vec().into_boxed_slice();
                PACKED_BYTES.fetch_add(packed.len() as u64, Relaxed);
                PACKED_PAGES.fetch_add(1, Relaxed);
                // SAFETY: held.
                unsafe { *s.packed.get() = Some(packed) };
                self.decommit(slot);
                SINCE[S_PACKED].fetch_add(1, Relaxed);
                PACKED
            } else {
                SINCE[S_FLAT].fetch_add(1, Relaxed);
                RAW | FLAT
            }
        };
        SINCE[S_PACK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        s.state.store(next, Release);
        PAGE
    }
}

#[cfg(test)]
impl Paged {
    /// Every page looked at by the packer as if all were old enough.
    pub(crate) fn pack_all_now(&self) {
        let mut out = vec![0u8; PAGE];
        for slot in 0..self.slots.len() {
            self.pack(slot, u32::MAX, &mut out);
        }
    }
}

impl Drop for Paged {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        for s in self.slots.iter_mut() {
            match *s.state.get_mut() & 3 {
                RAW => {
                    RAW_BYTES.fetch_sub(PAGE as u64, Relaxed);
                }
                PACKED => {
                    if let Some(p) = s.packed.get_mut().take() {
                        PACKED_BYTES.fetch_sub(p.len() as u64, Relaxed);
                        PACKED_PAGES.fetch_sub(1, Relaxed);
                    }
                }
                _ => {}
            }
        }
        ALL_PAGES.fetch_sub(self.slots.len() as u64, Relaxed);
        // SAFETY: our reservation; nothing holds a page of it any more.
        unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
    }
}

/// A page of a [`Paged`] mirror, locked.
pub(crate) struct Held<'a> {
    paged: &'a Paged,
    slot: usize,
    state: u8,
}

impl Held<'_> {
    /// Whether the page was never written, or held only zeros: nothing is
    /// committed for it and it reads zeros.
    pub(crate) fn zero(&self) -> bool {
        self.state & 3 == ZERO
    }

    /// Makes the page's bytes readable and writable at [`Paged::at`]: as
    /// they were (unpacked), or zeros. Whether they are (not when the system
    /// has no commit left).
    pub(crate) fn raw(&mut self) -> bool {
        match self.state & 3 {
            RAW => {
                self.state = RAW;
                true
            }
            ZERO => {
                if !self.paged.commit(self.slot) {
                    return false;
                }
                self.state = RAW;
                true
            }
            _ => {
                if !self.paged.commit(self.slot) {
                    return false;
                }
                let started = std::time::Instant::now();
                // SAFETY: held.
                let packed = unsafe { (*self.paged.slots[self.slot].packed.get()).take() };
                if let Some(packed) = packed {
                    // SAFETY: the page, committed just now.
                    let page = unsafe { std::slice::from_raw_parts_mut(self.paged.page_at(self.slot), PAGE) };
                    let (out, rc) = zlib_rs::decompress_slice(page, &packed, zlib_rs::InflateConfig { window_bits: -15 });
                    assert!(
                        rc == zlib_rs::ReturnCode::Ok && out.len() == PAGE,
                        "a packed mirror page did not unpack whole ({rc:?}, {} bytes)",
                        out.len()
                    );
                    PACKED_BYTES.fetch_sub(packed.len() as u64, Relaxed);
                    PACKED_PAGES.fetch_sub(1, Relaxed);
                }
                SINCE[S_UNPACKED].fetch_add(1, Relaxed);
                SINCE[S_UNPACK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
                self.state = RAW;
                true
            }
        }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let s = &self.paged.slots[self.slot];
        s.used.store(now_s(), Relaxed);
        s.state.store(self.state & !LOCK, Release);
    }
}

/// Whether all of `bytes` are zero.
pub(crate) fn zeros(bytes: &[u8]) -> bool {
    // SAFETY: any eight bytes are a u64.
    let (head, words, tail) = unsafe { bytes.align_to::<u64>() };
    head.iter().all(|&b| b == 0) && words.iter().all(|&w| w == 0) && tail.iter().all(|&b| b == 0)
}

fn start_packer() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-mirror-pack".into()).spawn(packer);
    });
}

fn packer() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    let Some(cold) = cold_s() else { return };
    let mut out = vec![0u8; PAGE];
    let mut logged = crate::host::now_ms();
    // Where the last pass stopped: the next goes on from there.
    let mut from = (0usize, 0usize);
    loop {
        std::thread::sleep(std::time::Duration::from_millis(250));
        let cold = if crate::governor::level() >= 1 { cold.min(5) } else { cold };
        // Short of free RAM (`VICTORY_MEM_GOVERNOR_FREE_MB`): pages untouched
        // for 3 s go, at four times the pace, while [`hurry`] holds.
        let hurried = crate::host::now_ms() < HURRY.load(Relaxed);
        let cold = if hurried { cold.min(3) } else { cold };
        let before = now_s().saturating_sub(cold);
        let mut budget = (budget_mbs() << 20) / 4 * if hurried { 4 } else { 1 };
        let all: Vec<Arc<Paged>> = ALL.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect();
        if from.0 >= all.len() {
            from = (0, 0);
        }
        'pass: for (i, paged) in all.iter().enumerate().skip(from.0) {
            let first = if i == from.0 { from.1 } else { 0 };
            for slot in first..paged.slots.len() {
                let took = paged.pack(slot, before, &mut out) as u64;
                budget = budget.saturating_sub(took.max(64));
                if budget == 0 {
                    from = (i, slot + 1);
                    break 'pass;
                }
            }
            from = (i + 1, 0);
        }
        drop(all);
        let now = crate::host::now_ms();
        if now >= logged + 10_000 {
            let secs = (now - logged) as f64 / 1000.0;
            logged = now;
            let since: Vec<u64> = SINCE.iter().map(|c| c.swap(0, Relaxed)).collect();
            let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
            let pages = ALL_PAGES.load(Relaxed);
            let raw = RAW_BYTES.load(Relaxed);
            let packed_pages = PACKED_PAGES.load(Relaxed);
            tracing::info!(
                "mirrors by pages (VICTORY_MIRROR_PACK={cold} s): {:.0} MB of mirrors; {:.0} MB in plain pages, {:.0} MB packed for {:.0} MB of pages, {:.0} MB zeros (nothing committed); \
                 per second: {:.1} pages packed, {:.1} unpacked ({:.2} ms), {:.1} would not pack, {:.1} given back as zeros; packing {:.1} ms/s",
                mb(pages * PAGE as u64),
                mb(raw),
                mb(PACKED_BYTES.load(Relaxed)),
                mb(packed_pages * PAGE as u64),
                mb((pages * PAGE as u64).saturating_sub(raw + packed_pages * PAGE as u64)),
                since[S_PACKED] as f64 / secs,
                since[S_UNPACKED] as f64 / secs,
                since[S_UNPACK_NS] as f64 / 1e6 / secs,
                since[S_FLAT] as f64 / secs,
                since[S_ZEROED] as f64 / secs,
                since[S_PACK_NS] as f64 / 1e6 / secs,
            );
        }
    }
}

/// Until when (`crate::host::now_ms`) the packer hurries ([`hurry`]).
static HURRY: AtomicU64 = AtomicU64::new(0);

/// For the next `ms`: pages untouched for 3 s are packed, at four times
/// `VICTORY_MIRROR_PACK_MBS` (`VICTORY_MEM_GOVERNOR_FREE_MB`). Whether a
/// packer runs (`VICTORY_MIRROR_PACK`).
pub(crate) fn hurry(ms: u64) -> bool {
    if cold_s().is_none() {
        return false;
    }
    HURRY.fetch_max(crate::host::now_ms() + ms, Relaxed);
    true
}

/// Bytes of the PC's memory the mirrors by pages hold: plain pages and
/// packed data.
pub(crate) fn held_bytes() -> u64 {
    RAW_BYTES.load(Relaxed) + PACKED_BYTES.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page written, packed and used again reads what was written; one of
    /// zeros goes back to the system; a page never used reads zeros.
    #[test]
    fn a_packed_page_comes_back_byte_for_byte() {
        let paged = Paged::new(0x1_2340, 3 * PAGE).unwrap();
        assert_eq!(paged.slots.len(), 4);
        let mut seed = 5u32;
        let at = PAGE - 0x2340;
        {
            let mut held = paged.hold(paged.slot_of(at));
            assert!(held.zero());
            assert!(held.raw());
            // SAFETY: the page held raw.
            let bytes = unsafe { std::slice::from_raw_parts_mut(paged.at(at), PAGE) };
            for (i, b) in bytes.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = if i % 7 == 0 { (seed >> 24) as u8 } else { (i / 64) as u8 };
            }
        }
        let want: Vec<u8> = unsafe { std::slice::from_raw_parts(paged.at(at), PAGE) }.to_vec();
        // A page of zeros, raw.
        {
            let mut held = paged.hold(3);
            assert!(held.raw());
        }
        let mut out = vec![0u8; PAGE];
        let slot = paged.slot_of(at);
        // Used just now: not packed with a line in the past.
        paged.slots[slot].used.store(10, Relaxed);
        assert_eq!(paged.pack(slot, 9, &mut out), 0);
        assert_eq!(paged.pack(slot, u32::MAX, &mut out), PAGE);
        assert_eq!(paged.slots[slot].state.load(Relaxed), PACKED);
        assert_eq!(paged.pack(3, u32::MAX, &mut out), PAGE);
        assert_eq!(paged.slots[3].state.load(Relaxed), ZERO);
        {
            let mut held = paged.hold(slot);
            assert!(!held.zero());
            assert!(held.raw());
            let got = unsafe { std::slice::from_raw_parts(paged.at(at), PAGE) };
            assert!(got == &want[..], "unpacked bytes differ");
        }
        {
            let mut held = paged.hold(2);
            assert!(held.zero());
            assert!(held.raw());
            let got = unsafe { std::slice::from_raw_parts(paged.page_at(2), PAGE) };
            assert!(zeros(got));
        }
        // Random bytes do not pack: the page stays, marked.
        {
            let mut held = paged.hold(0);
            assert!(held.raw());
            let bytes = unsafe { std::slice::from_raw_parts_mut(paged.page_at(0), PAGE) };
            for b in bytes.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (seed >> 24) as u8;
            }
        }
        assert_eq!(paged.pack(0, u32::MAX, &mut out), PAGE);
        assert_eq!(paged.slots[0].state.load(Relaxed), RAW | FLAT);
    }
}
