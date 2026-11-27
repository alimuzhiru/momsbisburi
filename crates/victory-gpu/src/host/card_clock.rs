//! The card's own clock around our lists for copies in the card's memory
//! (`VICTORY_CARD_CLOCK=0`: not read): the list that brings what changed up
//! to them before a submission's lists (copies of the bytes sent up, the
//! scatter of words, the hashes made again), and the compare after them
//! (the wait for the submission's shader writes its barrier makes, and the
//! compare passes). Timestamps written by the lists themselves and resolved
//! at their ends into memory read once the submission has run
//! (`Host::card_done`); one line a second.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

/// Timestamps in the ring; a plan takes [`EACH`].
const ALL: u32 = 4096;
/// A plan's: the list's start and end, the compare's start, after its
/// barrier, and end.
pub(super) const EACH: u32 = 8;
pub(super) const SYNC_BEGIN: u32 = 0;
pub(super) const SYNC_END: u32 = 1;
pub(super) const CHECK_BEGIN: u32 = 2;
pub(super) const CHECK_DRAINED: u32 = 3;
pub(super) const CHECK_END: u32 = 4;

struct Clock {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    data: usize,
    next: u32,
}
// SAFETY: D3D12 objects (free-threaded) and their mapping, under the lock.
unsafe impl Send for Clock {}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);

/// Whether the clock is read (on unless `VICTORY_CARD_CLOCK=0`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_CLOCK").is_none_or(|v| v != "0"))
}

/// The first of a plan's [`EACH`] timestamps, made at the first call.
pub(super) fn take(device: &ID3D12Device) -> Option<u32> {
    if !on() {
        return None;
    }
    let mut clock = CLOCK.lock().unwrap_or_else(|e| e.into_inner());
    if clock.is_none() {
        *clock = make(device);
    }
    let clock = clock.as_mut()?;
    let base = clock.next;
    clock.next = (clock.next + EACH) % ALL;
    Some(base)
}

fn make(device: &ID3D12Device) -> Option<Clock> {
    // SAFETY: plain object creation and a mapping of read-back memory.
    unsafe {
        let mut heap: Option<ID3D12QueryHeap> = None;
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: ALL, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        let mut back: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(ALL) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut back,
            )
            .ok()?;
        let back = back?;
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).ok()?;
        Some(Clock { heap: heap?, back, data: data as usize, next: 0 })
    }
}

/// Writes timestamp `base + k` in `list`.
///
/// # Safety
/// An open direct or compute list.
pub(super) unsafe fn stamp(list: &ID3D12GraphicsCommandList, base: u32, k: u32) {
    let clock = CLOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(clock) = clock.as_ref() {
        // SAFETY: the caller's; an index of the heap.
        unsafe { list.EndQuery(&clock.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + k) };
    }
}

/// Resolves timestamps `base + first .. base + first + n` at the end of
/// `list`, for [`read`].
///
/// # Safety
/// As [`stamp`]; those timestamps were written earlier in the list.
pub(super) unsafe fn resolve(list: &ID3D12GraphicsCommandList, base: u32, first: u32, n: u32) {
    let clock = CLOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(clock) = clock.as_ref() {
        let at = base + first;
        // SAFETY: the caller's; the read-back buffer holds every index.
        unsafe { list.ResolveQueryData(&clock.heap, D3D12_QUERY_TYPE_TIMESTAMP, at, n, &clock.back, u64::from(at) * 8) };
    }
}

/// Since the last line: sync lists and their ticks, compares and their
/// ticks, the ticks of their barriers' waits.
static SUMS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The submission of a plan whose timestamps begin at `base` has run: what
/// `sync` (its list was recorded) and `check` (its compare was) took.
pub(super) fn read(base: u32, sync: bool, check: bool) {
    let clock = CLOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(clock) = clock.as_ref() else { return };
    // SAFETY: the read-back buffer's mapping; its submission has run.
    let tick = |k: u32| unsafe { ((clock.data as *const u64).add((base + k) as usize)).read_volatile() };
    if sync {
        let (a, b) = (tick(SYNC_BEGIN), tick(SYNC_END));
        SUMS[0].fetch_add(1, Relaxed);
        SUMS[1].fetch_add(b.saturating_sub(a), Relaxed);
    }
    if check {
        let (a, d, b) = (tick(CHECK_BEGIN), tick(CHECK_DRAINED), tick(CHECK_END));
        SUMS[2].fetch_add(1, Relaxed);
        SUMS[3].fetch_add(b.saturating_sub(a), Relaxed);
        SUMS[4].fetch_add(d.saturating_sub(a), Relaxed);
    }
}

/// Once a second: the line, with the queue's ticks per second.
pub(super) fn say(queue: &ID3D12CommandQueue) {
    static LAST: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
    if !on() {
        return;
    }
    let now = std::time::Instant::now();
    let frame = crate::frame::current();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let Some((then, frame0)) = *last else {
        *last = Some((now, frame));
        return;
    };
    let secs = now.duration_since(then).as_secs_f64();
    if secs < 1.0 {
        return;
    }
    *last = Some((now, frame));
    drop(last);
    // SAFETY: a plain query.
    let Ok(frequency) = (unsafe { queue.GetTimestampFrequency() }) else { return };
    let frames = frame.saturating_sub(frame0).max(1) as f64;
    let s: [u64; 5] = std::array::from_fn(|i| SUMS[i].swap(0, Relaxed));
    let ms = |ticks: u64| ticks as f64 * 1000.0 / frequency.max(1) as f64 / frames;
    tracing::info!(
        "our lists for copies in the card's memory, on the card's clock, per frame over {secs:.1} s (VICTORY_CARD_CLOCK): \
         {:.1} lists bringing what changed up {:.2} ms; {:.1} compares {:.2} ms, {:.2} ms of it their barriers' wait for the \
         submission's shaders",
        s[0] as f64 / frames,
        ms(s[1]),
        s[2] as f64 / frames,
        ms(s[3]),
        ms(s[4]),
    );
}
