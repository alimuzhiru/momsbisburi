//! Upload memory a list used once, kept by size for the next list instead
//! of being freed (`VICTORY_BUFFER_REUSE=0`: freed, as before).
//!
//! A list's uploads (`HostList::upload`: a buffer for every copy from a
//! title buffer into a texture, every texture zeroed, every large scratch
//! request) were each a new committed buffer: made, made resident and
//! waited for until mapped (`crate::host::resident`, `crate::host::mapped`),
//! then freed when the list was reset. Now the list gives each back when it
//! is reset, through the same retirement the host's other objects go
//! through (`crate::host::retire_reuse`: once the submissions running then
//! have finished, and `bury_lag` more), and the buffer waits on a shelf of
//! its size for the next upload of about that size: it is resident and
//! mapped already. Buffers are made at the shelf's widths ([`width`]: steps
//! of at most an eighth), at most [`PER_SIZE`] wait on one shelf, at most
//! [`most`] bytes on all, and one that waited [`IDLE_MS`] is freed.
//!
//! With `VICTORY_RECYCLE` too (`host::recycle`): this pool owns the
//! lists' uploads (`HostList::upload`, large scratch), which it makes with
//! that one left out (`recycle::bypassed`); that one owns every other
//! upload, read-back and shared buffer of the host. No buffer is in both.
//! Without this pool (`VICTORY_BUFFER_REUSE=0`) the lists' uploads are made
//! as before and that one may keep them.
//!
//! Every new buffer of the host is counted too, by kind and by the line
//! that asked for it, with the `MakeResident` calls and the waits for
//! mappings: logged every five seconds as rates per second and per frame
//! ("buffer reuse ...").

use std::collections::HashMap;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The smallest width: a committed buffer takes 64 KiB however small.
const LEAST: u64 = 64 << 10;

/// Buffers on one shelf at most.
pub(crate) const PER_SIZE: usize = 48;

/// A buffer that waited this long on its shelf is freed.
pub(crate) const IDLE_MS: u64 = 10_000;

/// The width a buffer of `size` bytes is made at and kept by: 64 KiB, or
/// `size` rounded up to an eighth of the power of two at or below it (at
/// most an eighth more than asked for, or 64 KiB).
pub(crate) fn width(size: u64) -> u64 {
    let size = size.max(1);
    if size <= LEAST {
        return LEAST;
    }
    let below = 1u64 << (63 - size.leading_zeros());
    let step = (below / 8).max(LEAST);
    size.next_multiple_of(step)
}

/// Things waiting for someone to ask for one of their kind and width, the
/// oldest first on each shelf.
pub(crate) struct Shelf<T> {
    shelves: HashMap<(u8, u64), Vec<(T, u64)>>,
    bytes: u64,
    count: usize,
}

impl<T> Default for Shelf<T> {
    fn default() -> Self {
        Self { shelves: HashMap::new(), bytes: 0, count: 0 }
    }
}

impl<T> Shelf<T> {
    /// The one put on the shelf last, if any.
    pub(crate) fn take(&mut self, kind: u8, width: u64) -> Option<T> {
        let shelf = self.shelves.get_mut(&(kind, width))?;
        let (thing, _) = shelf.pop()?;
        self.bytes -= width;
        self.count -= 1;
        Some(thing)
    }

    /// Puts `thing` on its shelf at `now` (ms), unless that shelf holds
    /// `per_size` already or all would hold more than `most` bytes: then
    /// it comes back.
    pub(crate) fn give(&mut self, kind: u8, width: u64, thing: T, now: u64, per_size: usize, most: u64) -> Result<(), T> {
        if self.bytes + width > most {
            return Err(thing);
        }
        let shelf = self.shelves.entry((kind, width)).or_default();
        if shelf.len() >= per_size {
            return Err(thing);
        }
        shelf.push((thing, now));
        self.bytes += width;
        self.count += 1;
        Ok(())
    }

    /// Takes off what waited `idle` ms by `now`, then the oldest until
    /// at most `most` bytes are left: for the caller to free.
    pub(crate) fn trim(&mut self, now: u64, idle: u64, most: u64) -> Vec<T> {
        let mut out = Vec::new();
        for (&(_, width), shelf) in &mut self.shelves {
            let n = shelf.iter().take_while(|(_, at)| at.saturating_add(idle) <= now).count();
            for (thing, _) in shelf.drain(..n) {
                out.push(thing);
                self.bytes -= width;
                self.count -= 1;
            }
        }
        if self.bytes > most {
            let mut ages: Vec<(u64, (u8, u64))> =
                self.shelves.iter().flat_map(|(k, s)| s.iter().map(move |(_, at)| (*at, *k))).collect();
            ages.sort_unstable();
            for (_, key) in ages {
                if self.bytes <= most {
                    break;
                }
                let Some(shelf) = self.shelves.get_mut(&key) else { continue };
                if shelf.is_empty() {
                    continue;
                }
                let (thing, _) = shelf.remove(0);
                out.push(thing);
                self.bytes -= key.1;
                self.count -= 1;
            }
        }
        self.shelves.retain(|_, s| !s.is_empty());
        out
    }

    /// Things and bytes on the shelves.
    pub(crate) fn held(&self) -> (usize, u64) {
        (self.count, self.bytes)
    }
}

/// Whether uploads are kept for reuse (on by default; `VICTORY_BUFFER_REUSE=0`: not).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUFFER_REUSE").is_none_or(|v| v != "0"))
}

/// The most bytes on all shelves: `VICTORY_BUFFER_REUSE_MB` (256 by
/// default; a quarter of it with little of the PC's memory, or under
/// pressure, [`trim`]). The buffers lie in the PC's memory.
fn most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_BUFFER_REUSE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256);
        mb << 20
    })
}

/// Counters since the last line: taken off a shelf, made for a shelf, put
/// back on one, let go still held elsewhere, let go over the caps, trimmed.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const TAKEN: usize = 0;
const MADE: usize = 1;
const SHELVED: usize = 2;
const HELD: usize = 3;
const FULL: usize = 4;
const TRIMMED: usize = 5;

/// Every new buffer of the host since the last line, by kind (upload,
/// shared, card-mapped, unordered access): how many, microseconds.
static NEW: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];

/// New buffers by the line that asked, and `MakeResident` calls by theirs:
/// how many, microseconds.
type ByLine = HashMap<&'static Location<'static>, [u64; 2]>;
static NEW_BY: Mutex<Option<ByLine>> = Mutex::new(None);
static RESIDENT_BY: Mutex<Option<ByLine>> = Mutex::new(None);

fn note(by: &Mutex<Option<ByLine>>, at: &'static Location<'static>, us: u64) {
    let mut by = by.lock().unwrap_or_else(|e| e.into_inner());
    let e = by.get_or_insert_with(HashMap::new).entry(at).or_default();
    e[0] += 1;
    e[1] += us;
}

/// The making of one new buffer, timed from here to its drop and counted
/// for the line that asked for it.
pub(crate) struct Making {
    kind: usize,
    at: &'static Location<'static>,
    started: std::time::Instant,
}

/// Kinds of [`Making`].
pub(crate) const UPLOAD: usize = 0;
pub(crate) const SHARED: usize = 1;
pub(crate) const CARD_MAPPED: usize = 2;
pub(crate) const UNORDERED: usize = 3;

impl Making {
    #[track_caller]
    pub(crate) fn begin(kind: usize) -> Self {
        Self { kind, at: Location::caller(), started: std::time::Instant::now() }
    }
}

impl Drop for Making {
    fn drop(&mut self) {
        let us = self.started.elapsed().as_micros() as u64;
        NEW[self.kind][0].fetch_add(1, Relaxed);
        NEW[self.kind][1].fetch_add(us, Relaxed);
        note(&NEW_BY, self.at, us);
    }
}

/// A `MakeResident` call of `us` microseconds, asked for at `at`.
pub(crate) fn resident_by(at: &'static Location<'static>, us: u64) {
    note(&RESIDENT_BY, at, us);
}

fn line(at: &Location<'_>) -> String {
    let file = at.file().replace('\\', "/");
    let file = file.rsplit_once("/src/").map_or(file.as_str(), |(_, f)| f).to_owned();
    format!("{file}:{}", at.line())
}

/// The biggest entries of `by`, taken out of it: "line N (N ms)" per
/// second.
fn biggest(by: &Mutex<Option<ByLine>>, secs: f64) -> String {
    let taken = by.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = taken.into_iter().collect();
    all.sort_by_key(|(_, [n, us])| std::cmp::Reverse((*us, *n)));
    let shown: Vec<String> = all
        .iter()
        .take(8)
        .map(|(at, [n, us])| format!("{} {:.1}/s ({:.2} ms/s)", line(at), *n as f64 / secs, *us as f64 / 1000.0 / secs))
        .collect();
    if shown.is_empty() { "none".into() } else { shown.join(", ") }
}

#[cfg(windows)]
pub(crate) use on_windows::*;

#[cfg(windows)]
mod on_windows {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    /// What a shelf holds: a buffer, mapped at `.1`.
    struct Kept(ID3D12Resource, usize);
    // SAFETY: a D3D12 object (free-threaded) and its mapping.
    unsafe impl Send for Kept {}

    static SHELF: Mutex<Option<Shelf<Kept>>> = Mutex::new(None);

    /// The kinds of buffers kept.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Kind {
        /// `Host::upload_buffer`.
        Upload = 0,
        /// `Host::shared_buffer`.
        Shared = 1,
    }

    /// A buffer a list holds until it is reset, to go back on its shelf
    /// then ([`crate::host::retire_reuse`], then [`shelve`]).
    pub(crate) struct Back {
        kind: Kind,
        width: u64,
        buffer: ID3D12Resource,
        data: usize,
    }
    // SAFETY: as `Kept`.
    unsafe impl Send for Back {}

    /// A mapped buffer of at least `size` bytes of `kind`: off its shelf, or
    /// new at the shelf's [`width`], with what gives it back. Without
    /// [`on`]: new, of `size`, as before, and nothing to give back.
    #[track_caller]
    pub(crate) fn take(host: &crate::host::Host, kind: Kind, size: u64) -> Option<(ID3D12Resource, *mut u8, Option<Back>)> {
        if !on() {
            let (buffer, data) = match kind {
                Kind::Upload => host.upload_buffer(size)?,
                Kind::Shared => host.shared_buffer(size)?,
            };
            return Some((buffer, data, None));
        }
        let width = width(size);
        let kept = SHELF.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|s| s.take(kind as u8, width));
        let (buffer, data) = match kept {
            Some(Kept(buffer, data)) => {
                COUNTS[TAKEN].fetch_add(1, Relaxed);
                (buffer, data as *mut u8)
            }
            None => {
                // (Ours alone: `VICTORY_RECYCLE` leaves it out.)
                let made = crate::host::recycle::bypassed(|| match kind {
                    Kind::Upload => host.upload_buffer(width),
                    Kind::Shared => host.shared_buffer(width),
                })?;
                COUNTS[MADE].fetch_add(1, Relaxed);
                made
            }
        };
        let back = Back { kind, width, buffer: buffer.clone(), data: data as usize };
        Some((buffer, data, Some(back)))
    }

    /// `back` is free for another list (what may have used it has run):
    /// on its shelf if nothing else holds the buffer and there is room,
    /// else freed.
    pub(crate) fn shelve(back: Back) {
        let Back { kind, width, buffer, data } = back;
        if !on() {
            return;
        }
        if crate::host::references(&buffer) != 1 {
            COUNTS[HELD].fetch_add(1, Relaxed);
            return;
        }
        let now = crate::host::now_ms();
        let refused = {
            let mut shelf = SHELF.lock().unwrap_or_else(|e| e.into_inner());
            shelf.get_or_insert_with(Shelf::default).give(kind as u8, width, Kept(buffer, data), now, PER_SIZE, most()).err()
        };
        if refused.is_some() {
            COUNTS[FULL].fetch_add(1, Relaxed);
        } else {
            COUNTS[SHELVED].fetch_add(1, Relaxed);
        }
        drop(refused);
    }

    /// Once a second (`host::sweep`): frees what waited [`IDLE_MS`] and,
    /// under pressure on the PC's memory, down to a quarter of [`most`];
    /// every fifth second, the line.
    pub(crate) fn tick() {
        let pressed = crate::residency::pressured() || crate::residency::limited_host_ram();
        let most = if pressed { most() / 4 } else { most() };
        let freed = {
            let mut shelf = SHELF.lock().unwrap_or_else(|e| e.into_inner());
            shelf.as_mut().map(|s| s.trim(crate::host::now_ms(), IDLE_MS, most)).unwrap_or_default()
        };
        COUNTS[TRIMMED].fetch_add(freed.len() as u64, Relaxed);
        drop(freed);
        say();
    }

    /// The line, every five seconds: rates per second and per frame.
    fn say() {
        static LAST: Mutex<Option<(std::time::Instant, u64, [u64; 2], [u64; 2])>> = Mutex::new(None);
        let now = std::time::Instant::now();
        let frame = crate::frame::current();
        let resident = crate::host::resident_counts();
        let mapped = crate::host::mapped_counts();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let Some((then, frame0, resident0, mapped0)) = *last else {
            *last = Some((now, frame, resident, mapped));
            return;
        };
        let secs = now.duration_since(then).as_secs_f64();
        if secs < 5.0 {
            return;
        }
        *last = Some((now, frame, resident, mapped));
        drop(last);
        let frames = frame.saturating_sub(frame0).max(1) as f64;
        let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
        let new: Vec<[u64; 2]> = NEW.iter().map(|k| [k[0].swap(0, Relaxed), k[1].swap(0, Relaxed)]).collect();
        let (all_n, all_us) = new.iter().fold((0, 0), |(n, us), k| (n + k[0], us + k[1]));
        let per = |v: u64| v as f64 / secs;
        let ms = |us: u64| us as f64 / 1000.0 / secs;
        let (held, bytes) = SHELF.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or((0, 0), |s| s.held());
        let made_res = [resident[0] - resident0[0], resident[1] - resident0[1]];
        let made_map = [mapped[0] - mapped0[0], mapped[1] - mapped0[1]];
        tracing::info!(
            "buffer reuse per second over {secs:.1} s and {frames:.0} frames (VICTORY_BUFFER_REUSE={}): lists' uploads {:.1} off a shelf, {:.1} made new, \
             {:.1} put back, {:.1} let go still held elsewhere, {:.1} let go over the caps, {:.1} freed idle; on the shelves {held} buffers {} MB. \
             New buffers of every kind {:.1}/s ({:.2} per frame), {:.2} ms/s ({:.2} ms per frame) making them (upload {:.1}/s {:.2} ms/s, shared {:.1}/s {:.2} ms/s, \
             card-mapped {:.1}/s {:.2} ms/s, unordered access {:.1}/s {:.2} ms/s); MakeResident {:.1}/s ({:.2} per frame) {:.2} ms/s ({:.2} ms per frame); \
             waits for mappings {:.1}/s {:.2} ms/s ({:.2} ms per frame). New buffers by line: {}. MakeResident by line: {}",
            if on() { "1: on" } else { "0: off" },
            per(c[TAKEN]),
            per(c[MADE]),
            per(c[SHELVED]),
            per(c[HELD]),
            per(c[FULL]),
            per(c[TRIMMED]),
            bytes >> 20,
            per(all_n),
            all_n as f64 / frames,
            ms(all_us),
            all_us as f64 / 1000.0 / frames,
            per(new[UPLOAD][0]),
            ms(new[UPLOAD][1]),
            per(new[SHARED][0]),
            ms(new[SHARED][1]),
            per(new[CARD_MAPPED][0]),
            ms(new[CARD_MAPPED][1]),
            per(new[UNORDERED][0]),
            ms(new[UNORDERED][1]),
            per(made_res[0]),
            made_res[0] as f64 / frames,
            ms(made_res[1]),
            made_res[1] as f64 / 1000.0 / frames,
            per(made_map[0]),
            ms(made_map[1]),
            made_map[1] as f64 / 1000.0 / frames,
            biggest(&NEW_BY, secs),
            biggest(&RESIDENT_BY, secs),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_cover_and_waste_little() {
        assert_eq!(width(0), LEAST);
        assert_eq!(width(1), LEAST);
        assert_eq!(width(LEAST), LEAST);
        assert_eq!(width(LEAST + 1), 2 * LEAST);
        for size in (1..=64u64).map(|i| i * 37_123).chain((10..=30).map(|p| 1u64 << p)).chain((10..=30).map(|p| (1u64 << p) + 1)) {
            let w = width(size);
            assert!(w >= size, "{size} -> {w}");
            assert!(w <= size + size / 8 + LEAST, "{size} -> {w}");
            assert_eq!(w % LEAST, 0, "{size} -> {w}");
            assert_eq!(width(w), w, "a width is its own width: {size} -> {w}");
        }
        // Monotonic.
        let mut prev = 0;
        for size in (0..4096u64).map(|i| i * 4093) {
            let w = width(size);
            assert!(w >= prev);
            prev = w;
        }
    }

    #[test]
    fn sizes_close_together_share_a_shelf() {
        assert_eq!(width(3_000_000), width(3_100_000));
        assert_eq!(width(100), width(60_000));
    }

    #[test]
    fn takes_what_was_given_newest_first() {
        let mut s = Shelf::default();
        assert!(s.take(0, LEAST).is_none());
        s.give(0, LEAST, 'a', 1, 8, u64::MAX).unwrap();
        s.give(0, LEAST, 'b', 2, 8, u64::MAX).unwrap();
        assert_eq!(s.held(), (2, 2 * LEAST));
        assert_eq!(s.take(0, LEAST), Some('b'));
        assert_eq!(s.take(0, LEAST), Some('a'));
        assert_eq!(s.take(0, LEAST), None);
        assert_eq!(s.held(), (0, 0));
    }

    #[test]
    fn kinds_and_widths_are_kept_apart() {
        let mut s = Shelf::default();
        s.give(0, LEAST, 1, 0, 8, u64::MAX).unwrap();
        s.give(1, LEAST, 2, 0, 8, u64::MAX).unwrap();
        s.give(0, 2 * LEAST, 3, 0, 8, u64::MAX).unwrap();
        assert_eq!(s.take(1, 2 * LEAST), None);
        assert_eq!(s.take(1, LEAST), Some(2));
        assert_eq!(s.take(0, 2 * LEAST), Some(3));
        assert_eq!(s.take(0, LEAST), Some(1));
    }

    #[test]
    fn caps_refuse() {
        let mut s = Shelf::default();
        for i in 0..3 {
            s.give(0, LEAST, i, 0, 3, u64::MAX).unwrap();
        }
        assert_eq!(s.give(0, LEAST, 9, 0, 3, u64::MAX), Err(9));
        // Another shelf still takes one, until the bytes run out.
        s.give(0, 2 * LEAST, 4, 0, 3, 5 * LEAST).unwrap();
        assert_eq!(s.give(0, 2 * LEAST, 5, 0, 3, 5 * LEAST), Err(5));
        assert_eq!(s.held(), (4, 5 * LEAST));
    }

    #[test]
    fn trim_frees_the_idle_then_the_oldest() {
        let mut s = Shelf::default();
        s.give(0, LEAST, "old", 0, 8, u64::MAX).unwrap();
        s.give(0, LEAST, "mid", 50, 8, u64::MAX).unwrap();
        s.give(1, 4 * LEAST, "new", 90, 8, u64::MAX).unwrap();
        // Nothing idle long enough, no cap reached.
        assert!(s.trim(95, 100, u64::MAX).is_empty());
        // "old" waited 100 ms by 100.
        assert_eq!(s.trim(100, 100, u64::MAX), vec!["old"]);
        assert_eq!(s.held(), (2, 5 * LEAST));
        // Down to 4 widths: the oldest left goes first.
        assert_eq!(s.trim(100, 100, 4 * LEAST), vec!["mid"]);
        assert_eq!(s.take(1, 4 * LEAST), Some("new"));
        // Under pressure, everything.
        s.give(0, LEAST, "a", 200, 8, u64::MAX).unwrap();
        s.give(0, LEAST, "b", 201, 8, u64::MAX).unwrap();
        let mut all = s.trim(202, 1000, 0);
        all.sort_unstable();
        assert_eq!(all, vec!["a", "b"]);
        assert_eq!(s.held(), (0, 0));
    }

    #[test]
    fn steady_reuse_makes_nothing_new() {
        // A frame takes ten buffers of sizes that wander a little and gives
        // them back; once each size has been seen (a week of frames), every
        // take finds one.
        let mut s: Shelf<u64> = Shelf::default();
        let mut made = 0;
        for frame in 0..100u64 {
            let mut held = Vec::new();
            for i in 0..10u64 {
                let size = 200_000 + i * 300_000 + (frame % 7) * 1000;
                let w = width(size);
                let b = match s.take(0, w) {
                    Some(b) => b,
                    None => {
                        if frame >= 7 {
                            made += 1;
                        }
                        w
                    }
                };
                held.push((w, b));
            }
            for (w, b) in held {
                s.give(0, w, b, frame, PER_SIZE, 256 << 20).unwrap();
            }
            assert!(s.trim(frame, IDLE_MS, 256 << 20).is_empty());
        }
        assert_eq!(made, 0);
        assert!(s.held().0 <= 20);
    }
}
