//! Windows of indirect records clamped ahead of their draws
//! (`VICTORY_INDIRECT_WINDOW`, used by `draw`'s `execute_indirect`): the
//! bookkeeping, apart from the GPU work, so that it can be tested.
//!
//! The title issues its mesh draws one record per call, each from the next
//! slot of one argument buffer, and every record is clamped on the GPU
//! before it is drawn (`crate::indirect`): a compute pass of ours between
//! two waits, so the card goes from drawing to compute and back for every
//! draw (about 4-6 microseconds a draw on an RTX 5070 in the offline
//! benchmark, `victory_shader::emit::bench`, against 0.05 for the draw).
//! A window clamps the records the title walks to next in the same pass,
//! and the draws that follow read their record from it.
//!
//! - Mode 1 (`=1`): one window, of 16 records and then twice as many each
//!   time the title walks past its end, 64 at most; any other command of
//!   the list (a dispatch, a direct draw, another indirect call) ends it.
//! - Mode 2 (`=2`): up to [`SLOTS`] windows, one per argument buffer, kind
//!   and stride, each in a buffer of its own (so another clamp does not
//!   overwrite it), growing to 1,024 records. A command ends a window only
//!   if what its shaders may write overlaps the title memory the window's
//!   records were clamped from ([`Windows::written`]); a command whose
//!   writes are not known (stores by raw address, buffers picked from the
//!   heap by a computed index, root views without a size) ends them all.
//!   A window ended so is remembered, and the title's next record after it
//!   opens one of the same size at once.
//!
//! What a window costs the guard against garbage records: every record is
//! bounded as before, and a record clamped ahead that asks for more than can
//! run is left empty and charged nothing (`crate::indirect::bound_ahead`); a
//! record of the window's tail that looks real (left from an earlier frame)
//! is charged to the list's budget although it is never drawn. Windows
//! double, so that charge is at most about what the run drew before it.

/// Which windows: 0 none, 1 or 2 (see the module notes). 0 for the rest
/// of the run from the first error the card's driver reports to the
/// system (`crate::drvwatch`): losses of the card in runs with windows
/// were announced that way seconds ahead.
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_INDIRECT_WINDOW").ok().as_deref()));
    if mode != 0 && crate::drvwatch::tripped() { 0 } else { mode }
}

/// [`mode`] of the switch's value. Pure, for testing.
fn parse_mode(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// The most records clamped in one pass, by mode.
pub(crate) const MOST: [u64; 3] = [1, 64, 1024];

/// The windows mode 2 keeps open at once (one buffer each per list).
pub(crate) const SLOTS: usize = 4;

/// The records of a window: their host copy (its number), kind and stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    pub(crate) copy: u64,
    pub(crate) kind: u32,
    pub(crate) stride: u32,
}

/// A run of indirect records clamped in one pass into `scratch`, record
/// `i` at `i * step`.
#[derive(Clone, Debug)]
pub(crate) struct Window<S> {
    pub(crate) key: Key,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by.
    pub(crate) step: u32,
    /// The offset of the first record in the copy.
    pub(crate) base: u64,
    pub(crate) records: u32,
    /// The title memory the records were clamped from: start, end.
    pub(crate) src: (u64, u64),
    /// The refresh the clamp asked for (address, length): asked again by
    /// each draw the window serves, so that a title copy into the buffer
    /// recorded meanwhile reaches the host copy before the list runs, as it
    /// does without windows.
    pub(crate) refresh: (u64, u64),
    /// Mode 2: the list's window buffer the records are in.
    pub(crate) slot: usize,
    pub(crate) scratch: S,
    used: u64,
}

impl<S> Window<S> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        key: Key,
        step: u32,
        base: u64,
        records: u32,
        src: (u64, u64),
        refresh: (u64, u64),
        slot: usize,
        scratch: S,
    ) -> Self {
        Window {
            key,
            step,
            base,
            records,
            src,
            refresh,
            slot,
            scratch,
            used: 0,
        }
    }

    /// The offset in the copy of the last record.
    fn last(&self) -> u64 {
        self.base + u64::from(self.records.saturating_sub(1)) * u64::from(self.step)
    }
}

/// A window ended by a write (mode 2): where the title's walk stood.
#[derive(Clone, Copy, Debug)]
struct Ghost {
    key: Key,
    base: u64,
    last: u64,
    step: u32,
    records: u32,
}

/// The windows of one title list.
#[derive(Debug)]
pub(crate) struct Windows<S> {
    open: Vec<Window<S>>,
    ghosts: Vec<Ghost>,
    tick: u64,
}

impl<S> Default for Windows<S> {
    fn default() -> Self {
        Windows {
            open: Vec::new(),
            ghosts: Vec::new(),
            tick: 0,
        }
    }
}

/// Whether `[a.0, a.1)` and `[b.0, b.1)` share a byte.
pub(crate) fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

impl<S: Clone> Windows<S> {
    /// Ends every window (a new host list, others recording into the list):
    /// how many were open.
    pub(crate) fn clear(&mut self) -> usize {
        self.ghosts.clear();
        std::mem::take(&mut self.open).len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.open.is_empty()
    }

    /// The window holding the record at `offset` of `key`'s copy, and the
    /// record's offset in its scratch buffer.
    pub(crate) fn hit(&mut self, key: Key, offset: u64) -> Option<(&Window<S>, u64)> {
        self.tick += 1;
        let tick = self.tick;
        let w = self.open.iter_mut().find(|w| {
            w.key == key
                && offset >= w.base
                && (offset - w.base).is_multiple_of(u64::from(w.step))
                && (offset - w.base) / u64::from(w.step) < u64::from(w.records)
        })?;
        w.used = tick;
        let at = offset - w.base;
        Some((w, at))
    }

    /// How a record at `offset` of `key`'s copy that no window holds is
    /// clamped: the step and how many records. A record a short step after
    /// the last one of the open window of its buffer (the same step as that
    /// window's, if it had one) means the title walks the buffer: the ones
    /// that step apart after it are clamped with it, 16, then twice as many
    /// as last time, never more than `left` bytes reach or [`MOST`] allows.
    /// In mode 2 the window a write ended counts as open here, and the next
    /// one is as large as it was. Else that record alone.
    pub(crate) fn plan(&self, mode: u8, key: Key, offset: u64, left: u64) -> (u32, u32) {
        let most = MOST[usize::from(mode.min(2))];
        let walk = |last: u64, step: u32, records: u32| -> Option<(u32, u64)> {
            let gap = offset.checked_sub(last)?;
            let walks = gap >= u64::from(key.stride)
                && gap <= 256
                && gap % 4 == 0
                && (records == 1 || gap == u64::from(step));
            walks.then_some((gap as u32, gap))
        };
        let open = self.open.iter().find(|w| w.key == key);
        let found = match open {
            Some(w) => walk(w.last(), w.step, w.records).map(|(step, gap)| {
                let next = if w.records == 1 {
                    16
                } else {
                    u64::from(w.records) * 2
                };
                (step, gap, next)
            }),
            // The title goes on where it was: at a record the ended window
            // held or the one after it.
            None if mode >= 2 => self
                .ghosts
                .iter()
                .rev()
                .find(|g| g.key == key)
                .and_then(|g| {
                    if g.records == 1 {
                        return walk(g.last, g.step, 1).map(|(step, gap)| (step, gap, 16));
                    }
                    let step = u64::from(g.step);
                    let on = offset >= g.base
                        && (offset - g.base).is_multiple_of(step)
                        && offset <= g.last + step;
                    on.then_some((g.step, step, u64::from(g.records).max(16)))
                }),
            None => None,
        };
        match found {
            Some((step, gap, next)) => {
                let fit = (left / gap).min(most);
                (step, next.min(fit).max(1) as u32)
            }
            None => (key.stride, 1),
        }
    }

    /// The window slot a new window of `key` takes (mode 2): the one its
    /// buffer's window has, else a free one, else the one used longest ago.
    pub(crate) fn slot(&self, key: Key) -> usize {
        if let Some(w) = self.open.iter().find(|w| w.key == key) {
            return w.slot;
        }
        (0..SLOTS)
            .find(|s| !self.open.iter().any(|w| w.slot == *s))
            .or_else(|| self.open.iter().min_by_key(|w| w.used).map(|w| w.slot))
            .unwrap_or(0)
    }

    /// Opens `w`: in mode 1 alone, in mode 2 in place of the window of its
    /// key or of its slot. How many windows it ended.
    pub(crate) fn open(&mut self, mode: u8, mut w: Window<S>) -> usize {
        let ended = if mode >= 2 {
            let before = self.open.len();
            self.open.retain(|o| o.key != w.key && o.slot != w.slot);
            self.ghosts.retain(|g| g.key != w.key);
            before - self.open.len()
        } else {
            self.clear()
        };
        self.tick += 1;
        w.used = self.tick;
        self.open.push(w);
        ended
    }

    /// Shaders of a command may write `ranges` of title memory (start,
    /// end), and more where `unknown`: the windows whose records were
    /// clamped from memory they may write end (mode 2), remembered for
    /// [`Windows::plan`]. How many ended.
    pub(crate) fn written(&mut self, ranges: &[(u64, u64)], unknown: bool) -> usize {
        let before = self.open.len();
        let mut ended = Vec::new();
        self.open.retain(|w| {
            let keep = !unknown && !ranges.iter().any(|&r| overlaps(r, w.src));
            if !keep {
                ended.push(Ghost {
                    key: w.key,
                    base: w.base,
                    last: w.last(),
                    step: w.step,
                    records: w.records,
                });
            }
            keep
        });
        for g in ended {
            self.ghosts.retain(|o| o.key != g.key);
            self.ghosts.push(g);
        }
        if self.ghosts.len() > 2 * SLOTS {
            self.ghosts.remove(0);
        }
        before - self.open.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARGS: Key = Key {
        copy: 7,
        kind: 10,
        stride: 12,
    };
    /// The title address of the copy's first byte in these tests.
    const START: u64 = 0x10_0000;

    /// Opens a window as `execute_indirect` does for a record at `offset`
    /// of a 16 MiB buffer, returning (step, records).
    fn open_at(w: &mut Windows<()>, mode: u8, offset: u64) -> (u32, u32) {
        let (step, records) = w.plan(mode, ARGS, offset, 0x100_0000 - offset);
        let len = u64::from(step) * u64::from(records);
        let src = (START + offset, START + offset + len);
        let slot = w.slot(ARGS);
        w.open(
            mode,
            Window::new(ARGS, step, offset, records, src, src, slot, ()),
        );
        (step, records)
    }

    /// Draws records `step` apart from offset 0, calling `between` after each
    /// draw; returns the clamp passes.
    fn walk(
        mode: u8,
        draws: u64,
        step: u64,
        mut between: impl FnMut(&mut Windows<()>, u64),
    ) -> u32 {
        let mut w = Windows::default();
        let mut passes = 0;
        for n in 0..draws {
            let offset = n * step;
            if w.hit(ARGS, offset).is_none() {
                open_at(&mut w, mode, offset);
                passes += 1;
            }
            between(&mut w, n);
        }
        passes
    }

    #[test]
    fn the_switch_picks_the_mode() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some(" 2 ")), 2);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("yes")), 0);
    }

    #[test]
    fn a_walk_grows_its_window_up_to_the_mode_s_most() {
        let mut w = Windows::default();
        assert_eq!(open_at(&mut w, 2, 0), (12, 1));
        assert_eq!(open_at(&mut w, 2, 32), (32, 16));
        let mut at = 32;
        let mut sizes = Vec::new();
        for _ in 0..8 {
            at += 32 * u64::from(w.open[0].records);
            sizes.push(open_at(&mut w, 2, at).1);
        }
        assert_eq!(sizes, [32, 64, 128, 256, 512, 1024, 1024, 1024]);
        // Mode 1 stops at 64.
        let mut w = Windows::default();
        open_at(&mut w, 1, 0);
        open_at(&mut w, 1, 32);
        assert_eq!(open_at(&mut w, 1, 32 + 32 * 16).1, 32);
        assert_eq!(open_at(&mut w, 1, 32 + 32 * 48).1, 64);
        assert_eq!(open_at(&mut w, 1, 32 + 32 * 112).1, 64);
    }

    #[test]
    fn a_window_never_reaches_past_the_buffer() {
        let w: Windows<()> = {
            let mut w = Windows::default();
            open_at(&mut w, 2, 0);
            w
        };
        // 4 records of 32 bytes left after this one.
        assert_eq!(w.plan(2, ARGS, 32, 32 * 5), (32, 5));
    }

    #[test]
    fn a_record_off_the_walk_is_clamped_alone() {
        let mut w = Windows::default();
        open_at(&mut w, 2, 0);
        open_at(&mut w, 2, 32);
        // Another step than the window's, a step back, a jump.
        let last = 32 + 15 * 32;
        assert_eq!(w.plan(2, ARGS, last + 16, 0x1000), (12, 1));
        assert_eq!(w.plan(2, ARGS, 0, 0x1000), (12, 1));
        assert_eq!(w.plan(2, ARGS, last + 4096, 0x1000), (12, 1));
        // Another buffer.
        let other = Key { copy: 8, ..ARGS };
        assert_eq!(w.plan(2, other, last + 32, 0x1000), (12, 1));
    }

    #[test]
    fn a_writer_overlapping_the_records_ends_the_window() {
        let mut w = Windows::default();
        open_at(&mut w, 2, 0);
        open_at(&mut w, 2, 32);
        let src = w.open[0].src;
        assert_eq!(w.written(&[(src.0 + 64, src.0 + 68)], false), 1);
        assert!(w.is_empty());
        assert!(w.hit(ARGS, 64).is_none());
    }

    #[test]
    fn a_writer_elsewhere_leaves_the_window_open() {
        let mut w = Windows::default();
        open_at(&mut w, 2, 0);
        open_at(&mut w, 2, 32);
        let src = w.open[0].src;
        // Just before and just after the records, and another buffer.
        let ranges = [
            (src.0 - 64, src.0),
            (src.1, src.1 + 4096),
            (0x9000_0000, 0x9001_0000),
        ];
        assert_eq!(w.written(&ranges, false), 0);
        assert_eq!(w.hit(ARGS, 64).map(|(_, at)| at), Some(32));
        // No writes at all.
        assert_eq!(w.written(&[], false), 0);
        assert!(!w.is_empty());
    }

    #[test]
    fn a_writer_of_unknown_memory_ends_every_window() {
        let mut w = Windows::default();
        open_at(&mut w, 2, 0);
        let other = Key { copy: 9, ..ARGS };
        let slot = w.slot(other);
        assert_ne!(slot, w.open[0].slot);
        w.open(
            2,
            Window::new(other, 12, 0, 1, (0x50_0000, 0x50_000c), (0, 0), slot, ()),
        );
        assert_eq!(w.written(&[], true), 2);
        assert!(w.is_empty());
    }

    #[test]
    fn after_a_write_the_walk_resumes_at_the_size_it_had() {
        let mut w = Windows::default();
        open_at(&mut w, 2, 0);
        open_at(&mut w, 2, 32);
        open_at(&mut w, 2, 32 + 32 * 16);
        assert_eq!(w.open[0].records, 32);
        let src = w.open[0].src;
        w.written(&[src], false);
        // The next record after the window's last: a window of 32 at once.
        let next = 32 + 32 * 16 + 32 * 32;
        assert_eq!(w.plan(2, ARGS, next, 0x10_0000), (32, 32));
        // Mode 1 keeps no such memory.
        assert_eq!(w.plan(1, ARGS, next, 0x10_0000), (12, 1));
    }

    #[test]
    fn windows_of_several_buffers_stay_open_together() {
        let mut w = Windows::default();
        let keys: Vec<Key> = (0..SLOTS as u64 + 1)
            .map(|c| Key {
                copy: 100 + c,
                ..ARGS
            })
            .collect();
        for (n, &k) in keys.iter().enumerate().take(SLOTS) {
            let slot = w.slot(k);
            assert_eq!(slot, n);
            w.open(
                2,
                Window::new(
                    k,
                    32,
                    0,
                    16,
                    (n as u64 * 0x1000, n as u64 * 0x1000 + 512),
                    (0, 0),
                    slot,
                    (),
                ),
            );
        }
        // Each is hit; the first is used last, so the second is evicted.
        for &k in keys[1..SLOTS].iter().chain(&keys[..1]) {
            assert!(w.hit(k, 64).is_some());
        }
        let slot = w.slot(keys[SLOTS]);
        assert_eq!(slot, 1);
        assert_eq!(
            w.open(
                2,
                Window::new(keys[SLOTS], 32, 0, 16, (0x9000, 0x9200), (0, 0), slot, ())
            ),
            1
        );
        assert!(w.hit(keys[1], 64).is_none());
        assert!(w.hit(keys[0], 64).is_some());
        // Mode 1 keeps one.
        let mut w = Windows::default();
        w.open(1, Window::new(keys[0], 32, 0, 16, (0, 512), (0, 0), 0, ()));
        w.open(
            1,
            Window::new(keys[1], 32, 0, 16, (0x1000, 0x1200), (0, 0), 0, ()),
        );
        assert!(w.hit(keys[0], 64).is_none());
    }

    /// The clamp passes of 1,000 draws walking one buffer, with a compute
    /// dispatch after every tenth draw that writes another buffer: mode 1
    /// (ended by every dispatch) against mode 2 (kept), and one that writes
    /// the records every hundred draws.
    #[test]
    fn passes_for_a_walk_between_dispatches() {
        let elsewhere = |w: &mut Windows<()>, n: u64| {
            if n % 10 == 9 {
                w.written(&[(0x9000_0000, 0x9000_1000)], false);
            }
        };
        let mode1 = walk(1, 1000, 32, |w, n| {
            if n % 10 == 9 {
                w.clear();
            }
        });
        let mode2 = walk(2, 1000, 32, elsewhere);
        assert_eq!(mode1, 200);
        assert_eq!(mode2, 7);
        let rewritten = walk(2, 1000, 32, |w, n| {
            if n % 100 == 99 {
                let src = w.open.first().map(|o| o.src).unwrap_or((0, 0));
                w.written(&[src], false);
            }
        });
        eprintln!("passes with the records rewritten every 100 draws: {rewritten}");
        assert!(rewritten <= 16, "{rewritten}");
        // Without windows: one pass a draw.
        assert_eq!(walk(0, 1000, 32, |_, _| {}), 1000);
    }
}
