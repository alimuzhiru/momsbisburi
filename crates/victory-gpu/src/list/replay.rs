//! (fps) `VICTORY_REPLAY_STATS=1`: how much of what the title records each
//! frame was recorded before, word for word — the question behind keeping
//! translated lists and replaying them. Each recording's words (`thin`) are
//! cut into segments that end at a draw, dispatch or indirect execution, and
//! each segment is hashed three ways:
//!
//! - exact: every word (an upload block counts by its length only: its bytes
//!   are the title's per-frame data, which a replay would put in anyway);
//! - loose: as exact, but without the values that a replay could patch: root
//!   view addresses, root constants, descriptor table handles, index and
//!   vertex buffer views;
//! - shape: the calls alone, with the pipelines bound.
//!
//! A segment hits when its hash was seen in one of the last [`WINDOW`]
//! frames. Whole lists are hashed exactly too. The frame line says the
//! share of calls in segments (and lists) that hit.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Frames a hash is remembered for.
const WINDOW: u64 = 8;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REPLAY_STATS").is_some_and(|v| v == "1"))
}

#[inline]
fn mix(h: u64, w: u64) -> u64 {
    (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95)
}

/// A recording's running hashes.
#[derive(Default)]
pub(crate) struct State {
    exact: u64,
    loose: u64,
    shape: u64,
    calls: u64,
    list: u64,
    list_calls: u64,
}

/// Seen hashes: (kind, hash) -> last frame.
static SEEN: Mutex<Option<HashMap<(u8, u64), u64>>> = Mutex::new(None);
/// Calls: all, in segments that hit exact, loose, shape; in whole lists, in
/// lists that hit; segments, segments hitting exact.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Whether `(kind, hash)` was seen in the window; notes it seen now.
fn seen(map: &mut HashMap<(u8, u64), u64>, kind: u8, hash: u64, frame: u64) -> bool {
    match map.insert((kind, hash), frame) {
        Some(was) => frame.saturating_sub(was) <= WINDOW,
        None => false,
    }
}

/// What kind of argument an op's words are, for the loose hash: `true` for
/// ops whose arguments a replay would patch.
pub(crate) struct Ops {
    pub patched: &'static [u64],
    pub ends: &'static [u64],
    pub pipelines: &'static [u64],
    pub upload: u64,
    pub close: u64,
}

impl State {
    /// The words of one chunk of the stream.
    pub(crate) fn chunk(&mut self, stream: &[u64], ops: &Ops) {
        let frame = crate::frame::current();
        let mut ended: Vec<(u64, u64, u64, u64)> = Vec::new();
        let mut list_end = None;
        let mut i = 0;
        while i < stream.len() {
            let head = stream[i];
            let (op, len) = (head & 0xffff, (head >> 16) as usize);
            let w = &stream[i + 1..(i + 1 + len).min(stream.len())];
            i += 1 + len;
            self.calls += 1;
            self.shape = mix(self.shape, op);
            if op == ops.upload {
                self.exact = mix(self.exact, head);
                self.loose = mix(self.loose, head);
                self.list = mix(self.list, head);
                continue;
            }
            self.exact = mix(self.exact, head);
            self.list = mix(self.list, head);
            for &x in w {
                self.exact = mix(self.exact, x);
                self.list = mix(self.list, x);
            }
            self.loose = mix(self.loose, head);
            if !ops.patched.contains(&op) {
                for &x in w {
                    self.loose = mix(self.loose, x);
                }
            }
            if ops.pipelines.contains(&op) {
                self.shape = mix(self.shape, w.first().copied().unwrap_or(0));
            }
            if ops.ends.contains(&op) || op == ops.close {
                ended.push((self.exact, self.loose, self.shape, self.calls));
                self.list_calls += self.calls;
                self.exact = 0;
                self.loose = 0;
                self.shape = 0;
                self.calls = 0;
            }
            if op == ops.close {
                list_end = Some((self.list, self.list_calls));
                self.list = 0;
                self.list_calls = 0;
            }
        }
        if ended.is_empty() && list_end.is_none() {
            return;
        }
        let mut guard = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        if map.len() > 4_000_000 {
            map.retain(|_, &mut f| frame.saturating_sub(f) <= WINDOW);
        }
        for (e, l, s, calls) in ended {
            STATS[0].fetch_add(calls, Relaxed);
            STATS[6].fetch_add(1, Relaxed);
            if seen(map, 0, e, frame) {
                STATS[1].fetch_add(calls, Relaxed);
                STATS[7].fetch_add(1, Relaxed);
            }
            if seen(map, 1, l, frame) {
                STATS[2].fetch_add(calls, Relaxed);
            }
            if seen(map, 2, s, frame) {
                STATS[3].fetch_add(calls, Relaxed);
            }
        }
        if let Some((h, calls)) = list_end {
            STATS[4].fetch_add(calls, Relaxed);
            if seen(map, 3, h, frame) {
                STATS[5].fetch_add(calls, Relaxed);
            }
        }
    }
}

/// For the frame line.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let pct = |a: f64, b: f64| if b > 0.0 { 100.0 * a / b } else { 0.0 };
    tracing::info!(
        "replay stats (VICTORY_REPLAY_STATS): {:.0} calls/frame in {:.0} segments/frame; recorded before within {WINDOW} frames: \
         exact {:.1}% of calls ({:.1}% of segments), without patchable values {:.1}%, same calls and pipelines {:.1}%; whole lists exact {:.1}% of calls",
        s[0] / frames,
        s[6] / frames,
        pct(s[1], s[0]),
        pct(s[7], s[6]),
        pct(s[2], s[0]),
        pct(s[3], s[0]),
        pct(s[5], s[4]),
    );
}
