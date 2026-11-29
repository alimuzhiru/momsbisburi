//! Where texture refreshes spend their time (`VICTORY_DETILE_STATS=1`, off):
//! reading title memory, hashing it, detiling it into the staging buffer,
//! by the kind of thread that refreshes (the submitting thread and its
//! helpers, the threads of the uploads ahead), and the submitting thread's
//! own wall time in the textures' refreshes. One line a second, per frame.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DETILE_STATS").is_some_and(|v| v != "0"))
}

/// Per thread kind: refreshes, their ns, reads ns, read bytes, hashes ns,
/// hashed bytes, detiles ns, detiled (linear) bytes, detiles, zero fills ns,
/// detiles handed to the card, their bytes.
pub(crate) const REFRESHES: usize = 0;
pub(crate) const REFRESH_NS: usize = 1;
pub(crate) const READ_NS: usize = 2;
pub(crate) const READ_BYTES: usize = 3;
pub(crate) const HASH_NS: usize = 4;
pub(crate) const HASH_BYTES: usize = 5;
pub(crate) const DETILE_NS: usize = 6;
pub(crate) const DETILE_BYTES: usize = 7;
pub(crate) const DETILES: usize = 8;
pub(crate) const ZERO_NS: usize = 9;
pub(crate) const GPU_DETILES: usize = 10;
pub(crate) const GPU_BYTES: usize = 11;
pub(crate) const GPU_DISPATCHES: usize = 12;
const N: usize = 13;

static STATS: [[AtomicU64; N]; 2] = [const { [const { AtomicU64::new(0) }; N] }; 2];
/// The submitting thread's wall ns in texture refreshes (`refresh_textures`),
/// and the refreshes due in the front pass (counted with the copies).
pub(crate) static SUBMIT_WALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    /// This thread uploads ahead of the lists (`super::ahead`).
    pub(crate) static AHEAD_THREAD: Cell<bool> = const { Cell::new(false) };
}

fn kind() -> usize {
    usize::from(AHEAD_THREAD.get())
}

pub(crate) fn add(what: usize, n: u64) {
    if on() {
        STATS[kind()][what].fetch_add(n, Relaxed);
    }
}

/// `f` timed into `what` (and `bytes` into `bytes_at`), when counting.
#[inline]
pub(crate) fn timed<T>(what: usize, bytes_at: Option<(usize, u64)>, f: impl FnOnce() -> T) -> T {
    if !on() {
        return f();
    }
    let started = std::time::Instant::now();
    let out = f();
    let k = kind();
    STATS[k][what].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    if let Some((at, n)) = bytes_at {
        STATS[k][at].fetch_add(n, Relaxed);
    }
    out
}

/// Why refreshes went where they did (count, bytes): 0 once and filled, 1
/// watched and unwritten, 2 watched and written (read, detiled), 3 guarded
/// and unwritten, 4 guarded and written (or exact), 5 guarded, its hash
/// turn, 6 guarded and hot, 7 neither watched nor guarded, 8 read through
/// the kernel (remapping), 9 partly mapped and passed over, 10 partly mapped
/// and read, 11 through the copy (soft views), 12 read in place, 13 its
/// fingerprint the same at its turn (`VICTORY_TEXTURE_TURN_PRINT`).
static REASONS: [[AtomicU64; 2]; 14] = [const { [const { AtomicU64::new(0) }; 2] }; 14];

pub(crate) fn reason(i: usize, bytes: u64) {
    if on() {
        REASONS[i][0].fetch_add(1, Relaxed);
        REASONS[i][1].fetch_add(bytes, Relaxed);
    }
}

/// The line, per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let take = |k: usize, i: usize| STATS[k][i].swap(0, Relaxed) as f64 / frames;
    let mut text = String::new();
    for (k, name) in ["sub", "ahd"].iter().enumerate() {
        let v: Vec<f64> = (0..N).map(|i| take(k, i)).collect();
        use std::fmt::Write;
        let _ = write!(
            text,
            "{name}_n={:.1} {name}_ms={:.2} {name}_read={:.2} {name}_readmb={:.1} {name}_hash={:.2} {name}_hashmb={:.1} \
             {name}_detile={:.2} {name}_detmb={:.1} {name}_dets={:.1} {name}_zero={:.2} {name}_gpun={:.1} {name}_gpumb={:.1} {name}_disp={:.1} ",
            v[REFRESHES],
            v[REFRESH_NS] / 1e6,
            v[READ_NS] / 1e6,
            v[READ_BYTES] / 1e6,
            v[HASH_NS] / 1e6,
            v[HASH_BYTES] / 1e6,
            v[DETILE_NS] / 1e6,
            v[DETILE_BYTES] / 1e6,
            v[DETILES],
            v[ZERO_NS] / 1e6,
            v[GPU_DETILES],
            v[GPU_BYTES] / 1e6,
            v[GPU_DISPATCHES],
        );
    }
    let wall = SUBMIT_WALL[0].swap(0, Relaxed) as f64 / 1e6 / frames;
    let front = SUBMIT_WALL[1].swap(0, Relaxed) as f64 / frames;
    use std::fmt::Write;
    for (i, r) in REASONS.iter().enumerate() {
        let _ = write!(
            text,
            "r{i}={:.1} r{i}mb={:.1} ",
            r[0].swap(0, Relaxed) as f64 / frames,
            r[1].swap(0, Relaxed) as f64 / 1e6 / frames
        );
    }
    tracing::info!("detile stats per frame: {text}subwall={wall:.2} frontdue={front:.1} (VICTORY_DETILE_STATS=1)");
}
