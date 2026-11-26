//! (fps) `VICTORY_NEW_STATS=1`: how much of the title memory we copy up each
//! frame is new. Every 4 KiB block a path copies is read again into memory
//! of ours (through `copy_mapped`, which a missing page does not stop),
//! hashed, and its hash compared with the one the block had the last time
//! any path copied it. The frame line says per path the bytes copied and the
//! share that was the same as last time — what a scheme that knew static
//! memory would not have had to copy.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NEW_STATS").is_some_and(|v| v == "1"))
}

/// The paths: a title buffer copy's source, a fill of upload memory
/// (constants), a transient window's pages, a refresh of another host copy,
/// a refresh of a copy in the card's memory (compared there already), a
/// rebar window.
pub(crate) const COPY: usize = 0;
pub(crate) const FILL: usize = 1;
pub(crate) const WINDOW: usize = 2;
pub(crate) const PLAIN: usize = 3;
pub(crate) const CARD: usize = 4;
pub(crate) const REBAR: usize = 5;
const NAMES: [&str; 6] = ["title buffer copies", "fills of upload memory", "windows sent whole", "other host copies", "card copies", "rebar windows"];

/// Bytes per path: copied, and of those the same as last time.
static BYTES: [[AtomicU64; 2]; 6] = [const { [const { AtomicU64::new(0) }; 2] }; 6];
/// Block address -> hash of its bytes when last copied.
static SEEN: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

pub(crate) fn hash(block: &[u8]) -> u64 {
    let mut h = [0x9e37_79b9_7f4a_7c15u64, 0x6a09_e667_f3bc_c909, 0xbb67_ae85_84ca_a73b, 0x3c6e_f372_fe94_f82b];
    let words = block.chunks_exact(32);
    let rest = words.remainder();
    for w in words {
        for (k, lane) in h.iter_mut().enumerate() {
            let x = u64::from_le_bytes(w[k * 8..k * 8 + 8].try_into().unwrap_or([0; 8]));
            *lane = (*lane ^ x).wrapping_mul(0x517c_c1b7_2722_0a95).rotate_left(29);
        }
    }
    let mut out = h[0] ^ h[1].rotate_left(17) ^ h[2].rotate_left(31) ^ h[3].rotate_left(47) ^ block.len() as u64;
    for &b in rest {
        out = (out ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
    out
}

/// `len` bytes of title memory at `src` were copied up by `path`.
pub(crate) fn note(path: usize, src: usize, len: usize) {
    if len == 0 {
        return;
    }
    thread_local! {
        static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    const BLOCK: usize = 4096;
    BUF.with(|buf| {
        let mut buf = buf.borrow_mut();
        buf.clear();
        buf.resize(len, 0);
        crate::host::copy_mapped(buf.as_mut_ptr(), src as *const u8, len, false);
        let mut same = 0usize;
        let mut hashes = Vec::with_capacity(len / BLOCK + 2);
        let mut at = src;
        while at < src + len {
            let end = ((at / BLOCK + 1) * BLOCK).min(src + len);
            hashes.push((at, end - at, hash(&buf[at - src..end - src])));
            at = end;
        }
        {
            let mut guard = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let map = guard.get_or_insert_with(HashMap::new);
            for (at, n, h) in hashes {
                // Keyed by the block's start and length, so a part of a block is its own.
                if map.insert(at ^ (n << 48), h) == Some(h) {
                    same += n;
                }
            }
        }
        BYTES[path][0].fetch_add(len as u64, Relaxed);
        BYTES[path][1].fetch_add(same as u64, Relaxed);
    });
}

/// For the frame line.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let parts: Vec<String> = (0..6)
        .map(|p| {
            let all = BYTES[p][0].swap(0, Relaxed) as f64;
            let same = BYTES[p][1].swap(0, Relaxed) as f64;
            format!(
                "{} {:.1} MB ({:.0}% as last time)",
                NAMES[p],
                all / frames / 1048576.0,
                if all > 0.0 { 100.0 * same / all } else { 0.0 }
            )
        })
        .collect();
    tracing::info!("title memory copied up per frame, by path (VICTORY_NEW_STATS): {}", parts.join(", "));
}
