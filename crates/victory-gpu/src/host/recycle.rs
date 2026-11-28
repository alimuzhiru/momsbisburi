//! `VICTORY_RECYCLE=1`: upload, read-back and shared buffers are used again
//! instead of made and released.
//!
//! A run made and released 95,098 read-back buffers (21.6 GB), 22,112 upload
//! buffers (22 GB) and 34,453 shared buffers (16.7 GB) in nine minutes (census,
//! run ramcensus), and the card's driver kept 8.3-9.6 GB of write-combined
//! blocks it had placed such buffers in, most of it paged out, while the
//! buffers alive came to under 1 GB. Every buffer the host makes is kept here
//! too (one reference); one whose only reference is ours again has been let go
//! by every holder. The card may still read it by its address alone: what
//! the system releases stays there until the submissions that name it have
//! run, and our own late readers counted on that (with the scatter mapping
//! calls side by side, `VICTORY_SCATTER_WIDE=8`, buffers came back so fast
//! that models of the beach montage read zeros and were drawn black, run
//! cand5). So a let-go buffer first waits, as [`crate::host::retire`] has
//! everything let go wait, until every submission begun or queued when it
//! was found let go has run and `VICTORY_BURY_LAG` more; then it waits for
//! the next request of its exact width (no caller sees another width than
//! it asked for), the longest waiting first, zeroed as a new one starts.
//! Past `VICTORY_RECYCLE_KEEP_MB` (256) of such buffers per kind, a let-go
//! buffer is released.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

/// The kinds of buffer, each with a pool of its own.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Upload = 0,
    ReadBack = 1,
    Shared = 2,
}

const NAMES: [&str; 3] = ["upload", "read-back", "shared"];

/// Lent buffers looked at per request.
const LOOKED_AT: usize = 192;

thread_local! {
    /// The buffer being made is [`crate::reuse`]'s ([`bypassed`]).
    static BYPASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `make` with this pool left out: neither a let-go buffer taken nor the
/// new one lent. For the list uploads that `crate::reuse` keeps on its own
/// shelves (`VICTORY_BUFFER_REUSE`, by width, waiting through
/// `host::retire_reuse`): one pool for a buffer, not two holding it at
/// once, and no zeroing of what a caller fills whole anyway. This pool keeps
/// every other upload, read-back and shared buffer.
pub(crate) fn bypassed<R>(make: impl FnOnce() -> R) -> R {
    let was = BYPASS.with(|b| b.replace(true));
    let made = make();
    BYPASS.with(|b| b.set(was));
    made
}

fn bypass() -> bool {
    BYPASS.with(std::cell::Cell::get)
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_RECYCLE").is_some_and(|v| v == "1");
        if on {
            tracing::info!(keep_mb = keep() >> 20, "buffers used again (VICTORY_RECYCLE)");
        }
        on
    })
}

/// Whether buffers of `kind` are used again: upload and read-back buffers,
/// unless `VICTORY_RECYCLE_KINDS` names others (comma-separated: upload,
/// read-back, shared).
///
/// Shared buffers are not by default: with `VICTORY_SCATTER_WIDE=8` the beach
/// montage's full models were drawn solid black when they were used again
/// (runs cand5, clash1, also with the wait for submissions above), and lit
/// with upload and read-back buffers alone (clash3). They hold the host
/// copies of title memory (windows, exact views, card sides), which something
/// still reads by address after they are let go; not found yet.
fn kind_on(kind: Kind) -> bool {
    static KINDS: OnceLock<u8> = OnceLock::new();
    let kinds = *KINDS.get_or_init(|| match std::env::var("VICTORY_RECYCLE_KINDS") {
        Ok(v) if !v.trim().is_empty() => {
            let named = v.split(',').map(str::trim).collect::<Vec<_>>();
            let bits = NAMES.iter().enumerate().filter(|(_, n)| named.contains(n)).fold(0, |b, (i, _)| b | 1 << i);
            tracing::info!(kinds = v.trim(), "buffers used again of these kinds only (VICTORY_RECYCLE_KINDS)");
            bits
        }
        _ => 1 << Kind::Upload as u8 | 1 << Kind::ReadBack as u8,
    });
    kinds & 1 << kind as u8 != 0
}

fn keep() -> u64 {
    static KEEP: OnceLock<u64> = OnceLock::new();
    *KEEP.get_or_init(|| {
        std::env::var("VICTORY_RECYCLE_KEEP_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

struct Entry {
    buffer: ID3D12Resource,
    data: usize,
    width: u64,
}

#[derive(Default)]
struct Pool {
    /// Buffers some caller may hold.
    lent: Vec<Entry>,
    /// Where the next look at `lent` starts.
    cursor: usize,
    /// Let-go buffers not to be handed out yet, in the order they were let
    /// go, each with the submission it waits for
    /// ([`crate::host::retire_mark`]): until that has run, and
    /// `VICTORY_BURY_LAG` more, a list may still name it by its address
    /// alone, as [`crate::host::retire`] has it for everything let go.
    settling: VecDeque<(u64, Entry)>,
    /// Let-go buffers by width, the longest waiting first.
    free: HashMap<u64, VecDeque<Entry>>,
    /// The widths of let-go buffers in the order they were let go (some
    /// since taken).
    order: VecDeque<u64>,
    /// Bytes of `settling` and `free`.
    free_bytes: u64,
}

/// The buffers lent out, by address: [`crate::host::references`] leaves
/// out the pool's reference to them, as the owner-alone tests of the copies
/// of windows and the like expect.
static LENT: RwLock<Option<HashSet<usize>>> = RwLock::new(None);

/// Whether the pool holds a reference to `raw` that a caller does not see.
pub(crate) fn held(raw: usize) -> bool {
    on() && LENT.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.contains(&raw))
}

fn mark(raw: usize, lent: bool) {
    let mut set = LENT.write().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(HashSet::new);
    if lent {
        set.insert(raw);
    } else {
        set.remove(&raw);
    }
}

static POOLS: [Mutex<Option<Pool>>; 3] = [const { Mutex::new(None) }; 3];

/// Per kind: made, used again, bytes used again, released past the cap.
static STATS: [[AtomicU64; 4]; 3] = [const { [const { AtomicU64::new(0) }; 4] }; 3];

/// The references to `buffer` (ours included).
fn references(buffer: &ID3D12Resource) -> u32 {
    let raw = buffer.as_raw();
    // SAFETY: a live COM object; one reference taken and given back.
    unsafe {
        let vtable = *(raw as *const *const windows::core::IUnknown_Vtbl);
        ((*vtable).AddRef)(raw);
        ((*vtable).Release)(raw)
    }
}

impl Pool {
    /// Moves lent buffers no one else holds to `settling` (or releases them
    /// past the cap), looking at up to [`LOOKED_AT`]; then those of
    /// `settling` whose submissions have all run to `free`.
    fn sweep(&mut self, kind: Kind) {
        let n = self.lent.len().min(LOOKED_AT);
        let mut looked = 0;
        let mut now = None;
        while looked < n && !self.lent.is_empty() {
            if self.cursor >= self.lent.len() {
                self.cursor = 0;
            }
            looked += 1;
            if references(&self.lent[self.cursor].buffer) == 1 {
                let e = self.lent.swap_remove(self.cursor);
                mark(e.buffer.as_raw() as usize, false);
                // The longest waiting go first, past the cap.
                while self.free_bytes + e.width > keep()
                    && let Some(w) = self.order.pop_front()
                {
                    if let Some(old) = self.free.get_mut(&w).and_then(VecDeque::pop_front) {
                        self.free_bytes -= old.width;
                        STATS[kind as usize][3].fetch_add(1, Ordering::Relaxed);
                    }
                }
                if self.free_bytes + e.width > keep() {
                    // Released as without the pool: the system keeps its
                    // memory until the card is done with it.
                    STATS[kind as usize][3].fetch_add(1, Ordering::Relaxed);
                } else {
                    self.free_bytes += e.width;
                    let mark = *now.get_or_insert_with(crate::host::retire_mark);
                    self.settling.push_back((mark, e));
                }
            } else {
                self.cursor += 1;
            }
        }
        while self.settling.front().is_some_and(|(mark, _)| crate::host::buried(*mark)) {
            let Some((_, e)) = self.settling.pop_front() else { break };
            self.order.push_back(e.width);
            self.free.entry(e.width).or_default().push_back(e);
        }
    }
}

/// A let-go buffer of `width` bytes, zeroed, and its mapping (null for a
/// read-back buffer).
pub(crate) fn take(kind: Kind, width: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !on() || !kind_on(kind) || bypass() {
        return None;
    }
    let found = {
        let mut pool = POOLS[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
        let pool = pool.get_or_insert_with(Pool::default);
        pool.sweep(kind);
        // The longest let go: the furthest from any late reader of its
        // address.
        let e = pool.free.get_mut(&width).and_then(VecDeque::pop_front)?;
        pool.free_bytes -= e.width;
        let out = (e.buffer.clone(), e.data);
        mark(e.buffer.as_raw() as usize, true);
        pool.lent.push(e);
        out
    };
    let (buffer, data) = found;
    let n = STATS[kind as usize][1].fetch_add(1, Ordering::Relaxed) + 1;
    STATS[kind as usize][2].fetch_add(width, Ordering::Relaxed);
    static LAST: AtomicU64 = AtomicU64::new(0);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1;
    let last = LAST.load(Ordering::Relaxed);
    if (n == 1 || now.saturating_sub(last) >= 30_000) && LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        said();
    }
    if data != 0 {
        // SAFETY: our persistent mapping of the whole buffer, held by no one else.
        unsafe { std::ptr::write_bytes(data as *mut u8, 0, width as usize) };
    } else {
        let mut at = std::ptr::null_mut();
        // SAFETY: a read-back buffer no one else holds; the CPU writes it
        // before the card does again.
        unsafe {
            if buffer.Map(0, None, Some(&mut at)).is_ok() && !at.is_null() {
                std::ptr::write_bytes(at.cast::<u8>(), 0, width as usize);
                buffer.Unmap(0, None);
            }
        }
    }
    Some((buffer, data as *mut u8))
}

/// A buffer just made is kept, to be used again when let go.
pub(crate) fn lend(kind: Kind, buffer: &ID3D12Resource, data: *mut u8, width: u64) {
    if !on() || !kind_on(kind) || bypass() {
        return;
    }
    STATS[kind as usize][0].fetch_add(1, Ordering::Relaxed);
    let mut pool = POOLS[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
    mark(buffer.as_raw() as usize, true);
    pool.get_or_insert_with(Pool::default).lent.push(Entry {
        buffer: buffer.clone(),
        data: data as usize,
        width,
    });
}

/// The counts so far, one line.
pub(crate) fn said() {
    let mut text = String::new();
    for (k, name) in NAMES.iter().enumerate() {
        let (lent, settling, free, free_bytes) = POOLS[k]
            .lock()
            .map(|p| {
                p.as_ref().map_or((0, 0, 0, 0), |p| {
                    (p.lent.len(), p.settling.len(), p.free.values().map(VecDeque::len).sum::<usize>(), p.free_bytes)
                })
            })
            .unwrap_or_default();
        let s = &STATS[k];
        text.push_str(&format!(
            "; {name}: {} made, {} used again ({} MB), {} released past the cap, {lent} lent, {settling} until their submissions ran, {free} waiting ({} MB with those)",
            s[0].load(Ordering::Relaxed),
            s[1].load(Ordering::Relaxed),
            s[2].load(Ordering::Relaxed) >> 20,
            s[3].load(Ordering::Relaxed),
            free_bytes >> 20
        ));
    }
    tracing::info!("buffers used again (VICTORY_RECYCLE){text}");
}
