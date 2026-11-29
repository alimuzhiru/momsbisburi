//! `VICTORY_BVH_REFIT_EVERY=<n>` (off): the ray-tracing structure builder's
//! work that is the same as in the frames before runs only every `n`th
//! frame.
//!
//! The title's own builder (`XboxBvhBuilder.dll`, `crate::pipeline`'s
//! `Builder`) brings its dynamic bottom-level structures up to date in every
//! frame ("refit": the same structure, the same inputs, new vertex
//! positions), 360 to 543 dispatches a frame in the city (run ct-bvh-a),
//! with 50 to 80 ms on the card against 6 to 20 without it. A refit keeps a
//! structure's shape, so one that is left out leaves last frame's structure:
//! whole, only a frame older (the usual model for ray tracing: static structures
//! built once, then only the top level and the dynamic ones updated each frame).
//!
//! A **run** is the builder's dispatches one after another in a list with
//! no other draw or dispatch between them (one or more of the title's build
//! calls; its stages feed each other, so a run is left out whole or not at
//! all, as `crate::pipeline` wants of the builder). Each dispatch gets a
//! **key**: its pipeline, its thread counts, its root constants, views and
//! tables, and the first bytes of title memory at each root view (16 KiB of
//! one in a list's upload memory: a top-level build's instances, which
//! change whenever anything moves; 256 bytes of one elsewhere). When the list is submitted, the run is left out if every key of
//! it was submitted in one of the two frames before and the run last ran
//! fewer than `n` frames ago; otherwise it runs. Left out means each of its
//! dispatches is predicated off (`SetPredication` on a word of the list's
//! scratch memory the submission writes: 1 runs, 0 does not), so nothing
//! is recorded again and the decision waits for the whole run.
//!
//! Never left out, so that the title never reads garbage:
//! - a structure built or unpacked the first time (its keys are new);
//! - a run with the builder's program of a structure's size (one thread,
//!   the structure's address and what to store as constants:
//!   `crate::memory`), whose result comes back to title memory;
//! - a run with an indirect dispatch of the builder (its counts are in
//!   memory, unseen here).
//!
//! shortcut: a key sees only the first bytes at a root view: a top-level
//! build whose instances change only past them is left out like a refit
//! (its structure is then up to `n - 1` frames old, still whole).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;

/// Whether runs may be left out, and every how many frames each runs.
pub(crate) fn every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_BVH_REFIT_EVERY").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1);
        if n > 1 {
            tracing::info!(every = n, "ray tracing: the structure builder's runs that repeat run every so many frames (VICTORY_BVH_REFIT_EVERY)");
        }
        n.max(1)
    })
}

/// A run of the builder's dispatches in one list.
#[derive(Default)]
pub(crate) struct Run {
    /// The list's address, and the bind ([`Throttle::binds`]) of its last
    /// dispatch.
    list: usize,
    last: u64,
    /// Per dispatch its key and where its word is.
    keys: Vec<u64>,
    words: Vec<usize>,
    /// It runs whatever its keys are.
    must: bool,
    /// A bind of the builder came without its dispatch (an indirect one).
    open: bool,
}

/// What a list's recording state keeps (`crate::draw::State`).
#[derive(Default)]
pub(crate) struct Throttle {
    binds: u64,
    run: Option<Arc<Mutex<Run>>>,
}

/// Per key: the frame it was last submitted in, and the one it last ran in.
#[derive(Default)]
struct Seen {
    keys: HashMap<u64, (u64, u64)>,
    /// Since the last line: runs, of them left out, and their dispatches.
    runs: u64,
    out: u64,
    dispatches: u64,
    said: Option<std::time::Instant>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

impl Throttle {
    /// At every bind of a draw or dispatch; `builder`: of a builder's
    /// pipeline.
    pub(crate) fn bind(&mut self, list: &HostList, builder: bool) {
        self.binds += 1;
        if !builder || every() < 2 {
            return;
        }
        let at = std::ptr::from_ref(list) as usize;
        let mut cut = false;
        if let Some(run) = &self.run {
            let mut r = run.lock().unwrap_or_else(|e| e.into_inner());
            if r.list == at && r.last + 1 == self.binds {
                r.last = self.binds;
                // The bind before had no dispatch of ours.
                r.must |= r.open;
                r.open = true;
                return;
            }
            // (A list cut in two between the run's dispatches: neither
            // half alone.)
            if r.list != at && r.last + 1 == self.binds {
                r.must = true;
                cut = true;
            }
        }
        let run = Arc::new(Mutex::new(Run { list: at, last: self.binds, open: true, must: cut, ..Default::default() }));
        let decided = run.clone();
        list.defer_host(move || decide(&decided));
        self.run = Some(run);
    }

    /// Just before a direct dispatch of the builder that the bind before
    /// was for: its key, and whether it must run. With throttling on, the
    /// list is predicated on the dispatch's word (call [`Throttle::after`]
    /// behind the dispatch).
    pub(crate) fn dispatch(&mut self, list: &HostList, key: u64, must: bool) -> bool {
        let Some(run) = &self.run else { return false };
        let mut r = run.lock().unwrap_or_else(|e| e.into_inner());
        if r.last != self.binds || !r.open {
            return false;
        }
        r.open = false;
        r.must |= must;
        let Some((buffer, offset, data)) = list.scratch_held(8) else {
            r.must = true;
            return false;
        };
        // Runs unless the submission says otherwise.
        // SAFETY: 8 bytes of the list's scratch memory, until it is reset.
        unsafe { data.cast::<u64>().write_volatile(1) };
        r.keys.push(key);
        r.words.push(data as usize);
        // `scratch_held` gives the word's GPU address; predication takes its
        // offset in the buffer (the address there made the list fail to close
        // with E_INVALIDARG and removed the device: run ng-rtcost-a, 55 s).
        // SAFETY: a live buffer.
        let offset = offset - unsafe { buffer.GetGPUVirtualAddress() };
        // SAFETY: an open list; an upload buffer the list holds, which
        // predication reads (its state includes it).
        unsafe { list.list.SetPredication(&buffer, offset, D3D12_PREDICATION_OP_EQUAL_ZERO) };
        true
    }

    /// Behind a dispatch [`Throttle::dispatch`] predicated.
    pub(crate) fn after(list: &HostList) {
        // SAFETY: an open list.
        unsafe { list.list.SetPredication(None::<&ID3D12Resource>, 0, D3D12_PREDICATION_OP_EQUAL_ZERO) };
    }
}

/// The bytes of a root view read into a dispatch's key: of one in a list's
/// upload memory (written for this dispatch: a top-level build's instances,
/// spilled arguments), of one elsewhere (a title buffer used again with
/// other contents).
const UPLOAD_BYTES: usize = 16 << 10;
const VIEW_BYTES: usize = 256;

/// The key of a dispatch: its pipeline, counts, heaps and root arguments
/// (`roots`: per root parameter its kind, then its value or its
/// constants), with the first bytes of title memory at each root view.
pub(crate) fn key(pipeline: usize, threads: [u32; 3], heaps: [usize; 2], roots: &[u64], views: &[u64]) -> u64 {
    let mut h = blake3::Hasher::new();
    let mut put = |v: u64| {
        h.update(&v.to_le_bytes());
    };
    put(pipeline as u64);
    threads.iter().for_each(|&t| put(u64::from(t)));
    heaps.iter().for_each(|&x| put(x as u64));
    roots.iter().for_each(|&r| put(r));
    let mut bytes = vec![0u8; UPLOAD_BYTES];
    for &view in views {
        let n = match crate::upload::block(view as usize) {
            Some((start, len)) => (start + len - view as usize).min(UPLOAD_BYTES),
            None => VIEW_BYTES,
        };
        // (Pages that are not there read as zeros.)
        crate::host::copy_mapped(bytes.as_mut_ptr(), view as *const u8, n, false);
        h.update(&bytes[..n]);
    }
    let hash = h.finalize();
    u64::from_le_bytes(hash.as_bytes()[..8].try_into().unwrap_or_default())
}

/// At the submission of the list the run is in: whether it runs.
fn decide(run: &Mutex<Run>) {
    let r = run.lock().unwrap_or_else(|e| e.into_inner());
    if r.words.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let every = every();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    let out = !r.must
        && !r.open
        && r.keys.iter().all(|k| {
            seen.keys.get(k).is_some_and(|&(submitted, ran)| submitted < frame && submitted + 2 >= frame && ran + every > frame)
        });
    for &k in &r.keys {
        let e = seen.keys.entry(k).or_insert((0, 0));
        e.0 = frame;
        if !out {
            e.1 = frame;
        }
    }
    for &w in &r.words {
        // SAFETY: the run's words in the list's scratch memory, which lives
        // until the list is reset; the card reads them after this.
        unsafe { (w as *mut u64).write_volatile(u64::from(!out)) };
    }
    seen.runs += 1;
    if out {
        seen.out += 1;
        seen.dispatches += r.words.len() as u64;
    }
    if seen.keys.len() > 1 << 16 {
        seen.keys.retain(|_, e| e.0 + 64 > frame);
    }
    let now = std::time::Instant::now();
    if seen.said.is_none_or(|s| now.duration_since(s).as_secs() >= 10) {
        tracing::info!(
            runs = seen.runs,
            left_out = seen.out,
            dispatches_left_out = seen.dispatches,
            keys = seen.keys.len(),
            "ray tracing: the structure builder's runs since the last line, and those left out as repeats (VICTORY_BVH_REFIT_EVERY)"
        );
        (seen.runs, seen.out, seen.dispatches, seen.said) = (0, 0, 0, Some(now));
    }
}
