//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`victory_shader::emit::SLOT_MEMORY`: the
//! console's ray-tracing structure builder and the programs that walk its
//! structures; the structures themselves lie in plain title memory, in no
//! buffer object).
//!
//! A 64 KiB page in a title buffer that holds all of it is in that buffer's
//! copy ([`crate::shadow`]), which every other access uses. A page outside
//! buffers has a page of its own in an **arena**: memory of ours with a copy
//! on the card ([`crate::shadow::by_address`]). The streamed structures lie
//! anywhere between other data (6.6 GB of title memory in 4 MiB windows, run
//! light-1; 8 GB in windows of 256 KiB, light-2), so a page is what is kept.
//!
//! This module keeps what a shader needs to find the pages:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one for all lists, entries only ever go from empty to filled.
//!   The CPU writes it in memory of its own and shaders read a copy of that
//!   on the card, brought up to date as title memory is (over the bus, every
//!   step of every ray waited for it);
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the pages are there from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. For the structure builder that is the same as a dropped
//! stage, so before one of its dispatches the host makes ready what it can
//! see the dispatch name:
//!
//! - 256 KiB from each root view outside buffers, and where title memory has a
//!   packed ("dehydrated") structure there, all of it: the title ships its
//!   structures packed, and the builder's rehydration stages unpack each in
//!   place once it is streamed in;
//! - 4 MiB from each unordered access view outside buffers (structures built);
//! - the page of each pair of root constants that is a title address and of
//!   each root constant that is one in 256-byte units;
//! - the first page of every structure a list's upload memory names
//!   (a top-level build's instances).
//!
//! **What comes back to title memory**: what the builder stores in title
//! buffers of at most [`BACK`] bytes it names (the sizes the title reads to
//! make a structure smaller). Structures and scratch memory stay on the card
//! (the first whole run of the builder wrote garbage over the title's
//! objects). So an arena's page is the only place a structure is whole, and
//! title memory must not go over it: of a page the title wrote only the
//! dwords that changed since they were last taken go up. A packed structure
//! goes up whole when the builder comes to it, whatever is known of it: the
//! same bytes streamed in again do not differ from those last taken, and the
//! card holds them unpacked (run light-3: a quarter of the structures
//! unpacked a second time, into garbage all over their neighbours).
//!
//! **Stores are bounded**: a structure the builder misreads makes it store
//! anywhere. Pages of title buffers take its stores only once one of its
//! dispatches was given that buffer as an unordered access view (its scratch
//! memory, its results); what else a store reaches is an arena's.
//!
//! A packed structure is gone when title memory has no header of it any more
//! (looked at over [`SWEEP`] frames); the pages it alone has are given back.
//!
//! shortcut: a page held for anything else is kept for the rest of the run.
//! shortcut: pages a list does not name are looked at again in turn, over
//! [`SWEEP`] frames.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use victory_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY};
use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer).
const COPIES: u32 = (1 << 12) - 1;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// An arena's bytes.
const ARENA: u64 = 64 << 20;
/// What is compared at a time.
const PIECE: usize = 4096;
/// Pages held, at most (3 GiB).
const MOST: usize = 3 << 14;
/// Pages of title memory with small title buffers in them, at most.
const WINDOWS: usize = 512;
/// The biggest packed structure taken for one.
const PACKED: u64 = 64 << 20;
/// For so many frames what a page holds may still be on its way.
const YOUNG: u64 = 4;
/// Free pages there are, at least, when a list is recorded.
const SPARE: usize = 1024;
/// A packed structure not named for so many frames is another one.
const AGAIN: u64 = 8;
/// From a root view; from one that is written (a structure being built).
const VIEW: u64 = 256 << 10;
const BUILT: u64 = 4 << 20;
/// The biggest title buffer whose builder results come back.
const BACK: u64 = 256 << 10;
/// Pages taken from the faults, of one frame and in all, at most: a ray in a
/// structure that is not right goes anywhere, and 2,048 a frame took all the
/// pages there are in the first seconds (run light-4).
const FAULTS: usize = 128;
const FAULTS_ALL: usize = 2048;

/// `VICTORY_BVH_FAULTS=<a frame>[,<in all>[,<ahead>]]` (off: 128 and 2,048,
/// none ahead): how many pages are taken from the faults ([`FAULTS`],
/// [`FAULTS_ALL`]; "in all" left out is [`MOST`]), and how many pages after
/// each that are the title's come with it. With the builder on, run
/// ct-bvh-a had taken its 2,048 twenty seconds in; from then on the 100 to
/// 500 pages a frame that shaders found without a copy (streamed
/// structures, built ones bigger than [`BUILT`]) stayed so for the rest of
/// the run, and the structures with them. The pages held stay under
/// [`MOST`] whatever this says.
fn faults_taken() -> (usize, usize, u64) {
    static AT: std::sync::OnceLock<(usize, usize, u64)> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        let v = std::env::var("VICTORY_BVH_FAULTS").unwrap_or_default();
        let mut parts = v.split(',').map(|p| p.trim().parse::<u64>().ok());
        let frame = parts.next().flatten().map_or(FAULTS, |n| n as usize);
        let all = parts.next().flatten().map_or(if v.is_empty() { FAULTS_ALL } else { MOST }, |n| n as usize);
        let ahead = parts.next().flatten().unwrap_or(0).min(64);
        if !v.is_empty() {
            tracing::info!(frame, all, ahead, "title memory by address: pages taken from the faults (VICTORY_BVH_FAULTS)");
        }
        (frame, all, ahead)
    })
}

/// `VICTORY_BVH_CARD_OWNED=1` (off): an arena's pages belong to the card.
/// What the host takes from title memory goes straight into the CPU side
/// of the arena's copy and is sent up as it is taken (the dwords that
/// changed), and no submission asks the write watch about the arenas or
/// compares them: there is no memory of ours behind them any more, only
/// address space. Before, every list that came to by-address memory had all
/// arenas refreshed (22 of 64 MiB in run ct-bvh-a: 1.4 GB asked about at
/// every submission; asking the write watch went from 4.5 to 21-25 ms a
/// frame, the lists' refreshes from 10 to 15-21), and each arena page was
/// kept three times (ours, the CPU side, the card's: 30.4 GB at the peak
/// against 25.7 without the builder). Nothing the title reads comes from an
/// arena (what comes back is of title buffers, [`BACK`]), so nothing
/// changes for it.
fn card_owned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BVH_CARD_OWNED").is_some_and(|v| v == "1");
        if on {
            tracing::info!("title memory by address: the arenas' pages belong to the card (VICTORY_BVH_CARD_OWNED)");
        }
        on
    })
}

/// `VICTORY_BVH_SPARSE_TWIN=1` (off; needs [`card_owned`]): an arena's CPU
/// side holds only the 4 KiB pieces where title memory had other bytes than
/// zeros. Before, each arena had a 64 MiB buffer in the PC's memory the card
/// can read beside its 64 MiB on the card, for the rest of the run: run
/// ng-rt-soak-a (Series S house, 15 min) held 28 arenas, 1.8 GB on the card
/// and 1.8 GB more of the PC's memory, counted as private and as memory
/// shared with the card. The CPU side is only the reference of what was last
/// taken (so that only the dwords the title changed go up) and the source of
/// the sends, which go through a submission's own memory anyway
/// (`host::send`). So it is address space of ours, a piece committed the
/// first time title memory has a byte other than zero there; a piece never
/// committed stands for zeros on both sides (the card side is a fresh buffer,
/// all zeros, and nothing reaches an arena's place before it is held). A
/// place given back and held again is zeroed and sent up whole, as a fresh
/// arena was. Not done (as before) when the card side could not be made on
/// the card, or the sends do not all go through a submission's own memory.
fn sparse_twin() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_BVH_SPARSE_TWIN").is_some_and(|v| v == "1");
        let on = asked && card_owned() && crate::host::sends_from_own_memory();
        if on {
            tracing::info!("title memory by address: arenas keep on the CPU's side only the pieces title memory filled (VICTORY_BVH_SPARSE_TWIN)");
        } else if asked {
            tracing::warn!("VICTORY_BVH_SPARSE_TWIN needs VICTORY_BVH_CARD_OWNED=1, VICTORY_SEND_OWN on and VICTORY_UPCOPY_CHECK off; off");
        }
        on
    })
}

/// Pieces of an arena (bits of [`Twin`]).
const PIECES: usize = (ARENA as usize) / PIECE;

/// Of an arena of [`sparse_twin`]: which pieces of its CPU side are
/// committed.
struct Twin(Box<[u64; PIECES / 64]>);

impl Twin {
    fn new() -> Twin {
        Twin(Box::new([0; PIECES / 64]))
    }
    fn there(&self, piece: usize) -> bool {
        self.0[piece / 64] & (1 << (piece % 64)) != 0
    }
    fn set(&mut self, piece: usize) -> bool {
        let was = self.there(piece);
        self.0[piece / 64] |= 1 << (piece % 64);
        !was
    }
}

/// Whether all of `bytes` are zero.
fn zeros(bytes: &[u8]) -> bool {
    // SAFETY: any eight bytes are a u64.
    let (head, words, tail) = unsafe { bytes.align_to::<u64>() };
    head.iter().all(|&b| b == 0) && words.iter().all(|&w| w == 0) && tail.iter().all(|&b| b == 0)
}

/// Address space for an arena of [`card_owned`]: reserved, never committed,
/// so that nothing reads or writes it (it only names the arena's pages).
fn address_space(len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
    // SAFETY: a fresh reservation.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    (at != 0).then_some(at)
}
/// `VICTORY_BVH_PAGES_MB=<n>` (unset: [`MOST`], 3 GiB): the most pages held
/// in arenas, in MB. Each page held is 64 KiB on the card and 64 KiB of the
/// CPU's side in the PC's memory, kept for the rest of the run. Run
/// ng-rtnorefit-a (with `VICTORY_BVH_FAULTS=512,32768,3`) held all 3 GiB
/// three minutes in: 48 arenas, 3 GB on the card (beside the textures'
/// 5-6 GB) and 3 GB more in the PC's memory, with the card at its budget and
/// 11 GB of the PC's memory shared with it. Fewer pages: room for the rest,
/// but pages asked for past the line read zeros (rays miss what lies there)
/// for the rest of the run.
fn most_pages() -> usize {
    static MB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        let mb = std::env::var("VICTORY_BVH_PAGES_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb >= 64);
        if let Some(mb) = mb {
            tracing::info!(mb, "title memory by address: the most pages held (VICTORY_BVH_PAGES_MB)");
        }
        mb.map_or(MOST, |mb| ((mb << 20) / PAGE) as usize).min(MOST)
    })
}

/// Fault areas of the builder's dispatches, one per pipeline.
const AREAS: usize = 64;

/// Whether a dispatch's arguments are noted again for its fault area.
fn frame_is_said(frame: u64) -> bool {
    frame.is_multiple_of(64)
}

/// Frames over which every page is looked at once.
const SWEEP: usize = 128;

/// `VICTORY_BVH_ZERO_REFUSED=<frames>` (off; `1` is 240 frames): a page a
/// shader touched that is not the title's memory (refused by
/// [`Memory::possible`], or below the title's addresses) is given a page of
/// zeros of its own, read only, so that shaders stop noting it as missing.
/// A note is a store into the PC's memory by every lane that touches such a
/// page; in the house (run ng-rt-soak-a) 2,200 to 3,000 pages a frame were
/// noted and turned down, frame after frame, with 300 ms a frame on the card.
/// What a shader reads there is the same as before (zeros, stores dropped).
/// Every so many frames those pages are emptied again and looked at anew
/// (memory the title allocates later); a page asked for in the meantime
/// ([`Memory::map`]) is looked at at once.
fn zero_refused() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_BVH_ZERO_REFUSED").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        let n = if n == 1 { 240 } else { n };
        if n > 0 {
            tracing::info!(frames = n, "title memory by address: pages that are not the title's read a page of zeros, not noted (VICTORY_BVH_ZERO_REFUSED)");
        }
        n
    })
}

/// What a draw or dispatch does with title memory by address.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Use {
    Reads,
    /// Stores by address, as the structure builder; `back`: its results in
    /// small title buffers come back.
    Builds { back: bool },
}

/// A page of title memory in an arena.
struct Held {
    /// Where in the arena's memory, and the arena's place in `copies`.
    at: usize,
    copy: usize,
    /// The write-watch asking after which it was last taken (0: never).
    taken: u64,
    /// The frame it was last looked at in, and the one it came in.
    looked: u64,
    born: u64,
    /// Packed structures that have bytes in it, and whether it is held for
    /// them alone.
    owners: u32,
    theirs: bool,
}

/// A packed structure the builder came to.
struct Packed {
    /// The frame it last did.
    frame: u64,
    len: u64,
    /// Its first two dwords in title memory.
    header: u64,
}

struct Memory {
    /// The CPU's entries (number, offset), and the copy shaders read.
    directory: (*mut u32, Arc<Shadow>),
    faults: (ID3D12Resource, *mut u32, u64),
    /// The faults of the structure builder's own dispatches, apart (to tell
    /// what the builder read without a copy from what the walkers did).
    faults_built: (ID3D12Resource, *mut u32, u64),
    /// The builder's fault areas by pipeline (diagnostics names them; area 0:
    /// unnamed or past [`AREAS`]), with the last dispatch's root addresses
    /// and constants, and per area since the last line pages touched and
    /// pages left without a copy.
    areas: HashMap<String, usize>,
    area_last: Vec<String>,
    area_pages: Vec<(u64, u64)>,
    /// Copy `n` is `copies[n - 1]`.
    copies: Vec<Arc<Shadow>>,
    /// Places of title buffers' copies among `copies`.
    numbers: HashMap<usize, usize>,
    /// Arenas: place in `copies`, address.
    arenas: Vec<(usize, usize)>,
    /// By title page.
    pages: HashMap<u64, Held>,
    /// Their numbers in the order they came, and where the sweep is.
    order: Vec<u64>,
    sweep: usize,
    /// Windows of title memory itself ([`Memory::map`]).
    windows: usize,
    /// Packed structures the builder came to: the frame it last did.
    packed: HashMap<u64, Packed>,
    /// Their addresses in the order they came, and where the sweep is.
    packed_order: Vec<u64>,
    packed_sweep: usize,
    /// Places of pages that are free: the copy, the address in the arena.
    free: Vec<(usize, usize)>,
    /// Arenas of [`sparse_twin`], by their place in `copies`: the pieces of
    /// their CPU side that are committed; and places given back, whose
    /// sides hold another page's bytes.
    twins: HashMap<usize, Twin>,
    stale: std::collections::HashSet<usize>,
    /// Bytes of those CPU sides committed.
    twin_bytes: u64,
    /// Copies of title buffers the builder may store in.
    open: std::collections::HashSet<usize>,
    /// Pages taken from faults.
    faulted: usize,
    /// Per host view heap (by address): the first slot of its run, and how
    /// many copies have their view there.
    heaps: HashMap<usize, (u32, u32)>,
    /// The frame the faults were last read in.
    frame: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
    /// [`zero_refused`]: the copy that is a page of zeros, the pages given
    /// it, and the frame they were last emptied in.
    zero: Option<usize>,
    zeroed: Vec<u64>,
    zeroed_from: u64,
    /// A zeroed directory and a fault buffer nobody reads, for the programs
    /// that walk ray-tracing structures while the builder is off ([`empty`]).
    unbuilt: Option<(ID3D12Resource, u64, ID3D12Resource, u64)>,
    stats: Stats,
    #[cfg(feature = "diagnostics")]
    dump: dump::Dump,
    #[cfg(feature = "diagnostics")]
    trace: trace::Trace,
}

/// Since the last report.
#[derive(Default)]
struct Stats {
    from: Option<(std::time::Instant, u64)>,
    uses: [u64; 2],
    faults: u64,
    unknown: u64,
    /// Of `faults`, pages the builder's dispatches touched, and of those the
    /// ones still without a copy after the faults were taken.
    faults_built: u64,
    built_left: u64,
    /// Pages given the page of zeros ([`zero_refused`]).
    zeroed: u64,
    back: u64,
    /// Pages looked at, bytes that changed, packed structures sent.
    looked: u64,
    changed: u64,
    packed: u64,
    packed_bytes: u64,
    gone: u64,
    /// Pages that came for an address in constants, a written view, another
    /// view, a structure named in upload memory.
    came: [u64; 4],
    micros: u64,
}

// SAFETY: the mappings are of memory the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        // Zeroed, and watched for writes as the title's memory is.
        let entries = crate::upload::reserve(bytes as usize)?;
        let directory = crate::shadow::by_address(entries as u64, bytes)?;
        crate::host::name(&directory.buffer, || "title memory by address: directory".into());
        let (faults, data) = host.shared_buffer(u64::from(MEMORY_FAULTS) * 4)?;
        crate::host::name(&faults, || "title memory by address: faults".into());
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, MEMORY_FAULTS as usize * 4) };
        // SAFETY: a live buffer.
        let gpu = unsafe { faults.GetGPUVirtualAddress() };
        let (built, built_data) = host.shared_buffer(u64::from(MEMORY_FAULTS) * 4 * AREAS as u64)?;
        crate::host::name(&built, || "title memory by address: faults of the builder".into());
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(built_data, 0, MEMORY_FAULTS as usize * 4 * AREAS) };
        // SAFETY: a live buffer.
        let built_gpu = unsafe { built.GetGPUVirtualAddress() };
        tracing::info!("title memory by address: a shader reads or writes through raw addresses");
        Some(Memory {
            directory: (entries as *mut u32, directory),
            faults: (faults, data.cast::<u32>(), gpu),
            faults_built: (built, built_data.cast::<u32>(), built_gpu),
            areas: HashMap::new(),
            area_last: vec![String::new(); AREAS],
            area_pages: vec![(0, 0); AREAS],
            copies: Vec::new(),
            numbers: HashMap::new(),
            arenas: Vec::new(),
            pages: HashMap::new(),
            order: Vec::new(),
            sweep: 0,
            windows: 0,
            packed: HashMap::new(),
            packed_order: Vec::new(),
            packed_sweep: 0,
            free: Vec::new(),
            twins: HashMap::new(),
            stale: Default::default(),
            twin_bytes: 0,
            open: Default::default(),
            faulted: 0,
            heaps: HashMap::new(),
            frame: u64::MAX,
            refused: Default::default(),
            zero: None,
            zeroed: Vec::new(),
            zeroed_from: 0,
            unbuilt: None,
            stats: Stats::default(),
            #[cfg(feature = "diagnostics")]
            dump: Default::default(),
            #[cfg(feature = "diagnostics")]
            trace: Default::default(),
        })
    }

    /// The directory's entry of `page`.
    fn entry(&self, page: u64) -> *mut u32 {
        debug_assert!(page < u64::from(MEMORY_PAGES));
        // SAFETY: inside the directory.
        unsafe { self.directory.0.add(page as usize * 2) }
    }

    /// The place in `copies` of the copy that holds `page`, if one does.
    fn copy_of(&self, page: u64) -> Option<usize> {
        if page >= u64::from(MEMORY_PAGES) {
            return None;
        }
        // SAFETY: an entry of the directory.
        ((unsafe { self.entry(page).read() } & !MEMORY_READ_ONLY) as usize).checked_sub(1)
    }

    /// Whether `page` can be given a place: in the directory, not turned down
    /// this frame, and the title's GPU memory. (A shader's pointer, or a
    /// constant taken for an address, may be anything.)
    fn possible(&mut self, page: u64) -> bool {
        // Not the last entry: addresses past the directory read it, and it
        // stays empty.
        if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
            return false;
        }
        let at = (page * PAGE) as usize;
        let ours = crate::texture::committed(at as *const u8, PAGE as usize)
            && crate::watch::writes(at, at + PAGE as usize, true).is_some();
        if !ours {
            self.refused.insert(page);
            self.stats.unknown += 1;
        }
        ours
    }

    /// Whether `page` reads the page of zeros ([`zero_refused`]).
    fn is_zeroed(&self, page: u64) -> bool {
        self.zero.is_some_and(|z| {
            page < u64::from(MEMORY_PAGES) - 1
                // SAFETY: an entry of the directory.
                && (unsafe { self.entry(page).read() } & !MEMORY_READ_ONLY) as usize == z + 1
        })
    }

    /// `page`, which is not the title's memory, reads the page of zeros
    /// from now on ([`zero_refused`]).
    fn give_zeros(&mut self, page: u64) {
        if page >= u64::from(MEMORY_PAGES) - 1 || self.copy_of(page).is_some() {
            return;
        }
        if self.zero.is_none() {
            let Some(at) = crate::upload::reserve(PAGE as usize) else { return };
            let Some(shadow) = crate::shadow::by_address(at as u64, PAGE) else { return };
            crate::host::name(&shadow.buffer, || "title memory by address: a page of zeros".into());
            self.zero = self.number(shadow);
        }
        let Some(z) = self.zero else { return };
        close(self.entry(page), z, 0);
        crate::watch::wrote(self.entry(page) as usize, 8);
        self.zeroed.push(page);
        self.stats.zeroed += 1;
    }

    /// Every [`zero_refused`] frames the pages given zeros are emptied again.
    fn empty_zeroed(&mut self) {
        let every = zero_refused();
        if every == 0 || self.frame < self.zeroed_from + every {
            return;
        }
        self.zeroed_from = self.frame;
        for page in std::mem::take(&mut self.zeroed) {
            if self.is_zeroed(page) {
                // SAFETY: an entry of the directory, under the mutex.
                unsafe { self.entry(page).write_volatile(0) };
                crate::watch::wrote(self.entry(page) as usize, 8);
            }
        }
    }

    /// Gives a copy a number, if one is left.
    fn number(&mut self, shadow: Arc<Shadow>) -> Option<usize> {
        let key = Arc::as_ptr(&shadow) as usize;
        if let Some(&n) = self.numbers.get(&key) {
            return Some(n);
        }
        if self.copies.len() >= COPIES as usize {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(COPIES, "title memory by address: no number left for another copy; its pages read zeros"));
            return None;
        }
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return None;
        }
        self.copies.push(shadow);
        let n = self.copies.len() - 1;
        self.numbers.insert(key, n);
        Some(n)
    }

    /// Gives `page` a place, if it has none and the memory is the title's;
    /// whether it has one then.
    fn map(&mut self, page: u64) -> bool {
        if self.is_zeroed(page) {
            // Still not the title's: it keeps its zeros.
            if !self.possible(page) {
                return false;
            }
            // SAFETY: an entry of the directory, under the mutex.
            unsafe { self.entry(page).write_volatile(0) };
            crate::watch::wrote(self.entry(page) as usize, 8);
        }
        if self.copy_of(page).is_some() {
            return true;
        }
        if !self.possible(page) {
            return false;
        }
        let start = page * PAGE;
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            let Some(shadow) = crate::shadow::find(start, PAGE) else {
                return false;
            };
            let fresh = !self.numbers.contains_key(&(Arc::as_ptr(&shadow) as usize));
            let Some(n) = self.number(shadow.clone()) else {
                return false;
            };
            // Every page the copy holds whole, not only the one asked for.
            // shortcut: a page of a title buffer inside this one that has a
            // copy of its own is given this copy too.
            if fresh {
                let (first, len) = shadow.span();
                let mut at = first.next_multiple_of(PAGE);
                while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    let entry = self.entry(at / PAGE);
                    // SAFETY: an entry of the directory.
                    if unsafe { entry.read() } == 0 {
                        close(entry, n, at - first);
                    }
                    at += PAGE;
                }
            }
            // SAFETY: as above.
            if unsafe { self.entry(page).read() } == 0 {
                close(self.entry(page), n, start - shadow.span().0);
            }
            return true;
        }
        // Small title buffers in it: what the builder stores in them comes
        // back, so title memory itself.
        if self.windows < WINDOWS && crate::shadow::small_buffer_in(start, PAGE, BACK) {
            if let Some(shadow) = crate::shadow::by_address(start, PAGE)
                && let Some(n) = self.number(shadow)
            {
                self.windows += 1;
                fill(self.entry(page), n, 0);
                return true;
            }
            return false;
        }
        if self.pages.len() >= most_pages() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(most = most_pages(), "title memory by address: no more pages are taken; others read zeros"));
            return false;
        }
        if let Some((copy, at)) = self.free.pop() {
            self.hold(page, at, copy);
            return true;
        }
        if !self.another() {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        true
    }

    /// Another arena's pages.
    fn another(&mut self) -> bool {
        let owned = card_owned();
        let at = if owned { address_space(ARENA as usize) } else { crate::upload::reserve(ARENA as usize) };
        let Some(at) = at else {
            return false;
        };
        let made = if owned && sparse_twin() {
            crate::shadow::by_address_twinless(at as u64, ARENA)
        } else {
            crate::shadow::by_address(at as u64, ARENA).map(|shadow| (shadow, false))
        };
        let Some((shadow, twinless)) = made else {
            return false;
        };
        if twinless {
            // Zeros on both sides already: nothing committed, the card's a
            // fresh buffer.
            let Some(n) = self.number(shadow) else {
                return false;
            };
            self.twins.insert(n, Twin::new());
            self.arenas.push((n, at));
            self.free.extend((0..(ARENA / PAGE) as usize).rev().map(|i| (n, at + i * PAGE as usize)));
            return true;
        }
        if owned {
            // Its CPU side may be a buffer used before, and so may the
            // card's: zeros on both, as a fresh arena of ours reads.
            // SAFETY: the mapping of the CPU side, all of it; no list has it.
            unsafe { std::ptr::write_bytes(shadow.card_data().cast_mut(), 0, ARENA as usize) };
            shadow.resend(0, ARENA as usize);
        }
        let Some(n) = self.number(shadow) else {
            return false;
        };
        self.arenas.push((n, at));
        // The lowest first.
        self.free.extend((0..(ARENA / PAGE) as usize).rev().map(|i| (n, at + i * PAGE as usize)));
        true
    }

    /// `page` is held at `at` in the arena that is `copy`.
    fn hold(&mut self, page: u64, at: usize, copy: usize) {
        if self.twins.contains_key(&copy) && self.stale.remove(&at) {
            // Another page's bytes on both sides: zeros, sent up whole, as
            // a fresh arena's.
            let offset = at - self.copies[copy].span().0 as usize;
            if (offset / PIECE..(offset + PAGE as usize) / PIECE).all(|piece| self.commit(copy, piece)) {
                let side = self.side(copy, at);
                // SAFETY: a page of the arena's CPU side, committed just
                // now, under the mutex.
                unsafe { std::ptr::write_bytes(side as *mut u8, 0, PAGE as usize) };
                self.copies[copy].resend(offset, offset + PAGE as usize);
            }
        }
        self.pages.insert(page, Held { at, copy, taken: 0, looked: u64::MAX, born: self.frame, owners: 0, theirs: false });
        self.order.push(page);
        fill(self.entry(page), copy, at as u64 - self.copies[copy].span().0);
    }

    /// Of an arena of [`sparse_twin`] (`copy`): its CPU side's `piece` is
    /// committed (reads zeros the first time). Whether it is (always, unless
    /// the system has no memory left: then it is not touched and stands for
    /// zeros).
    fn commit(&mut self, copy: usize, piece: usize) -> bool {
        let Some(twin) = self.twins.get_mut(&copy) else {
            return true;
        };
        if twin.there(piece) {
            return true;
        }
        let data = self.copies[copy].card_data() as usize;
        if !crate::shadow::commit_twin(data + piece * PIECE, PIECE) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("title memory by address: a piece of an arena's CPU side could not be committed; it stays zeros"));
            return false;
        }
        twin.set(piece);
        self.twin_bytes += PIECE as u64;
        true
    }

    /// Whether `piece` of the arena that is `copy` is to be read and written
    /// for title bytes `title` (all of an arena's are, without
    /// [`sparse_twin`]): committed, or committed now because they are not all
    /// zeros or `whole` (they go up whatever the card has).
    fn piece_for(&mut self, copy: usize, piece: usize, title: &[u8], whole: bool) -> bool {
        match self.twins.get(&copy) {
            None => true,
            Some(twin) if twin.there(piece) => true,
            Some(_) if !whole && zeros(title) => false,
            Some(_) => self.commit(copy, piece),
        }
    }

    /// The runs `[from, to)` of offsets in the arena that is `copy` go up,
    /// but for pieces never committed (zeros on both sides).
    fn resend_held(&self, copy: usize, from: usize, to: usize) {
        let shadow = &self.copies[copy];
        let Some(twin) = self.twins.get(&copy) else {
            shadow.resend(from, to);
            return;
        };
        let mut at = from;
        while at < to {
            let piece = at / PIECE;
            let end = ((piece + 1) * PIECE).min(to);
            if twin.there(piece) {
                shadow.resend(at, end);
            }
            at = end;
        }
    }

    /// Where the CPU keeps the bytes of an arena's page at `at` (in the arena
    /// that is `copy`): in the arena's memory, or with [`card_owned`] in the
    /// CPU side of its copy, which goes to the card as it is written.
    fn side(&self, copy: usize, at: usize) -> usize {
        if card_owned() {
            let shadow = &self.copies[copy];
            shadow.card_data() as usize + (at - shadow.span().0 as usize)
        } else {
            at
        }
    }

    /// The packed structure at `address` is gone: the pages it alone had are
    /// given back.
    fn gone(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else { return };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            let Some(held) = self.pages.get_mut(&page) else { continue };
            held.owners = held.owners.saturating_sub(1);
            if held.owners == 0 && held.theirs {
                if self.twins.contains_key(&held.copy) {
                    self.stale.insert(held.at);
                }
                self.free.push((held.copy, held.at));
                self.pages.remove(&page);
                // SAFETY: an entry of the directory, under the mutex.
                unsafe { self.entry(page).write_volatile(0) };
            }
        }
        self.stats.gone += 1;
    }

    /// Whether the packed structure at `address` is still in title memory.
    fn there(&self, address: u64) -> bool {
        let mut header = [0u8; 8];
        crate::texture::committed(address as *const u8, 8) && {
            crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
            self.packed.get(&address).is_some_and(|p| p.header == u64::from_le_bytes(header))
        }
    }

    /// Looks at some of the pages and packed structures again.
    fn look_again(&mut self) {
        for _ in 0..self.order.len().div_ceil(SWEEP) {
            self.sweep = (self.sweep + 1) % self.order.len();
            let page = self.order[self.sweep];
            if self.pages.contains_key(&page) {
                self.bring(page, page + 1);
            } else {
                self.order.swap_remove(self.sweep);
                if self.order.is_empty() {
                    break;
                }
            }
        }
        for _ in 0..self.packed_order.len().div_ceil(SWEEP) {
            self.packed_sweep = (self.packed_sweep + 1) % self.packed_order.len();
            let address = self.packed_order[self.packed_sweep];
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                if self.packed_order.is_empty() {
                    break;
                }
            } else if !self.there(address) {
                self.gone(address);
            }
        }
    }

    /// A dispatch of the builder was given `address` to write: if it is in a
    /// title buffer's copy, stores by address reach that from here on.
    fn opens(&mut self, address: u64) {
        let Some(n) = self.map(address / PAGE).then(|| self.copy_of(address / PAGE)).flatten() else {
            return;
        };
        if self.pages.contains_key(&(address / PAGE)) || !self.open.insert(n) {
            return;
        }
        // (Its pages hold what the CPU writes beside the builder's scratch.)
        self.copies[n].keep_stores();
        let (first, len) = self.copies[n].span();
        tracing::info!(
            start = format_args!("{first:#x}"),
            len,
            "title memory by address: the structure builder may store in a title buffer"
        );
        for page in first.div_ceil(PAGE)..(first + len) / PAGE {
            if self.copy_of(page) == Some(n) {
                fill(self.entry(page), n, page * PAGE - first);
            }
        }
    }

    /// [`Memory::map`] of the pages of `[address, address + len)`, up to the
    /// first that is not the title's, and what the title wrote there since
    /// they were taken goes into the arenas.
    fn ready(&mut self, address: u64, len: u64) {
        let first = address / PAGE;
        let mut end = first;
        while end * PAGE < address + len && self.map(end) {
            end += 1;
        }
        self.bring(first, end);
    }

    /// Takes the pages `[first, end)` that are in arenas from title memory
    /// where it wrote them.
    fn bring(&mut self, first: u64, end: u64) {
        // Once a frame: the builder names the same pages list after list.
        let frame = self.frame;
        if !(first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame)) {
            return;
        }
        let started = std::time::Instant::now();
        let answer = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true);
        for page in first..end {
            let Some(held) = self.pages.get_mut(&page) else {
                continue;
            };
            if held.looked == frame {
                continue;
            }
            held.looked = frame;
            self.stats.looked += 1;
            let wrote = answer
                .as_ref()
                .map(|(_, w)| w.binary_search_by_key(&(page as usize), |w| w.0).map_or(0, |i| w[i].1));
            let now = answer.as_ref().map_or(1, |a| a.0);
            let stale = held.taken == 0 || wrote.is_none_or(|w| w > held.taken);
            if !stale {
                continue;
            }
            let never = std::mem::replace(&mut held.taken, now.max(1)) == 0;
            let (copy, at) = (held.copy, held.at);
            let side = self.side(copy, at);
            let shadow = self.copies[copy].clone();
            let base = at - shadow.span().0 as usize;
            let mut title = [0u8; PIECE];
            let mut runs = Vec::new();
            for piece in (0..PAGE as usize).step_by(PIECE) {
                let from = (page * PAGE) as usize + piece;
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, PIECE, false);
                // (Zeros where the CPU side has none: nothing changed.)
                if !self.piece_for(copy, (base + piece) / PIECE, &title, false) {
                    continue;
                }
                // SAFETY: a page of an arena of ours (or of its copy's CPU
                // side), under the mutex.
                let ours = unsafe { std::slice::from_raw_parts_mut((side + piece) as *mut u8, PIECE) };
                runs.clear();
                self.stats.changed += merge(&title, ours, never, &mut runs) as u64 * 4;
                // Only the dwords that changed: the card's side holds what
                // the builder made of the others. (A page taken the first
                // time goes up whole below.)
                if card_owned() && !never {
                    for &(a, b) in &runs {
                        shadow.resend(base + piece + a, base + piece + b);
                    }
                }
            }
            if never {
                self.resend_held(copy, base, base + PAGE as usize);
            }
        }
        self.stats.micros += started.elapsed().as_micros() as u64;
    }

    /// The bytes of a packed structure title memory has at `address` by now,
    /// and its first two dwords.
    fn packed_at(&self, address: u64) -> Option<(u64, u64)> {
        if address & 0xFF != 0 {
            return None;
        }
        let mut header = [0u8; 8];
        crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
        let header = u64::from_le_bytes(header);
        Some((packed_len(header)?, header))
    }

    /// At the submission of a list whose builder dispatch was given `address`
    /// outside buffers, in the order of its copies: what title memory has
    /// there now goes up. When the dispatch is recorded it may not be there
    /// yet: the title's queue waits for its streaming. (Nothing is asked of
    /// the write watch here: the submission's asking stands.)
    fn land(&mut self, address: u64) {
        let page = address / PAGE;
        if !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize) {
            return;
        }
        let Some((len, header)) = self.packed_at(address) else {
            // Anything else: what came since its page was first taken.
            for page in page..=(address + VIEW - 1) / PAGE {
                if self.pages.get(&page).is_some_and(|h| h.born + YOUNG >= self.frame) {
                    self.take(page, 0, PAGE as usize, false);
                }
            }
            return;
        };
        if let Some(known) = self.packed.get_mut(&address) {
            let soon = known.frame + AGAIN >= self.frame;
            known.frame = self.frame;
            if known.header == header && soon {
                return;
            }
            if known.header != header {
                self.gone(address);
            }
        }
        let last = (address + len - 1) / PAGE;
        if !self.packed.contains_key(&address) {
            self.packed.insert(address, Packed { frame: self.frame, len, header });
            self.packed_order.push(address);
            for page in page..=last {
                let new = self.copy_of(page).is_none();
                if new && !self.place(page) {
                    continue;
                }
                if let Some(held) = self.pages.get_mut(&page) {
                    held.owners += 1;
                    held.theirs |= new;
                }
            }
            self.stats.packed_bytes += len;
        }
        for page in page..=last {
            let from = address.max(page * PAGE) - page * PAGE;
            let to = (address + len).min((page + 1) * PAGE) - page * PAGE;
            self.take(page, from as usize, to as usize, true);
        }
        self.stats.packed += 1;
    }

    /// A place in an arena for a page of committed title memory, at a
    /// submission: only one there is already (the list brings up the arenas
    /// it knew when it was recorded).
    fn place(&mut self, page: u64) -> bool {
        if page < 0x1_0000
            || page >= u64::from(MEMORY_PAGES) - 1
            || !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize)
            || crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
        {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        crate::watch::wrote(self.entry(page) as usize, 8);
        // (With a sparse CPU side the place holds zeros on both sides now,
        // fresh or zeroed by `hold`: what differs from them is all there is
        // to send, and pieces of zeros stay uncommitted.)
        let whole = !self.twins.contains_key(&copy);
        self.take(page, 0, PAGE as usize, whole);
        true
    }

    /// Bytes `from..to` of `page` from title memory into its arena's page, at
    /// a submission; `whole`: sent whether they differ from those last taken
    /// or not.
    fn take(&mut self, page: u64, from: usize, to: usize, whole: bool) {
        let Some(held) = self.pages.get(&page) else { return };
        let (copy, held_at) = (held.copy, held.at);
        let side = self.side(copy, held_at);
        let shadow = self.copies[copy].clone();
        let base = held_at - shadow.span().0 as usize;
        let mut title = [0u8; PIECE];
        let mut at = from;
        while at < to {
            let n = (PIECE - at % PIECE).min(to - at);
            crate::host::copy_mapped(title.as_mut_ptr(), (page as usize * PAGE as usize + at) as *const u8, n, false);
            // (Zeros where a sparse CPU side has none, and not `whole`:
            // nothing changed.)
            if !self.piece_for(copy, (base + at) / PIECE, &title[..n], whole) {
                at += n;
                continue;
            }
            // SAFETY: a page of an arena of ours (or of its copy's CPU
            // side), under the mutex.
            let ours = unsafe { std::slice::from_raw_parts_mut((side + at) as *mut u8, n) };
            if *ours != title[..n] {
                if !card_owned() {
                    ours.copy_from_slice(&title[..n]);
                    crate::watch::wrote(held_at + at, n);
                } else if whole {
                    ours.copy_from_slice(&title[..n]);
                } else {
                    // Only the dwords that changed, as [`Memory::bring`].
                    let mut runs = Vec::new();
                    changed_runs(&title[..n], ours, &mut runs);
                    for (a, b) in runs {
                        shadow.resend(base + at + a, base + at + b);
                    }
                }
            }
            at += n;
        }
        if whole {
            self.resend_held(copy, base + from, base + to);
        }
    }

    /// The pages shaders found empty since the last frame.
    fn take_faults(&mut self) {
        let mut pages = Vec::new();
        let mut built = Vec::new();
        let mut by_area: Vec<(usize, u64)> = Vec::new();
        for area in 0..=AREAS {
            let (buffer, into) = if area == 0 {
                (self.faults.1, &mut pages)
            } else {
                // SAFETY: inside the builder's faults' mapping.
                (unsafe { self.faults_built.1.add((area - 1) * MEMORY_FAULTS as usize) }, &mut built)
            };
            for i in 1..MEMORY_FAULTS as usize {
                // SAFETY: inside the faults' mapping; the GPU may be writing,
                // a number missed now is written again next frame.
                let at = unsafe { buffer.add(i) };
                // SAFETY: as above.
                let page = unsafe { at.read_volatile() };
                if page != 0 {
                    into.push(u64::from(page));
                    if area > 0 {
                        by_area.push((area - 1, u64::from(page)));
                    }
                    // SAFETY: as above.
                    unsafe { at.write_volatile(0) };
                }
            }
        }
        self.stats.faults_built += built.len() as u64;
        pages.extend_from_slice(&built);
        if pages.is_empty() {
            return;
        }
        pages.sort_unstable();
        pages.dedup();
        let (most, all, ahead) = faults_taken();
        let mut made = 0;
        for &page in &pages {
            if made < most && self.faulted < all && self.copy_of(page).is_none() && self.map(page) {
                made += 1;
                self.faulted += 1;
                // The pages after it that are the title's too: a structure
                // is read page after page, a frame lost for each.
                let mut end = page + 1;
                while end <= page + ahead && made < most && (self.copy_of(end).is_some() || self.map(end)) {
                    made += 1;
                    end += 1;
                }
                self.bring(page, end);
            }
        }
        if zero_refused() > 0 {
            for &page in &pages {
                if (page < 0x1_0000 || self.refused.contains(&page)) && self.copy_of(page).is_none() {
                    self.give_zeros(page);
                }
            }
        }
        self.stats.faults += pages.len() as u64;
        for &(area, page) in &by_area {
            let left = self.copy_of(page).is_none_or(|_| self.is_zeroed(page));
            let e = &mut self.area_pages[area];
            e.0 += 1;
            e.1 += u64::from(left);
        }
        self.stats.built_left += built.iter().filter(|&&p| self.copy_of(p).is_none_or(|_| self.is_zeroed(p))).count() as u64;
        if !built.is_empty() {
            static SAID_BUILT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let said = SAID_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if said < 40 || said.is_multiple_of(100) {
                let some: Vec<String> = built.iter().step_by(built.len().div_ceil(12)).map(|&p| format!("{:#x}", p * PAGE)).collect();
                tracing::warn!(
                    frame = self.frame,
                    pages = built.len(),
                    left = built.iter().filter(|&&p| self.copy_of(p).is_none_or(|_| self.is_zeroed(p))).count(),
                    ?some,
                    "title memory by address: the structure builder's dispatches touched pages that had no copy (what they read was 0, what they stored dropped)"
                );
            }
        }
        // Each is an access that read 0 or was dropped.
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let said = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if said < 40 || said.is_multiple_of(100) {
            let some: Vec<String> = pages
                .iter()
                .step_by(pages.len().div_ceil(12))
                .map(|&p| format!("{:#x}", p * PAGE))
                .collect();
            tracing::warn!(
                frame = self.frame,
                pages = pages.len(),
                made,
                held = self.pages.len(),
                ?some,
                "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); those that are the title's are there now"
            );
        }
    }

    /// The structures named in a list's upload memory around `address`
    /// (instances of a top-level build: a structure's address is their last
    /// 8 bytes): the first page of each.
    fn named_in_upload(&mut self, address: u64) {
        let Some((from, len)) = crate::upload::block(address as usize) else {
            return;
        };
        // SAFETY: the block is handed out and stays mapped; the title wrote
        // it before it recorded the dispatch.
        let words = unsafe { std::slice::from_raw_parts(from as *const u64, len / 8) };
        let mut seen = std::collections::HashSet::new();
        for &word in words {
            if word & 0xFF == 0 && (1 << 32..1 << 37).contains(&word) && seen.insert(word / PAGE) && self.map(word / PAGE) {
                let page = word / PAGE;
                self.bring(page, page + 1);
            }
        }
    }

    /// A small title buffer whose results come back, if its pages are
    /// windows of title memory itself (or a copy of the buffer's own).
    fn small(&mut self, list: &HostList, start: u64, len: u64) {
        let mut at = start;
        while at < start + len {
            let page = at / PAGE;
            let n = ((page + 1) * PAGE).min(start + len) - at;
            self.map(page);
            if let Some(k) = self.copy_of(page)
                && !self.pages.contains_key(&page)
            {
                self.copies[k].refresh(list, at, n);
                self.copies[k].gpu_writes(list, at, n);
                self.stats.back += 1;
            }
            at += n;
        }
    }

    /// Every copy is brought up to date when `list` is submitted, after what
    /// it deferred so far (once until a copy of the title's intervenes).
    fn bring_up(&self, list: &HostList) {
        let (start, len) = self.directory.1.span();
        self.directory.1.refresh(list, start, len);
        let owned = card_owned();
        for (n, shadow) in self.copies.iter().enumerate() {
            // (An arena of the card's goes up as it is written.)
            if owned && self.arenas.iter().any(|a| a.0 == n) {
                continue;
            }
            let (start, len) = shadow.span();
            shadow.refresh(list, start, len);
        }
    }

    /// Every ten seconds or so, what was used.
    fn report(&mut self) {
        let now = std::time::Instant::now();
        let (since, frame) = *self.stats.from.get_or_insert((now, self.frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = self.frame.wrapping_sub(frame).max(1) as f64;
        let s = std::mem::take(&mut self.stats);
        tracing::info!(
            "title memory by address: {} pages ({} MB) in {} arenas, {} copies in all; per frame {:.0} dispatches that read, {:.0} that build, \
             {:.1} pages that had no copy ({:.1} of them the builder's, {:.1} of those left without one), {:.1} pages turned down ({:.1} given zeros, {} reading them), {:.1} results brought back; {:.0} pages looked at, {:.1} KB changed, \
             {:.1} packed structures ({} there), {:.2} ms; {} windows; since the last line {} KB of packed structures came and {} of them went, \
             and pages for constants {}, views written {}, others {}, upload memory {}, faults in all {}",
            self.pages.len(),
            (self.pages.len() as u64 * PAGE) >> 20,
            self.arenas.len(),
            self.copies.len(),
            s.uses[0] as f64 / frames,
            s.uses[1] as f64 / frames,
            s.faults as f64 / frames,
            s.faults_built as f64 / frames,
            s.built_left as f64 / frames,
            s.unknown as f64 / frames,
            s.zeroed as f64 / frames,
            self.zeroed.len(),
            s.back as f64 / frames,
            s.looked as f64 / frames,
            s.changed as f64 / 1024.0 / frames,
            s.packed as f64 / frames,
            self.packed.len(),
            s.micros as f64 / 1000.0 / frames,
            self.windows,
            s.packed_bytes >> 10,
            s.gone,
            s.came[0],
            s.came[1],
            s.came[2],
            s.came[3],
            self.faulted
        );
        if !self.twins.is_empty() {
            let held: u64 = self.pages.values().filter(|h| self.twins.contains_key(&h.copy)).count() as u64 * PAGE;
            tracing::info!(
                "title memory by address, arenas' CPU sides (VICTORY_BVH_SPARSE_TWIN): {} MB committed for {} MB of pages held in {} arenas ({:.0} %), {} places given back to be zeroed",
                self.twin_bytes >> 20,
                held >> 20,
                self.twins.len(),
                self.twin_bytes as f64 * 100.0 / held.max(1) as f64,
                self.stale.len()
            );
        }
        let mut areas: Vec<(usize, (u64, u64))> = self.area_pages.iter().copied().enumerate().filter(|a| a.1.0 > 0).collect();
        areas.sort_by_key(|a| std::cmp::Reverse(a.1.1));
        for (area, (n, left)) in areas.into_iter().take(8) {
            tracing::info!(
                "title memory by address: the builder's pages without a copy by pipeline, per frame: {:.1} touched, {:.1} left without one: {}",
                n as f64 / frames,
                left as f64 / frames,
                if self.area_last[area].is_empty() { "(unnamed)" } else { &self.area_last[area] }
            );
        }
        self.area_pages.iter_mut().for_each(|a| *a = (0, 0));
        self.stats.from = Some((now, self.frame));
    }
}

/// A list with this key ([`HostList::used`]) asks the builder for sizes.
const SIZES: usize = usize::MAX - (9 << 33);

/// Whether a submission that asks for the sizes of structures is waited for,
/// and landed, before the title goes on (`VICTORY_BVH_SIZES_WAIT=1`; off).
///
/// Off: it does not help. In run light-15, with it, 33 of 154 copies had the
/// slot's old size still (all of them recorded one frame after the size was
/// asked for) against 53 of 230 in light-11, 48 of 275 dynamic structures
/// were good, and the title asks in every frame, so every frame waits (109 ms
/// against 90). The title reads the slot before our submission of the asking
/// list is through, or reads it for another purpose; not known.
///
/// The title asks for a new structure's compacted size (a program of one
/// thread stores it into a small buffer), reads it a frame or two later
/// without looking whether it is there, takes memory of that size and copies
/// the structure into it. With submissions that land up to two frames late it
/// read what the slot held before, some other structure's size, and the copy
/// wrote over its neighbours: of 230 such copies of run light-11, 99 were
/// asked for two frames earlier and landed in that frame, none of those with
/// the right size.
fn sizes_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_SIZES_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a dispatch of the builder is its program of a structure's size:
/// one thread, the structure's address and what to store (1: the compacted
/// size) as constants, a small title buffer to store into.
fn asks_size(written: &[u64], constants: &[u32], threads: Option<[u32; 3]>) -> bool {
    threads == Some([1, 1, 1])
        && matches!(*constants, [_, hi, 1..=3, ..] if (1..0x20).contains(&hi))
        && written.first().is_some_and(|&at| crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK))
}

/// Whether one of `lists` asks for sizes.
pub(crate) fn asked_sizes<'a>(lists: impl Iterator<Item = &'a HostList>) -> bool {
    let mut lists = lists;
    let asked = sizes_wait() && lists.any(|l| l.used(SIZES));
    if asked {
        static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || n.is_multiple_of(100) {
            tracing::info!(n, frame = crate::frame::current(), "submissions that ask for structures' sizes, waited for");
        }
    }
    asked
}

/// [`fill`] of a page stores by address do not reach.
fn close(entry: *mut u32, n: usize, offset: u64) {
    fill(entry, n | MEMORY_READ_ONLY as usize, offset);
}

/// The offset first: a shader that sees the number sees it too.
fn fill(entry: *mut u32, n: usize, offset: u64) {
    // SAFETY: an entry of the directory, under the mutex.
    unsafe {
        entry.add(1).write_volatile(offset as u32);
        entry.write_volatile(n as u32 + 1);
    }
}

/// The bytes of a packed structure whose first two dwords these are: the
/// version (6) with the marks of a bottom level and of one that is packed,
/// and its size unpacked in 64-byte nodes.
fn packed_len(header: u64) -> Option<u64> {
    let (version, nodes) = (header as u32, header >> 32);
    let marks = version >> 16;
    // The header counts its nodes of 64 bytes without the last one: the
    // builder's own program of a structure's size stores one more.
    let len = (nodes + 1) * 64;
    (version & 0xFFFF == 6 && marks & 0x8100 == 0x8100 && nodes > 0 && len <= PACKED).then_some(len)
}

/// Puts what `title` holds into `ours` (what was last taken): the dwords that
/// differ, their runs into `runs` (bytes into the piece; not when `never`).
/// How many.
fn merge(title: &[u8; PIECE], ours: &mut [u8], never: bool, runs: &mut Vec<(usize, usize)>) -> usize {
    if never {
        ours.copy_from_slice(title);
        return PIECE / 4;
    }
    if ours == title {
        return 0;
    }
    changed_runs(title, ours, runs)
}

/// The dwords of `title` that differ from `ours` go into `ours` (a tail of
/// fewer than four bytes as one), their runs into `runs` (bytes into them,
/// those that touch as one). How many.
fn changed_runs(title: &[u8], ours: &mut [u8], runs: &mut Vec<(usize, usize)>) -> usize {
    let mut changed = 0;
    for (i, (t, o)) in title.chunks(4).zip(ours.chunks_mut(4)).enumerate() {
        if t != o {
            o.copy_from_slice(t);
            changed += 1;
            let (a, b) = (i * 4, i * 4 + t.len());
            match runs.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => runs.push((a, b)),
            }
        }
    }
    changed
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name is made ready (`addresses`: its root views, of them
/// `written` those it writes; `constants`: its root constants, see the
/// module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted. None if the host cannot hold it; the draw is then dropped.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
    who: &str,
) -> Option<Ready> {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    // The builder's dispatch's fault area (by pipeline, named in diagnostics).
    let area = if use_ != Use::Reads && !who.is_empty() {
        let next = m.areas.len() + 1;
        let area = *m.areas.entry(who.to_owned()).or_insert(if next < AREAS { next } else { 0 });
        if m.area_last[area].is_empty() || frame_is_said(m.frame) {
            let some: Vec<String> = addresses.iter().take(6).map(|a| format!("{a:#x}")).collect();
            m.area_last[area] = format!("{who} threads {threads:?} views {some:?} constants {:x?}", &constants[..constants.len().min(12)]);
        }
        area
    } else {
        0
    };
    let frame = crate::frame::current();
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        m.empty_zeroed();
        m.take_faults();
        m.look_again();
        m.report();
        #[cfg(feature = "diagnostics")]
        m.trace.look(frame);
    }
    #[cfg(feature = "diagnostics")]
    if use_ != Use::Reads {
        m.trace.dispatch(frame, list, addresses, written, constants, threads);
    }
    let builds = use_ != Use::Reads;
    if builds && sizes_wait() && asks_size(written, constants, threads) {
        list.first_use(SIZES);
    }
    while builds && m.free.len() < SPARE && m.pages.len() + m.free.len() < most_pages() && m.another() {}
    m.stats.uses[usize::from(builds)] += 1;
    // Once per list and page named: the builder dispatches hundreds of times
    // a frame with the same arguments.
    const READ: usize = usize::MAX - 0x6d;
    let named = |kind: usize, at: u64| list.first_use(usize::MAX - (kind << 26) - (at / PAGE) as usize);
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units (the builder's alone). A constant that only
    // looks like one names memory nothing reads; one that is not the title's
    // memory is refused.
    let held = |m: &Memory| m.pages.len() as u64;
    let before = held(m);
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0x1F).contains(&high)
            && c >= 0x1_0000
        {
            let at = u64::from(c) | u64::from(high) << 32;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
        if builds && (0x0100_0000..0x2000_0000).contains(&c) {
            let at = u64::from(c) << 8;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
    }
    let mut came = [held(m) - before, 0, 0, 0];
    for &at in addresses.iter().filter(|&&a| a >= 1 << 32) {
        // (Several structures to a page.)
        let mut packed = false;
        if builds
            && list.first_use(usize::MAX - (3 << 33) - (at >> 8) as usize)
            && crate::shadow::in_buffer(at, 1).is_none()
            && m.possible(at / PAGE)
        {
            // What it needs, as far as it is known now; the rest when the
            // list is submitted ([`Memory::land`]).
            if let Some((len, _)) = m.packed_at(at) {
                packed = true;
                for page in at / PAGE..=(at + len - 1) / PAGE {
                    let new = m.copy_of(page).is_none();
                    if m.map(page)
                        && new
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        held.theirs = true;
                    }
                }
                m.bring(at / PAGE, (at + len - 1) / PAGE + 1);
            }
            list.defer_host(move || {
                if let Some(m) = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    m.land(at);
                }
            });
            m.bring_up(list);
        }
        if builds && written.contains(&at) && list.first_use(usize::MAX - (4 << 33) - (at >> 2 & 0x7FFF_FFFF) as usize) {
            if let Some((start, len)) = crate::shadow::in_buffer(at, 1)
                && len <= BACK
                && use_ == (Use::Builds { back: true })
                && list.first_use(usize::MAX - (5 << 33) - (start >> 2 & 0x7FFF_FFFF) as usize)
            {
                m.small(list, start, len);
            }
            m.opens(at);
            if !packed && crate::shadow::in_buffer(at, 1).is_none() {
                #[cfg(feature = "diagnostics")]
                {
                    let built = m.dump.built.entry(at).or_insert((frame, frame, 0));
                    (built.1, built.2) = (frame, built.2 + 1);
                }
                let before = held(m);
                m.ready(at, BUILT);
                came[1] += held(m).saturating_sub(before);
            }
        }
        if packed || !named(2, at) {
            continue;
        }
        let before = held(m);
        match crate::shadow::in_buffer(at, 1) {
            Some(_) => {
                m.ready(at, 1);
                m.named_in_upload(at);
                came[3] += held(m).saturating_sub(before);
            }
            None => {
                m.ready(at, if builds { VIEW } else { PAGE });
                came[2] += held(m).saturating_sub(before);
            }
        }
    }
    for (sum, n) in m.stats.came.iter_mut().zip(came) {
        *sum += n;
    }
    let key = std::ptr::from_ref(heap) as usize;
    let (base, made) = match m.heaps.get(&key) {
        Some(&run) => run,
        None => {
            // Held for the heap's life: not given back with a list's slots.
            let base = heap.dynamic(COPIES + 1)?;
            // Every slot of the run: a number shows no view of another kind.
            for n in 0..=COPIES {
                heap.null_raw_uav_at(base + n);
            }
            (base, 0)
        }
    };
    for (n, shadow) in m.copies.iter().enumerate().skip(made as usize) {
        let (_, len) = shadow.span();
        heap.raw_uav_at(base + 1 + n as u32, &shadow.buffer, 0, len);
    }
    m.heaps.insert(key, (base, m.copies.len() as u32));
    // Every copy by every list that has come to by-address memory, whoever
    // numbered it: an arena another list made while this one was being
    // recorded was brought up to date by that list's submission alone, which
    // may run after this one's (structures unpacked from zeros, and then
    // written over by the arena's first upload: in frames that stream much in
    // half of them, run light-8).
    let first_read = list.first_use(READ);
    if list.first_use(usize::MAX - (6 << 33) - m.copies.len()) {
        m.bring_up(list);
    }
    if first_read {
        list.keep(&m.faults.0);
        list.keep(&m.faults_built.0);
        #[cfg(feature = "diagnostics")]
        m.dump(list, addresses);
    }
    #[cfg(feature = "diagnostics")]
    if use_ == Use::Reads {
        m.dump.walked(addresses);
    }
    let directory = &m.directory.1;
    Some(Ready {
        directory: directory.gpu(directory.span().0),
        faults: if builds { m.faults_built.2 + area as u64 * u64::from(MEMORY_FAULTS) * 4 } else { m.faults.2 },
        base,
    })
}

/// `VICTORY_RT_WALK_UNBUILT=1`: the programs that walk the ray-tracing
/// structures read title memory at the structures' addresses while the
/// builder is off, as before [`empty`].
pub(crate) fn walks_unbuilt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_WALK_UNBUILT").is_some_and(|v| v == "1"))
}

/// For a draw whose shader walks ray-tracing structures while the
/// structure builder is off (`crate::pipeline::builder_runs`): title memory
/// by address with no page in it (ported from Neptune's `memory::empty`).
/// What lies at a structure's address is then not a structure, and stale
/// bytes there would turn into random hits (speckle, black patches). A
/// structure of zeros is the empty scene (its root is a triangle of three
/// equal points, which no ray hits), so every ray misses and the stand-ins
/// (`crate::ambient`) take every ray. Every read gives 0 (the directory's
/// entries all name copy 0, the null view), every store is dropped, the
/// faults go to a buffer nobody reads, and nothing is copied for it.
/// None if the host cannot hold it; the draw is then dropped.
pub(crate) fn empty(list: &HostList, heap: &HostHeap) -> Option<Ready> {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    let key = std::ptr::from_ref(heap) as usize;
    let base = match m.heaps.get(&key) {
        Some(&(base, _)) => base,
        None => {
            // As in [`ready`]: held for the heap's life, every slot null
            // until a copy's view is put there.
            let base = heap.dynamic(COPIES + 1)?;
            for n in 0..=COPIES {
                heap.null_raw_uav_at(base + n);
            }
            m.heaps.insert(key, (base, 0));
            base
        }
    };
    if m.unbuilt.is_none() {
        let host = host()?;
        let zeroed = |bytes: u64, name: &'static str| -> Option<(ID3D12Resource, u64)> {
            let (buffer, data) = host.shared_buffer(bytes)?;
            // SAFETY: a fresh mapping of at least that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            crate::host::name(&buffer, || name.into());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, gpu))
        };
        let (directory, directory_gpu) = zeroed(u64::from(MEMORY_PAGES) * 8, "title memory by address: directory of unbuilt structures")?;
        let (faults, faults_gpu) = zeroed(u64::from(MEMORY_FAULTS) * 4, "title memory by address: faults of unbuilt structures")?;
        m.unbuilt = Some((directory, directory_gpu, faults, faults_gpu));
        tracing::info!(
            "ray tracing: the structure builder is off, so the programs that walk its structures are given empty ones (every ray misses) and no title memory is copied for them (VICTORY_RT_WALK_UNBUILT=1: as before)"
        );
    }
    let (directory, directory_gpu, faults, faults_gpu) = m.unbuilt.as_ref()?;
    const UNBUILT: usize = usize::MAX - 0x6f;
    if list.first_use(UNBUILT) {
        list.keep(directory);
        list.keep(faults);
    }
    Some(Ready {
        directory: *directory_gpu,
        faults: *faults_gpu,
        base,
    })
}

/// `VICTORY_BVH_TRACE=1`: the sizes the builder is asked for (its program of
/// one thread that stores a structure's compacted size) and when title memory
/// has them, and the copies to a place of that size.
#[cfg(feature = "diagnostics")]
mod trace {
    use super::*;

    #[derive(Default)]
    pub(super) struct Trace {
        /// Frame, where the size goes, the structure, what title memory had.
        asked: Vec<(u64, u64, u64, u64)>,
        /// By structure, what its size was when last seen to change.
        sizes: HashMap<u64, (u64, u64)>,
        said: u32,
    }

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_TRACE").is_some_and(|v| v == "1"))
    }

    fn value(at: u64) -> u64 {
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), at as *const u8, 8, false);
        u64::from_le_bytes(b)
    }

    impl Trace {
        fn say(&mut self, text: String) {
            self.said += 1;
            if self.said < 6000 {
                tracing::info!("bvh trace: {text}");
            }
        }

        pub(super) fn look(&mut self, frame: u64) {
            if !on() {
                return;
            }
            let mut gone = Vec::new();
            for i in 0..self.asked.len() {
                let (then, at, structure, was) = self.asked[i];
                let now = value(at);
                if now != was {
                    self.sizes.insert(structure, (now, frame));
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: {was:#x} -> {now:#x}"));
                } else if frame > then + 60 {
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: still {was:#x}"));
                }
            }
            for i in gone.into_iter().rev() {
                self.asked.swap_remove(i);
            }
        }

        pub(super) fn dispatch(
            &mut self,
            frame: u64,
            list: &HostList,
            addresses: &[u64],
            written: &[u64],
            constants: &[u32],
            threads: Option<[u32; 3]>,
        ) {
            if !on() {
                return;
            }
            let _ = addresses;
            let list = std::ptr::from_ref(list) as usize & 0xFFFF_FFFF;
            if threads == Some([1, 1, 1])
                && let [lo, hi, mode, ..] = *constants
                && (1..=3).contains(&mode)
                && hi < 0x20
                && let Some(&at) = written.first()
                && crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK)
            {
                let structure = u64::from(lo) | u64::from(hi) << 32;
                let was = value(at);
                self.say(format!("frame {frame} list {list:x}: asks mode {mode} of {structure:#x} to {at:#x}, there {was:#x}"));
                if mode == 1 {
                    self.asked.push((frame, at, structure, was));
                }
            } else if threads == Some([32, 1, 1])
                && let [from, to] = *written
                && [from, to].iter().all(|&a| a >= 1 << 32 && crate::shadow::in_buffer(a, 1).is_none())
            {
                let known = self.sizes.get(&from).copied();
                self.say(format!("frame {frame} list {list:x}: copies {from:#x} to {to:#x} constants {:x?}, its size was {known:x?}", &constants[..constants.len().min(4)]));
            }
        }
    }
}

/// `VICTORY_MEMORY_DUMP=<folder>`: when a file `go` appears there, the arenas
/// as the card holds them are copied out and written (`arena-<n>.bin`), with
/// `pages.txt` (title page, arena, offset) and the structures the walking
/// programs were given: to look at the structures offline.
#[cfg(feature = "diagnostics")]
mod dump {
    use super::*;

    #[derive(Default)]
    pub(super) struct Dump {
        walked: std::collections::BTreeSet<u64>,
        /// Views the builder was given to write outside buffers: the first
        /// and the last frame, how often.
        pub(super) built: std::collections::BTreeMap<u64, (u64, u64, u64)>,
        /// The frame it is written at, and the copies.
        due: Option<(u64, Vec<(ID3D12Resource, usize)>)>,
        done: bool,
    }

    impl Dump {
        pub(super) fn walked(&mut self, addresses: &[u64]) {
            if !self.done && self.walked.len() < 64 {
                self.walked.extend(addresses);
            }
        }
    }

    fn folder() -> Option<&'static std::path::PathBuf> {
        static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        FOLDER.get_or_init(|| std::env::var_os("VICTORY_MEMORY_DUMP").map(Into::into)).as_ref()
    }

    fn turn(buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: the same pointer, not counted; the barrier is
                    // used while the buffer lives.
                    pResource: unsafe { std::mem::transmute_copy(buffer) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    impl Memory {
        /// At a list's first use: the copies are recorded into it.
        pub(super) fn dump(&mut self, list: &HostList, _: &[u64]) {
            let Some(folder) = folder() else { return };
            if let Some((due, _)) = &self.dump.due {
                if self.frame < *due {
                    return;
                }
                let copies = self.dump.due.take().map(|d| d.1).unwrap_or_default();
                let mut text = String::new();
                for a in &self.dump.walked {
                    text += &format!("walked {a:#x}\n");
                }
                for (a, (first, last, n)) in &self.dump.built {
                    text += &format!("built {a:#x} {first} {last} {n}\n");
                }
                for (a, p) in &self.packed {
                    text += &format!("packed {a:#x} {} {}\n", p.len, p.frame);
                }
                text += &format!("frame {}\n", self.frame);
                for (page, held) in &self.pages {
                    let arena = self.arenas.iter().position(|a| a.0 == held.copy).unwrap_or(usize::MAX);
                    let at = held.at - self.arenas[arena].1;
                    text += &format!("{:#x} {arena} {at:#x}\n", page * PAGE);
                }
                let _ = std::fs::write(folder.join("pages.txt"), text);
                for (n, (_, data)) in copies.iter().enumerate() {
                    // SAFETY: a mapping of an arena's bytes; the copies ran
                    // frames ago.
                    let bytes = unsafe { std::slice::from_raw_parts(*data as *const u8, ARENA as usize) };
                    let _ = std::fs::write(folder.join(format!("arena-{n}.bin")), bytes);
                }
                tracing::info!(arenas = copies.len(), "title memory by address: the arenas are written out");
                return;
            }
            if self.dump.done || !folder.join("go").exists() {
                return;
            }
            self.dump.done = true;
            let Some(host) = host() else { return };
            let mut copies = Vec::new();
            for &(n, _) in &self.arenas {
                let buffer = &self.copies[n].buffer;
                let Some((to, data)) = host.shared_buffer(ARENA) else { break };
                // SAFETY: an open list; live buffers of those sizes. The list
                // has not used the arena yet.
                unsafe {
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.list.CopyBufferRegion(&to, 0, buffer, 0, ARENA);
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                }
                list.keep(&to);
                copies.push((to, data as usize));
            }
            self.dump.due = Some((self.frame + 12, copies));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_takes_what_changed() {
        let mut title = [7u8; PIECE];
        let mut ours = vec![0u8; PIECE];
        let mut runs = Vec::new();
        assert_eq!(merge(&title, &mut ours, true, &mut runs), PIECE / 4);
        assert_eq!(ours, title);
        assert_eq!(merge(&title, &mut ours, false, &mut runs), 0);
        // A dword of it, the next one, and one further on: two runs, the
        // bytes between them not.
        title[41] = 8;
        title[44] = 8;
        title[1000] = 9;
        assert_eq!(merge(&title, &mut ours, false, &mut runs), 3);
        assert_eq!(runs, [(40, 48), (1000, 1004)]);
        assert_eq!(ours, title);
    }

    #[test]
    fn a_sparse_twin_commits_only_the_pieces_it_is_told() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery};
        let state = |at: usize| {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a query of our own address space.
            unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
            info.State
        };
        let at = crate::shadow::reserve_twin(ARENA as usize).expect("a reservation");
        assert_eq!(state(at), MEM_RESERVE);
        assert!(crate::shadow::commit_twin(at + 5 * PIECE, PIECE));
        assert_eq!(state(at + 5 * PIECE), MEM_COMMIT);
        assert_eq!(state(at + 4 * PIECE), MEM_RESERVE);
        assert_eq!(state(at + 6 * PIECE), MEM_RESERVE);
        // Zeros the first time; committed again, its bytes stay.
        // SAFETY: the piece just committed.
        let piece = unsafe { std::slice::from_raw_parts_mut((at + 5 * PIECE) as *mut u8, PIECE) };
        assert!(zeros(piece));
        piece[100] = 7;
        assert!(crate::shadow::commit_twin(at + 5 * PIECE, PIECE));
        assert_eq!(piece[100], 7);
        assert!(!zeros(piece));
        let mut twin = Twin::new();
        assert!(!twin.there(5) && twin.set(5) && twin.there(5) && !twin.set(5));
        assert!(!twin.there(4) && !twin.there(69) && twin.set(PIECES - 1) && twin.there(PIECES - 1));
        // An odd start and length: the bytes, not the words, are looked at.
        let mut bytes = [0u8; 37];
        assert!(zeros(&bytes[3..]));
        bytes[36] = 1;
        assert!(!zeros(&bytes[3..]) && zeros(&bytes[..36]));
    }

    #[test]
    fn a_packed_structure_is_known_by_its_header() {
        let header = |version: u32, nodes: u32| u64::from(version) | u64::from(nodes) << 32;
        assert_eq!(packed_len(header(0x8102_0006, 0x9a1a)), Some(0x9a1b * 64));
        // Unpacked, a top level, another version, no size, too big.
        assert_eq!(packed_len(header(0x8002_0006, 0x9a1a)), None);
        assert_eq!(packed_len(header(0x0000_0006, 5)), None);
        assert_eq!(packed_len(header(0x8102_0007, 5)), None);
        assert_eq!(packed_len(header(0x8102_0006, 0)), None);
        assert_eq!(packed_len(header(0x8102_0006, 1 << 21)), None);
    }
}
