//! The card's memory by what holds it (`VICTORY_MEMORY_CENSUS=1`), the
//! residency priorities of what we make (`VICTORY_RESIDENCY_PRIORITY=1`) and
//! the room left free on the card (`VICTORY_VRAM_HEADROOM_MB`).
//!
//! The census and the priorities see the resources and heaps our own code
//! makes ([`made`], [`made_heap`], called where we make buffers, textures,
//! blocks, tiles and twins); the device itself is not watched (a hook on its
//! creating methods broke Streamline's start). Each object counted is told
//! to say when it goes (a private-data interface of ours, released with the
//! object). What it is comes from the thread's tag ([`tag`], set where we
//! make textures, card copies, blocks...) or else from its heap and flags.
//! What the census does not see (the driver's, NGX's, Streamline's, the
//! swap chain, our smaller passes) is the system's use less ours.
//!
//! Where it lies: the card's own memory (default heaps, card memory the CPU
//! maps, custom heaps in L1) or the PC's (upload, read-back, custom heaps in
//! L0). The system counts in "shared" what lies in the PC's memory plus what
//! it moved out of the card's for want of room, so the shared use less what
//! we made in the PC's memory is what was moved out (an estimate: the
//! driver's own allocations in the PC's memory count in it too).

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// What a thing of the card's is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Kind {
    /// No tag: told by its heap and flags ([`auto`]).
    None = 0,
    /// Host copies of textures the title fills (committed).
    TitleTexture,
    /// Host copies the host renders to or writes (targets, depth, UAV).
    Target,
    /// Blocks textures the title fills are cut from (`crate::pool`).
    PoolBlock,
    /// Colour twins of depth textures shaders write.
    DepthTwin,
    /// Host copies of placed textures that alias a target in another
    /// format (R9G9B9E5 views of R32 textures).
    AliasCopy,
    /// Card sides of title buffers' copies.
    CardCopy,
    /// Card sides of windows outside buffers.
    WindowCard,
    /// Windows in card memory the CPU maps.
    WindowMapped,
    /// Copies of title memory in the PC's memory (CPU sides, windows).
    TitleCopy,
    /// Tiles of textures made level by level.
    Tiles,
    /// Staging (upload) of textures.
    Staging,
    // Told by heap and flags.
    TargetOther,
    TextureOther,
    CardBuffer,
    HeapOther,
    Upload,
    ReadBack,
    SharedPc,
    MappedCard,
    Descriptors,
    Reserved,
    /// Copies of title memory found by address (`crate::memory`: the
    /// ray-tracing structures' arenas, their directory, small windows), both
    /// sides; before, counted with the title copies.
    ByAddress,
    /// Title buffers' one copy in card memory the CPU maps (`VICTORY_WC_BAR`);
    /// before, counted with the windows there.
    BarCopy,
}

const KINDS: usize = 24;
const NAMES: [&str; KINDS] = [
    "?",
    "title textures",
    "targets (ours)",
    "texture blocks",
    "depth twins",
    "alias copies",
    "card copies of title buffers",
    "card copies of windows",
    "windows in mapped card memory",
    "title copies in the PC",
    "tiles",
    "texture staging",
    "other targets",
    "other textures",
    "other card buffers",
    "other heaps",
    "upload",
    "read-back",
    "other PC buffers",
    "other mapped card memory",
    "descriptor heaps",
    "reserved (no memory)",
    "title memory by address (ray-tracing arenas)",
    "title buffers in mapped card memory",
];

/// Where: the card's own memory (0) or the PC's (1).
const CARD: usize = 0;
const PC: usize = 1;

/// Bytes and counts alive, by kind and place.
static BYTES: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];
static COUNT: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];
/// Bytes of resources placed in heaps of ours, by kind (inside the heaps'
/// bytes, so not added to [`BYTES`]).
static PLACED: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

thread_local! {
    static TAG: Cell<u8> = const { Cell::new(0) };
}

/// Until dropped, what this thread makes is `kind`.
pub(crate) struct Tagged(u8);

impl Drop for Tagged {
    fn drop(&mut self) {
        TAG.set(self.0);
    }
}

/// What this thread makes until the guard goes is `kind` (the outer tag
/// comes back then).
pub(crate) fn tag(kind: Kind) -> Tagged {
    Tagged(TAG.replace(kind as u8))
}

/// [`tag`], unless this thread has a tag already (an outer call's
/// inner tags win: a card copy made while a title copy is looked up).
pub(crate) fn tag_outer(kind: Kind) -> Tagged {
    let was = TAG.get();
    if was == 0 {
        TAG.set(kind as u8);
    }
    Tagged(was)
}

/// `VICTORY_MEMORY_CENSUS=1`.
pub(crate) fn census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_CENSUS").is_some_and(|v| v != "0"))
}

/// `VICTORY_RESIDENCY_PRIORITY=1`: targets, depth, card copies of title
/// memory and shader-visible descriptor heaps are of high priority, title
/// textures and their blocks normal; what the system must move out of the
/// card's memory is then the textures, not what every frame writes and reads.
pub(crate) fn priority_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENCY_PRIORITY").is_some_and(|v| v != "0"))
}

/// `VICTORY_VRAM_HEADROOM_MB` (0, the default: none): the card's memory our
/// fill lines leave free beside what they left before (the texture queue's
/// line, the card copies' and windows' lines), for what the driver makes
/// without asking (frame generation's buffers) and so that new memory needs
/// no eviction first.
///
/// At most a tenth of the budget the lines are weighed against (so 680 MB of
/// a 6,800 MB budget): on a small card the textures keep their room first.
pub(crate) fn headroom() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    let asked = *MB.get_or_init(|| {
        std::env::var("VICTORY_VRAM_HEADROOM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(8192)
    }) << 20;
    let extra = adapt_extra();
    if asked == 0 && extra == 0 {
        return 0;
    }
    with_extra(asked, extra, BUDGET.load(Relaxed))
}

/// [`headroom`] of `asked` bytes (at most a tenth of `budget`) and `extra`
/// bytes of [`adapt_extra`] (at most a tenth more); `budget` 0: unknown yet.
fn with_extra(asked: u64, extra: u64, budget: u64) -> u64 {
    match budget {
        0 => asked + extra,
        budget => asked.min(budget / 10) + extra.min(budget / 10),
    }
}

/// `VICTORY_VRAM_ADAPT=1` (off by default): while DLSS frame generation runs
/// or the ray-tracing structure builder ran in the last 10 s, the headroom
/// ([`headroom`]) grows by `VICTORY_VRAM_ADAPT_FG_MB` (768) and
/// `VICTORY_VRAM_ADAPT_RT_MB` (768), together at most a tenth of the budget
/// more; it shrinks back once they stop.
///
/// Both make card memory with no room test of ours: frame generation its
/// own buffers (inside the driver), the builder its structures and scratch.
/// With both on, a 10.7 GB budget stood at 11.4-11.9 GB in use and DLSS
/// dropped upscalings; the launcher works around it by setting the card's
/// trio (`VICTORY_WINDOWS_BAR_MB`, `VICTORY_WC_BAR_MIN_KB`,
/// `VICTORY_VRAM_HEADROOM_MB`) to 1,024 whenever either is asked for, for
/// the whole run, even while neither runs. With this switch the extra room
/// follows what runs.
pub(crate) fn adapt_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_VRAM_ADAPT").is_some_and(|v| v == "1");
        if on {
            let [fg, rt] = adapt_mb();
            tracing::info!(fg_mb = fg, rt_mb = rt, "more card headroom while frame generation or ray tracing runs (VICTORY_VRAM_ADAPT)");
        }
        on
    })
}

/// `VICTORY_VRAM_ADAPT_FG_MB` and `VICTORY_VRAM_ADAPT_RT_MB`.
fn adapt_mb() -> [u64; 2] {
    static MB: OnceLock<[u64; 2]> = OnceLock::new();
    *MB.get_or_init(|| {
        ["VICTORY_VRAM_ADAPT_FG_MB", "VICTORY_VRAM_ADAPT_RT_MB"]
            .map(|name| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(768).min(4096))
    })
}

/// What [`adapt_on`] adds now, in bytes: for frame generation running, for
/// the builder having run in the last 10 s. Said in the log when it changes.
fn adapt_extra() -> u64 {
    if !adapt_on() {
        return 0;
    }
    // Asked for many times a frame: looked at again every quarter second.
    static LAST: AtomicU64 = AtomicU64::new(0);
    static AT: AtomicU64 = AtomicU64::new(u64::MAX);
    let quarter = crate::host::now_ms() / 250;
    if AT.swap(quarter, Relaxed) == quarter {
        return LAST.load(Relaxed);
    }
    let fg = crate::streamline::framegen_window().is_some_and(|w| w.running && w.on_fps > 0.0);
    let rt = crate::pipeline::builder_ran_within(10_000);
    let [fg_mb, rt_mb] = adapt_mb();
    let extra = adapt_bytes(fg, rt, fg_mb, rt_mb);
    let was = LAST.swap(extra, Relaxed);
    if was != extra {
        tracing::info!(frame_generation = fg, ray_tracing = rt, extra_mb = extra >> 20, was_mb = was >> 20, "card headroom follows what runs (VICTORY_VRAM_ADAPT)");
    }
    extra
}

/// [`adapt_extra`]'s bytes for frame generation `fg` and ray tracing `rt`
/// running, of `fg_mb` and `rt_mb` MB each.
fn adapt_bytes(fg: bool, rt: bool, fg_mb: u64, rt_mb: u64) -> u64 {
    (if fg { fg_mb } else { 0 } + if rt { rt_mb } else { 0 }) << 20
}

/// The last budget [`headroom`] was weighed against (`Host::video_memory`).
static BUDGET: AtomicU64 = AtomicU64::new(0);

/// `Host::video_memory` saw `budget` (capped).
pub(crate) fn saw_budget(budget: u64) {
    BUDGET.store(budget, Relaxed);
}

/// The budget the system gives us, `budget` bytes, as our accounting takes
/// it: at most `VICTORY_VRAM_BUDGET_MB` (unset, the default: as it is), so
/// that an 8 GB card (budget some 6,500-7,000 MB) can be tried on a bigger
/// one. Every fill line of ours follows `Host::video_memory`'s budget.
pub(crate) fn capped_budget(budget: u64) -> u64 {
    crate::host::vram_budget_cap().map_or(budget, |cap| budget.min(cap))
}

// ---------------------------------------------------------------------------
// What goes tells us.

#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    kind: u8,
    place: u8,
    placed: bool,
    bytes: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>()).references.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Notice>());
            let k = gone.kind as usize;
            if gone.placed {
                PLACED[k].fetch_sub(gone.bytes, Relaxed);
            } else {
                BYTES[k][gone.place as usize].fetch_sub(gone.bytes, Relaxed);
                COUNT[k][gone.place as usize].fetch_sub(1, Relaxed);
            }
        }
        left
    }
}

/// Counts `object` (made just now) and has it uncounted when it goes.
fn count(object: &ID3D12Object, kind: Kind, place: usize, placed: bool, bytes: u64) {
    const KEY: GUID = GUID::from_u128(0x6b1f0c3e_2a47_4d9b_9e55_0c7a61d2f4b8);
    let k = kind as usize;
    if placed {
        PLACED[k].fetch_add(bytes, Relaxed);
    } else {
        BYTES[k][place].fetch_add(bytes, Relaxed);
        COUNT[k][place].fetch_add(1, Relaxed);
    }
    let notice = Box::into_raw(Box::new(Notice {
        methods: &NOTICE.0,
        references: AtomicU32::new(1),
        kind: kind as u8,
        place: place as u8,
        placed,
        bytes,
    }));
    // SAFETY: a COM object of ours with one reference, which this drops; the
    // object takes its own.
    unsafe {
        let notice = IUnknown::from_raw(notice.cast());
        if object.SetPrivateDataInterface(&KEY, &notice).is_err() {
            // Not told when it goes: not counted either.
            if placed {
                PLACED[k].fetch_sub(bytes, Relaxed);
            } else {
                BYTES[k][place].fetch_sub(bytes, Relaxed);
                COUNT[k][place].fetch_sub(1, Relaxed);
            }
        }
    }
}

/// Where memory of heap properties `props` lies.
fn place_of(props: &D3D12_HEAP_PROPERTIES) -> usize {
    match props.Type {
        D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK => PC,
        D3D12_HEAP_TYPE_CUSTOM => {
            if props.MemoryPoolPreference == D3D12_MEMORY_POOL_L1 {
                CARD
            } else {
                PC
            }
        }
        _ => CARD,
    }
}

/// The kind of a resource with no tag: by its heap and flags.
fn auto(props: Option<&D3D12_HEAP_PROPERTIES>, desc: Option<&D3D12_RESOURCE_DESC>) -> Kind {
    let Some(props) = props else {
        return Kind::HeapOther;
    };
    match props.Type {
        D3D12_HEAP_TYPE_UPLOAD => return Kind::Upload,
        D3D12_HEAP_TYPE_READBACK => return Kind::ReadBack,
        D3D12_HEAP_TYPE_GPU_UPLOAD => return Kind::MappedCard,
        _ => {}
    }
    if place_of(props) == PC {
        return Kind::SharedPc;
    }
    match desc {
        Some(d) if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => Kind::CardBuffer,
        Some(d)
            if d.Flags.0 & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0 =>
        {
            Kind::TargetOther
        }
        Some(_) => Kind::TextureOther,
        None => Kind::HeapOther,
    }
}

/// The tag, or [`auto`].
fn kind_of(props: Option<&D3D12_HEAP_PROPERTIES>, desc: Option<&D3D12_RESOURCE_DESC>) -> Kind {
    let t = TAG.get();
    if t != 0 && (t as usize) < KINDS {
        // SAFETY: `Kind` is `repr(u8)` with values 0..KINDS.
        return unsafe { std::mem::transmute::<u8, Kind>(t) };
    }
    auto(props, desc)
}

/// The priority `kind` is given ([`priority_on`]); `None`: left normal.
fn priority(kind: Kind) -> Option<D3D12_RESIDENCY_PRIORITY> {
    match kind {
        Kind::Target
        | Kind::TargetOther
        | Kind::DepthTwin
        | Kind::CardCopy
        | Kind::WindowCard
        | Kind::WindowMapped
        | Kind::BarCopy
        | Kind::CardBuffer
        | Kind::Descriptors => Some(D3D12_RESIDENCY_PRIORITY_HIGH),
        // (As before unless `VICTORY_BVH_ON_CARD` is on: then high whatever
        // this switch says, `crate::shadow::by_address`.)
        Kind::ByAddress if crate::shadow::by_address_on_card() => Some(D3D12_RESIDENCY_PRIORITY_HIGH),
        _ => None,
    }
}

/// Sets `object`'s residency priority by `kind`, in the card's memory: only
/// for what we made ourselves (a tag of ours is set), never for what the
/// driver, Streamline or NGX make with the device (run vram8, with
/// priorities for everything: Streamline's features did not start, no swap
/// chain, a white window), and with our own device's interface.
fn prioritize(object: &ID3D12Pageable, kind: Kind, place: usize) {
    if !priority_on() || place != CARD || TAG.get() == 0 {
        return;
    }
    let Some(p) = priority(kind) else {
        return;
    };
    set_priority(object, p);
}

/// Sets `object`'s residency priority to `p` with our own device's
/// interface, whatever [`priority_on`] says: for the switches that give
/// objects of ours a priority of their own (`VICTORY_BVH_ON_CARD`,
/// `VICTORY_IDLE_BLOCKS_LOW`). Only for what we made ourselves (see
/// [`prioritize`]). Whether it was set.
pub(crate) fn set_priority(object: &ID3D12Pageable, p: D3D12_RESIDENCY_PRIORITY) -> bool {
    static DEVICE1: OnceLock<Option<ID3D12Device1>> = OnceLock::new();
    let Some(host) = crate::host::host_made() else {
        return false;
    };
    let device = DEVICE1.get_or_init(|| host.device.cast::<ID3D12Device1>().ok());
    let Some(device) = device else {
        return false;
    };
    let one = [Some(object.clone())];
    // SAFETY: a live pageable object of the device's.
    let set = unsafe { device.SetResidencyPriority(1, one.as_ptr(), &p) }.is_ok();
    if set {
        PRIORITIZED.fetch_add(1, Relaxed);
    }
    set
}

static PRIORITIZED: AtomicU64 = AtomicU64::new(0);

/// Counts `resource`, just made by us (`placed`: in a heap of ours, whose
/// bytes are counted already), and gives it its priority
/// ([`priority_on`]). Only our own creating calls tell this: the device is
/// not watched (Streamline and NGX make what they make with it as they
/// like).
pub(crate) fn made(resource: &ID3D12Resource, placed: bool) {
    if !census_on() && !priority_on() {
        return;
    }
    // SAFETY: plain queries of a live resource.
    let desc = unsafe { resource.GetDesc() };
    let mut props = D3D12_HEAP_PROPERTIES::default();
    let committed = !placed && unsafe { resource.GetHeapProperties(Some(&mut props), None) }.is_ok();
    let props = committed.then_some(props);
    let reserved = !placed && !committed;
    let kind = if reserved { Kind::Reserved } else { kind_of(props.as_ref(), Some(&desc)) };
    let place = props.as_ref().map_or(CARD, place_of);
    let bytes = if reserved {
        0
    } else if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Width
    } else {
        crate::host::host_made()
            // SAFETY: a plain query.
            .map(|h| unsafe { h.device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes)
            .filter(|&b| b != u64::MAX)
            .unwrap_or(0)
    };
    if census_on()
        && let Ok(object) = resource.cast::<ID3D12Object>()
    {
        count(&object, kind, place, placed, bytes);
    }
    if committed && let Ok(pageable) = resource.cast::<ID3D12Pageable>() {
        prioritize(&pageable, kind, place);
    }
}

/// [`made`] for a heap of ours.
pub(crate) fn made_heap(heap: &ID3D12Heap) {
    if !census_on() && !priority_on() {
        return;
    }
    // SAFETY: a plain query of a live heap.
    let d = unsafe { heap.GetDesc() };
    let kind = kind_of(Some(&d.Properties), None);
    let place = place_of(&d.Properties);
    if census_on()
        && let Ok(object) = heap.cast::<ID3D12Object>()
    {
        count(&object, kind, place, false, d.SizeInBytes);
    }
    if let Ok(pageable) = heap.cast::<ID3D12Pageable>() {
        prioritize(&pageable, kind, place);
    }
}

// ---------------------------------------------------------------------------
// Waits for new memory to be resident (`crate::host::resident`).

/// By kind and place: waits, microseconds, the longest, bytes.
static WAITS: [[[AtomicU64; 4]; 2]; KINDS] = [const { [const { [const { AtomicU64::new(0) }; 4] }; 2] }; KINDS];
/// By size (under 64 KiB, 1 MiB, 16 MiB, more): waits, microseconds, the longest.
static WAIT_SIZES: [[AtomicU64; 3]; 4] = [const { [const { AtomicU64::new(0) }; 3] }; 4];
/// Waits of 50 ms and more, and of 200 ms and more.
static WAIT_LONG: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `crate::host::resident` waited `us` for `object` (just made, on this
/// thread: its tag is the one it was made with).
pub(crate) fn note_wait(object: &ID3D12Pageable, us: u64) {
    if !census_on() {
        return;
    }
    let (kind, place, bytes) = if let Ok(r) = object.cast::<ID3D12Resource>() {
        // SAFETY: plain queries of a live resource.
        let desc = unsafe { r.GetDesc() };
        let mut props = D3D12_HEAP_PROPERTIES::default();
        let committed = unsafe { r.GetHeapProperties(Some(&mut props), None) }.is_ok();
        let props = committed.then_some(props);
        let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            desc.Width
        } else {
            crate::host::host_made().map_or(0, |h| unsafe { h.device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes)
        };
        (kind_of(props.as_ref(), Some(&desc)), props.as_ref().map_or(CARD, place_of), bytes)
    } else if let Ok(h) = object.cast::<ID3D12Heap>() {
        // SAFETY: as above.
        let d = unsafe { h.GetDesc() };
        (kind_of(Some(&d.Properties), None), place_of(&d.Properties), d.SizeInBytes)
    } else {
        (Kind::None, CARD, 0)
    };
    let w = &WAITS[kind as usize][place];
    w[0].fetch_add(1, Relaxed);
    w[1].fetch_add(us, Relaxed);
    w[2].fetch_max(us, Relaxed);
    w[3].fetch_add(bytes, Relaxed);
    let size = match bytes {
        b if b < 64 << 10 => 0,
        b if b < 1 << 20 => 1,
        b if b < 16 << 20 => 2,
        _ => 3,
    };
    let s = &WAIT_SIZES[size];
    s[0].fetch_add(1, Relaxed);
    s[1].fetch_add(us, Relaxed);
    s[2].fetch_max(us, Relaxed);
    if us >= 50_000 {
        WAIT_LONG[0].fetch_add(1, Relaxed);
    }
    if us >= 200_000 {
        WAIT_LONG[1].fetch_add(1, Relaxed);
    }
}

fn wait_line() {
    let mut parts = Vec::new();
    for (k, name) in NAMES.iter().enumerate() {
        for (place, at) in [(CARD, "card"), (PC, "PC")] {
            let w = &WAITS[k][place];
            let n = w[0].load(Relaxed);
            if n > 0 {
                parts.push(format!(
                    "{name} ({at}) {n} waits {:.0} ms, longest {:.1} ms, {:.0} MB",
                    w[1].load(Relaxed) as f64 / 1e3,
                    w[2].load(Relaxed) as f64 / 1e3,
                    w[3].load(Relaxed) as f64 / (1u64 << 20) as f64
                ));
            }
        }
    }
    let sizes: Vec<String> = ["<64 KiB", "<1 MiB", "<16 MiB", ">=16 MiB"]
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let s = &WAIT_SIZES[i];
            format!(
                "{name} {} waits {:.0} ms longest {:.1} ms",
                s[0].load(Relaxed),
                s[1].load(Relaxed) as f64 / 1e3,
                s[2].load(Relaxed) as f64 / 1e3
            )
        })
        .collect();
    tracing::info!(
        "card memory census, waits for new memory to be resident (MakeResident) since the start, by kind: {}; by size: {}; waits of 50 ms and more: {}, of 200 ms and more: {}",
        parts.join("; "),
        sizes.join("; "),
        WAIT_LONG[0].load(Relaxed),
        WAIT_LONG[1].load(Relaxed)
    );
}

// ---------------------------------------------------------------------------
// The line.

/// The census line, every `every`th call (`VICTORY_MEMORY_CENSUS=1`), with
/// the system's numbers `memory` (`Host::video_memory_groups`).
pub(crate) fn log(memory: Option<[[u64; 4]; 2]>) {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if !census_on() || !CALLS.fetch_add(1, Relaxed).is_multiple_of(6) {
        return;
    }
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let mut parts = [Vec::new(), Vec::new()];
    let mut total = [0u64; 2];
    for (k, name) in NAMES.iter().enumerate() {
        for place in [CARD, PC] {
            let bytes = BYTES[k][place].load(Relaxed);
            let n = COUNT[k][place].load(Relaxed);
            total[place] += bytes;
            if n > 0 {
                parts[place].push(format!("{name} {:.0} MB ({n})", mb(bytes)));
            }
        }
    }
    let inside: Vec<String> = NAMES
        .iter()
        .enumerate()
        .filter(|&(k, _)| PLACED[k].load(Relaxed) > 0)
        .map(|(k, name)| format!("{name} {:.0} MB", mb(PLACED[k].load(Relaxed))))
        .collect();
    let [own, shared] = memory.unwrap_or_default();
    tracing::info!(
        "card memory census (VICTORY_MEMORY_CENSUS): the system counts {:.0} MB of the card's in use (budget {:.0}, taken as {:.0}; headroom {:.0}) and {:.0} MB of the PC's shared with it; \
         we hold {:.0} MB in the card's memory: {}; and {:.0} MB in the PC's: {}; placed in our heaps: {}; \
         so not ours in the card's (driver, pipelines, DLSS, swap chain) less what was moved out: {:.0} MB; \
         moved out of the card's for want of room (shared use less ours in the PC's, estimate): {:.0} MB; priorities set: {}",
        mb(own[1]),
        mb(own[0]),
        mb(capped_budget(own[0])),
        mb(headroom()),
        mb(shared[1]),
        mb(total[CARD]),
        parts[CARD].join(", "),
        mb(total[PC]),
        parts[PC].join(", "),
        inside.join(", "),
        own[1] as f64 / (1u64 << 20) as f64 - mb(total[CARD]),
        (shared[1].saturating_sub(total[PC])) as f64 / (1u64 << 20) as f64,
        PRIORITIZED.load(Relaxed),
    );
    {
        let c = crate::resource::COMPACTED.iter().map(|c| c.load(Relaxed)).collect::<Vec<_>>();
        tracing::info!(
            "card memory census, texture blocks: {:.0} MB, of them free or resting {:.0} MB; compaction (VICTORY_POOL_COMPACT) since the start:              {} looks, {} blocks drained, {} textures let go ({:.0} MB), {} drained blocks gone",
            mb(crate::pool::block_bytes()),
            mb(crate::pool::texture_room()),
            c[0],
            c[1],
            c[2],
            mb(c[3]),
            crate::pool::drained()
        );
    }
    {
        let [card, pc] = crate::shadow::by_address_bytes();
        let d = crate::resource::DEMOTIONS.iter().map(|c| c.load(Relaxed)).collect::<Vec<_>>();
        tracing::info!(
            "card memory census, title memory by address (ray-tracing arenas, their directory, small windows): {:.0} MB with the side shaders read on the card,              {:.0} MB with it in the PC's memory, each with a CPU's side as big in the PC's memory (VICTORY_BVH_ON_CARD: {}); texture blocks of low priority              (VICTORY_IDLE_BLOCKS_LOW): {} now, {} made low and {} made normal again since the start",
            mb(card),
            mb(pc),
            crate::shadow::by_address_on_card(),
            d[2],
            d[0],
            d[1]
        );
    }
    wait_line();
    crate::resource::idle_census_line();
    crate::shadow::card_idle_census_line();
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    /// `VICTORY_VRAM_ADAPT`: the headroom grows by what runs, each part at
    /// most a tenth of the budget.
    #[test]
    fn headroom_follows_frame_generation_and_ray_tracing() {
        assert_eq!(adapt_bytes(false, false, 768, 768), 0);
        assert_eq!(adapt_bytes(true, false, 768, 1024), 768 * MIB);
        assert_eq!(adapt_bytes(true, true, 768, 1024), 1792 * MIB);
        let budget = 10_700 * MIB;
        // The play setting (512) alone, and with both running.
        assert_eq!(with_extra(512 * MIB, 0, budget), 512 * MIB);
        assert_eq!(with_extra(512 * MIB, 1536 * MIB, budget), 512 * MIB + budget / 10);
        // Before the budget is known: as asked.
        assert_eq!(with_extra(512 * MIB, 768 * MIB, 0), 1280 * MIB);
    }
}
