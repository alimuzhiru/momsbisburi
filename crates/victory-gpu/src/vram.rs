//! The card's memory by what holds it (`VICTORY_MEMORY_CENSUS=1`), the
//! residency priorities of what we make (`VICTORY_RESIDENCY_PRIORITY=1`) and
//! the room left free on the card (`VICTORY_VRAM_HEADROOM_MB`).
//!
//! The census and the priorities see every resource, heap and descriptor
//! heap made with the device at the D3D12 boundary: the device gets a method
//! table of its own (a copy of its table with the creating methods changed;
//! other objects are untouched), and each object made is told to say when it
//! goes (a private-data interface of ours, released with the object). What it
//! is comes from the thread's tag ([`tag`], set where we make textures, card
//! copies, blocks...) or else from its heap and flags.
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
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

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
}

const KINDS: usize = 22;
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
    if asked == 0 {
        return 0;
    }
    match BUDGET.load(Relaxed) {
        0 => asked,
        budget => asked.min(budget / 10),
    }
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
    static CAP: OnceLock<u64> = OnceLock::new();
    let cap = *CAP.get_or_init(|| {
        let mb = std::env::var("VICTORY_VRAM_BUDGET_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb >= 1024);
        if let Some(mb) = mb {
            tracing::info!(budget_mb = mb, "the card's budget is taken as at most this (VICTORY_VRAM_BUDGET_MB)");
        }
        mb.map_or(u64::MAX, |mb| mb << 20)
    });
    budget.min(cap)
}

// ---------------------------------------------------------------------------
// The device's own table, copied.

/// Entries copied: more than `ID3D12Device14` has.
const SLOTS: usize = 128;

/// The device's table before ours.
static ORIG: AtomicUsize = AtomicUsize::new(0);

/// The slot of a method in its table.
macro_rules! slot {
    ($vtbl:ident . $name:ident) => {
        std::mem::offset_of!($vtbl, $name) / 8
    };
}

/// The device's own method.
macro_rules! orig {
    ($vtbl:ident . $name:ident) => {{
        // (Within the caller's `unsafe`: `ORIG` is the device's table, of
        // `$vtbl`'s layout.)
        (*(ORIG.load(Relaxed) as *const $vtbl)).$name
    }};
}

/// Bytes readable from `at` (up to `most`).
fn readable(at: usize, most: usize) -> usize {
    use windows_sys::Win32::System::Memory::*;
    let mut end = at;
    while end < at + most {
        // SAFETY: a plain query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        let n = unsafe { VirtualQuery(end as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        const READ: u32 =
            PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
        if n == 0 || info.State != MEM_COMMIT || info.Protect & READ == 0 || info.Protect & PAGE_GUARD != 0 {
            break;
        }
        end = info.BaseAddress as usize + info.RegionSize;
    }
    end.min(at + most) - at
}

/// Gives `device` its own table, with the creating methods ours, if the
/// census or the priorities are on. Called once, right after the device was
/// made, before anything is made with it; not with the frame recorder (which
/// hooks the device itself).
pub(crate) fn hook(device: &ID3D12Device) {
    if !(census_on() || priority_on()) || std::env::var_os("VICTORY_RECORD").is_some_and(|v| !v.is_empty()) {
        return;
    }
    let raw = device.as_raw();
    // SAFETY: a live COM object starts with its table's address.
    let at = unsafe { *raw.cast::<usize>() };
    if ORIG.compare_exchange(0, at, Relaxed, Relaxed).is_err() {
        return;
    }
    let have = readable(at, SLOTS * 8) / 8;
    let mut table: Box<[usize; SLOTS]> = Box::new([0; SLOTS]);
    // SAFETY: `have` entries are readable.
    unsafe { std::ptr::copy_nonoverlapping(at as *const usize, table.as_mut_ptr(), have) };
    // The compiler checks each function's type against the table's.
    macro_rules! set {
        ($vtbl:ident . $name:ident = $f:expr) => {{
            let _ = |v: &mut $vtbl| v.$name = $f;
            let s = slot!($vtbl.$name);
            if s < have {
                table[s] = $f as *const () as usize;
            }
        }};
    }
    set!(ID3D12Device_Vtbl.CreateCommittedResource = committed);
    set!(ID3D12Device_Vtbl.CreatePlacedResource = placed);
    set!(ID3D12Device_Vtbl.CreateHeap = heap);
    set!(ID3D12Device_Vtbl.CreateDescriptorHeap = descriptors);
    set!(ID3D12Device_Vtbl.CreateReservedResource = reserved);
    if device.cast::<ID3D12Device4>().is_ok() {
        set!(ID3D12Device4_Vtbl.CreateCommittedResource1 = committed1);
        set!(ID3D12Device4_Vtbl.CreateHeap1 = heap1);
    }
    let table: &'static [usize; SLOTS] = Box::leak(table);
    // SAFETY: the device's first word, its table's address; no other thread
    // uses the device yet.
    unsafe { raw.cast::<*const usize>().write(table.as_ptr()) };
    tracing::info!(census = census_on(), priority = priority_on(), headroom_mb = headroom() >> 20, "card memory census / residency priorities: the device's creating methods are watched");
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
        Kind::Target | Kind::TargetOther | Kind::DepthTwin | Kind::CardCopy | Kind::WindowCard | Kind::WindowMapped | Kind::CardBuffer | Kind::Descriptors => {
            Some(D3D12_RESIDENCY_PRIORITY_HIGH)
        }
        _ => None,
    }
}

/// Sets `object`'s residency priority by `kind`, in the card's memory: only
/// for what we made ourselves (a tag of ours is set), never for what the
/// driver, Streamline or NGX make with the device (run vram8, with
/// priorities for everything: Streamline's features did not start, no swap
/// chain, a white window), and with our own device's interface.
fn prioritize(_this: *mut c_void, object: &ID3D12Pageable, kind: Kind, place: usize) {
    if !priority_on() || place != CARD || TAG.get() == 0 {
        return;
    }
    let Some(p) = priority(kind) else {
        return;
    };
    static DEVICE1: OnceLock<Option<ID3D12Device1>> = OnceLock::new();
    let Some(host) = crate::host::made_host() else {
        return;
    };
    let device = DEVICE1.get_or_init(|| host.device.cast::<ID3D12Device1>().ok());
    if let Some(device) = device {
        let one = [Some(object.clone())];
        // SAFETY: a live pageable object of the device's.
        let _ = unsafe { device.SetResidencyPriority(1, one.as_ptr(), &p) };
        PRIORITIZED.fetch_add(1, Relaxed);
    }
}

static PRIORITIZED: AtomicU64 = AtomicU64::new(0);

/// After a resource was made: counted, given its priority.
///
/// # Safety
/// `this` is the device; `out` what the method was given.
unsafe fn made_resource(
    this: *mut c_void,
    hr: HRESULT,
    out: *mut *mut c_void,
    props: Option<&D3D12_HEAP_PROPERTIES>,
    heap: *mut c_void,
    reserved: bool,
) {
    if hr.is_err() || out.is_null() {
        return;
    }
    // SAFETY: the caller's.
    let p = unsafe { *out };
    if p.is_null() {
        return;
    }
    // SAFETY: a live COM object the method made.
    let Some(unknown) = (unsafe { IUnknown::from_raw_borrowed(&p) }) else {
        return;
    };
    let Ok(resource) = unknown.cast::<ID3D12Resource>() else {
        return;
    };
    // SAFETY: a live resource.
    let desc = unsafe { resource.GetDesc() };
    // The heap of a placed resource: its properties say where it lies.
    let heap_props = if heap.is_null() {
        None
    } else {
        // SAFETY: the heap the caller passed.
        unsafe { ID3D12Heap::from_raw_borrowed(&heap) }.map(|h| unsafe { h.GetDesc() }.Properties)
    };
    let props = props.copied().or(heap_props);
    let kind = if reserved { Kind::Reserved } else { kind_of(props.as_ref(), Some(&desc)) };
    let place = props.as_ref().map_or(CARD, place_of);
    let bytes = if reserved {
        0
    } else if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Width
    } else {
        // SAFETY: the device's own method, a plain query.
        let mut info = D3D12_RESOURCE_ALLOCATION_INFO::default();
        unsafe { orig!(ID3D12Device_Vtbl.GetResourceAllocationInfo)(this, &mut info, 0, 1, &desc) };
        if info.SizeInBytes == u64::MAX { 0 } else { info.SizeInBytes }
    };
    if census_on()
        && let Ok(object) = resource.cast::<ID3D12Object>()
    {
        count(&object, kind, place, !heap.is_null(), bytes);
    }
    if heap.is_null()
        && !reserved
        && let Ok(pageable) = resource.cast::<ID3D12Pageable>()
    {
        prioritize(this, &pageable, kind, place);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn committed(
    this: *mut c_void,
    props: *const D3D12_HEAP_PROPERTIES,
    flags: D3D12_HEAP_FLAGS,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const D3D12_CLEAR_VALUE,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let hr = unsafe { orig!(ID3D12Device_Vtbl.CreateCommittedResource)(this, props, flags, desc, state, clear, iid, out) };
    // SAFETY: the method's own arguments.
    unsafe { made_resource(this, hr, out, props.as_ref(), std::ptr::null_mut(), false) };
    hr
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn committed1(
    this: *mut c_void,
    props: *const D3D12_HEAP_PROPERTIES,
    flags: D3D12_HEAP_FLAGS,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const D3D12_CLEAR_VALUE,
    session: *mut c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let hr = unsafe { orig!(ID3D12Device4_Vtbl.CreateCommittedResource1)(this, props, flags, desc, state, clear, session, iid, out) };
    // SAFETY: as above.
    unsafe { made_resource(this, hr, out, props.as_ref(), std::ptr::null_mut(), false) };
    hr
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn placed(
    this: *mut c_void,
    heap: *mut c_void,
    offset: u64,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const D3D12_CLEAR_VALUE,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let hr = unsafe { orig!(ID3D12Device_Vtbl.CreatePlacedResource)(this, heap, offset, desc, state, clear, iid, out) };
    if census_on() && !heap.is_null() {
        // SAFETY: as above.
        unsafe { made_resource(this, hr, out, None, heap, false) };
    }
    hr
}

unsafe extern "system" fn reserved(
    this: *mut c_void,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const D3D12_CLEAR_VALUE,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let hr = unsafe { orig!(ID3D12Device_Vtbl.CreateReservedResource)(this, desc, state, clear, iid, out) };
    if census_on() {
        // SAFETY: as above.
        unsafe { made_resource(this, hr, out, None, std::ptr::null_mut(), true) };
    }
    hr
}

/// After a heap was made.
///
/// # Safety
/// As [`made_resource`].
unsafe fn made_heap(this: *mut c_void, hr: HRESULT, out: *mut *mut c_void, desc: *const D3D12_HEAP_DESC) {
    if hr.is_err() || out.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: the caller's.
    let (p, d) = unsafe { (*out, *desc) };
    if p.is_null() {
        return;
    }
    // SAFETY: a live COM object the method made.
    let Some(unknown) = (unsafe { IUnknown::from_raw_borrowed(&p) }) else {
        return;
    };
    let kind = kind_of(Some(&d.Properties), None);
    let place = place_of(&d.Properties);
    if census_on()
        && let Ok(object) = unknown.cast::<ID3D12Object>()
    {
        count(&object, kind, place, false, d.SizeInBytes);
    }
    if let Ok(pageable) = unknown.cast::<ID3D12Pageable>() {
        prioritize(this, &pageable, kind, place);
    }
}

unsafe extern "system" fn heap(this: *mut c_void, desc: *const D3D12_HEAP_DESC, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let hr = unsafe { orig!(ID3D12Device_Vtbl.CreateHeap)(this, desc, iid, out) };
    // SAFETY: as above.
    unsafe { made_heap(this, hr, out, desc) };
    hr
}

unsafe extern "system" fn heap1(
    this: *mut c_void,
    desc: *const D3D12_HEAP_DESC,
    session: *mut c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let hr = unsafe { orig!(ID3D12Device4_Vtbl.CreateHeap1)(this, desc, session, iid, out) };
    // SAFETY: as above.
    unsafe { made_heap(this, hr, out, desc) };
    hr
}

unsafe extern "system" fn descriptors(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let hr = unsafe { orig!(ID3D12Device_Vtbl.CreateDescriptorHeap)(this, desc, iid, out) };
    if hr.is_ok() && !out.is_null() && !desc.is_null() {
        // SAFETY: the method's arguments; a live object it made.
        unsafe {
            let d = *desc;
            let p = *out;
            let step = orig!(ID3D12Device_Vtbl.GetDescriptorHandleIncrementSize)(this, d.Type);
            let visible = d.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0;
            let place = if visible { CARD } else { PC };
            if let Some(unknown) = IUnknown::from_raw_borrowed(&p) {
                if census_on()
                    && let Ok(object) = unknown.cast::<ID3D12Object>()
                {
                    count(&object, Kind::Descriptors, place, false, u64::from(d.NumDescriptors) * u64::from(step));
                }
                if visible && let Ok(pageable) = unknown.cast::<ID3D12Pageable>() {
                    prioritize(this, &pageable, Kind::Descriptors, place);
                }
            }
        }
    }
    hr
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
            crate::host::made_host().map_or(0, |h| unsafe { h.device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes)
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
    if !census_on() || ORIG.load(Relaxed) == 0 || !CALLS.fetch_add(1, Relaxed).is_multiple_of(6) {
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
    wait_line();
    crate::resource::idle_census_line();
    crate::shadow::card_idle_census_line();
}
