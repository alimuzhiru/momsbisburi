//! The process's modules with their function tables, looked up without
//! the loader's locks: the sampler walks stacks while another thread is
//! suspended, perhaps holding them (`RtlLookupFunctionEntry` takes the
//! inverted function table's lock).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW, GetModuleHandleW, GetProcAddress,
};
use windows_sys::Win32::System::ProcessStatus::K32EnumProcessModules;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// What a module is, for attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// The title's executable or one of its DLLs.
    Title,
    /// Our own executable (runtime, GPU, loader).
    Victory,
    /// Anything else: Windows, drivers.
    System,
}

/// `RUNTIME_FUNCTION`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct RuntimeFunction {
    pub begin: u32,
    pub end: u32,
    pub unwind: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Module {
    pub base: usize,
    pub end: usize,
    pdata: usize,
    count: usize,
    pub name: String,
    pub kind: Kind,
    /// ntdll or win32u: a `syscall` before `rip` means the thread is in
    /// the kernel.
    pub syscalls: bool,
}

/// Title images named by the loader: base, size, display name.
static TITLE: Mutex<Vec<(usize, usize, String)>> = Mutex::new(Vec::new());

pub(crate) fn note_title_image(base: usize, size: usize, name: &str) {
    let mut title = TITLE.lock().unwrap_or_else(|e| e.into_inner());
    title.retain(|t| t.0 != base);
    title.push((base, size, name.to_owned()));
}

/// Shows the image at `base` as `name` (the title's own file name rather
/// than the prepared copy's).
pub fn name_image(base: usize, name: &str) {
    let mut title = TITLE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = title.iter_mut().find(|t| t.0 == base) {
        t.2 = name.to_owned();
    }
}

/// Bumped on every DLL load and unload. A walk that sees it change uses no
/// table built before.
pub(crate) static GENERATION: AtomicU64 = AtomicU64::new(0);
/// Set while the sampler reads module memory; an unload waits for it.
pub(crate) static IN_WALK: AtomicBool = AtomicBool::new(false);

type Notify = unsafe extern "system" fn(u32, *const core::ffi::c_void, *mut core::ffi::c_void);
type Register = unsafe extern "system" fn(
    u32,
    Notify,
    *mut core::ffi::c_void,
    *mut *mut core::ffi::c_void,
) -> i32;

/// Runs on the loading or unloading thread, under the loader lock, before
/// an unloaded DLL is unmapped.
unsafe extern "system" fn on_dll(
    reason: u32,
    _: *const core::ffi::c_void,
    _: *mut core::ffi::c_void,
) {
    GENERATION.fetch_add(1, Ordering::SeqCst);
    // 2: unloaded. Wait out a walk that may be reading its tables.
    if reason == 2 {
        while IN_WALK.load(Ordering::SeqCst) {
            std::hint::spin_loop();
        }
    }
}

/// Asks ntdll for DLL load and unload notices (once).
pub(crate) fn watch_dlls() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let ntdll: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
        // SAFETY: ntdll is always loaded; the name is NUL-terminated.
        let register = unsafe {
            GetProcAddress(
                GetModuleHandleW(ntdll.as_ptr()),
                c"LdrRegisterDllNotification".as_ptr().cast(),
            )
        };
        let Some(register) = register else { return };
        // SAFETY: the documented signature of LdrRegisterDllNotification.
        let register: Register = unsafe { std::mem::transmute(register) };
        let mut cookie = std::ptr::null_mut();
        // SAFETY: registers a callback that lives as long as the process.
        unsafe { register(0, on_dll, std::ptr::null_mut(), &mut cookie) };
    });
}

/// The module holding this code.
pub(crate) fn own_base() -> usize {
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module containing this function; no reference.
    unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            own_base as *const () as *const u16,
            &mut module,
        )
    };
    module as usize
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Modules {
    list: Vec<Module>,
    /// [`GENERATION`] when the list was made.
    pub generation: u64,
}

impl Modules {
    /// Every module of the process now.
    pub fn snapshot() -> Modules {
        loop {
            let generation = GENERATION.load(Ordering::SeqCst);
            let list = enumerate();
            if GENERATION.load(Ordering::SeqCst) == generation {
                return Modules { list, generation };
            }
        }
    }

    pub fn find(&self, address: usize) -> Option<&Module> {
        let i = self.list.partition_point(|m| m.base <= address);
        let m = self.list.get(i.checked_sub(1)?)?;
        (address < m.end).then_some(m)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Module> {
        self.list.iter()
    }
}

fn enumerate() -> Vec<Module> {
    let mut handles: Vec<HMODULE> = vec![std::ptr::null_mut(); 1024];
    loop {
        let mut needed = 0u32;
        // SAFETY: fills `handles`, whose size in bytes is passed.
        let ok = unsafe {
            K32EnumProcessModules(
                GetCurrentProcess(),
                handles.as_mut_ptr(),
                (handles.len() * size_of::<HMODULE>()) as u32,
                &mut needed,
            )
        };
        if ok == 0 {
            return Vec::new();
        }
        let count = needed as usize / size_of::<HMODULE>();
        if count <= handles.len() {
            handles.truncate(count);
            break;
        }
        handles.resize(count + 64, std::ptr::null_mut());
    }
    let own = own_base();
    let title = TITLE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut list: Vec<Module> = handles
        .into_iter()
        .filter_map(|h| {
            let base = h as usize;
            // SAFETY: a module loaded now; its headers are mapped.
            let (size, pdata, count) = unsafe { headers(base) }?;
            let file = file_name(h);
            let named = title.iter().find(|t| t.0 == base);
            let kind = if named.is_some() {
                Kind::Title
            } else if base == own {
                Kind::Victory
            } else {
                Kind::System
            };
            let lower = file.to_ascii_lowercase();
            Some(Module {
                base,
                end: base + size,
                pdata,
                count,
                name: named.map_or(file, |t| t.2.clone()),
                kind,
                syscalls: lower == "ntdll.dll" || lower == "win32u.dll",
            })
        })
        .collect();
    list.sort_by_key(|m| m.base);
    list
}

fn file_name(module: HMODULE) -> String {
    let mut path = [0u16; 520];
    // SAFETY: the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    path.rsplit('\\').next().unwrap_or(&path).to_owned()
}

/// Size of image, and the exception directory (address, entry count).
///
/// # Safety
/// `base` must be a mapped PE image.
unsafe fn headers(base: usize) -> Option<(usize, usize, usize)> {
    // SAFETY: the DOS and NT headers of a mapped image.
    unsafe {
        if (base as *const u16).read_unaligned() != 0x5A4D {
            return None;
        }
        let nt = base + ((base + 0x3C) as *const u32).read_unaligned() as usize;
        let optional = nt + 24;
        if (optional as *const u16).read_unaligned() != 0x20B {
            return None;
        }
        let size = ((optional + 56) as *const u32).read_unaligned() as usize;
        let dirs = ((optional + 108) as *const u32).read_unaligned();
        let (rva, len) = if dirs > 3 {
            let dir = optional + 112 + 3 * 8;
            (
                (dir as *const u32).read_unaligned() as usize,
                ((dir + 4) as *const u32).read_unaligned() as usize,
            )
        } else {
            (0, 0)
        };
        let count = if rva != 0 && rva + len <= size {
            len / size_of::<RuntimeFunction>()
        } else {
            0
        };
        Some((size, base + rva, count))
    }
}

/// `UNWIND_INFO`'s header and where its chained entry is, if any.
pub(crate) struct UnwindHeader {
    pub prolog: u8,
    pub frame_register: u8,
    pub chained: Option<*const RuntimeFunction>,
}

const UNW_FLAG_CHAININFO: u8 = 4;

impl Module {
    fn table(&self) -> &[RuntimeFunction] {
        if self.count == 0 {
            return &[];
        }
        // SAFETY: the image's exception directory, inside the image, mapped
        // while the module is loaded (see `GENERATION`).
        unsafe { std::slice::from_raw_parts(self.pdata as *const RuntimeFunction, self.count) }
    }

    /// The function table entry covering `address`, indirect entries
    /// resolved. Allocates nothing and takes no lock.
    pub fn entry(&self, address: usize) -> Option<*const RuntimeFunction> {
        let rva = u32::try_from(address.checked_sub(self.base)?).ok()?;
        let table = self.table();
        let i = table.partition_point(|f| f.begin <= rva);
        let f = table.get(i.checked_sub(1)?)?;
        if rva >= f.end {
            return None;
        }
        let mut entry = f as *const RuntimeFunction;
        if f.unwind & 1 != 0 {
            entry = (self.base + (f.unwind as usize - 1)) as *const RuntimeFunction;
        }
        Some(entry)
    }

    /// # Safety
    /// `entry` must come from [`Self::entry`] of this module.
    pub unsafe fn unwind_header(&self, entry: *const RuntimeFunction) -> UnwindHeader {
        // SAFETY: the entry and its unwind info are inside the image.
        unsafe {
            let info = self.base + (*entry).unwind as usize;
            let b = info as *const u8;
            let (first, prolog, codes, frame) = (*b, *b.add(1), *b.add(2), *b.add(3));
            let flags = first >> 3;
            let chained = (flags & UNW_FLAG_CHAININFO != 0)
                .then(|| (info + 4 + ((codes as usize + 1) & !1) * 2) as *const RuntimeFunction);
            UnwindHeader {
                prolog,
                frame_register: frame & 0xF,
                chained,
            }
        }
    }

    /// RVA where the function holding `address` starts (chained fragments
    /// followed back to their parent), if the table covers it.
    pub fn function_start(&self, address: usize) -> Option<u32> {
        let mut entry = self.entry(address)?;
        for _ in 0..32 {
            // SAFETY: an entry of this module.
            let header = unsafe { self.unwind_header(entry) };
            match header.chained {
                Some(parent) => entry = parent,
                None => break,
            }
        }
        // SAFETY: as above.
        Some(unsafe { (*entry).begin })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;

    #[inline(never)]
    fn probe(x: u64) -> u64 {
        let v: Vec<u64> = (0..x).collect();
        std::hint::black_box(v.iter().sum())
    }

    #[test]
    fn lookups_match_the_system() {
        let modules = Modules::snapshot();
        assert!(modules.iter().any(|m| m.syscalls));
        let own = modules.find(probe as *const () as usize).unwrap();
        assert_eq!(own.kind, Kind::Victory);
        let ntdll = modules.iter().find(|m| m.syscalls).unwrap().clone();
        for m in [own.clone(), ntdll] {
            let step = ((m.end - m.base) / 5000).max(1);
            let mut checked = 0;
            for address in (m.base + 0x1000..m.end).step_by(step) {
                let mut image = 0u64;
                // SAFETY: a plain lookup.
                let system = unsafe {
                    RtlLookupFunctionEntry(address as u64, &mut image, std::ptr::null_mut())
                };
                let ours = m.entry(address);
                match (system.is_null(), ours) {
                    (true, None) => {}
                    (false, Some(e)) => {
                        // SAFETY: both point at function table entries.
                        unsafe {
                            assert_eq!((*system).BeginAddress, (*e).begin);
                        }
                        checked += 1;
                    }
                    (s, o) => panic!("{} {address:#x}: system {s} ours {o:?}", m.name),
                }
            }
            assert!(checked > 10, "{}: {checked}", m.name);
        }
        let start = own.function_start(probe as *const () as usize + 3).unwrap();
        assert_eq!(start as usize + own.base, probe as *const () as usize);
        std::hint::black_box(probe(3));
    }
}
