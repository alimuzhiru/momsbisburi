//! Per-import call counters: in a profiled run, each import bound to our
//! runtime goes through a 24-byte stub that loads its [`CallSite`] into
//! `r11` and jumps to [`victory_profile_wrapper`], which counts the call,
//! copies 16 stack arguments into its own frame, calls the import, and adds
//! the `rdtsc` ticks it took. It has unwind data (`.seh_*`), so stack walks
//! and exceptions pass through it, and it knows nothing of the signature:
//! `rcx`, `rdx`, `r8`, `r9` and `xmm0`-`xmm3` reach the callee untouched,
//! and `rax` and `xmm0` come back untouched. A callee with more than 20
//! arguments would read garbage for the rest; none of ours has that many.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result;

use crate::Provenance;
use crate::thunks::ThunkBlock;

/// One wrapped import. The wrapper reads `target` at offset 0 and updates
/// the counters at 8 and 16.
#[repr(C)]
#[derive(Debug)]
pub struct CallSite {
    target: usize,
    calls: AtomicU64,
    ticks: AtomicU64,
    pub dll: String,
    pub symbol: String,
    pub provenance: Provenance,
}

impl CallSite {
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    /// `rdtsc` ticks spent inside, summed over calls.
    pub fn ticks(&self) -> u64 {
        self.ticks.load(Ordering::Relaxed)
    }

    pub fn target(&self) -> usize {
        self.target
    }
}

static SITES: Mutex<Vec<&'static CallSite>> = Mutex::new(Vec::new());

/// Every wrapped import so far.
pub fn sites() -> Vec<&'static CallSite> {
    SITES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Which imports to wrap: `VICTORY_PROFILE_CALLS` = `hle` (the default when
/// `VICTORY_PROFILE` is set), `all` (the host's too), `off`.
fn wanted(provenance: Provenance) -> bool {
    if std::env::var_os("VICTORY_PROFILE").is_none() {
        return false;
    }
    let mode = std::env::var("VICTORY_PROFILE_CALLS").unwrap_or_default();
    match mode.trim().to_ascii_lowercase().as_str() {
        "off" | "0" | "none" => false,
        "all" => provenance != Provenance::Title,
        _ => provenance == Provenance::Hle,
    }
}

/// Imports with their own calling convention, or that work on their
/// caller's frame, stay unwrapped.
fn excluded(symbol: &str) -> bool {
    const PREFIXES: [&str; 14] = [
        "__chkstk",
        "_chkstk",
        "_alloca",
        "__alloca",
        "setjmp",
        "_setjmp",
        "longjmp",
        "RtlUnwind",
        "RtlRestoreContext",
        "RtlCaptureContext",
        "NtContinue",
        "__C",
        "_except_handler",
        "__GSHandlerCheck",
    ];
    PREFIXES.iter().any(|p| symbol.starts_with(p))
}

/// Stubs for one bind, emitted into a block sealed by [`Wrapper::finish`].
pub(crate) struct Wrapper {
    block: Option<ThunkBlock>,
    capacity: usize,
}

impl Wrapper {
    /// Room for up to `count` stubs, or none when call counting is off.
    pub(crate) fn new(count: usize) -> Result<Self> {
        let on = wanted(Provenance::Hle) || wanted(Provenance::Host);
        Ok(Wrapper {
            block: if on && count > 0 {
                Some(ThunkBlock::new(count)?)
            } else {
                None
            },
            capacity: count,
        })
    }

    /// The address to bind for `dll!symbol`: a counting stub, or `address`.
    pub(crate) fn wrap(
        &mut self,
        dll: &str,
        symbol: &str,
        provenance: Provenance,
        address: usize,
    ) -> Result<usize> {
        let Some(block) = &mut self.block else {
            return Ok(address);
        };
        if self.capacity == 0 || !wanted(provenance) || excluded(symbol) {
            return Ok(address);
        }
        self.capacity -= 1;
        let site: &'static CallSite = Box::leak(Box::new(CallSite {
            target: address,
            calls: AtomicU64::new(0),
            ticks: AtomicU64::new(0),
            dll: dll.to_owned(),
            symbol: symbol.to_owned(),
            provenance,
        }));
        let stub = block.emit_code(stub_code(site))?;
        SITES.lock().unwrap_or_else(|e| e.into_inner()).push(site);
        Ok(stub)
    }

    pub(crate) fn finish(self) -> Result<()> {
        match self.block {
            Some(block) => block.seal(),
            None => Ok(()),
        }
    }
}

/// `mov r11, site; jmp [rip+0]; dq wrapper`, padded with `int3`.
fn stub_code(site: &'static CallSite) -> [u8; 32] {
    let mut code = [0xCC_u8; 32];
    code[0..2].copy_from_slice(&[0x49, 0xBB]);
    code[2..10].copy_from_slice(&(site as *const CallSite as u64).to_le_bytes());
    code[10..16].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    code[16..24].copy_from_slice(&(wrapper_address() as u64).to_le_bytes());
    code
}

/// Where the shared wrapper starts (its stack frame shows in samples).
pub fn wrapper_address() -> usize {
    victory_profile_wrapper as *const () as usize
}

unsafe extern "C" {
    /// Not callable from Rust: takes its [`CallSite`] in `r11`.
    fn victory_profile_wrapper();
}

// Frame: 4 pushes (0x20) + 0xA8 = 0xC8 below the return address, so `rsp`
// is 16-byte aligned at the call. The caller's fifth argument is at
// entry `rsp` + 0x28 = `rsp` + 0xA8 + 0x20 + 0x28 = `rsp` + 0xF0; it is
// copied with the 15 after it to `rsp` + 0x20, above the callee's home space.
std::arch::global_asm!(
    ".text",
    ".globl victory_profile_wrapper",
    ".p2align 4",
    ".def victory_profile_wrapper",
    ".scl 2",
    ".type 32",
    ".endef",
    "victory_profile_wrapper:",
    ".seh_proc victory_profile_wrapper",
    "push rbx",
    ".seh_pushreg rbx",
    "push rsi",
    ".seh_pushreg rsi",
    "push rdi",
    ".seh_pushreg rdi",
    "push r12",
    ".seh_pushreg r12",
    "sub rsp, 0xA8",
    ".seh_stackalloc 0xA8",
    ".seh_endprologue",
    "mov rbx, r11",
    "lock inc qword ptr [rbx + 8]",
    "mov r11, rcx",
    "mov r10, rdx",
    "lea rsi, [rsp + 0xF0]",
    "lea rdi, [rsp + 0x20]",
    "mov ecx, 16",
    "rep movsq",
    "rdtsc",
    "shl rdx, 32",
    "or rax, rdx",
    "mov r12, rax",
    "mov rcx, r11",
    "mov rdx, r10",
    "call qword ptr [rbx]",
    "mov rsi, rax",
    "rdtsc",
    "shl rdx, 32",
    "or rax, rdx",
    "sub rax, r12",
    "lock add qword ptr [rbx + 16], rax",
    "mov rax, rsi",
    "add rsp, 0xA8",
    "pop r12",
    "pop rdi",
    "pop rsi",
    "pop rbx",
    "ret",
    ".seh_endproc",
);

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    extern "system" fn many(
        a: u64,
        b: f64,
        c: u64,
        d: f32,
        e: u64,
        f: f64,
        g: u32,
        h: u64,
        i: f64,
        j: u16,
        k: u64,
        l: u64,
    ) -> f64 {
        a as f64
            + b * 2.0
            + c as f64 * 3.0
            + d as f64 * 4.0
            + e as f64 * 5.0
            + f * 6.0
            + g as f64 * 7.0
            + h as f64 * 8.0
            + i * 9.0
            + j as f64 * 10.0
            + k as f64 * 11.0
            + l as f64 * 12.0
    }

    extern "system" fn words(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
        a ^ (b << 1) ^ (c << 2) ^ (d << 3) ^ (e << 4) ^ (f << 5)
    }

    /// Walks its own stack: unwinding must pass through the wrapper back
    /// into `caller`.
    extern "system" fn walker(out: *mut [usize; 32]) -> u64 {
        let mut frames = [std::ptr::null_mut(); 32];
        // SAFETY: writes up to 32 frames into our buffer.
        let n = unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
                0,
                32,
                frames.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        for (i, f) in frames.iter().enumerate() {
            // SAFETY: the caller's buffer.
            unsafe { (*out)[i] = *f as usize };
        }
        n as u64
    }

    fn site(target: usize, name: &str) -> &'static CallSite {
        Box::leak(Box::new(CallSite {
            target,
            calls: AtomicU64::new(0),
            ticks: AtomicU64::new(0),
            dll: "test.dll".into(),
            symbol: name.into(),
            provenance: Provenance::Hle,
        }))
    }

    fn stubs(sites: &[&'static CallSite]) -> Vec<usize> {
        let mut block = ThunkBlock::new(sites.len()).unwrap();
        let out = sites
            .iter()
            .map(|s| block.emit_code(stub_code(s)).unwrap())
            .collect();
        block.seal().unwrap();
        out
    }

    #[inline(never)]
    fn caller(stub: usize, out: &mut [usize; 32]) -> u64 {
        // SAFETY: the stub forwards to `walker`.
        let f: extern "system" fn(*mut [usize; 32]) -> u64 = unsafe { std::mem::transmute(stub) };
        std::hint::black_box(f(out))
    }

    #[test]
    fn wrapped_calls_keep_arguments_results_and_unwinding() {
        let s_many = site(many as *const () as usize, "many");
        let s_words = site(words as *const () as usize, "words");
        let s_walk = site(walker as *const () as usize, "walker");
        let stub = stubs(&[s_many, s_words, s_walk]);

        type Many =
            extern "system" fn(u64, f64, u64, f32, u64, f64, u32, u64, f64, u16, u64, u64) -> f64;
        // SAFETY: the stub forwards to `many`, same signature.
        let f: Many = unsafe { std::mem::transmute(stub[0]) };
        let args = (1, 2.5, 3, 4.25f32, 5, 6.5, 7, 8, 9.5, 10, 11, 12);
        let want = many(
            args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8, args.9,
            args.10, args.11,
        );
        for _ in 0..1000 {
            let got = f(
                args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8, args.9,
                args.10, args.11,
            );
            assert_eq!(got, want);
        }
        assert_eq!(s_many.calls(), 1000);
        assert!(s_many.ticks() > 0);

        type Words = extern "system" fn(u64, u64, u64, u64, u64, u64) -> u64;
        // SAFETY: the stub forwards to `words`.
        let w: Words = unsafe { std::mem::transmute(stub[1]) };
        assert_eq!(w(1, 2, 3, 4, 5, 6), words(1, 2, 3, 4, 5, 6));
        assert_eq!(s_words.calls(), 1);

        let mut frames = [0usize; 32];
        let n = caller(stub[2], &mut frames) as usize;
        let start = caller as *const () as usize;
        // One of the return addresses past the wrapper lies in `caller`.
        let found = frames[..n]
            .iter()
            .any(|&pc| pc > start && pc < start + 0x400);
        assert!(found, "no frame in caller: {:x?}", &frames[..n]);
        let wrapper = wrapper_address();
        assert!(
            frames[..n]
                .iter()
                .any(|&pc| pc > wrapper && pc < wrapper + 0x80)
        );
    }

    #[test]
    fn wrapping_costs_little() {
        extern "system" fn nothing(a: u64) -> u64 {
            std::hint::black_box(a)
        }
        let s = site(nothing as *const () as usize, "nothing");
        let stub = stubs(&[s])[0];
        // SAFETY: forwards to `nothing`.
        let wrapped: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(stub) };
        let direct: extern "system" fn(u64) -> u64 = std::hint::black_box(nothing);
        let n = 200_000u64;
        let time = |f: extern "system" fn(u64) -> u64| {
            let t = std::time::Instant::now();
            let mut acc = 0u64;
            for i in 0..n {
                acc = acc.wrapping_add(f(i));
            }
            std::hint::black_box(acc);
            t.elapsed().as_secs_f64() * 1e9 / n as f64
        };
        let (d, w) = (time(direct), time(wrapped));
        eprintln!("direct {d:.1} ns/call, wrapped {w:.1} ns/call");
        assert_eq!(s.calls(), n);
        assert!(w < d + 200.0, "wrapper overhead {:.1} ns", w - d);
    }

    #[test]
    fn unusual_conventions_stay_unwrapped() {
        assert!(excluded("__chkstk"));
        assert!(excluded("__C_specific_handler"));
        assert!(excluded("RtlUnwindEx"));
        assert!(!excluded("XMemAlloc"));
    }
}
