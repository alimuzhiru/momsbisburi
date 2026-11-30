//! The title's level of detail (`VICTORY_LOD_SCALE`, off without it): how far
//! out Grand Theft Auto VI keeps the detailed models of buildings, props,
//! people and cars is one setting of its own, and the one place in its code
//! that hands that setting out is changed at load to hand out another.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets):
//!
//! - Its graphics settings (the object whose +0x210 is the frame rate, see
//!   `frame_rate`) hold a float at +0xd4, 1.0 as the title starts. The
//!   function that applies the settings, +0x22434a0, copies it to
//!   +0xa15e200 (store at +0x2243612); +0x1df5040 sets it to 1.0 when the
//!   detail state is first made.
//! - +0x45f460 is its getter: the float as it is, or at least 1.0 while
//!   +0x45f4a0 says so (a state of the camera or of a cut).
//! - +0x3e571f0, run every frame (from +0x80d250, which also stores the
//!   getter's value at +0x8550b20), makes the scales every part of the world
//!   is drawn at from it: a global scale `world (+0xab4a20c, the time of day
//!   and place) x setting`, times the camera's field-of-view factor, eased
//!   toward from the last frame; then the scale of each kind of model (high
//!   detail, stand-ins, distant stand-ins and so on, +0xa15e12c..+0xa15e168)
//!   is the global scale times the kind's own; +0xa15e100 keeps the global
//!   scale, +0xa15e20c the scale over the setting. A model is drawn in its
//!   detailed form, or at all, up to its distance times its kind's scale.
//! - Series S and Series X both start from 1.0 here: what Series S lowers is
//!   the render size (2/3 of Series X, +0x28ef680 and +0x1fb4300), memory
//!   budgets and pool sizes (+0x56fe410: 10 and 25 against 20 and 50), and
//!   at +0x3e574ee it leaves the field-of-view factor out of the global scale
//!   in one state. No other setting of the title's own lowers the distance.
//!
//! So the getter's first ten bytes become `mov eax, <float> ; vmovd xmm0,
//! eax ; ret`: every reader of the setting, the per-frame scales above among
//! them, gets the scale asked for, in every state (the 1.0 floor of the
//! camera state included). The setting itself is left as it is. The
//! function's bytes are compared before anything is written; if they differ
//! (another build of the title) it is left alone and said so.

use crate::frame_rate::Patched;

/// The switch: the scale asked for, from 0.1 to 2.0 (1.0 is the title's
/// own). `None` if unset, `off` or malformed (said why).
pub fn asked_lod_scale() -> Option<f32> {
    let spec = std::env::var("VICTORY_LOD_SCALE").ok()?;
    if spec.trim() == "off" {
        return None;
    }
    let scale = parse_lod_scale(&spec);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_LOD_SCALE={spec}: expected a scale from 0.1 to 2.0 (1.0 = the title's own)");
    }
    scale
}

/// `0.75` -> 0.75; from 0.1 to 2.0.
pub fn parse_lod_scale(spec: &str) -> Option<f32> {
    spec.trim().parse::<f32>().ok().filter(|s| s.is_finite() && (0.1..=2.0).contains(s))
}

/// The getter of the setting (+0x45f460), all of it, as the title has it.
pub const LOD_GETTER_AT: usize = 0x45f460;
pub const LOD_GETTER: [u8; 0x35] = [
    0x48, 0x83, 0xec, 0x28, // sub rsp, 28h
    0xf6, 0x05, 0xb9, 0x4e, 0x6e, 0x0a, 0x02, // test byte [+0xab44324], 2
    0x75, 0x16, // jne (the floor)
    0xe8, 0x2e, 0x00, 0x00, 0x00, // call +0x45f4a0
    0x84, 0xc0, 0x75, 0x0d, // test al, al ; jne (the floor)
    0xc5, 0xfa, 0x10, 0x05, 0x82, 0xed, 0xcf, 0x09, // vmovss xmm0, [+0xa15e200]
    0x48, 0x83, 0xc4, 0x28, 0xc3, // add rsp, 28h ; ret
    0xc5, 0xfa, 0x10, 0x05, 0x75, 0xed, 0xcf, 0x09, // vmovss xmm0, [+0xa15e200]
    0xc5, 0xfa, 0x5f, 0x05, 0x45, 0x7a, 0xb6, 0x05, // vmaxss xmm0, xmm0, [1.0]
    0xeb, 0xe9, // jmp (the ret)
];

/// Title data worth seeing while it runs (`VICTORY_DETAIL_LOG=1`).
pub const LOD_SETTING: usize = 0xa15e200;
pub const LOD_WORLD: usize = 0xab4a20c;
pub const LOD_GLOBAL: usize = 0xa15e100;
/// The scale of each kind of model (16 floats from +0xa15e12c).
pub const LOD_KINDS: usize = 0xa15e12c;
/// What the getter last gave the frame (+0x80d250 stores it).
pub const LOD_FRAME: usize = 0x8550b20;
/// The settings: `*(*(+0xaad3ce0) + 8)` is the settings manager; its
/// function at vtable +0x48 is +0x5073a10 (`+0x848`), and the graphics
/// settings are 0x450 further on.
pub const SETTINGS_ROOT: usize = 0xaad3ce0;
pub const SETTINGS_GETTER: usize = 0x5073a10;
pub const SETTINGS_OFFSET: u64 = 0x848 + 0x450;

/// `mov eax, <scale> ; vmovd xmm0, eax ; ret`.
pub fn getter_code(scale: f32) -> [u8; 10] {
    let b = scale.to_bits().to_le_bytes();
    [0xb8, b[0], b[1], b[2], b[3], 0xc5, 0xf9, 0x6e, 0xc0, 0xc3]
}

/// Makes the getter at `at` (its bytes `expected`) in the image of `size`
/// bytes at `base` return `scale`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply_lod_scale(base: usize, size: usize, at: usize, expected: &[u8], scale: f32) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let code = getter_code(scale);
    let done = (|| {
        if expected.len() < code.len() || at.checked_add(expected.len()).is_none_or(|end| end > size) {
            return Patched::Failed("outside the image");
        }
        let place = base + at;
        // SAFETY: inside the mapped image (checked above).
        let there = unsafe { std::slice::from_raw_parts(place as *const u8, expected.len()) };
        if there != expected {
            return Patched::Differs;
        }
        let mut old = 0;
        // SAFETY: the getter's first bytes, made writable for this and put
        // back; nothing runs them yet.
        unsafe {
            if VirtualProtect(place as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return Patched::Failed("Windows would not make it writable");
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), place as *mut u8, code.len());
            VirtualProtect(place as *const _, code.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), place as *const _, code.len());
        }
        Patched::Done
    })();
    match done {
        Patched::Done => tracing::info!(scale, "detail: the title's level-of-detail setting reads {scale} (VICTORY_LOD_SCALE)"),
        Patched::Differs => tracing::warn!("detail: not patched, the title's bytes there are not the ones expected (another build?)"),
        Patched::Failed(why) => tracing::warn!(why, "detail: not patched"),
    }
    done
}

/// Every 2 s (`VICTORY_DETAIL_LOG=1`): the setting, the world's scale, the
/// global scale and each kind's, and the graphics settings' fields read by
/// +0x22434a0 (all 0x220 bytes once, at 60 s). Pointers are read with
/// `ReadProcessMemory`, so a chain not made yet only reads as missing.
#[cfg(windows)]
pub fn log_detail(base: usize, size: usize) {
    if std::env::var("VICTORY_DETAIL_LOG").ok().as_deref() != Some("1") {
        return;
    }
    if [LOD_SETTING, LOD_WORLD, LOD_GLOBAL, LOD_KINDS + 0x40, LOD_FRAME, SETTINGS_ROOT].iter().any(|&rva| rva + 8 > size) {
        return;
    }
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let mut dumped = false;
        loop {
            std::thread::sleep(std::time::Duration::from_secs(2));
            let f = |rva: usize| f32::from_bits(read::<u32>((base + rva) as u64).unwrap_or(0));
            let kinds: Vec<String> = (0..16).map(|i| format!("{:.3}", f(LOD_KINDS + 4 * i))).collect();
            let settings = settings_at(base);
            let fields = settings.map(|s| {
                let u = |o: u64| read::<u32>(s + o).unwrap_or(0);
                format!(
                    "+d4 {:.3} +10c {:.3} +184 {:.3} +60 {} +68 {} +70 {} +80 {} +b8 {} +110 {} +210 {}",
                    f32::from_bits(u(0xd4)),
                    f32::from_bits(u(0x10c)),
                    f32::from_bits(u(0x184)),
                    u(0x60),
                    u(0x68),
                    u(0x70),
                    u(0x80),
                    u(0xb8),
                    u(0x110),
                    u(0x210)
                )
            });
            println!(
                "detail {:.0}s: setting {:.3} frame {:.3} world {:.3} global {:.3} kinds [{}] settings {}",
                start.elapsed().as_secs_f32(),
                f(LOD_SETTING),
                f(LOD_FRAME),
                f(LOD_WORLD),
                f(LOD_GLOBAL),
                kinds.join(" "),
                fields.as_deref().unwrap_or("(not made yet)")
            );
            if !dumped
                && start.elapsed().as_secs() >= 60
                && let Some(s) = settings
            {
                dumped = true;
                let words: Vec<String> = (0..0x220u64).step_by(4).map(|o| format!("{:08x}", read::<u32>(s + o).unwrap_or(0))).collect();
                println!("detail settings dump (+0..+0x220, dwords): {}", words.join(" "));
            }
        }
    });
}

/// The graphics settings' address, if the manager is made and is the one
/// expected.
#[cfg(windows)]
fn settings_at(base: usize) -> Option<u64> {
    let manager = read::<u64>((base + SETTINGS_ROOT) as u64).filter(|&p| p != 0)?;
    let object = read::<u64>(manager + 8).filter(|&p| p != 0)?;
    let vtable = read::<u64>(object)?;
    let getter = read::<u64>(vtable + 0x48)?;
    (getter == (base + SETTINGS_GETTER) as u64).then_some(object + SETTINGS_OFFSET)
}

#[cfg(windows)]
fn read<T: Copy + Default>(at: u64) -> Option<T> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut value = T::default();
    let mut got = 0usize;
    // SAFETY: reads into our own value; a bad address fails the call.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), at as *const _, (&raw mut value).cast(), size_of::<T>(), &mut got)
    };
    (ok != 0 && got == size_of::<T>()).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales() {
        assert_eq!(parse_lod_scale("0.75"), Some(0.75));
        assert_eq!(parse_lod_scale(" 1 "), Some(1.0));
        assert_eq!(parse_lod_scale("0.05"), None);
        assert_eq!(parse_lod_scale("3"), None);
        assert_eq!(parse_lod_scale("far"), None);
        assert_eq!(parse_lod_scale("NaN"), None);
        assert_eq!(getter_code(1.0), [0xb8, 0x00, 0x00, 0x80, 0x3f, 0xc5, 0xf9, 0x6e, 0xc0, 0xc3]);
    }

    /// The getter as the title has it: both loads read +0xa15e200, the call
    /// is of +0x45f4a0, the floor is 1.0 (+0x5fc6ed8).
    #[test]
    fn the_getter_reads_the_setting() {
        let rel = |at: usize, len: usize| {
            let disp = i32::from_le_bytes(LOD_GETTER[at + len - 4..at + len].try_into().unwrap());
            (LOD_GETTER_AT + at + len) as i64 + i64::from(disp)
        };
        // test byte [rip+d], 2: the displacement is followed by the byte.
        let disp = i32::from_le_bytes(LOD_GETTER[6..10].try_into().unwrap());
        assert_eq!((LOD_GETTER_AT + 11) as i64 + i64::from(disp), 0xab44324);
        assert_eq!(rel(13, 5), 0x45f4a0);
        assert_eq!(rel(22, 8), LOD_SETTING as i64);
        assert_eq!(rel(35, 8), LOD_SETTING as i64);
        assert_eq!(rel(43, 8), 0x5fc6ed8);
        // The jumps land on the floor and on the ret.
        assert_eq!(13 + i64::from(LOD_GETTER[12] as i8), 35);
        assert_eq!(22 + i64::from(LOD_GETTER[21] as i8), 35);
        assert_eq!(0x35 + i64::from(LOD_GETTER[0x34] as i8), 30);
        assert_eq!(LOD_GETTER[30..35], [0x48, 0x83, 0xc4, 0x28, 0xc3]);
    }

    #[cfg(windows)]
    #[test]
    fn the_getter_returns_the_scale_and_others_are_left_alone() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: fresh memory of our own, written and run inside it.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!place.is_null());
            std::ptr::copy_nonoverlapping(LOD_GETTER.as_ptr(), place.add(0x100), LOD_GETTER.len());
            let mut other = LOD_GETTER;
            other[25] ^= 1; // reads another float
            std::ptr::copy_nonoverlapping(other.as_ptr(), place.add(0x200), other.len());
            assert_eq!(apply_lod_scale(place as usize, 0x1000, 0x100, &LOD_GETTER, 0.6), Patched::Done);
            assert_eq!(apply_lod_scale(place as usize, 0x1000, 0x200, &LOD_GETTER, 0.6), Patched::Differs);
            assert!(matches!(apply_lod_scale(place as usize, 0x1000, 0xff0, &LOD_GETTER, 0.6), Patched::Failed(_)));
            let getter: extern "system" fn() -> f32 = std::mem::transmute(place.add(0x100));
            assert_eq!(getter(), 0.6);
            assert_eq!(std::slice::from_raw_parts(place.add(0x100 + 10), LOD_GETTER.len() - 10), &LOD_GETTER[10..]);
            assert_eq!(std::slice::from_raw_parts(place.add(0x200), other.len()), &other[..]);
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }

    #[cfg(windows)]
    #[test]
    fn reads_fail_softly() {
        assert_eq!(read::<u32>(0), None);
        let x = 0x1234_5678u32;
        assert_eq!(read::<u32>(&raw const x as u64), Some(0x1234_5678));
    }
}
