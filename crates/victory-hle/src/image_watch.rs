//! Diagnostics (`VICTORY_IMAGE_WATCH`; off by default): words of the title's
//! image, logged once a second, for what a launch's own counters say (how
//! much of its streaming memory it uses, whether an allocation failed) where
//! two launches end up with different pictures.
//!
//! `VICTORY_IMAGE_WATCH=used=98d26d8:8,failed=98d26d0:1`: a name, the offset
//! in the image (hexadecimal) and the bytes (1, 2, 4 or 8).

use std::time::Duration;

struct Word {
    name: String,
    offset: usize,
    bytes: usize,
}

/// The words `text` names; what cannot be read of it is left out.
fn words(text: &str) -> Vec<Word> {
    text.split(',')
        .filter_map(|part| {
            let (name, rest) = part.trim().split_once('=')?;
            let (offset, bytes) = rest.split_once(':').unwrap_or((rest, "8"));
            let offset = usize::from_str_radix(offset.trim().trim_start_matches("0x"), 16).ok()?;
            let bytes = bytes.trim().parse().ok().filter(|n| matches!(n, 1 | 2 | 4 | 8))?;
            Some(Word { name: name.trim().to_owned(), offset, bytes })
        })
        .collect()
}

/// `word` of the image at `base`; `None` if it cannot be read.
fn read(base: usize, word: &Word) -> Option<u64> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut value = [0u8; 8];
    // SAFETY: the kernel copies at most eight bytes into `value`, and fails
    // where there is nothing to read.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            (base + word.offset) as *const _,
            value.as_mut_ptr().cast(),
            word.bytes,
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then(|| u64::from_le_bytes(value))
}

/// A 32-bit word written into the image again and again from a time on.
struct Poke {
    from: Duration,
    offset: usize,
    value: u32,
}

/// `VICTORY_IMAGE_POKE=<seconds>@<offset>:<value>,...` (offset and value
/// hexadecimal): what cannot be read is left out.
fn pokes(text: &str) -> Vec<Poke> {
    text.split(',')
        .filter_map(|part| {
            let (from, rest) = part.trim().split_once('@')?;
            let (offset, value) = rest.split_once(':')?;
            let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
            Some(Poke {
                from: Duration::from_secs_f64(from.trim().parse().ok()?),
                offset: usize::try_from(hex(offset)?).ok()?,
                value: u32::try_from(hex(value)?).ok()?,
            })
        })
        .collect()
}

/// Diagnostics (`VICTORY_IMAGE_POKE`; off by default): words of the title's
/// image overwritten every 20 ms from a time on, to see what a value
/// changes on screen (`VICTORY_IMAGE_POKE=300@a9438ec:a00,300@a9438f0:5a0`).
fn start_pokes(base: usize) {
    let Ok(text) = std::env::var("VICTORY_IMAGE_POKE") else {
        return;
    };
    let pokes = pokes(&text);
    if base == 0 || pokes.is_empty() {
        return;
    }
    let _ = std::thread::Builder::new().name("victory-image-poke".into()).spawn(move || {
        use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let start = std::time::Instant::now();
        let mut told = vec![false; pokes.len()];
        loop {
            std::thread::sleep(Duration::from_millis(20));
            let now = start.elapsed();
            for (poke, told) in pokes.iter().zip(&mut told) {
                if now < poke.from {
                    continue;
                }
                let bytes = poke.value.to_le_bytes();
                // SAFETY: the kernel writes four bytes of our own process,
                // and fails where they cannot be written.
                let ok = unsafe {
                    WriteProcessMemory(
                        GetCurrentProcess(),
                        (base + poke.offset) as *const _,
                        bytes.as_ptr().cast(),
                        4,
                        std::ptr::null_mut(),
                    )
                };
                if !*told {
                    *told = true;
                    tracing::info!(offset = format_args!("{:#x}", poke.offset), value = format_args!("{:#x}", poke.value), ok = ok != 0, "the title's image poked (VICTORY_IMAGE_POKE)");
                }
            }
        }
    });
}

/// Diagnostics (`VICTORY_IMAGE_SCAN=<seconds>[,<seconds>...]`; off by
/// default): at those times the title's writable image (from `.data` on) is
/// searched for display sizes (3840x2160, 2560x1440, 1920x1080 as 32-bit
/// integer or float pairs, and the floats alone), each place logged by its
/// offset, to see which of the title's values follow the output size.
fn start_scan(base: usize) {
    let Ok(text) = std::env::var("VICTORY_IMAGE_SCAN") else {
        return;
    };
    let times: Vec<u64> = text.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    if base == 0 || times.is_empty() {
        return;
    }
    let _ = std::thread::Builder::new().name("victory-image-scan".into()).spawn(move || {
        let start = std::time::Instant::now();
        for at in times {
            std::thread::sleep(Duration::from_secs(at).saturating_sub(start.elapsed()));
            scan(base, at);
        }
    });
}

fn scan(base: usize, at: u64) {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // The retail image's .data to the end of its .bss (`native_1440p`'s build).
    let (from, to) = (0x67e_2000usize, 0xabc_e398usize);
    let mut bytes = vec![0u8; to - from];
    let mut read = 0usize;
    // SAFETY: the kernel copies what can be read of the range into `bytes`.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), (base + from) as *const _, bytes.as_mut_ptr().cast(), bytes.len(), &mut read)
    };
    if ok == 0 {
        tracing::info!(seconds = at, "IMAGE SCAN: the image could not be read");
        return;
    }
    let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap_or_default());
    let mut found = 0;
    for i in (0..read.saturating_sub(8)).step_by(4) {
        let (a, b) = (word(i), word(i + 4));
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        let what = match (a, b) {
            (3840, 2160) => "u32 3840,2160",
            (2560, 1440) => "u32 2560,1440",
            (1920, 1080) => "u32 1920,1080",
            _ if (fa, fb) == (3840.0, 2160.0) => "f32 3840,2160",
            _ if (fa, fb) == (2560.0, 1440.0) => "f32 2560,1440",
            _ if (fa, fb) == (1920.0, 1080.0) => "f32 1920,1080",
            _ if [3840.0, 2160.0, 2560.0, 1440.0].contains(&fa) => "f32 alone",
            _ => continue,
        };
        found += 1;
        if found <= 600 {
            tracing::info!(seconds = at, offset = format_args!("{:#x}", from + i), what, value = fa, "IMAGE SCAN");
        }
    }
    tracing::info!(seconds = at, found, "IMAGE SCAN done");
}

/// Diagnostics (`VICTORY_IMAGE_ACCESS=<from>-<to>@<offset>:<bytes>`, seconds
/// and hexadecimal; off by default): from `from` to `to` seconds the page
/// holding those bytes of the title's image is made inaccessible; every
/// instruction that reads or writes them is logged once (its offset in the
/// image and the image addresses on its stack), each access let through by
/// one single step. Shows which code reads a value. The whole page is
/// guarded: a page our runtime reads for the title (a structure it passes to
/// a system call) makes that call fail, as the settings page at 0xa943000
/// did from the start (watch such a page only after the title's startup).
fn start_access_watch(base: usize) {
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_SINGLE_STEP, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;

    let Ok(text) = std::env::var("VICTORY_IMAGE_ACCESS") else {
        return;
    };
    let parsed = (|| {
        let (times, place) = text.trim().split_once('@')?;
        let (from, to) = times.split_once('-')?;
        let (offset, bytes) = place.split_once(':')?;
        let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
        Some((from.trim().parse::<f64>().ok()?, to.trim().parse::<f64>().ok()?, hex(offset)?, hex(bytes)?))
    })();
    let Some((from, to, offset, bytes)) = parsed else {
        return;
    };
    if base == 0 {
        return;
    }
    static ON: AtomicU32 = AtomicU32::new(0);
    static BASE: AtomicUsize = AtomicUsize::new(0);
    static LO: AtomicUsize = AtomicUsize::new(0);
    static HI: AtomicUsize = AtomicUsize::new(0);
    static PAGE: AtomicUsize = AtomicUsize::new(0);
    static FAULTS: AtomicUsize = AtomicUsize::new(0);
    static STEPPING: [AtomicU32; 128] = [const { AtomicU32::new(0) }; 128];
    /// Places seen: instruction offset + 1 (0: free), whether a write, callers.
    static SEEN: [[AtomicU64; 6]; 64] = [const { [const { AtomicU64::new(0) }; 6] }; 64];
    BASE.store(base, Ordering::Relaxed);
    LO.store(base + offset, Ordering::Relaxed);
    HI.store(base + offset + bytes, Ordering::Relaxed);
    PAGE.store((base + offset) & !0xFFF, Ordering::Relaxed);
    fn protect(prot: u32) {
        let mut old = 0;
        // SAFETY: a committed page of the title's image.
        unsafe { VirtualProtect(PAGE.load(Ordering::Relaxed) as *const _, 0x1000, prot, &mut old) };
    }
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and its context.
        let (r, ctx) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
        // SAFETY: no preconditions.
        let me = unsafe { GetCurrentThreadId() };
        if r.ExceptionCode == EXCEPTION_SINGLE_STEP as NTSTATUS {
            let Some(slot) = STEPPING.iter().find(|s| s.load(Ordering::Relaxed) == me) else {
                return EXCEPTION_CONTINUE_SEARCH;
            };
            slot.store(0, Ordering::Relaxed);
            ctx.EFlags &= !0x100;
            if ON.load(Ordering::Relaxed) == 1 && STEPPING.iter().all(|s| s.load(Ordering::Relaxed) == 0) {
                protect(PAGE_NOACCESS);
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        if at & !0xFFF != PAGE.load(Ordering::Relaxed) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        FAULTS.fetch_add(1, Ordering::Relaxed);
        let (lo, hi, base) = (LO.load(Ordering::Relaxed), HI.load(Ordering::Relaxed), BASE.load(Ordering::Relaxed));
        // An access of up to 32 bytes that covers the watched ones.
        if at < hi && at + 32 > lo {
            let rip = (ctx.Rip as usize).wrapping_sub(base) as u64 + 1;
            let write = u64::from(r.ExceptionInformation[0] == 1);
            for slot in &SEEN {
                match slot[0].compare_exchange(0, rip, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        slot[1].store(write, Ordering::Relaxed);
                        let mut k = 2;
                        let mut sp = ctx.Rsp as usize;
                        for _ in 0..256 {
                            if k >= 6 {
                                break;
                            }
                            // SAFETY: the faulting thread's own stack, above its pointer.
                            let v = unsafe { std::ptr::read_volatile(sp as *const usize) };
                            if v > base && v < base + 0xb10_0000 {
                                slot[k].store((v - base) as u64, Ordering::Relaxed);
                                k += 1;
                            }
                            sp += 8;
                        }
                        break;
                    }
                    Err(seen) if seen == rip => break,
                    Err(_) => {}
                }
            }
        }
        protect(PAGE_READWRITE);
        if STEPPING.iter().any(|s| s.compare_exchange(0, me, Ordering::Relaxed, Ordering::Relaxed).is_ok()) {
            ctx.EFlags |= 0x100;
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: the handler touches only its statics, the page's protection and the context.
    unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
    let _ = std::thread::Builder::new().name("victory-image-access".into()).spawn(move || {
        let start = std::time::Instant::now();
        std::thread::sleep(Duration::from_secs_f64(from).saturating_sub(start.elapsed()));
        ON.store(1, Ordering::Relaxed);
        protect(PAGE_NOACCESS);
        tracing::info!(offset = format_args!("{offset:#x}"), bytes, "IMAGE ACCESS watch on (VICTORY_IMAGE_ACCESS)");
        let mut shown = 0;
        loop {
            std::thread::sleep(Duration::from_millis(500));
            let done = start.elapsed().as_secs_f64() >= to;
            if done {
                ON.store(0, Ordering::Relaxed);
                protect(PAGE_READWRITE);
            } else if STEPPING.iter().all(|s| s.load(Ordering::Relaxed) == 0) {
                protect(PAGE_NOACCESS);
            }
            while shown < SEEN.len() && SEEN[shown][0].load(Ordering::Relaxed) != 0 {
                let s: Vec<u64> = SEEN[shown].iter().map(|a| a.load(Ordering::Relaxed)).collect();
                tracing::info!(
                    at = format_args!("{:#x}", s[0] - 1),
                    write = s[1] == 1,
                    callers = format_args!("{:#x} {:#x} {:#x} {:#x}", s[2], s[3], s[4], s[5]),
                    faults = FAULTS.load(Ordering::Relaxed),
                    "IMAGE ACCESS"
                );
                shown += 1;
            }
            if done {
                tracing::info!(faults = FAULTS.load(Ordering::Relaxed), "IMAGE ACCESS watch off");
                return;
            }
        }
    });
}

/// Starts watching the image at `base`, if asked for.
pub(crate) fn start(base: usize) {
    start_pokes(base);
    start_scan(base);
    start_access_watch(base);
    let Ok(text) = std::env::var("VICTORY_IMAGE_WATCH") else {
        return;
    };
    let words = words(&text);
    if base == 0 || words.is_empty() {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-image-watch".into()).spawn(move || {
            let mut last = Vec::new();
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let now: Vec<Option<u64>> = words.iter().map(|word| read(base, word)).collect();
                if now == last {
                    continue;
                }
                let values: Vec<String> = words
                    .iter()
                    .zip(&now)
                    .map(|(word, value)| match value {
                        Some(value) => format!("{}={value:#x}", word.name),
                        None => format!("{}=?", word.name),
                    })
                    .collect();
                tracing::info!("the title's image: {}", values.join(" "));
                last = now;
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_read_where_they_are_named() {
        let all = words("used=98d26d8:8, failed = 0x10:1,odd=3:3,none");
        assert_eq!(all.len(), 2);
        assert_eq!((all[0].name.as_str(), all[0].offset, all[0].bytes), ("used", 0x98d_26d8, 8));
        assert_eq!((all[1].name.as_str(), all[1].offset, all[1].bytes), ("failed", 0x10, 1));
        let memory = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let word = |offset, bytes| Word { name: String::new(), offset, bytes };
        let base = memory.as_ptr() as usize;
        assert_eq!(read(base, &word(0, 4)), Some(0x4433_2211));
        assert_eq!(read(base, &word(2, 1)), Some(0x33));
        assert_eq!(read(8, &word(0, 8)), None);
    }
}
