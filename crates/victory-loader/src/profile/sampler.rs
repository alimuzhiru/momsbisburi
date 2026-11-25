//! The sampling thread: each tick, every other thread of the process is
//! suspended, its context read and its stack unwound into a buffer made
//! beforehand, and resumed; only then is anything recorded. Between suspend
//! and resume nothing allocates or takes a user-mode lock (the thread may
//! hold the heap's or the loader's): function tables are looked up in our
//! own copy of the module list (`modules`) and unwound with
//! `RtlVirtualUnwind`, which takes no lock.
//!
//! A thread that has used no CPU since its last sample, and was then in a
//! system call, is not suspended again (suspending a waiting thread wakes
//! it to run the suspend APC): it is recorded as waiting where it was.
//!
//! Should a walk still fault (a stack switched under us, a module gone),
//! a vectored handler sends the sampler to [`abandon`], which resumes the
//! suspended thread and replaces the sampler with a fresh one.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading::{NtQueryInformationThread, ThreadBasicInformation};
use windows_sys::Win32::Foundation::{
    CloseHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE, LocalFree, NTSTATUS, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64,
    EXCEPTION_POINTERS, GetThreadContext, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
use windows_sys::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, ExitThread, GetCurrentProcess,
    GetCurrentThread, GetCurrentThreadId, GetThreadDescription, GetThreadId, INFINITE,
    ResumeThread, SetThreadPriority, SetWaitableTimer, SuspendThread,
    THREAD_PRIORITY_TIME_CRITICAL, TIMER_ALL_ACCESS, WaitForSingleObject,
};
use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;

use super::Shared;
use super::modules::{GENERATION, IN_WALK, Modules, RuntimeFunction};

/// Frames kept per sample.
pub(crate) const MAX_DEPTH: usize = 128;

/// Sample states.
pub(crate) const RUN: u8 = 0;
/// In a system call, having used CPU since the last tick.
pub(crate) const KERNEL: u8 = 1;
/// In a system call, idle since the last tick.
pub(crate) const WAIT: u8 = 2;

/// The sampler's thread id while it is in a guarded region, else 0.
static GUARD_TID: AtomicU32 = AtomicU32::new(0);
/// The thread the sampler has suspended, if any (a handle value).
static SUSPENDED: AtomicUsize = AtomicUsize::new(0);
/// Tests: make the next walk fault.
#[cfg(test)]
pub(crate) static INJECT_FAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// The report writer's thread id: never sampled.
pub(crate) static REPORTER_TID: AtomicU32 = AtomicU32::new(0);

fn rdtsc() -> u64 {
    // SAFETY: `rdtsc` is available on every x86-64 CPU.
    unsafe { core::arch::x86_64::_rdtsc() }
}

pub(crate) fn thread_cycles(thread: HANDLE) -> Option<u64> {
    let mut cycles = 0;
    // SAFETY: writes one u64.
    (unsafe { QueryThreadCycleTime(thread, &mut cycles) } != 0).then_some(cycles)
}

/// `GetThreadContext` and `RtlVirtualUnwind` want 16-byte alignment.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// One thread of the process.
struct Slot {
    tid: u32,
    handle: HANDLE,
    teb: usize,
    cycles: u64,
    last_syscall: bool,
    has_last: bool,
    idle_streak: u32,
    frames: Box<[u64; MAX_DEPTH]>,
    depth: usize,
    /// The interned id of the last stack taken.
    last_stack: u32,
    dead: bool,
    // This tick:
    taken: Taken,
    delta: u64,
    suspended_ticks: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Taken {
    Nothing,
    /// A new stack in `frames[..depth]`, with its state.
    Fresh(u8),
    /// The same stack as last time, waiting.
    Again,
}

pub(crate) struct Sampler {
    shared: Arc<Shared>,
    me: u32,
    slots: Vec<Slot>,
    modules: Modules,
    context: Box<Aligned>,
    /// Cycles below which a thread counts as idle for a tick.
    idle_cycles: u64,
    next_refresh: Instant,
    next_names: Instant,
    next_thread: Option<NtGetNextThread>,
    /// This thread's CPU cycles at the end of the last tick.
    own_cycles: u64,
}

type NtGetNextThread = unsafe extern "system" fn(
    process: HANDLE,
    thread: HANDLE,
    access: u32,
    attributes: u32,
    flags: u32,
    next: *mut HANDLE,
) -> NTSTATUS;

const THREAD_ACCESS: u32 = 0x0002 | 0x0008 | 0x0040 | 0x0010_0000; // suspend, get context, query, synchronize

impl Sampler {
    pub(crate) fn new(shared: Arc<Shared>) -> Sampler {
        let ntdll: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
        // SAFETY: ntdll is always loaded; the name is NUL-terminated.
        let next_thread = unsafe {
            GetProcAddress(
                GetModuleHandleW(ntdll.as_ptr()),
                c"NtGetNextThread".as_ptr().cast(),
            )
        }
        // SAFETY: NtGetNextThread's signature.
        .map(|f| unsafe { std::mem::transmute::<_, NtGetNextThread>(f) });
        let idle_cycles = (shared.tsc_hz / f64::from(shared.opts.hz) / 20.0) as u64;
        Sampler {
            shared,
            // SAFETY: plain query.
            me: unsafe { GetCurrentThreadId() },
            slots: Vec::new(),
            modules: Modules::snapshot(),
            // SAFETY: zeroed is a valid CONTEXT.
            context: Box::new(Aligned(unsafe { std::mem::zeroed() })),
            idle_cycles,
            next_refresh: Instant::now(),
            next_names: Instant::now(),
            next_thread,
            // SAFETY: the pseudo-handle of this thread.
            own_cycles: thread_cycles(unsafe { GetCurrentThread() }).unwrap_or(0),
        }
    }

    /// Samples until told to stop or the configured end.
    pub(crate) fn run(mut self) {
        // SAFETY: plain calls on this thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
        // SAFETY: an unnamed high-resolution timer (Windows 10 1803+); a
        // plain one if that is refused.
        let timer = unsafe {
            let t = CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            );
            if t.is_null() {
                CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), 0, TIMER_ALL_ACCESS)
            } else {
                t
            }
        };
        let period = Duration::from_secs_f64(1.0 / f64::from(self.shared.opts.hz));
        let mut next = Instant::now();
        while !self.shared.stop.load(Ordering::SeqCst) && !crate::threads::exiting() {
            if self.shared.end.is_some_and(|end| Instant::now() >= end) {
                break;
            }
            next += period;
            let now = Instant::now();
            if next <= now {
                self.shared.overruns.fetch_add(1, Ordering::Relaxed);
                next = now;
            } else {
                let wait = next - now;
                let due = -((wait.as_nanos() / 100).max(1) as i64);
                // SAFETY: our timer; relative due time in 100 ns units.
                unsafe {
                    if timer.is_null()
                        || SetWaitableTimer(timer, &due, 0, None, std::ptr::null(), 0) == 0
                    {
                        std::thread::sleep(wait);
                    } else {
                        WaitForSingleObject(timer, INFINITE);
                    }
                }
            }
            self.tick();
        }
        for slot in &self.slots {
            if !slot.dead {
                // SAFETY: we opened it.
                unsafe { CloseHandle(slot.handle) };
            }
        }
        if !timer.is_null() {
            // SAFETY: we created it.
            unsafe { CloseHandle(timer) };
        }
    }

    fn tick(&mut self) {
        let start = rdtsc();
        let now = Instant::now();
        if now >= self.next_refresh {
            self.refresh_threads(now >= self.next_names);
            if now >= self.next_names {
                self.next_names = now + Duration::from_secs(2);
            }
            self.next_refresh = now + Duration::from_millis(250);
        }
        if self.modules.generation != GENERATION.load(Ordering::SeqCst) {
            self.modules = Modules::snapshot();
        }
        for i in 0..self.slots.len() {
            self.sample(i);
        }
        let mut agg = self.shared.agg.lock().unwrap_or_else(|e| e.into_inner());
        agg.ticks += 1;
        for slot in &mut self.slots {
            let state = match slot.taken {
                Taken::Nothing => continue,
                Taken::Fresh(state) => {
                    slot.last_stack = agg.intern(&slot.frames[..slot.depth]);
                    state
                }
                Taken::Again => WAIT,
            };
            agg.record(
                slot.tid,
                slot.last_stack,
                state,
                slot.delta,
                slot.suspended_ticks,
            );
            slot.taken = Taken::Nothing;
        }
        // Our own cost, with the lock still held so it counts the record.
        agg.sampler_ticks += rdtsc().wrapping_sub(start);
        // SAFETY: the pseudo-handle of this thread.
        let own = thread_cycles(unsafe { GetCurrentThread() }).unwrap_or(0);
        agg.sampler_cycles += own.saturating_sub(self.own_cycles);
        self.own_cycles = own;
    }

    /// Takes one sample of slot `i` into its buffer.
    fn sample(&mut self, i: usize) {
        let idle_cycles = self.idle_cycles;
        let slot = &mut self.slots[i];
        slot.taken = Taken::Nothing;
        slot.suspended_ticks = 0;
        if slot.dead {
            return;
        }
        // A thread last seen in a system call is asked first whether it ran
        // since (cheap: it is not running). One last seen running would be
        // interrupted for the answer, so it is asked once suspended.
        let waited = slot.has_last && slot.last_syscall;
        if waited {
            let Some(cycles) = thread_cycles(slot.handle) else {
                return;
            };
            slot.delta = cycles.saturating_sub(slot.cycles);
            slot.cycles = cycles;
            if slot.delta < idle_cycles && slot.idle_streak < 1000 {
                slot.idle_streak += 1;
                slot.taken = Taken::Again;
                return;
            }
        }
        slot.idle_streak = 0;
        let begin = rdtsc();
        // SAFETY: a thread of ours that is not this one.
        if unsafe { SuspendThread(slot.handle) } == u32::MAX {
            return;
        }
        SUSPENDED.store(slot.handle as usize, Ordering::SeqCst);
        let context = &mut self.context.0;
        context.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
        // SAFETY: the thread is suspended; the context is aligned.
        let got = unsafe { GetThreadContext(slot.handle, context) } != 0;
        if !waited && let Some(cycles) = thread_cycles(slot.handle) {
            slot.delta = cycles.saturating_sub(slot.cycles);
            slot.cycles = cycles;
        }
        let mut syscall = false;
        if got {
            GUARD_TID.store(self.me, Ordering::SeqCst);
            IN_WALK.store(true, Ordering::SeqCst);
            if GENERATION.load(Ordering::SeqCst) == self.modules.generation {
                // SAFETY: the thread is suspended and its TEB is live.
                let depth = unsafe {
                    walk(
                        context,
                        slot.teb,
                        &self.modules,
                        &mut slot.frames[..self.shared.opts.depth.clamp(1, MAX_DEPTH)],
                    )
                };
                slot.depth = depth;
                syscall = in_syscall(&self.modules, slot.frames[0] as usize);
                #[cfg(test)]
                if INJECT_FAULT.swap(false, Ordering::SeqCst) {
                    // SAFETY: none: faults on purpose, as a bad walk would.
                    unsafe { std::ptr::read_volatile(std::ptr::without_provenance::<u64>(8)) };
                }
            } else {
                // Modules changed: the RIP alone, no memory read.
                slot.frames[0] = context.Rip;
                slot.depth = 1;
            }
            IN_WALK.store(false, Ordering::SeqCst);
            GUARD_TID.store(0, Ordering::SeqCst);
        }
        // SAFETY: we suspended it.
        unsafe { ResumeThread(slot.handle) };
        SUSPENDED.store(0, Ordering::SeqCst);
        slot.suspended_ticks = rdtsc().wrapping_sub(begin);
        if !got || slot.depth == 0 {
            return;
        }
        let state = if !syscall {
            RUN
        } else if slot.delta >= idle_cycles {
            KERNEL
        } else {
            WAIT
        };
        slot.has_last = true;
        slot.last_syscall = syscall;
        slot.taken = Taken::Fresh(state);
    }

    /// Opens threads that started since the last look, drops those that
    /// ended, and (if `names`) reads every thread's description again.
    fn refresh_threads(&mut self, names: bool) {
        let reporter = REPORTER_TID.load(Ordering::SeqCst);
        for slot in &mut self.slots {
            if !slot.dead && slot.tid == reporter {
                slot.dead = true;
                // SAFETY: we opened it.
                unsafe { CloseHandle(slot.handle) };
                continue;
            }
            // SAFETY: our handle; a zero timeout only polls.
            if !slot.dead && unsafe { WaitForSingleObject(slot.handle, 0) } == WAIT_OBJECT_0 {
                slot.dead = true;
                // SAFETY: we opened it.
                unsafe { CloseHandle(slot.handle) };
                let mut agg = self.shared.agg.lock().unwrap_or_else(|e| e.into_inner());
                agg.thread(slot.tid).ended = true;
            }
        }
        self.slots.retain(|s| !s.dead);
        let Some(next_thread) = self.next_thread else {
            return;
        };
        let mut previous: HANDLE = std::ptr::null_mut();
        let mut keep_previous = false;
        let mut fresh = Vec::new();
        loop {
            let mut next: HANDLE = std::ptr::null_mut();
            // SAFETY: iterates this process's threads, opening each.
            let status = unsafe {
                next_thread(
                    GetCurrentProcess(),
                    previous,
                    THREAD_ACCESS,
                    0,
                    0,
                    &mut next,
                )
            };
            if !previous.is_null() && !keep_previous {
                // SAFETY: opened by the previous call, not kept.
                unsafe { CloseHandle(previous) };
            }
            if status != 0 || next.is_null() {
                break;
            }
            // SAFETY: a thread handle just opened.
            let tid = unsafe { GetThreadId(next) };
            keep_previous = tid != 0
                && tid != self.me
                && tid != reporter
                && !super::is_sampler(tid)
                && !self.slots.iter().any(|s| s.tid == tid);
            if keep_previous {
                fresh.push((tid, next));
            }
            previous = next;
        }
        for (tid, handle) in fresh {
            let cycles = thread_cycles(handle).unwrap_or(0);
            self.slots.push(Slot {
                tid,
                handle,
                teb: teb_of(handle),
                cycles,
                last_syscall: false,
                has_last: false,
                idle_streak: 0,
                frames: Box::new([0; MAX_DEPTH]),
                depth: 0,
                last_stack: 0,
                dead: false,
                taken: Taken::Nothing,
                delta: 0,
                suspended_ticks: 0,
            });
            let name = name_of(handle);
            let mut agg = self.shared.agg.lock().unwrap_or_else(|e| e.into_inner());
            agg.thread(tid).name = name;
        }
        if names {
            let named: Vec<(u32, String)> = self
                .slots
                .iter()
                .map(|s| (s.tid, name_of(s.handle)))
                .collect();
            let mut agg = self.shared.agg.lock().unwrap_or_else(|e| e.into_inner());
            for (tid, name) in named {
                if !name.is_empty() {
                    agg.thread(tid).name = name;
                }
            }
        }
    }
}

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

fn teb_of(thread: HANDLE) -> usize {
    let mut info = BasicInfo {
        exit_status: 0,
        teb: 0,
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // SAFETY: writes `info`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status == 0 { info.teb } else { 0 }
}

pub(crate) fn name_of(thread: HANDLE) -> String {
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast());
        text
    }
}

/// Is `rip` just past a `syscall` in ntdll or win32u?
fn in_syscall(modules: &Modules, rip: usize) -> bool {
    match modules.find(rip) {
        Some(m) if m.syscalls && rip >= m.base + 2 => {
            // SAFETY: two code bytes inside a loaded system module.
            unsafe { ((rip - 2) as *const u16).read_unaligned() == 0x050F }
        }
        _ => false,
    }
}

fn register(context: &CONTEXT, n: u8) -> u64 {
    match n {
        0 => context.Rax,
        1 => context.Rcx,
        2 => context.Rdx,
        3 => context.Rbx,
        4 => context.Rsp,
        5 => context.Rbp,
        6 => context.Rsi,
        7 => context.Rdi,
        8 => context.R8,
        9 => context.R9,
        10 => context.R10,
        11 => context.R11,
        12 => context.R12,
        13 => context.R13,
        14 => context.R14,
        _ => context.R15,
    }
}

/// The bounds of the stack `rsp` is on: the TEB's, or (a stack the TEB
/// does not describe) the memory region holding `rsp`.
///
/// # Safety
/// `teb` must be the TEB of a live (suspended) thread, or 0.
unsafe fn stack_bounds(teb: usize, rsp: usize) -> Option<(usize, usize)> {
    if teb != 0 {
        // SAFETY: NT_TIB's StackBase (+8) and StackLimit (+0x10), and
        // DeallocationStack (+0x1478) of an x64 TEB.
        let (base, limit, reserve) = unsafe {
            (
                ((teb + 8) as *const usize).read(),
                ((teb + 0x10) as *const usize).read(),
                ((teb + 0x1478) as *const usize).read(),
            )
        };
        if rsp >= limit.min(reserve) && rsp < base {
            return Some((rsp, base));
        }
    }
    // SAFETY: zeroed is valid; VirtualQuery takes no user-mode lock.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: writes `info`.
    let len = unsafe {
        VirtualQuery(
            rsp as *const _,
            &mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    const MEM_COMMIT: u32 = 0x1000;
    if len == 0 || info.State != MEM_COMMIT {
        return None;
    }
    Some((rsp, info.BaseAddress as usize + info.RegionSize))
}

/// Unwinds `context` into `frames` (instruction pointer first, then return
/// addresses); returns how many. Allocates nothing and takes no lock.
///
/// # Safety
/// The thread `context` belongs to must be suspended, `teb` its TEB.
pub(crate) unsafe fn walk(
    context: &mut CONTEXT,
    teb: usize,
    modules: &Modules,
    frames: &mut [u64],
) -> usize {
    if frames.is_empty() {
        return 0;
    }
    frames[0] = context.Rip;
    let mut n = 1;
    // SAFETY: forwarded.
    let Some((low, high)) = (unsafe { stack_bounds(teb, context.Rsp as usize) }) else {
        return n;
    };
    let mut first = true;
    while n < frames.len() {
        let rsp = context.Rsp as usize;
        if rsp < low || rsp + 8 > high || rsp & 7 != 0 {
            break;
        }
        let rip = context.Rip as usize;
        let entry = modules.find(rip).map(|m| (m, m.entry(rip)));
        match entry {
            Some((module, Some(entry))) => {
                // SAFETY: an entry of this module.
                let header = unsafe { module.unwind_header(entry) };
                // SAFETY: as above.
                let begin = unsafe { (*entry).begin } as usize + module.base;
                let past_prolog = header.chained.is_some() || rip - begin >= header.prolog as usize;
                if header.frame_register != 0 && past_prolog {
                    let frame = register(context, header.frame_register) as usize;
                    if frame < low || frame >= high {
                        break;
                    }
                }
                let (mut data, mut establisher) = (std::ptr::null_mut(), 0u64);
                // SAFETY: the entry belongs to `module`, whose image is
                // mapped (see `IN_WALK`); the stack reads are inside the
                // suspended thread's stack.
                unsafe {
                    RtlVirtualUnwind(
                        UNW_FLAG_NHANDLER,
                        module.base as u64,
                        rip as u64,
                        entry.cast::<RuntimeFunction>().cast(),
                        context,
                        &mut data,
                        &mut establisher,
                        std::ptr::null_mut(),
                    )
                };
            }
            // A leaf function (no table entry) or generated code: only the
            // innermost frame can be one; its return address is at `rsp`.
            _ if first => {
                // SAFETY: `rsp` is inside the stack.
                context.Rip = unsafe { (rsp as *const u64).read() };
                context.Rsp += 8;
            }
            _ => break,
        }
        first = false;
        if context.Rip == 0 || (context.Rsp as usize) <= rsp {
            break;
        }
        frames[n] = context.Rip;
        n += 1;
    }
    n
}

/// Vectored handler: a fault on the sampler inside a guarded region goes to
/// [`abandon`].
unsafe extern "system" fn guard(info: *mut EXCEPTION_POINTERS) -> i32 {
    let guarded = GUARD_TID.load(Ordering::SeqCst);
    // SAFETY: plain query.
    if guarded == 0 || guarded != unsafe { GetCurrentThreadId() } {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    // SAFETY: the system passes valid exception pointers.
    unsafe {
        let code = (*(*info).ExceptionRecord).ExceptionCode;
        if code != EXCEPTION_ACCESS_VIOLATION && code != 0xC000_0006_u32 as i32 {
            return 0;
        }
        let context = &mut *(*info).ContextRecord;
        // As if `abandon` had been called: `rsp` 8 off 16-byte alignment.
        context.Rsp = (context.Rsp & !0xF) - 0x108;
        context.Rip = abandon as *const () as u64;
    }
    -1 // EXCEPTION_CONTINUE_EXECUTION
}

pub(crate) fn install_guard() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: registers a handler that lives as long as the process.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(guard));
    });
}

/// Where a faulting walk ends up: resumes the suspended thread, starts a
/// new sampler (up to a limit), and ends this one. Holds no lock and
/// allocates only once nothing is suspended.
extern "system" fn abandon() -> ! {
    IN_WALK.store(false, Ordering::SeqCst);
    GUARD_TID.store(0, Ordering::SeqCst);
    let suspended = SUSPENDED.swap(0, Ordering::SeqCst);
    if suspended != 0 {
        // SAFETY: the handle the sampler suspended.
        unsafe { ResumeThread(suspended as HANDLE) };
    }
    super::sampler_faulted();
    // SAFETY: ends this thread; it holds nothing others wait for.
    unsafe { ExitThread(1) }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn walks_a_suspended_thread_to_its_start() {
        let (tx, rx) = std::sync::mpsc::channel();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop2 = stop.clone();
        let spinner = std::thread::spawn(move || {
            // SAFETY: plain query.
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            while !stop2.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }
        });
        let tid = rx.recv().unwrap();
        // SAFETY: a thread of this process.
        let handle =
            unsafe { windows_sys::Win32::System::Threading::OpenThread(THREAD_ACCESS, 0, tid) };
        assert!(!handle.is_null());
        let modules = Modules::snapshot();
        let mut frames = [0u64; 64];
        let mut context = Box::new(Aligned(unsafe { std::mem::zeroed() }));
        context.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
        let teb = teb_of(handle);
        // SAFETY: suspends another thread, walks, resumes.
        let n = unsafe {
            assert_ne!(SuspendThread(handle), u32::MAX);
            assert_ne!(GetThreadContext(handle, &mut context.0), 0);
            let n = walk(&mut context.0, teb, &modules, &mut frames);
            ResumeThread(handle);
            n
        };
        stop.store(true, Ordering::Relaxed);
        spinner.join().unwrap();
        // SAFETY: opened above.
        unsafe { CloseHandle(handle) };
        // Spinning in the closure, called from std's thread start, from
        // kernel32's BaseThreadInitThunk, from ntdll's RtlUserThreadStart.
        assert!(n >= 4, "{:x?}", &frames[..n]);
        let last = modules.find(frames[n - 1] as usize).unwrap();
        assert!(last.syscalls, "outermost frame in {}", last.name);
    }
}

#[cfg(test)]
mod cost {
    use super::*;

    /// Where a sample's time goes (run by hand, `--ignored --nocapture`).
    #[test]
    #[ignore]
    fn sample_cost_breakdown() {
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let s2 = stop.clone();
        let t = std::thread::spawn(move || {
            // SAFETY: plain query.
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            let mut x = 1u64;
            while !s2.load(Ordering::Relaxed) {
                x = std::hint::black_box(x.wrapping_mul(3).wrapping_add(1));
            }
        });
        let tid = rx.recv().unwrap();
        // SAFETY: a thread of ours.
        let h = unsafe { windows_sys::Win32::System::Threading::OpenThread(THREAD_ACCESS, 0, tid) };
        let teb = teb_of(h);
        let modules = Modules::snapshot();
        let mut ctx = Box::new(Aligned(unsafe { std::mem::zeroed() }));
        let mut frames = [0u64; 96];
        let mut sum = [0u64; 5];
        let n = 2000;
        for _ in 0..n {
            std::thread::sleep(Duration::from_millis(1));
            let t0 = rdtsc();
            let _ = thread_cycles(h);
            let t1 = rdtsc();
            // SAFETY: as in the sampler.
            unsafe { SuspendThread(h) };
            let t2 = rdtsc();
            ctx.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
            // SAFETY: as in the sampler.
            unsafe { GetThreadContext(h, &mut ctx.0) };
            let t3 = rdtsc();
            // SAFETY: as in the sampler.
            unsafe { walk(&mut ctx.0, teb, &modules, &mut frames) };
            let t4 = rdtsc();
            // SAFETY: as in the sampler.
            unsafe { ResumeThread(h) };
            let t5 = rdtsc();
            for (i, d) in [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4]
                .into_iter()
                .enumerate()
            {
                sum[i] += d;
            }
        }
        stop.store(true, Ordering::Relaxed);
        t.join().unwrap();
        let hz = super::super::tsc_hz();
        let us = |c: u64| c as f64 / hz * 1e6 / f64::from(n);
        // An idle thread: what do the queries cost?
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (ttx, trx) = std::sync::mpsc::channel();
        let idle = std::thread::spawn(move || {
            // SAFETY: plain query.
            ttx.send(unsafe { GetCurrentThreadId() }).unwrap();
            let _ = rx.recv();
        });
        let itid = trx.recv().unwrap();
        // SAFETY: a thread of ours.
        let ih =
            unsafe { windows_sys::Win32::System::Threading::OpenThread(THREAD_ACCESS, 0, itid) };
        std::thread::sleep(Duration::from_millis(10));
        let t0 = rdtsc();
        for _ in 0..n {
            let _ = thread_cycles(ih);
        }
        let t1 = rdtsc();
        for _ in 0..n {
            let _ = teb_of(ih);
        }
        let t2 = rdtsc();
        for _ in 0..n {
            // SAFETY: a zero-timeout poll.
            unsafe { WaitForSingleObject(ih, 0) };
        }
        let t3 = rdtsc();
        drop(tx);
        idle.join().unwrap();
        let hz2 = super::super::tsc_hz();
        let per = |c: u64| c as f64 / hz2 * 1e6 / f64::from(n);
        eprintln!(
            "idle thread: cycle query {:.2} us, basic info {:.2} us, wait poll {:.2} us",
            per(t1 - t0),
            per(t2 - t1),
            per(t3 - t2)
        );
        eprintln!(
            "cycle query {:.2} us, suspend {:.2} us, get context {:.2} us, walk {:.2} us, resume {:.2} us",
            us(sum[0]),
            us(sum[1]),
            us(sum[2]),
            us(sum[3]),
            us(sum[4])
        );
    }
}
