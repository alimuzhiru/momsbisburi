//! From sampled addresses to functions, and the report files.
//!
//! Title code is named by its function table (`<title>!fn_<rva>`, the RVA
//! where the function starts; `nopdata_<rva>` for leaf code the table does
//! not cover), everything else by dbghelp (our PDB beside the executable,
//! exports for system DLLs).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    SYMBOL_INFOW, SYMOPT_DEFERRED_LOADS, SYMOPT_FAIL_CRITICAL_ERRORS, SYMOPT_NO_PROMPTS,
    SYMOPT_UNDNAME, SymFromAddrW, SymInitializeW, SymRefreshModuleList, SymSetOptions,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::modules::{Kind, Modules, own_base};
use super::sampler::{KERNEL, RUN, WAIT};
use super::{Options, Shared, Snapshot};

/// A named piece of code.
#[derive(Debug)]
pub(crate) struct Func {
    pub name: Arc<str>,
    pub kind: Kind,
    pub module: Arc<str>,
    /// The call-counting wrapper (not an entry point itself).
    pub wrapper: bool,
}

/// Names addresses, caching each.
pub(crate) struct Symbols {
    process: HANDLE,
    modules: Modules,
    cache: HashMap<u64, Arc<Func>>,
    module_names: HashMap<String, Arc<str>>,
}

const MAX_NAME: usize = 1024;

impl Symbols {
    pub fn new() -> Symbols {
        let mut process: HANDLE = std::ptr::null_mut();
        // SAFETY: a second handle to our own process, so dbghelp's session
        // is ours alone (std's backtraces use the pseudo-handle).
        let ok = unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                GetCurrentProcess(),
                GetCurrentProcess(),
                &mut process,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        } != 0;
        if ok {
            let mut path = [0u16; 520];
            // SAFETY: the buffer length is passed.
            let len = unsafe {
                GetModuleFileNameW(own_base() as _, path.as_mut_ptr(), path.len() as u32)
            } as usize;
            let dir_len = path[..len]
                .iter()
                .rposition(|&c| c == u16::from(b'\\'))
                .unwrap_or(0);
            let mut dir: Vec<u16> = path[..dir_len].to_vec();
            dir.push(0);
            // SAFETY: global options, then a session for our handle.
            unsafe {
                SymSetOptions(
                    SYMOPT_UNDNAME
                        | SYMOPT_DEFERRED_LOADS
                        | SYMOPT_FAIL_CRITICAL_ERRORS
                        | SYMOPT_NO_PROMPTS,
                );
                if SymInitializeW(process, dir.as_ptr(), 1) == 0 {
                    process = std::ptr::null_mut();
                }
            }
        } else {
            process = std::ptr::null_mut();
        }
        Symbols {
            process,
            modules: Modules::default(),
            cache: HashMap::new(),
            module_names: HashMap::new(),
        }
    }

    /// Picks up modules loaded since the last report.
    pub fn refresh(&mut self) {
        let modules = Modules::snapshot();
        if modules.generation != self.modules.generation || self.modules.iter().next().is_none() {
            if !self.process.is_null() {
                // SAFETY: our dbghelp session.
                unsafe { SymRefreshModuleList(self.process) };
            }
            self.modules = modules;
        }
    }

    fn module_name(&mut self, name: &str) -> Arc<str> {
        if let Some(n) = self.module_names.get(name) {
            return n.clone();
        }
        let n: Arc<str> = name.into();
        self.module_names.insert(name.to_owned(), n.clone());
        n
    }

    /// The function holding `address`.
    pub fn resolve(&mut self, address: u64) -> Arc<Func> {
        if let Some(f) = self.cache.get(&address) {
            return f.clone();
        }
        let wrapper = super::calls::wrapper_address() as u64;
        let a = address as usize;
        let func = match self.modules.find(a).cloned() {
            None => Func {
                name: "[generated code]".into(),
                kind: Kind::System,
                module: "[generated code]".into(),
                wrapper: false,
            },
            Some(m) => {
                let module = self.module_name(&m.name);
                let name = match m.kind {
                    Kind::Title => match m.function_start(a) {
                        Some(rva) => format!("{}!fn_{rva:x}", m.name),
                        None => format!("{}!nopdata_{:x}", m.name, (a - m.base) & !0x3F),
                    },
                    _ => match self.symbol(address) {
                        Some((sym, displacement)) if displacement < 0x10000 => {
                            format!("{}!{sym}", m.name)
                        }
                        _ => format!("{}+{:#x}", m.name, (a - m.base) & !0xFFF),
                    },
                };
                Func {
                    name: sanitize(&name).into(),
                    kind: m.kind,
                    module,
                    wrapper: m.kind == Kind::Victory
                        && address >= wrapper
                        && address < wrapper + 0x80,
                }
            }
        };
        let func = Arc::new(func);
        self.cache.insert(address, func.clone());
        func
    }

    fn symbol(&self, address: u64) -> Option<(String, u64)> {
        if self.process.is_null() {
            return None;
        }
        #[repr(C, align(8))]
        struct Buffer {
            info: SYMBOL_INFOW,
            name: [u16; MAX_NAME],
        }
        // SAFETY: zeroed is valid for both.
        let mut buffer: Box<Buffer> = Box::new(unsafe { std::mem::zeroed() });
        buffer.info.SizeOfStruct = size_of::<SYMBOL_INFOW>() as u32;
        buffer.info.MaxNameLen = MAX_NAME as u32;
        let mut displacement = 0u64;
        // SAFETY: our session; the buffer holds MaxNameLen characters
        // after the struct.
        let ok =
            unsafe { SymFromAddrW(self.process, address, &mut displacement, &mut buffer.info) };
        if ok == 0 {
            return None;
        }
        let len = (buffer.info.NameLen as usize).min(MAX_NAME);
        // SAFETY: `Name` starts the name, which runs on into `name`.
        let name = unsafe { std::slice::from_raw_parts(buffer.info.Name.as_ptr(), len) };
        Some((String::from_utf16_lossy(name), displacement))
    }
}

fn sanitize(name: &str) -> String {
    name.replace([';', '\n', '\r'], ":")
}

/// One thread's share.
#[derive(Debug, Clone, Default)]
pub struct ThreadRow {
    pub tid: u32,
    pub name: String,
    /// Running, in the kernel, waiting.
    pub samples: [u64; 3],
    pub cpu_ms: f64,
    pub suspends: u64,
    pub suspend_us: f64,
    pub ended: bool,
    /// On-CPU samples by where the innermost frame is: title, runtime,
    /// system.
    pub kinds: [u64; 3],
    pub top_self: Vec<(String, u64)>,
    pub entries: Vec<EntryRow>,
}

impl ThreadRow {
    pub fn cpu_samples(&self) -> u64 {
        self.samples[0] + self.samples[1]
    }
}

/// A function the title calls into (our runtime, or the host directly).
#[derive(Debug, Clone, Default)]
pub struct EntryRow {
    pub name: String,
    /// On-CPU samples with this entry anywhere on the stack.
    pub inclusive: u64,
    /// On-CPU samples inside it (no title frame further in).
    pub inside: u64,
    /// Waiting samples inside it.
    pub waiting: u64,
}

/// One wrapped import's counters over the profile.
#[derive(Debug, Clone)]
pub struct CallRow {
    pub name: String,
    pub calls: u64,
    pub ms: f64,
}

/// Everything the reports say.
#[derive(Debug, Clone, Default)]
pub struct Analysis {
    pub seconds: f64,
    pub hz: u32,
    pub ticks: u64,
    pub total_samples: u64,
    pub cpu_samples: u64,
    /// Share of one core the samplers were busy (waits for a thread to
    /// stop included).
    pub sampler_core: f64,
    /// Share of one core the samplers used.
    pub sampler_cpu: f64,
    pub sampler_us_per_tick: f64,
    pub faults: u32,
    pub overruns: u64,
    pub threads: Vec<ThreadRow>,
    /// On-CPU self samples per function.
    pub flat: Vec<(String, u64)>,
    /// Self samples per function, waits included.
    pub flat_all: Vec<(String, u64)>,
    pub by_module: Vec<(String, u64)>,
    pub inclusive_ours: Vec<(String, u64)>,
    pub inclusive_title: Vec<(String, u64)>,
    pub title_rvas: Vec<(String, u64)>,
    pub hle_entries: Vec<EntryRow>,
    pub host_entries: Vec<EntryRow>,
    pub calls: Vec<CallRow>,
    /// Distinct stacks by function: thread, function ids outermost first
    /// (into `names`), samples by state (running, kernel, waiting).
    pub stacks: Vec<(u32, Box<[u32]>, [u64; 3])>,
    pub names: Vec<Arc<str>>,
    /// Thread labels for the collapsed stacks: `name (tid)`.
    pub labels: HashMap<u32, String>,
}

fn sorted(map: HashMap<Arc<str>, u64>) -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = map.into_iter().map(|(k, n)| (k.to_string(), n)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v
}

fn sorted_entries(map: HashMap<Arc<str>, EntryRow>) -> Vec<EntryRow> {
    let mut v: Vec<EntryRow> = map.into_values().collect();
    v.sort_by(|a, b| {
        (b.inclusive + b.waiting)
            .cmp(&(a.inclusive + a.waiting))
            .then_with(|| a.name.cmp(&b.name))
    });
    v
}

#[derive(Default)]
struct PerThread {
    self_cpu: HashMap<Arc<str>, u64>,
    kinds: [u64; 3],
    entries: HashMap<Arc<str>, EntryRow>,
}

fn entry<'a>(map: &'a mut HashMap<Arc<str>, EntryRow>, name: &Arc<str>) -> &'a mut EntryRow {
    map.entry(name.clone()).or_insert_with(|| EntryRow {
        name: name.to_string(),
        ..EntryRow::default()
    })
}

pub(crate) fn analyze(shared: &Shared, snap: &Snapshot, symbols: &mut Symbols) -> Analysis {
    symbols.refresh();
    let mut flat = HashMap::new();
    let mut flat_all = HashMap::new();
    let mut by_module = HashMap::new();
    let mut incl_ours = HashMap::new();
    let mut incl_title = HashMap::new();
    let mut rvas = HashMap::new();
    let mut hle: HashMap<Arc<str>, EntryRow> = HashMap::new();
    let mut host: HashMap<Arc<str>, EntryRow> = HashMap::new();
    let mut by_stack: HashMap<(u32, Box<[u32]>), [u64; 3]> = HashMap::new();
    let mut name_ids: HashMap<Arc<str>, u32> = HashMap::new();
    let mut names: Vec<Arc<str>> = Vec::new();
    let mut path: Vec<u32> = Vec::with_capacity(128);
    let mut per: HashMap<u32, PerThread> = HashMap::new();
    let labels: HashMap<u32, String> = snap
        .threads
        .iter()
        .map(|(tid, t)| {
            let name = if t.name.is_empty() { "thread" } else { &t.name };
            (*tid, sanitize(&format!("{name} ({tid})")))
        })
        .collect();
    let mut funcs: Vec<Arc<Func>> = Vec::with_capacity(128);
    let (mut total, mut cpu_total) = (0u64, 0u64);
    for &((tid, sid, state), n) in &snap.counts {
        let n = u64::from(n);
        let Some(stack) = snap.stacks.get(sid as usize) else {
            continue;
        };
        if stack.is_empty() {
            continue;
        }
        funcs.clear();
        for (i, &pc) in stack.iter().enumerate() {
            // A return address is just past its call.
            funcs.push(symbols.resolve(if i == 0 { pc } else { pc.wrapping_sub(1) }));
        }
        let cpu = state != WAIT;
        total += n;
        let leaf = &funcs[0];
        *flat_all.entry(leaf.name.clone()).or_default() += n;
        let thread = per.entry(tid).or_default();
        if cpu {
            cpu_total += n;
            *flat.entry(leaf.name.clone()).or_default() += n;
            *by_module.entry(leaf.module.clone()).or_default() += n;
            *thread.self_cpu.entry(leaf.name.clone()).or_default() += n;
            thread.kinds[match leaf.kind {
                Kind::Title => 0,
                Kind::Victory => 1,
                Kind::System => 2,
            }] += n;
            if leaf.kind == Kind::Title {
                let at: Arc<str> =
                    format!("{}+{:#x}", leaf.module, rva_of(symbols, stack[0])).into();
                *rvas.entry(at).or_default() += n;
            }
            let mut seen: HashSet<Arc<str>> = HashSet::new();
            for f in &funcs {
                if seen.insert(f.name.clone()) {
                    match f.kind {
                        Kind::Victory => *incl_ours.entry(f.name.clone()).or_default() += n,
                        Kind::Title => *incl_title.entry(f.name.clone()).or_default() += n,
                        Kind::System => {}
                    }
                }
            }
        }
        // Calls from title code into ours or the host's: frame i called
        // from title frame i + 1 (past the counting wrapper).
        let mut seen: HashSet<Arc<str>> = HashSet::new();
        let mut title_inside = false;
        let mut innermost_done = false;
        for i in 0..funcs.len().saturating_sub(1) {
            let (callee, caller) = (&funcs[i], &funcs[i + 1]);
            if callee.kind == Kind::Title {
                title_inside = true;
                continue;
            }
            if caller.kind != Kind::Title {
                continue;
            }
            let target = if callee.wrapper && i > 0 {
                &funcs[i - 1]
            } else {
                callee
            };
            let map = if callee.kind == Kind::Victory {
                &mut hle
            } else {
                &mut host
            };
            let first = seen.insert(target.name.clone());
            let inside = !title_inside && !innermost_done;
            innermost_done = true;
            let row = entry(map, &target.name);
            if cpu && first {
                row.inclusive += n;
            }
            if inside {
                if cpu {
                    row.inside += n;
                } else {
                    row.waiting += n;
                }
                let row = entry(&mut thread.entries, &target.name);
                if cpu {
                    row.inside += n;
                } else {
                    row.waiting += n;
                }
            }
            if cpu && first {
                entry(&mut thread.entries, &target.name).inclusive += n;
            }
        }
        // Collapsed stacks: thread, then outermost to innermost.
        path.clear();
        for f in funcs.iter().rev() {
            let next = names.len() as u32;
            let id = *name_ids.entry(f.name.clone()).or_insert_with(|| {
                names.push(f.name.clone());
                next
            });
            path.push(id);
        }
        by_stack.entry((tid, path.as_slice().into())).or_default()[state as usize] += n;
    }

    let tsc = shared.tsc_hz;
    let mut threads: Vec<ThreadRow> = snap
        .threads
        .iter()
        .map(|(tid, t)| {
            let p = per.remove(tid).unwrap_or_default();
            let mut entries = sorted_entries(p.entries);
            entries.truncate(shared.opts.top);
            let mut top_self = sorted(p.self_cpu);
            top_self.truncate(shared.opts.top);
            ThreadRow {
                tid: *tid,
                name: t.name.clone(),
                samples: t.samples,
                cpu_ms: t.cycles as f64 / tsc * 1e3,
                suspends: t.suspends,
                suspend_us: if t.suspends == 0 {
                    0.0
                } else {
                    t.suspended_ticks as f64 / tsc * 1e6 / t.suspends as f64
                },
                ended: t.ended,
                kinds: p.kinds,
                top_self,
                entries,
            }
        })
        .collect();
    threads.sort_by(|a, b| {
        b.cpu_samples()
            .cmp(&a.cpu_samples())
            .then_with(|| b.samples[2].cmp(&a.samples[2]))
    });

    let seconds = shared.begin.elapsed().as_secs_f64();
    let mut calls: Vec<CallRow> = super::calls::sites()
        .into_iter()
        .map(|s| {
            let (c0, t0) = shared
                .calls_base
                .iter()
                .find(|b| std::ptr::eq(b.0, s))
                .map_or((0, 0), |b| (b.1, b.2));
            CallRow {
                name: format!("{}!{}", s.dll, s.symbol),
                calls: s.calls() - c0,
                ms: (s.ticks() - t0) as f64 / tsc * 1e3,
            }
        })
        .filter(|c| c.calls > 0)
        .collect();
    calls.sort_by(|a, b| b.ms.total_cmp(&a.ms));

    let mut stacks: Vec<(u32, Box<[u32]>, [u64; 3])> = by_stack
        .into_iter()
        .map(|((tid, path), n)| (tid, path, n))
        .collect();
    stacks.sort_unstable_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    Analysis {
        seconds,
        hz: shared.opts.hz,
        ticks: snap.ticks,
        total_samples: total,
        cpu_samples: cpu_total,
        sampler_core: snap.sampler_ticks as f64 / tsc / seconds.max(1e-9),
        sampler_cpu: snap.sampler_cycles as f64 / tsc / seconds.max(1e-9),
        sampler_us_per_tick: if snap.ticks == 0 {
            0.0
        } else {
            snap.sampler_ticks as f64 / tsc * 1e6 / snap.ticks as f64
        },
        faults: shared.faults.load(Ordering::SeqCst),
        overruns: shared.overruns.load(Ordering::Relaxed),
        threads,
        flat: sorted(flat),
        flat_all: sorted(flat_all),
        by_module: sorted(by_module),
        inclusive_ours: sorted(incl_ours),
        inclusive_title: sorted(incl_title),
        title_rvas: sorted(rvas),
        hle_entries: sorted_entries(hle),
        host_entries: sorted_entries(host),
        calls,
        stacks,
        names,
        labels,
    }
}

fn rva_of(symbols: &Symbols, address: u64) -> usize {
    symbols
        .modules
        .find(address as usize)
        .map_or(address as usize, |m| address as usize - m.base)
}

fn pct(n: u64, of: u64) -> f64 {
    if of == 0 {
        0.0
    } else {
        n as f64 * 100.0 / of as f64
    }
}

fn table(out: &mut String, title: &str, rows: &[(String, u64)], of: u64, top: usize) {
    let _ = writeln!(out, "\n{title}\n  {:>8} {:>6}  function", "samples", "%");
    for (name, n) in rows.iter().take(top) {
        let _ = writeln!(out, "  {n:>8} {:>6.2}  {name}", pct(*n, of));
    }
}

fn entries(out: &mut String, title: &str, rows: &[EntryRow], of: u64, top: usize) {
    let _ = writeln!(
        out,
        "\n{title}\n  {:>8} {:>6} {:>8} {:>6} {:>8}  function",
        "incl", "%", "inside", "%", "waiting"
    );
    for r in rows.iter().take(top) {
        let _ = writeln!(
            out,
            "  {:>8} {:>6.2} {:>8} {:>6.2} {:>8}  {}",
            r.inclusive,
            pct(r.inclusive, of),
            r.inside,
            pct(r.inside, of),
            r.waiting,
            r.name
        );
    }
}

fn calls_table(out: &mut String, a: &Analysis, top: usize) {
    let _ = writeln!(
        out,
        "\nper-import calls (title -> wrapped import), by total time\n  {:>10} {:>9} {:>9} {:>10} {:>8}  import",
        "calls", "calls/s", "total ms", "avg us", "ms/s"
    );
    for c in a.calls.iter().take(top) {
        let _ = writeln!(
            out,
            "  {:>10} {:>9.0} {:>9.1} {:>10.2} {:>8.2}  {}",
            c.calls,
            c.calls as f64 / a.seconds.max(1e-9),
            c.ms,
            c.ms * 1e3 / c.calls.max(1) as f64,
            c.ms / a.seconds.max(1e-9),
            c.name
        );
    }
}

fn header(out: &mut String, a: &Analysis) {
    let _ = writeln!(
        out,
        "VIctory profile: {:.1} s at {} Hz ({} ticks, {:.0} ticks/s, {} overrun)",
        a.seconds,
        a.hz,
        a.ticks,
        a.ticks as f64 / a.seconds.max(1e-9),
        a.overruns
    );
    let _ = writeln!(
        out,
        "samples: {} ({} on-CPU, {} waiting)",
        a.total_samples,
        a.cpu_samples,
        a.total_samples - a.cpu_samples
    );
    let _ = writeln!(
        out,
        "sampler: busy {:.1}% of one core, using {:.1}% of one core's CPU ({:.0} us per tick); {} faults recovered",
        a.sampler_core * 100.0,
        a.sampler_cpu * 100.0,
        a.sampler_us_per_tick,
        a.faults
    );
    let _ = writeln!(
        out,
        "on-CPU = running user code or busy in a system call; waiting = in a system call and\n\
         idle since the previous tick. 'samples' / ticks = share of one core.\n\
         incl = on-CPU samples with the function on the stack; inside = with no title frame\n\
         further in (time spent in our code on the title's behalf); waiting = blocked inside."
    );
}

fn threads_table(out: &mut String, a: &Analysis) {
    let _ = writeln!(
        out,
        "\nthreads (by on-CPU samples; susp% = share of the thread's time we held it suspended)\n  {:>6} {:>6} {:>7} {:>7} {:>7} {:>9} {:>6} {:>6} {:>6} {:>8} {:>7} {:>6}  name",
        "tid",
        "core%",
        "run",
        "kernel",
        "wait",
        "cpu ms",
        "title%",
        "ours%",
        "sys%",
        "suspends",
        "susp us",
        "susp%"
    );
    for t in &a.threads {
        let cpu = t.cpu_samples();
        let _ = writeln!(
            out,
            "  {:>6} {:>6.1} {:>7} {:>7} {:>7} {:>9.0} {:>6.1} {:>6.1} {:>6.1} {:>8} {:>7.1} {:>6.2}  {}{}",
            t.tid,
            pct(cpu, a.ticks),
            t.samples[0],
            t.samples[1],
            t.samples[2],
            t.cpu_ms,
            pct(t.kinds[0], cpu),
            pct(t.kinds[1], cpu),
            pct(t.kinds[2], cpu),
            t.suspends,
            t.suspend_us,
            t.suspends as f64 * t.suspend_us / 1e4 / a.seconds.max(1e-9),
            t.name,
            if t.ended { " (ended)" } else { "" }
        );
    }
}

pub(crate) fn write(a: &Analysis, opts: &Options) -> std::io::Result<()> {
    let top = opts.top;
    let dir = &opts.out;
    std::fs::create_dir_all(dir)?;

    let mut s = String::new();
    header(&mut s, a);
    threads_table(&mut s, a);
    table(
        &mut s,
        "top functions, self, on-CPU, all threads",
        &a.flat,
        a.cpu_samples,
        40,
    );
    entries(
        &mut s,
        "title -> runtime entry points (on-CPU samples; waiting samples)",
        &a.hle_entries,
        a.cpu_samples,
        30,
    );
    entries(
        &mut s,
        "title -> host direct calls",
        &a.host_entries,
        a.cpu_samples,
        15,
    );
    calls_table(&mut s, a, 30);
    save(dir, "summary.txt", &s)?;

    let mut s = String::new();
    header(&mut s, a);
    table(
        &mut s,
        "self, on-CPU, all threads",
        &a.flat,
        a.cpu_samples,
        top,
    );
    table(
        &mut s,
        "self by module, on-CPU",
        &a.by_module,
        a.cpu_samples,
        top,
    );
    table(
        &mut s,
        "self, waits included, all threads",
        &a.flat_all,
        a.total_samples,
        top,
    );
    save(dir, "flat.txt", &s)?;

    let mut s = String::new();
    header(&mut s, a);
    table(
        &mut s,
        "our functions, inclusive, on-CPU",
        &a.inclusive_ours,
        a.cpu_samples,
        top * 2,
    );
    entries(
        &mut s,
        "title -> runtime entry points",
        &a.hle_entries,
        a.cpu_samples,
        top * 2,
    );
    entries(
        &mut s,
        "title -> host direct calls",
        &a.host_entries,
        a.cpu_samples,
        top,
    );
    save(dir, "inclusive.txt", &s)?;

    let mut s = String::new();
    header(&mut s, a);
    let title_self: Vec<(String, u64)> = a
        .flat
        .iter()
        .filter(|(n, _)| a.inclusive_title.iter().any(|(t, _)| t == n))
        .cloned()
        .collect();
    table(
        &mut s,
        "title functions, self, on-CPU",
        &title_self,
        a.cpu_samples,
        top * 2,
    );
    table(
        &mut s,
        "title functions, inclusive, on-CPU",
        &a.inclusive_title,
        a.cpu_samples,
        top * 2,
    );
    table(
        &mut s,
        "title instructions (exact RVA of the innermost frame), on-CPU",
        &a.title_rvas,
        a.cpu_samples,
        top * 2,
    );
    save(dir, "title.txt", &s)?;

    let mut s = String::new();
    header(&mut s, a);
    threads_table(&mut s, a);
    for t in a
        .threads
        .iter()
        .filter(|t| t.cpu_samples() + t.samples[2] > 0)
        .take(32)
    {
        let cpu = t.cpu_samples();
        let _ = writeln!(
            s,
            "\n==== {} ({}): {:.1}% of a core on-CPU, {} waiting samples",
            t.name,
            t.tid,
            pct(cpu, a.ticks),
            t.samples[2]
        );
        table(&mut s, "self, on-CPU", &t.top_self, cpu, 25);
        entries(
            &mut s,
            "entry points called from title code",
            &t.entries,
            cpu,
            25,
        );
    }
    save(dir, "threads.txt", &s)?;

    let mut s = String::new();
    calls_table(&mut s, a, usize::MAX);
    save(dir, "calls.txt", &s)?;

    collapsed(a, dir)
}

/// The stacks for flame graph tools (`inferno-flamegraph`, `flamegraph.pl`,
/// speedscope): one line per distinct stack, thread first, then outermost
/// to innermost function, then the sample count. `stacks-cpu` has on-CPU
/// samples; `stacks-all` waits too, marked by a last `[waiting]` (or
/// `[kernel]`: busy in a system call) frame.
fn collapsed(a: &Analysis, dir: &Path) -> std::io::Result<()> {
    use std::io::Write as _;
    let open = |name: &str| -> std::io::Result<_> {
        Ok(std::io::BufWriter::new(std::fs::File::create(
            dir.join(format!("{name}.tmp")),
        )?))
    };
    let (mut cpu, mut all) = (open("stacks-cpu.collapsed")?, open("stacks-all.collapsed")?);
    let mut line = String::new();
    for (tid, path, n) in &a.stacks {
        line.clear();
        line.push_str(a.labels.get(tid).map_or("thread", String::as_str));
        for &id in path.iter() {
            line.push(';');
            line.push_str(&a.names[id as usize]);
        }
        if n[0] + n[1] > 0 {
            writeln!(cpu, "{line} {}", n[0] + n[1])?;
        }
        for (state, suffix) in [(RUN, ""), (KERNEL, ";[kernel]"), (WAIT, ";[waiting]")] {
            if n[state as usize] > 0 {
                writeln!(all, "{line}{suffix} {}", n[state as usize])?;
            }
        }
    }
    for (file, w) in [("stacks-cpu.collapsed", cpu), ("stacks-all.collapsed", all)] {
        drop(w.into_inner().map_err(|e| e.into_error())?);
        std::fs::rename(dir.join(format!("{file}.tmp")), dir.join(file))?;
    }
    Ok(())
}

/// Writes through a temporary file, so a reader never sees half a report.
fn save(dir: &Path, name: &str, text: &str) -> std::io::Result<()> {
    let tmp = dir.join(format!("{name}.tmp"));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, dir.join(name))
}
