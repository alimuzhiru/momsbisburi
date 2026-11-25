//! The profiler on a stand-in title (tests/fixtures/hle-probe): its calls
//! into a runtime function are counted and timed by the call wrapper, and
//! samples taken inside that function are attributed to it as an entry
//! point called from title code.
#![cfg(all(windows, feature = "diagnostics"))]

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use victory_loader::profile::{Options, start};
use victory_loader::{ImportResolver, Provenance, Resolution, UnimplementedPolicy, prepare};
use victory_pe::ImportSymbol;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

fn build_probe() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let manifest = root.join("tests/fixtures/hle-probe/Cargo.toml");
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("hle-probe");
    let status = Command::new(env!("CARGO"))
        .args(["build", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target)
        .status()
        .expect("running cargo");
    assert!(status.success(), "building hle-probe failed");
    target.join("debug").join("hle_probe.dll")
}

/// A runtime function that takes about 200 us of CPU per call.
#[inline(never)]
extern "system" fn slow_runtime_call() -> i32 {
    let until = Instant::now() + Duration::from_micros(200);
    let mut x = 1u64;
    while Instant::now() < until {
        for _ in 0..64 {
            x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(7));
        }
    }
    std::hint::black_box(x);
    0x1234
}

struct Resolver;

impl ImportResolver for Resolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let ImportSymbol::Name { name, .. } = symbol else {
            return Resolution::Missing;
        };
        if dll.eq_ignore_ascii_case("xgameruntime.dll") && name == "XGameRuntimeInitialize" {
            return Resolution::Found {
                address: slow_runtime_call as *const () as usize,
                provenance: Provenance::Hle,
            };
        }
        let (Ok(d), Ok(n)) = (CString::new(dll), CString::new(name.as_str())) else {
            return Resolution::Missing;
        };
        // SAFETY: NUL-terminated names; system DLLs into the test process.
        let found = unsafe {
            let module = LoadLibraryA(d.as_ptr().cast());
            if module.is_null() {
                None
            } else {
                GetProcAddress(module, n.as_ptr().cast()).map(|f| f as *const () as usize)
            }
        };
        found.map_or(Resolution::Missing, |address| Resolution::Found {
            address,
            provenance: Provenance::Host,
        })
    }
}

#[test]
fn title_calls_into_the_runtime_are_counted_and_attributed() {
    // Before binding: the wrapper is chosen then. This binary has one test.
    // SAFETY: no other thread reads the environment yet.
    unsafe { std::env::set_var("VICTORY_PROFILE", std::env::temp_dir()) };
    let original = std::fs::read(build_probe()).unwrap();
    let prepared = prepare(&original).unwrap();
    let cache = tempfile::tempdir().unwrap();
    let image = victory_loader::load(&prepared, cache.path()).unwrap();
    victory_loader::profile::name_image(image.base(), "probe-title.dll");
    image
        .bind_imports(&Resolver, UnimplementedPolicy::ReturnZero)
        .unwrap();
    let init = image.export("probe_xgameruntime_init").unwrap();
    // SAFETY: the fixture's signature; its imports are bound.
    let init: extern "system" fn() -> i32 = unsafe { std::mem::transmute(init) };
    assert_eq!(init(), 0x1234, "the wrapper forwards the result");

    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let title = std::thread::Builder::new()
        .name("title-thread".into())
        .spawn(move || {
            let mut calls = 0u64;
            while !flag.load(Ordering::Relaxed) {
                assert_eq!(init(), 0x1234);
                calls += 1;
            }
            calls
        })
        .unwrap();

    let out = tempfile::tempdir().unwrap();
    let session = start(Options::new(out.path().to_owned()));
    std::thread::sleep(Duration::from_millis(1500));
    let analysis = session.stop().unwrap();
    stop.store(true, Ordering::SeqCst);
    let calls = title.join().unwrap();

    let row = analysis
        .calls
        .iter()
        .find(|c| {
            c.name == "XGameRuntime.dll!XGameRuntimeInitialize"
                || c.name
                    .eq_ignore_ascii_case("xgameruntime.dll!XGameRuntimeInitialize")
        })
        .unwrap_or_else(|| panic!("{:?}", analysis.calls));
    assert!(
        row.calls > 1000 && row.calls <= calls + 1,
        "{row:?} of {calls}"
    );
    let avg_us = row.ms * 1e3 / row.calls as f64;
    assert!((150.0..2000.0).contains(&avg_us), "{avg_us} us per call");

    let entry = analysis
        .hle_entries
        .iter()
        .find(|e| e.name.ends_with("slow_runtime_call"))
        .unwrap_or_else(|| panic!("{:#?}", analysis.hle_entries));
    let thread = analysis
        .threads
        .iter()
        .find(|t| t.name == "title-thread")
        .unwrap();
    // Nearly all of the title thread's time is inside the runtime call.
    assert!(
        entry.inside as f64 > 0.8 * thread.cpu_samples() as f64,
        "{entry:?} of {thread:?}"
    );
    assert!(
        analysis
            .inclusive_title
            .iter()
            .any(|(name, _)| name.starts_with("probe-title.dll!fn_")),
        "{:?}",
        analysis.inclusive_title
    );
    let summary = std::fs::read_to_string(out.path().join("summary.txt")).unwrap();
    eprintln!("{summary}");
    let collapsed = std::fs::read_to_string(out.path().join("stacks-cpu.collapsed")).unwrap();
    assert!(
        collapsed
            .lines()
            .any(|l| l.contains("probe-title.dll!fn_") && l.contains("victory_profile_wrapper")),
        "title -> wrapper -> runtime stacks"
    );
}
