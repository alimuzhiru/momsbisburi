//! The stats overlay, ported from the Neptune build (`nep2-src`, branch `play-nep`): a small
//! rounded, translucent panel at the top left of every presented frame with the frame rate (big),
//! the frame time, the last thirty seconds' highest, lowest and mean frame rate, draws per frame,
//! a frame's CPU and GPU time, system CPU load, GPU busy share, RAM, video memory, the CPU and GPU
//! names and the build (the short git commit).
//!
//! `VICTORY_OVERLAY=0`: off. F10 shows and hides it, F12 asks for a screenshot ([`crate::screenshot`]);
//! both only while one of this process's windows is in front.
//!
//! A thread of its own samples the machine and draws the panel twice a second, with GDI as a glyph
//! rasteriser into a premultiplied RGBA bitmap ([`render`]), as the Neptune overlay did. Neptune
//! showed that bitmap in a topmost layered window; here [`Painter`] blends it over the swap chain's
//! buffer in the present path, after everything else (the title's planes, the composed interface),
//! so a frame costs one small draw and two barriers, plus a copy of the panel's pixels into the
//! card's memory when they changed. With DLSS Frame Generation it is drawn on our present and is
//! not in the colour without the interface that is tagged for it (`docs/dlss.md`), so generated
//! frames do not warp it.
//!
//! GPU %: the share of the frame time the host's direct queue had work of ours on it, from the
//! card's clock in `host.rs` (`CARD_CLOCK_US`: a fence signalled behind every send, whose idle
//! stretches are timed), not the submitting thread's waits (which Neptune showed as "GPU"). Only
//! when that clock is not running: the Windows GPU-engine counter (3D engines) of this process.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3};
use windows_sys::Win32::Foundation::{FILETIME, HWND, RECT, SIZE};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId, GetSystemTimes};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
use windows_sys::Win32::UI::WindowsAndMessaging::{GetClientRect, GetForegroundWindow, GetWindowThreadProcessId, IsIconic, IsWindow};

use crate::pixels::{Bitmap, short_cpu, short_gpu};

/// "None" in the atomics below.
const NONE: u64 = u64::MAX;

/// Frames per second, ms per frame and draws per frame, times 100, from the present path's
/// one-second meter; then GPU busy percent and a frame's CPU and GPU ms, times 100 (or [`NONE`]).
static FRAME_X100: [AtomicU64; 6] =
    [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(NONE), AtomicU64::new(NONE), AtomicU64::new(NONE)];
/// The meter's last thirty frame rates (one a second).
static RATES: Mutex<std::collections::VecDeque<f64>> = Mutex::new(std::collections::VecDeque::new());
static VISIBLE: AtomicBool = AtomicBool::new(true);
/// Whether the overlay runs at all (its thread was started).
static RUNNING: AtomicBool = AtomicBool::new(false);
/// The height of the swap chain's buffers, for the panel's size.
static BACK_H: AtomicU32 = AtomicU32::new(0);
/// The newest panel (none while hidden) with its gap to the picture's corner, and how many were
/// published.
static PANEL: Mutex<Option<(Arc<Bitmap>, u32)>> = Mutex::new(None);
static PANELS: AtomicU64 = AtomicU64::new(0);

const VK_F10: i32 = 0x79;
const VK_F12: i32 = 0x7B;
/// How often the panel is drawn again, and the keys looked at.
const REFRESH: Duration = Duration::from_millis(500);
const KEYS: Duration = Duration::from_millis(40);

/// What the present path's meter measured over its last second.
pub(crate) struct Frame {
    pub fps: f64,
    pub ms: f64,
    pub draws: f64,
    /// The direct queue's busy share of the frame time, percent (none: not measured).
    pub gpu_busy: Option<f64>,
    /// Of a frame: ms the submitting thread worked, and ms the direct queue was busy.
    pub cpu_ms: Option<f64>,
    pub gpu_ms: Option<f64>,
}

/// Called once a second by the present path's meter.
pub(crate) fn set_frame(f: Frame) {
    let x100 = |v: f64| (v.max(0.0) * 100.0) as u64;
    let opt = |v: Option<f64>| v.filter(|v| v.is_finite()).map_or(NONE, x100);
    for (i, v) in [x100(f.fps), x100(f.ms), x100(f.draws), opt(f.gpu_busy), opt(f.cpu_ms), opt(f.gpu_ms)].into_iter().enumerate() {
        FRAME_X100[i].store(v, Ordering::Relaxed);
    }
    let mut rates = RATES.lock().unwrap_or_else(|e| e.into_inner());
    rates.push_back(f.fps);
    while rates.len() > 30 {
        rates.pop_front();
    }
}

fn frame_value(i: usize) -> Option<f64> {
    let v = FRAME_X100[i].load(Ordering::Relaxed);
    (v != NONE).then(|| v as f64 / 100.0)
}

/// The highest, lowest and mean of the last thirty seconds' frame rates (none before there are two).
fn half_minute() -> Option<(f64, f64, f64)> {
    let rates = RATES.lock().unwrap_or_else(|e| e.into_inner());
    (rates.len() >= 2).then(|| {
        let (high, low) = rates.iter().fold((f64::MIN, f64::MAX), |(h, l), &r| (h.max(r), l.min(r)));
        (high, low, rates.iter().sum::<f64>() / rates.len() as f64)
    })
}

/// What the panel shows.
#[derive(Clone, Default)]
pub(crate) struct Stats {
    fps: f64,
    ms: f64,
    /// System CPU load, percent.
    cpu: f64,
    /// GPU busy, percent.
    gpu: Option<f64>,
    /// A frame's CPU and GPU time, ms.
    frame_cpu_gpu: Option<(f64, f64)>,
    /// This process's working set, system memory used and total, in GB.
    ram: (f64, f64, f64),
    /// Video memory used and budget, in GB.
    vram: Option<(f64, f64)>,
    cpu_name: String,
    gpu_name: String,
    /// Draws per frame.
    draws: f64,
    half_minute: Option<(f64, f64, f64)>,
    /// With frame generation asked for: its row's value.
    framegen: Option<String>,
    /// With the memory governor on: its row's value.
    mem: Option<String>,
}

/// Starts the overlay thread for the game window `hwnd` (the first call only), unless
/// `VICTORY_OVERLAY=0`.
pub(crate) fn start(hwnd: windows::Win32::Foundation::HWND, adapter: Option<IDXGIAdapter3>) {
    static ONCE: Once = Once::new();
    if std::env::var_os("VICTORY_OVERLAY").is_some_and(|v| v == "0") {
        return;
    }
    let game = hwnd.0 as usize;
    ONCE.call_once(|| {
        let adapter = adapter.map(Shared);
        let spawned = std::thread::Builder::new().name("victory-overlay".into()).spawn(move || run(game as HWND, adapter.map(|a| a.0)));
        match spawned {
            Ok(_) => RUNNING.store(true, Ordering::Relaxed),
            Err(e) => tracing::warn!(error = %e, "overlay thread not started"),
        }
    });
}

/// The adapter, handed to the overlay's thread (DXGI objects are free-threaded).
struct Shared(IDXGIAdapter3);
// SAFETY: DXGI adapters may be used from any thread.
unsafe impl Send for Shared {}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn ft(t: FILETIME) -> u64 {
    u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)
}

/// System CPU load since the last call, in percent.
struct Cpu(u64, u64);
impl Cpu {
    fn read() -> (u64, u64) {
        let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut idle, mut kernel, mut user) = (z, z, z);
        // SAFETY: plain out-parameters.
        unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
        // Kernel time includes idle.
        (ft(idle), ft(kernel) + ft(user))
    }
    fn percent(&mut self) -> f64 {
        let (idle, total) = Cpu::read();
        let (di, dt) = (idle.saturating_sub(self.0), total.saturating_sub(self.1));
        *self = Cpu(idle, total);
        if dt == 0 { 0.0 } else { (dt - di.min(dt)) as f64 * 100.0 / dt as f64 }
    }
}

/// The fallback for GPU %: this process's load of the 3D engines (the Windows GPU-engine
/// performance counter, English names so any Windows language works), summed over its instances.
struct Gpu3d(*mut std::ffi::c_void, *mut std::ffi::c_void);
impl Gpu3d {
    fn new() -> Option<Self> {
        use windows_sys::Win32::System::Performance::*;
        // SAFETY: a plain query.
        let pid = unsafe { GetCurrentProcessId() };
        let (mut query, mut counter) = (std::ptr::null_mut(), std::ptr::null_mut());
        let path = wide(&format!(r"\GPU Engine(pid_{pid}_*engtype_3D)\Utilization Percentage"));
        // SAFETY: out handles and a NUL-terminated path.
        unsafe {
            if PdhOpenQueryW(std::ptr::null(), 0, &mut query) != 0 {
                return None;
            }
            if PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) != 0 {
                PdhCloseQuery(query);
                return None;
            }
            PdhCollectQueryData(query);
        }
        Some(Gpu3d(query, counter))
    }
    fn percent(&self) -> Option<f64> {
        use windows_sys::Win32::System::Performance::*;
        // SAFETY: the sizing call, then a buffer of the size it named (8-aligned).
        unsafe {
            if PdhCollectQueryData(self.0) != 0 {
                return None;
            }
            let (mut size, mut count) = (0u32, 0u32);
            PdhGetFormattedCounterArrayW(self.1, PDH_FMT_DOUBLE, &mut size, &mut count, std::ptr::null_mut());
            if size == 0 {
                return None;
            }
            let mut buf = vec![0u64; (size as usize).div_ceil(8)];
            let items = buf.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            if PdhGetFormattedCounterArrayW(self.1, PDH_FMT_DOUBLE, &mut size, &mut count, items) != 0 {
                return None;
            }
            let sum = (0..count as usize)
                .map(|i| &*items.add(i))
                .filter(|item| item.FmtValue.CStatus == 0 || item.FmtValue.CStatus == 1)
                .map(|item| item.FmtValue.Anonymous.doubleValue)
                .sum::<f64>();
            Some(sum.clamp(0.0, 100.0))
        }
    }
}

impl Drop for Gpu3d {
    fn drop(&mut self) {
        // SAFETY: the query this value opened.
        unsafe { windows_sys::Win32::System::Performance::PdhCloseQuery(self.0) };
    }
}

fn cpu_name() -> String {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let key = wide(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
    let value = wide("ProcessorNameString");
    let mut buf = [0u16; 128];
    let mut bytes = std::mem::size_of_val(&buf) as u32;
    // SAFETY: a buffer of the size passed.
    let rc = unsafe {
        RegGetValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), value.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), buf.as_mut_ptr().cast(), &mut bytes)
    };
    if rc != 0 {
        return "CPU".into();
    }
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len]).trim().to_string()
}

const GB: f64 = 1024.0 * 1024.0 * 1024.0;

/// The machine's figures now. `fallback`: made at the first sample the meter has no GPU busy
/// share for (the card's clock is not running).
fn sample(cpu: &mut Cpu, fallback: &mut Option<Option<Gpu3d>>, adapter: Option<&IDXGIAdapter3>, names: &(String, String)) -> Stats {
    // SAFETY: plain structs filled by the calls.
    let (working, used, total) = unsafe {
        let mut pm = std::mem::zeroed::<PROCESS_MEMORY_COUNTERS_EX>();
        pm.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        GetProcessMemoryInfo(GetCurrentProcess(), std::ptr::from_mut(&mut pm).cast(), pm.cb);
        let mut ms = std::mem::zeroed::<MEMORYSTATUSEX>();
        ms.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        GlobalMemoryStatusEx(&mut ms);
        (pm.WorkingSetSize as f64, (ms.ullTotalPhys - ms.ullAvailPhys) as f64, ms.ullTotalPhys as f64)
    };
    let mut vram = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: a plain query filling our struct.
    let vram = match adapter.map(|a| unsafe { a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut vram) }) {
        Some(Ok(())) => Some((vram.CurrentUsage as f64 / GB, vram.Budget as f64 / GB)),
        _ => None,
    };
    // (Nothing before the meter's first second.)
    let metered = !RATES.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
    let gpu = metered
        .then(|| frame_value(3).map(|g| g.min(100.0)).or_else(|| fallback.get_or_insert_with(Gpu3d::new).as_ref().and_then(Gpu3d::percent)))
        .flatten();
    Stats {
        fps: frame_value(0).unwrap_or(0.0),
        ms: frame_value(1).unwrap_or(0.0),
        draws: frame_value(2).unwrap_or(0.0),
        half_minute: half_minute(),
        cpu: cpu.percent(),
        gpu,
        frame_cpu_gpu: frame_value(4).zip(frame_value(5)),
        ram: (working / GB, used / GB, total / GB),
        vram,
        cpu_name: names.0.clone(),
        gpu_name: names.1.clone(),
        framegen: crate::streamline::framegen_window().map(|w| w.overlay_text()),
        mem: crate::governor::overlay_text(),
    }
}

/// Whether a window of this process is in front.
fn ours_in_front() -> bool {
    let mut pid = 0u32;
    // SAFETY: plain queries.
    unsafe {
        let front = GetForegroundWindow();
        GetWindowThreadProcessId(front, &mut pid);
        !front.is_null() && pid == GetCurrentProcessId()
    }
}

/// The panel's scale on screen for a window `h` pixels tall (the design is made for 1080).
fn scale(h: usize) -> f32 {
    (h as f32 / 1080.0).clamp(0.75, 4.0)
}

/// The panel's scale in the swap chain's pixels: as on screen for a window whose client area is
/// `client_h` tall, showing buffers `back_h` tall (stretched to the window).
fn back_scale(client_h: usize, back_h: usize) -> f32 {
    let client_h = if client_h == 0 { back_h } else { client_h };
    scale(client_h) * back_h.max(1) as f32 / client_h.max(1) as f32
}

/// The gap between the panel and the picture's corner, at scale `s`.
fn margin(s: f32) -> u32 {
    (8.0 * s).round() as u32
}

const FACE: &str = "Segoe UI";
const BG: [u8; 3] = [12, 13, 16];
const DIM: [u8; 3] = [140, 146, 158];
const DIMMER: [u8; 3] = [104, 110, 122];
const WHITE: [u8; 3] = [240, 242, 246];
/// Font slots: big number, semibold value, regular row, small hardware line.
const BIG: usize = 0;
const VALUE: usize = 1;
const ROW: usize = 2;
const SMALL: usize = 3;

/// GDI as a glyph rasteriser only: each run is drawn white on black into a scratch DIB, and its
/// grey level becomes the coverage the pure canvas blends in the run's colour.
struct Gdi {
    dc: HDC,
    fonts: [HFONT; 4],
    /// Ascent of each font, in pixels.
    ascent: [i32; 4],
}

impl Gdi {
    fn new(s: f32) -> Option<Gdi> {
        let face = wide(FACE);
        let make = |px: f32, weight: i32| {
            // SAFETY: a plain font creation.
            unsafe { CreateFontW(-(px * s).round() as i32, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, ANTIALIASED_QUALITY as u32, 0, face.as_ptr()) }
        };
        // SAFETY: a memory DC compatible with the screen.
        let dc = unsafe { CreateCompatibleDC(std::ptr::null_mut()) };
        let fonts = [make(34.0, 600), make(15.0, 600), make(14.0, 400), make(12.5, 400)];
        let mut g = Gdi { dc, fonts, ascent: [0; 4] };
        if dc.is_null() || fonts.iter().any(|f| f.is_null()) {
            return None; // Drop frees what exists.
        }
        for i in 0..4 {
            // SAFETY: live DC and font; a plain struct filled by the call.
            unsafe {
                SelectObject(dc, g.fonts[i]);
                let mut tm = std::mem::zeroed::<TEXTMETRICW>();
                GetTextMetricsW(dc, &mut tm);
                g.ascent[i] = tm.tmAscent;
            }
        }
        Some(g)
    }

    fn measure(&self, font: usize, text: &str) -> (i32, i32) {
        let t: Vec<u16> = text.encode_utf16().collect();
        let mut size = SIZE { cx: 0, cy: 0 };
        // SAFETY: live DC and font, a slice and its length.
        unsafe {
            SelectObject(self.dc, self.fonts[font]);
            GetTextExtentPoint32W(self.dc, t.as_ptr(), t.len() as i32, &mut size);
        }
        (size.cx, size.cy)
    }

    /// Draws `text` with its top-left at (x, y) in `rgb`.
    fn draw(&self, canvas: &mut Bitmap, font: usize, text: &str, x: i32, y: i32, rgb: [u8; 3]) {
        let t: Vec<u16> = text.encode_utf16().collect();
        let (w, h) = self.measure(font, text);
        let (w, h) = (w + 2, h);
        if w <= 2 || h <= 0 {
            return;
        }
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [RGBQUAD { rgbBlue: 0, rgbGreen: 0, rgbRed: 0, rgbReserved: 0 }],
        };
        let mut bits = std::ptr::null_mut();
        // SAFETY: a DIB section of w x h x 4 bytes (zeroed: black) selected for the text, read after
        // GdiFlush, and freed here.
        unsafe {
            let dib = CreateDIBSection(self.dc, &info, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
            if dib.is_null() || bits.is_null() {
                return;
            }
            let old = SelectObject(self.dc, dib);
            SelectObject(self.dc, self.fonts[font]);
            SetBkMode(self.dc, TRANSPARENT as i32);
            SetTextColor(self.dc, 0x00ff_ffff);
            TextOutW(self.dc, 0, 0, t.as_ptr(), t.len() as i32);
            GdiFlush();
            let grey = std::slice::from_raw_parts(bits.cast::<u8>(), (w * h) as usize * 4);
            for row in 0..h {
                for col in 0..w {
                    let (px, py) = (x + col, y + row);
                    if px >= 0 && py >= 0 {
                        // Green channel: grey-scale anti-aliasing leaves all three equal.
                        canvas.over(px as usize, py as usize, rgb, u32::from(grey[((row * w + col) * 4 + 1) as usize]));
                    }
                }
            }
            SelectObject(self.dc, old);
            DeleteObject(dib);
        }
    }
}

impl Drop for Gdi {
    fn drop(&mut self) {
        // SAFETY: objects this value made.
        unsafe {
            for f in self.fonts {
                if !f.is_null() {
                    DeleteObject(f);
                }
            }
            if !self.dc.is_null() {
                DeleteDC(self.dc);
            }
        }
    }
}

fn fps_colour(fps: f64) -> [u8; 3] {
    if fps >= 55.0 {
        [96, 220, 130]
    } else if fps >= 30.0 {
        [250, 204, 70]
    } else {
        [255, 98, 88]
    }
}

/// The build: the short git commit it was made from.
fn build() -> &'static str {
    option_env!("VICTORY_BUILD").unwrap_or("?")
}

/// The panel's rows: label and value.
fn rows(stats: &Stats) -> Vec<(&'static str, String)> {
    let pct = |p: f64| format!("{p:.0}%");
    let rate = |r: f64| if r < 10.0 { format!("{r:.1} fps") } else { format!("{r:.0} fps") };
    let mut rows = vec![
        ("30 s high", stats.half_minute.map_or("...".into(), |(high, _, _)| rate(high))),
        ("30 s low", stats.half_minute.map_or("...".into(), |(_, low, _)| rate(low))),
        ("30 s avg", stats.half_minute.map_or("...".into(), |(_, _, mean)| format!("{mean:.1} fps"))),
        ("Draws", format!("{:.0} / frame", stats.draws)),
        ("Frame CPU / GPU", stats.frame_cpu_gpu.map_or("n/a".into(), |(c, g)| format!("{c:.1} / {g:.1} ms"))),
        ("CPU", pct(stats.cpu)),
        ("GPU", stats.gpu.map_or("n/a".into(), pct)),
        ("RAM", format!("{:.1} GB  \u{b7}  {:.1} / {:.0} GB", stats.ram.0, stats.ram.1, stats.ram.2)),
        ("VRAM", stats.vram.map_or("n/a".into(), |(u, b)| format!("{u:.1} / {b:.1} GB"))),
    ];
    if let Some(fg) = &stats.framegen {
        rows.insert(0, ("FG on", fg.clone()));
    }
    if let Some(mem) = &stats.mem {
        rows.push(("Mem / budget", mem.clone()));
    }
    rows
}

/// Draws the panel at scale `s` (1: made for a 1080-line picture): a premultiplied RGBA bitmap,
/// sized to its content.
fn render(stats: &Stats, s: f32) -> Option<Bitmap> {
    let px = |v: f32| (v * s).round() as i32;
    let g = Gdi::new(s)?;
    let (pad, gap) = (px(12.0), px(10.0));
    let rows = rows(stats);
    let hardware = [
        short_cpu(&stats.cpu_name),
        short_gpu(&stats.gpu_name),
        format!("{:.0} GB RAM  \u{b7}  build {}", stats.ram.2.round(), build()),
    ];
    let fps_text = format!("{:.0}", stats.fps);
    let ms_text = format!("{:.1} ms", stats.ms);
    // Width: the widest line, with at least a comfortable minimum.
    let top = g.measure(BIG, &fps_text).0 + px(6.0) + g.measure(SMALL, "FPS").0 + gap * 2 + g.measure(VALUE, &ms_text).0;
    let body = rows.iter().map(|(l, v)| g.measure(ROW, l).0 + gap * 2 + g.measure(ROW, v).0);
    let foot = hardware.iter().map(|t| g.measure(SMALL, t).0);
    let inner = body.chain(foot).chain([top]).max().unwrap_or(0).max(px(190.0));
    let (w, row_h) = (inner + 2 * pad, g.measure(ROW, "Ag").1 + px(3.0));
    let big_h = g.measure(BIG, "0").1;
    let small_h = g.measure(SMALL, "Ag").1 + px(1.0);
    let sep = px(9.0);
    let h = pad + big_h + sep + rows.len() as i32 * row_h + sep + hardware.len() as i32 * small_h + pad - px(1.0);
    let mut bm = Bitmap::new(w as usize, h as usize);
    bm.fill_round((0, 0, w as usize, h as usize), 10.0 * s, BG, 218);

    let right = |font, text: &str| w - pad - g.measure(font, text).0;
    let mut y = pad;
    // The big number with FPS beside it on the same baseline; the frame time at the right edge.
    g.draw(&mut bm, BIG, &fps_text, pad, y, fps_colour(stats.fps));
    let nx = pad + g.measure(BIG, &fps_text).0 + px(6.0);
    g.draw(&mut bm, SMALL, "FPS", nx, y + g.ascent[BIG] - g.ascent[SMALL], DIM);
    g.draw(&mut bm, VALUE, &ms_text, right(VALUE, &ms_text), y + g.ascent[BIG] - g.ascent[VALUE], WHITE);
    y += big_h + sep / 2;
    let line = |bm: &mut Bitmap, y: i32| {
        for x in pad..w - pad {
            bm.over(x as usize, y as usize, [255, 255, 255], 24);
        }
    };
    line(&mut bm, y);
    y += sep - sep / 2;
    for (label, value) in &rows {
        g.draw(&mut bm, ROW, label, pad, y, DIM);
        g.draw(&mut bm, ROW, value, right(ROW, value), y, WHITE);
        y += row_h;
    }
    y += sep / 2 - 1;
    line(&mut bm, y);
    y += sep - sep / 2 + 1;
    for (i, t) in hardware.iter().enumerate() {
        g.draw(&mut bm, SMALL, t, pad, y, if i < 2 { DIM } else { DIMMER });
        y += small_h;
    }
    Some(bm)
}

fn publish(panel: Option<(Bitmap, u32)>) {
    *PANEL.lock().unwrap_or_else(|e| e.into_inner()) = panel.map(|(b, m)| (Arc::new(b), m));
    PANELS.fetch_add(1, Ordering::Release);
}

fn run(game: HWND, adapter: Option<IDXGIAdapter3>) {
    let gpu_name = adapter
        .as_ref()
        // SAFETY: a plain query.
        .and_then(|a| unsafe { a.GetDesc().ok() })
        .map(|d| String::from_utf16_lossy(&d.Description).trim_end_matches('\0').trim().to_string())
        .unwrap_or_else(|| "GPU".into());
    let names = (cpu_name(), gpu_name.clone());
    tracing::info!(gpu = %gpu_name, build = build(), "stats overlay on (F10 shows and hides it, F12 saves a screenshot, VICTORY_OVERLAY=0 turns it off)");
    let mut cpu = Cpu(0, 0);
    cpu.percent();
    let mut fallback = None;
    let (mut f10, mut f12) = (false, false);
    let mut due = Instant::now();
    loop {
        // SAFETY: a plain query.
        if unsafe { IsWindow(game) } == 0 {
            publish(None);
            return;
        }
        // Edge-triggered: acts on the press, not the hold.
        // SAFETY: plain queries.
        let down = |vk| unsafe { GetAsyncKeyState(vk) } < 0;
        let (d10, d12) = (down(VK_F10), down(VK_F12));
        let front = ours_in_front();
        if front && d10 && !f10 {
            VISIBLE.fetch_xor(true, Ordering::Relaxed);
            due = Instant::now();
        }
        if front && d12 && !f12 {
            crate::screenshot::request();
        }
        (f10, f12) = (d10, d12);
        if Instant::now() >= due {
            due = Instant::now() + REFRESH;
            let stats = sample(&mut cpu, &mut fallback, adapter.as_ref(), &names);
            let back_h = BACK_H.load(Ordering::Relaxed) as usize;
            let mut client = RECT { left: 0, top: 0, right: 0, bottom: 0 };
            // SAFETY: plain queries.
            let client_h = if unsafe { IsIconic(game) } == 0 && unsafe { GetClientRect(game, &mut client) } != 0 {
                client.bottom.max(0) as usize
            } else {
                0
            };
            let s = back_scale(client_h, back_h);
            let panel = (VISIBLE.load(Ordering::Relaxed) && back_h > 0).then(|| render(&stats, s)).flatten();
            publish(panel.map(|p| (p, margin(s))));
        }
        std::thread::sleep(KEYS);
    }
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_PIXEL)"
cbuffer Place : register(b0) { uint left; uint top; uint width; uint linear_out; };
ByteAddressBuffer pixels : register(t0);
[RootSignature(RS)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
[RootSignature(RS)]
float4 ps(float4 at : SV_Position) : SV_Target {
    uint2 p = uint2(at.xy) - uint2(left, top);
    uint v = pixels.Load((p.y * width + p.x) * 4);
    float4 c = float4(v & 255, (v >> 8) & 255, (v >> 16) & 255, v >> 24) / 255.0;
    if (linear_out != 0 && c.a > 0) {
        c.rgb = pow(saturate(c.rgb / c.a), 2.2) * c.a;
    }
    return c;
}
"#;

/// Views of the panel's pixels: a ring, one per set of [`Buffers`] made.
const VIEWS: u32 = 8;

/// The panel's draw pass for one back-buffer format. The pixels are read through a raw view in a
/// descriptor table, which bounds-checks every read (a root view does not: reads past a buffer
/// through one hung the card).
struct Pass {
    root: ID3D12RootSignature,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: u32,
    pipelines: Vec<(DXGI_FORMAT, ID3D12PipelineState)>,
    vs: Vec<u8>,
    ps: Vec<u8>,
}

impl Pass {
    fn new(host: &crate::host::Host) -> windows::core::Result<Pass> {
        use windows::core::s;
        let vs = crate::host::compile(SOURCE, s!("vs"), s!("vs_5_1"))?;
        let ps = crate::host::compile(SOURCE, s!("ps"), s!("ps_5_1"))?;
        // SAFETY: the root signature inside the vertex shader's code.
        let root = unsafe { host.device.CreateRootSignature(0, &vs[..])? };
        // SAFETY: plain creation.
        let (views, step) = unsafe {
            let views: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            (views, host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV))
        };
        Ok(Pass { root, views, step, next: 0, pipelines: Vec::new(), vs, ps })
    }

    /// Writes a raw view of `card` (`bytes` long) into the next slot of the ring; its slot.
    fn view(&mut self, host: &crate::host::Host, card: &ID3D12Resource, bytes: u64) -> u32 {
        let slot = self.next % VIEWS;
        self.next += 1;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: (bytes / 4) as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        // SAFETY: a live buffer and a slot of our heap no frame in the air reads (a view is
        // written once per set of buffers, and those are made a few times in a run at most).
        unsafe {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.views.GetCPUDescriptorHandleForHeapStart().ptr + (slot * self.step) as usize };
            host.device.CreateShaderResourceView(card, Some(&desc), at);
        }
        slot
    }

    fn pipeline(&mut self, host: &crate::host::Host, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        if let Some((_, p)) = self.pipelines.iter().find(|(f, _)| *f == format) {
            return Some(p.clone());
        }
        let code = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
        // SAFETY: the description points at live data and does not keep the root signature.
        let made = unsafe {
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&self.vs),
                PS: code(&self.ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            // Premultiplied alpha over what is there; the buffer's alpha is left as it was.
            desc.BlendState.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                SrcBlend: D3D12_BLEND_ONE,
                DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ZERO,
                DestBlendAlpha: D3D12_BLEND_ONE,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                RenderTargetWriteMask: (D3D12_COLOR_WRITE_ENABLE_RED.0 | D3D12_COLOR_WRITE_ENABLE_GREEN.0 | D3D12_COLOR_WRITE_ENABLE_BLUE.0) as u8,
                ..Default::default()
            };
            host.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc)
        };
        match made {
            Ok(p) => {
                self.pipelines.push((format, p.clone()));
                Some(p)
            }
            Err(e) => {
                tracing::warn!(error = %e, format = format.0, "stats overlay: no pipeline for this format");
                None
            }
        }
    }
}

/// The panel's pixels are put into one of these in turn: the card reads the others, at least
/// half a second old.
const UPLOADS: usize = 4;

/// The panel's pixels: upload buffers and the copy in the card's memory the draw reads.
struct Buffers {
    bytes: u64,
    /// Its view's slot in [`Pass::views`] (none yet).
    view: Option<u32>,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    turn: usize,
}

impl Buffers {
    fn new(host: &crate::host::Host, bytes: u64) -> Option<Buffers> {
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card).ok()?;
        }
        Some(Buffers { bytes, view: None, uploads, card: card?, turn: 0 })
    }
}

/// Draws the newest panel over a presenter's buffers.
pub(crate) struct Painter {
    pass: Option<Pass>,
    failed: bool,
    buffers: Option<Buffers>,
    /// Buffers grown out of, kept for a present in the air that may still read them.
    retired: Vec<Buffers>,
    /// The panels published when this last looked, and the size and corner gap of the one in the
    /// card's memory.
    seen: u64,
    shown: Option<(u32, u32, u32)>,
    /// The upload written last is not in the card's memory yet.
    fresh: bool,
}

// SAFETY: free-threaded D3D12 objects, and mapped memory only written under the presenter's lock.
unsafe impl Send for Painter {}

impl Painter {
    pub(crate) fn new() -> Painter {
        Painter { pass: None, failed: false, buffers: None, retired: Vec::new(), seen: 0, shown: None, fresh: false }
    }

    /// Takes the newest panel if one was published since the last look.
    fn update(&mut self, host: &crate::host::Host) {
        let published = PANELS.load(Ordering::Acquire);
        if published == self.seen {
            return;
        }
        self.seen = published;
        let Some((panel, gap)) = PANEL.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
            self.shown = None;
            return;
        };
        let bytes = panel.px.len() as u64;
        if self.buffers.as_ref().is_none_or(|b| b.bytes < bytes) {
            // Some room to grow, so a wider number does not make new buffers.
            let room = (bytes + bytes / 4).next_multiple_of(1 << 16);
            if let Some(old) = self.buffers.take() {
                self.retired.push(old);
            }
            self.buffers = Buffers::new(host, room);
            if self.buffers.is_none() {
                tracing::warn!(bytes = room, "stats overlay: no buffers for the panel; it is not shown");
                self.failed = true;
                return;
            }
        }
        let Some(b) = &mut self.buffers else { return };
        b.turn = (b.turn + 1) % UPLOADS;
        // SAFETY: a mapped upload buffer at least the panel's size, which the card read half a
        // second or more ago.
        unsafe { std::ptr::copy_nonoverlapping(panel.px.as_ptr(), b.uploads[b.turn].1, panel.px.len()) };
        self.shown = Some((panel.w as u32, panel.h as u32, gap));
        self.fresh = true;
    }

    /// Records the panel's draw over `back` (that size and format, in the copy-destination state,
    /// as it stays) into `list`.
    pub(crate) fn draw(&mut self, host: &crate::host::Host, list: &crate::host::HostList, back: &ID3D12Resource, (width, height): (u32, u32), format: DXGI_FORMAT) {
        BACK_H.store(height, Ordering::Relaxed);
        if !RUNNING.load(Ordering::Relaxed) || self.failed {
            return;
        }
        self.update(host);
        if self.shown.is_none() || self.buffers.is_none() {
            return;
        }
        if self.pass.is_none() {
            match Pass::new(host) {
                Ok(pass) => self.pass = Some(pass),
                Err(e) => {
                    tracing::warn!(error = %e, "stats overlay: its pass was not made; it is not shown");
                    self.failed = true;
                    return;
                }
            }
        }
        let (Some((w, h, m)), Some(b), Some(pass)) = (self.shown, &mut self.buffers, &mut self.pass) else { return };
        let Some(pipeline) = pass.pipeline(host, format) else {
            self.failed = true;
            return;
        };
        let slot = *b.view.get_or_insert_with(|| pass.view(host, &b.card, b.bytes));
        // Not the title's: the frame recorder leaves it out.
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let right = (m + w).min(width);
        let bottom = (m + h).min(height);
        if right <= m || bottom <= m {
            return;
        }
        let linear = u32::from(format == DXGI_FORMAT_R16G16B16A16_FLOAT);
        let constants = [m, m, w, linear];
        let barrier = |r: &ID3D12Resource, from, to| crate::host::transition(r, from, to);
        let l = &list.list;
        list.keep(&b.card);
        // SAFETY: an open list, live resources; the panel lies within the buffer and the scissor
        // within the back buffer.
        unsafe {
            if std::mem::take(&mut self.fresh) {
                l.ResourceBarrier(&[barrier(&b.card, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                l.CopyBufferRegion(&b.card, 0, &b.uploads[b.turn].0, 0, u64::from(w) * u64::from(h) * 4);
                l.ResourceBarrier(&[
                    barrier(&b.card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    barrier(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
                ]);
            } else {
                l.ResourceBarrier(&[
                    barrier(&b.card, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    barrier(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
                ]);
            }
            let rtv = host.rtv(Some(back), None);
            l.OMSetRenderTargets(1, Some(&rtv), false, None);
            l.SetGraphicsRootSignature(&pass.root);
            l.SetPipelineState(&pipeline);
            l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            l.SetGraphicsRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            l.SetGraphicsRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.views.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(slot * pass.step) });
            l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: width as f32, Height: height as f32, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: m as i32, top: m as i32, right: right as i32, bottom: bottom as i32 }]);
            l.DrawInstanced(3, 1, 0, 0);
            l.ResourceBarrier(&[
                barrier(&b.card, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
                barrier(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_follows_the_window_not_the_buffers() {
        // A 1440-line buffer shown in a 1080-line window: the panel is 1080's, in 1440's pixels.
        assert!((back_scale(1080, 1440) - 1440.0 / 1080.0).abs() < 1e-4);
        // A 1440-line buffer shown in a 1440-line window.
        assert!((back_scale(1440, 1440) - 1440.0 / 1080.0).abs() < 1e-4);
        // No window size: the buffer's.
        assert!((back_scale(0, 2160) - 2.0).abs() < 1e-4);
        // Small windows keep a readable minimum.
        assert!((back_scale(540, 540) - 0.75).abs() < 1e-4);
        assert_eq!(margin(1.0), 8);
    }

    #[test]
    fn frame_figures_round_trip() {
        set_frame(Frame { fps: 59.94, ms: 16.68, draws: 2100.0, gpu_busy: Some(61.5), cpu_ms: Some(9.25), gpu_ms: None });
        assert_eq!(frame_value(0), Some(59.94));
        assert_eq!(frame_value(3), Some(61.5));
        assert_eq!(frame_value(4), Some(9.25));
        assert_eq!(frame_value(5), None);
        let s = Stats { gpu: Some(61.5), frame_cpu_gpu: Some((9.25, 10.26)), ..Default::default() };
        let rows = rows(&s);
        assert!(rows.contains(&("GPU", "62%".into())));
        assert!(rows.contains(&("Frame CPU / GPU", "9.2 / 10.3 ms".into())) || rows.contains(&("Frame CPU / GPU", "9.3 / 10.3 ms".into())));
        assert!(!rows.iter().any(|(l, _)| *l == "FG on"));
        let w = crate::streamline::FgWindow { rendered_fps: 17.0, on_fps: 17.0, shown_fps: 34.2, per_present: 2.01, running: true, ..Default::default() };
        let s = Stats { framegen: Some(w.overlay_text()), ..s };
        assert_eq!(super::rows(&s)[0], ("FG on", "2x, 34 fps shown (17 rendered)".into()));
    }

    #[test]
    fn the_panel_is_drawn() {
        let s = Stats { fps: 60.0, ms: 16.7, cpu_name: "CPU".into(), gpu_name: "GPU".into(), ..Default::default() };
        let Some(bm) = render(&s, 1.0) else { return }; // (no GDI: nothing to test)
        assert!(bm.w >= 190 && bm.h > 100);
        // The corner is rounded off, the middle covered.
        assert_eq!(bm.px[3], 0);
        let mid = (bm.h / 2 * bm.w + bm.w / 2) * 4;
        assert!(bm.px[mid + 3] >= 200);
        // Twice the scale, about twice the size.
        let big = render(&s, 2.0).unwrap();
        assert!(big.w as f32 > bm.w as f32 * 1.7 && big.h as f32 > bm.h as f32 * 1.7);
    }
}
