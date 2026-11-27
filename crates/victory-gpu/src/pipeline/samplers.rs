//! The card's table of static samplers, filled in one fixed order in every
//! process (`static-samplers.txt` beside the pipeline library).
//!
//! The driver (NVIDIA, 4070 SUPER) keeps every distinct static sampler state
//! in a table of its own, in the order root signatures first bring them,
//! and compiles a pipeline with its samplers' places in that table. Its
//! shader cache on disk keys a compiled pipeline by those places too: a
//! pipeline made in a process whose table came in another order is compiled
//! again. Measured (`victory warm --these`, the same 40 pipelines the title
//! draws with): made again in the same order, all 40 came from the driver's
//! cache (0.3-15 ms); in the reverse order, 4 of them were compiled again
//! (100-3,100 ms); and 20 of the 40 had been compiled again in the first
//! process after a full warm, whose 40-pipeline processes had each filled
//! the table in an order of their own. The runs made some 1,200 such
//! pipelines while playing (all those with static samplers: they are never
//! kept in our library, `library::with_static_samplers`), 3 to 7 a second
//! through the prison flashback: 1,236 draws a frame dropped and about
//! 170-240 ms a frame waited for them (runs foxdlss2, foxtrim).
//!
//! What makes an entry (`examples/sampler_table_probe.rs`): the sampler's
//! state alone. 2,100 root signatures with one sampler alike but for its
//! register, its space or its visibility make no new entry; alike but for
//! the LOD bias, the 2,032nd removes the device.
//!
//! So every process makes, before anything else, root signatures for every
//! state listed (kept for its whole life), and a state met for the first
//! time is given its own root signature before the pipeline's and is added
//! to the end of the list: each state has the same place in every process,
//! and the driver's cache serves the warm's pipelines to the runs.
//! `VICTORY_SAMPLER_PRELUDE=0`: as before (the table in whatever order).

use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

const FILE: &str = "static-samplers.txt";
/// Listed states made at most (the table holds 2,031; the title and the
/// upscaler need room of their own).
const MOST: usize = 1500;

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// The list is kept in `dir` (the pipeline library's folder).
pub(crate) fn use_folder(dir: PathBuf) {
    let _ = DIR.set(dir);
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SAMPLER_PRELUDE").is_none_or(|v| v != "0"))
}

/// A sampler's state: what the card's table tells apart.
type State = [u32; 10];

fn state(s: &D3D12_STATIC_SAMPLER_DESC) -> State {
    [
        s.Filter.0 as u32,
        s.AddressU.0 as u32,
        s.AddressV.0 as u32,
        s.AddressW.0 as u32,
        s.MipLODBias.to_bits(),
        s.MaxAnisotropy,
        s.ComparisonFunc.0 as u32,
        s.BorderColor.0 as u32,
        s.MinLOD.to_bits(),
        s.MaxLOD.to_bits(),
    ]
}

fn desc(s: &State) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(s[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s[3] as i32),
        MipLODBias: f32::from_bits(s[4]),
        MaxAnisotropy: s[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(s[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(s[7] as i32),
        MinLOD: f32::from_bits(s[8]),
        MaxLOD: f32::from_bits(s[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

fn line(s: &State) -> String {
    s.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ")
}

fn parse(l: &str) -> Option<State> {
    let words: Vec<u32> = l.split_whitespace().map(|w| u32::from_str_radix(w, 16).ok()).collect::<Option<_>>()?;
    words.try_into().ok()
}

struct Table {
    known: HashSet<State>,
    /// One root signature per state made, alive while the process is.
    kept: Vec<ID3D12RootSignature>,
    refused: bool,
}

// SAFETY: D3D12 objects are free-threaded; only kept alive here.
unsafe impl Send for Table {}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);

/// A root signature with the one sampler `s`, kept: its state takes the
/// next place in the card's table (none if it has one already).
fn make(device: &ID3D12Device, table: &mut Table, s: &State) -> bool {
    let sampler = desc(s);
    let root = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumStaticSamplers: 1, pStaticSamplers: &sampler, ..Default::default() },
        },
    };
    // SAFETY: the description points at a live sampler; the blob is read
    // before it is released.
    let made = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&root, &mut blob, None).ok().and_then(|()| {
            let blob = blob?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            device.CreateRootSignature::<ID3D12RootSignature>(0, bytes).ok()
        })
    };
    match made {
        Some(r) => {
            table.kept.push(r);
            true
        }
        None => {
            if !table.refused {
                table.refused = true;
                tracing::warn!(sampler = line(s), "a static sampler's root signature refused; the table is filled as it comes from here on");
            }
            false
        }
    }
}

/// Fills the card's table in the listed order (once per process, before the
/// first root signature with static samplers).
fn table(device: &ID3D12Device) -> std::sync::MutexGuard<'static, Option<Table>> {
    let mut held = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_none() {
        let mut table = Table { known: HashSet::new(), kept: Vec::new(), refused: false };
        let listed = DIR.get().and_then(|d| std::fs::read_to_string(d.join(FILE)).ok()).unwrap_or_default();
        for s in listed.lines().filter_map(parse) {
            if table.known.len() >= MOST {
                break;
            }
            if table.known.insert(s) && !make(device, &mut table, &s) {
                break;
            }
        }
        tracing::info!(states = table.known.len(), "static samplers made in the listed order");
        *held = Some(table);
    }
    held
}

/// At the host device's creation: the listed states first.
pub(crate) fn prelude(device: &ID3D12Device) {
    if on() {
        drop(table(device));
    }
}

/// Before a root signature with `samplers`: each state not met yet gets its
/// place now, and is listed for the next processes.
pub(crate) fn ensure(device: &ID3D12Device, samplers: &[D3D12_STATIC_SAMPLER_DESC]) {
    if !on() || samplers.is_empty() {
        return;
    }
    let mut held = table(device);
    let Some(table) = held.as_mut() else { return };
    let mut new = Vec::new();
    for s in samplers.iter().map(state) {
        if table.refused || table.known.len() >= MOST || table.known.contains(&s) {
            continue;
        }
        table.known.insert(s);
        if make(device, table, &s) {
            new.push(line(&s));
        }
    }
    if new.is_empty() {
        return;
    }
    // Small appends: processes that write at once (the warm's) only add
    // lines; a state listed twice is made once.
    if let Some(dir) = DIR.get() {
        let written = std::fs::create_dir_all(dir).and_then(|()| {
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(FILE))?;
            f.write_all(format!("{}\n", new.join("\n")).as_bytes())
        });
        if let Err(e) = written {
            tracing::warn!(error = %e, "static samplers not listed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_state_reads_back_and_ignores_its_register() {
        let mut s = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            MipLODBias: -0.5,
            MaxLOD: 12.0,
            MaxAnisotropy: 8,
            ..Default::default()
        };
        let a = state(&s);
        s.ShaderRegister = 7;
        s.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        assert_eq!(state(&s), a);
        assert_eq!(parse(&line(&a)), Some(a));
        assert_eq!(state(&desc(&a)), a);
        assert_eq!(parse("1 2 3"), None);
    }
}
