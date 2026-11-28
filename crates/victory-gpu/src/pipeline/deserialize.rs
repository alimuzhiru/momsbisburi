//! (Neptune) Device methods 0x1c8, `DeserializeGraphicsPipelineStateX`, and 0x218,
//! `DeserializeComputePipelineStateX`: pipelines from the console driver's own pipeline
//! cache, which the title tries before creating a pipeline from its shader containers.
//!
//! Both are called `(this, description, interface id, out)`. The description is the root
//! signature (one of ours), then fifteen `{pointer, size}` pairs of raw driver data in title
//! memory, null where a part is absent. As the title's calls show it (25,450 graphics and 2,689
//! compute descriptions saved with `VICTORY_DESERIALIZE_DUMP`, 2026-11-27):
//!
//! ```text
//! graphics  pair 0  register state, 0x17c-0x1f0 bytes (offsets below)
//!           pair 1  the D3D12 side: +0x00 u32 hash, +0x0c u32 vertex buffer slots read,
//!                   +0x10 u8 x8 render target formats, +0x1c u32 sample mask, +0x24 u8 depth
//!                   format, +0x26 u8 topology type, +0x28 u32 x2 sample count and quality,
//!                   +0x38 u32 bytes of the input layout from +0x4c: u32 element count, then
//!                   per element u32 name length (with its NUL), the name, u32 x6 semantic
//!                   index, format, slot, offset, slot class, step rate (unaligned)
//!           pairs 2, 3  pixel program: code, records; 4, 5 vertex (hardware VS);
//!                   6, 7 mesh (NGG); the rest null
//! compute   pair 0 0x1c bytes (thread-group size, RSRC1, RSRC2), 1 a hash, 2 code, 3 records
//! code      the program, on a 256-byte boundary: three `v_nop`s with literals, the first
//!           two carrying the shader's hash, then the code; compiled for this pipeline
//!           (vertex fetch inline from a table at s[0:1], exports packed for the targets'
//!           formats)
//! records   the `FSPX` program metadata (`victory_shader::native::fspx_program`):
//!           a 0x10-byte header (0x18 for compute), 32-byte records 0x41/0x42/0x43
//! ```
//!
//! Register state, from the values (offsets into pair 0; +0x04 is 4, and for a pipeline with
//! a mesh program 6 and every offset below 0x54 more): +0x7c CB_COLOR_CONTROL,
//! +0x84 SPI_VS_OUT_CONFIG, +0x9c PA_CL_CLIP_CNTL, +0xa0 PA_SU_SC_MODE_CNTL,
//! +0xac..0xb4 PA_SU_POLY_OFFSET_CLAMP, _FRONT_SCALE (16 x slope), _FRONT_OFFSET,
//! +0xb8 DB_DEPTH_CONTROL, +0xbc DB_STENCIL_CONTROL, +0xc0/0xc4 DB_STENCILREFMASK(_BF),
//! +0xcc CB_TARGET_MASK, +0xd0 CB_BLEND0..7_CONTROL, +0xf4 SPI_SHADER_COL_FORMAT,
//! +0xfc SX_BLEND_OPT_CONTROL, +0x100 SX_MRT0..7_BLEND_OPT,
//! +0x120 PA_SC_CONSERVATIVE_RASTERIZATION_CNTL, then (varying length) the pixel inputs.
//!
//! The title creates the same pipeline from its containers when this method fails: every
//! deserialized vertex-plus-pixel description of the capture had a pipeline of the same two
//! programs created in the same run (12,772 of 12,772), and the user's pipeline book holds
//! the pixel program of every mesh-plus-pixel one and the program of every compute one. So
//! the stub loses no pipeline. What the methods give with `VICTORY_DESERIALIZE_GFX=1` and
//! `VICTORY_DESERIALIZE_COMPUTE=1` (both off by default) is that pipeline made at once,
//! from the same containers: each program is found by its hash words among the containers
//! the title passed this run and those in the pipeline book (`known`), and the graphics
//! state is read from pairs 0 and 1. Checked against the book: the state read so equals the
//! state of a pipeline the title created from the same two programs for 11,680 of the 12,772
//! (the rest: no created pipeline of that state in the capture). Anything not understood is
//! refused, and the title then creates the pipeline itself as before. The deserialized code
//! itself is never used: its vertex fetch and packed exports are not what the translator
//! reads, and the containers translate already.
//!
//! The compute descriptions of the earlier attempt (`VICTORY_DESERIALIZE_PSO`, commit 1117284)
//! wrapped the deserialized code with its root arguments placed by a rule, not the records,
//! in place of the pipeline the title would have created from its container: the likely
//! cause of its black screen.
//!
//! shortcut: depth bounds (the console enables them by command, not in this state) and alpha
//! to coverage (no description of the capture had it; its register is not known) are left
//! off; blend factors of a target that does not blend are D3D12's defaults (the registers
//! keep none), which only gives such pipelines another key than the title's own.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use victory_shader::HwStage;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::Shader;
use super::host::GraphicsState;
use crate::object::{HRESULT, Iid, This};

/// The largest part read: the title's largest program is 0x1f9c0 bytes.
const MOST: usize = 1 << 20;
/// The root signature and fifteen pairs.
const PAIRS: usize = 15;
const DESCRIPTION: usize = 8 + 16 * PAIRS;
/// The hash words a program starts with (two `v_nop`s with literals).
pub(crate) const HEAD: usize = 0x18;
type Head = [u8; HEAD];
/// Graphics pairs: state, the D3D12 side, then code and records per stage.
const STATE: usize = 0;
const META: usize = 1;
const PIXEL: usize = 2;
const VERTEX: usize = 4;
const MESH: usize = 6;
/// Compute pairs: head, hash, code, records.
const COMPUTE_CODE: usize = 2;
const COMPUTE_PAIRS: usize = 4;

fn switch(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// `VICTORY_DESERIALIZE_GFX=1`: graphics descriptions are made into pipelines.
fn graphics_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_DESERIALIZE_GFX"))
}

/// `VICTORY_DESERIALIZE_COMPUTE=1`: compute descriptions are made into pipelines.
fn compute_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_DESERIALIZE_COMPUTE"))
}

/// `size` bytes of title memory at `at`, read through the kernel: the description's pointers
/// are not known to be mapped.
fn read(at: u64, size: usize) -> Option<Vec<u8>> {
    // The size is the title's word, unchecked: test it before allocating (a stray one asked
    // for 55 GB and aborted the process, 06d0381).
    if at == 0 || size > MOST {
        return None;
    }
    let mut bytes = vec![0; size];
    crate::host::read_into(at as *const u8, &mut bytes).then_some(bytes)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// A description: the root signature and the fifteen pairs, as read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Description {
    pub(crate) root: u64,
    pub(crate) pairs: [(u64, u64); PAIRS],
}

impl Description {
    /// From the description's bytes (at least [`DESCRIPTION`]; a compute description is
    /// shorter, and what follows it is not read as its pairs).
    pub(crate) fn parse(d: &[u8]) -> Option<Description> {
        if d.len() < DESCRIPTION {
            return None;
        }
        let mut pairs = [(0, 0); PAIRS];
        for (i, p) in pairs.iter_mut().enumerate() {
            *p = (u64_at(d, 8 + 16 * i), u64_at(d, 16 + 16 * i));
        }
        Some(Description { root: u64_at(d, 0), pairs })
    }

    /// The description at `desc`, of `pairs` pairs (the rest null): a compute description has
    /// four, and another description follows it.
    fn at(desc: *const u8, pairs: usize) -> Option<Description> {
        let mut d = read(desc as u64, 8 + 16 * pairs.min(PAIRS))?;
        d.resize(DESCRIPTION, 0);
        Description::parse(&d)
    }

    fn present(&self, i: usize) -> bool {
        self.pairs[i].0 != 0 && self.pairs[i].1 != 0
    }

    /// Pair `i`'s bytes, if at most `most` of them.
    fn part(&self, i: usize, most: usize) -> Result<Vec<u8>, &'static str> {
        let (at, size) = self.pairs[i];
        let size = usize::try_from(size).ok().filter(|&s| s <= most).ok_or("a part of an implausible size")?;
        read(at, size).ok_or("a part not readable")
    }

    /// The hash words of the program in pair `i`.
    fn head(&self, i: usize) -> Result<Head, &'static str> {
        if self.pairs[i].1 < 0x40 {
            return Err("a program too short to carry its hash");
        }
        let bytes = read(self.pairs[i].0, HEAD).ok_or("a program not readable")?;
        let head: Head = bytes.try_into().unwrap();
        // v_nop (VOP3 0x180) with a literal, twice.
        let nop = |at: usize| u32_at(&head, at) >> 16 == 0xd580 && u32_at(&head, at + 4) >> 24 == 0x03;
        if !(nop(0) && nop(12)) {
            return Err("a program without its hash words");
        }
        Ok(head)
    }
}

/// The stages of a graphics description: `(pair, stage)` in the order a stream names them
/// (vertex or mesh, then pixel).
pub(crate) fn graphics_stages(d: &Description) -> Result<Vec<(usize, HwStage)>, &'static str> {
    if (8..PAIRS).any(|i| d.present(i)) {
        return Err("a stage of an unknown kind");
    }
    if !d.present(STATE) || !d.present(META) {
        return Err("no state parts");
    }
    let mut stages = Vec::new();
    match (d.present(VERTEX), d.present(MESH)) {
        (true, false) => stages.push((VERTEX, HwStage::Vs)),
        (false, true) => stages.push((MESH, HwStage::Ms)),
        (true, true) => return Err("both a vertex and a mesh stage"),
        (false, false) => return Err("no vertex or mesh stage"),
    }
    if d.present(PIXEL) {
        stages.push((PIXEL, HwStage::Ps));
    }
    Ok(stages)
}

/// An input element as pair 1 has it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Element {
    pub(crate) name: CString,
    /// Semantic index, format, slot, offset, slot class, step rate.
    pub(crate) numbers: [u32; 6],
}

/// Pair 1: what the pipeline's D3D12 description held besides its shaders and the state
/// pair 0 keeps as registers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Meta {
    pub(crate) targets: [u8; 8],
    pub(crate) depth_format: u8,
    pub(crate) topology: u8,
    pub(crate) sample_mask: u32,
    pub(crate) samples: [u32; 2],
    pub(crate) inputs: Vec<Element>,
}

const META_LAYOUT: usize = 0x4c;

pub(crate) fn meta(b: &[u8]) -> Result<Meta, &'static str> {
    if b.len() < META_LAYOUT + 4 {
        return Err("the D3D12 part is short");
    }
    let layout = u32_at(b, 0x38) as usize;
    let end = META_LAYOUT.checked_add(layout).filter(|&e| e <= b.len()).ok_or("the input layout runs past its part")?;
    let count = u32_at(b, META_LAYOUT) as usize;
    if count > 32 {
        return Err("an implausible input element count");
    }
    let mut at = META_LAYOUT + 4;
    let mut inputs = Vec::with_capacity(count);
    for _ in 0..count {
        let len = b.get(at..at + 4).map(|_| u32_at(b, at) as usize).ok_or("an input element runs past the layout")?;
        let name_end = (at + 4).checked_add(len).filter(|&e| len > 0 && e + 24 <= end).ok_or("an input element runs past the layout")?;
        let name = CString::new(&b[at + 4..name_end - 1]).map_err(|_| "an input element's name is not a string")?;
        if b[name_end - 1] != 0 {
            return Err("an input element's name is not a string");
        }
        let mut numbers = [0u32; 6];
        for (i, n) in numbers.iter_mut().enumerate() {
            *n = u32_at(b, name_end + 4 * i);
        }
        inputs.push(Element { name, numbers });
        at = name_end + 24;
    }
    Ok(Meta {
        targets: b[0x10..0x18].try_into().unwrap(),
        depth_format: b[0x24],
        topology: b[0x26],
        sample_mask: u32_at(b, 0x1c),
        samples: [u32_at(b, 0x28), u32_at(b, 0x2c)],
        inputs,
    })
}

impl Meta {
    /// Render targets: up to the last with a format.
    pub(crate) fn target_count(&self) -> usize {
        self.targets.iter().rposition(|&f| f != 0).map_or(0, |i| i + 1)
    }
}

/// Register offsets in pair 0, for a pipeline with a hardware vertex stage; a pipeline with
/// a mesh program (word 1 is 6, not 4) has 0x54 bytes more of its own before them all
/// (`layout`).
mod reg {
    pub(super) const CLIP_CNTL: usize = 0x9c;
    pub(super) const SC_MODE_CNTL: usize = 0xa0;
    pub(super) const POLY_OFFSET_CLAMP: usize = 0xac;
    pub(super) const POLY_OFFSET_FRONT_SCALE: usize = 0xb0;
    pub(super) const POLY_OFFSET_FRONT_OFFSET: usize = 0xb4;
    pub(super) const DEPTH_CONTROL: usize = 0xb8;
    pub(super) const STENCIL_CONTROL: usize = 0xbc;
    pub(super) const STENCILREFMASK: usize = 0xc0;
    pub(super) const TARGET_MASK: usize = 0xcc;
    pub(super) const BLEND0_CONTROL: usize = 0xd0;
    pub(super) const CONSERVATIVE_CNTL: usize = 0x120;
    /// The shortest state part seen.
    pub(super) const END: usize = 0x17c;
    /// Word 1: which layout.
    pub(super) const LAYOUT: usize = 0x04;
}

/// Where pair 0's registers start: by its word 1 (4 for a hardware vertex stage, 6 for a
/// mesh program, whose own registers come first).
fn layout(s: &[u8]) -> Result<usize, &'static str> {
    match s.get(reg::LAYOUT..reg::LAYOUT + 4).map(|_| u32_at(s, reg::LAYOUT)) {
        Some(4) => Ok(0),
        Some(6) => Ok(0x54),
        _ => Err("a register state of an unknown layout"),
    }
}

/// The state pair 0 holds, as D3D12 describes it.
pub(crate) struct State {
    pub(crate) blend: D3D12_BLEND_DESC,
    pub(crate) rasterizer: D3D12_RASTERIZER_DESC,
    pub(crate) depth: D3D12_DEPTH_STENCIL_DESC,
}

/// A GFX10 blend factor (`CB_BLEND*_CONTROL`) as D3D12's; `alpha`: for the alpha factors, where
/// D3D12 wants the alpha form of a colour factor (the hardware takes its alpha there).
fn factor(f: u32, alpha: bool) -> Option<D3D12_BLEND> {
    let d = match f {
        0 => D3D12_BLEND_ZERO,
        1 => D3D12_BLEND_ONE,
        2 if alpha => D3D12_BLEND_SRC_ALPHA,
        2 => D3D12_BLEND_SRC_COLOR,
        3 if alpha => D3D12_BLEND_INV_SRC_ALPHA,
        3 => D3D12_BLEND_INV_SRC_COLOR,
        4 => D3D12_BLEND_SRC_ALPHA,
        5 => D3D12_BLEND_INV_SRC_ALPHA,
        6 => D3D12_BLEND_DEST_ALPHA,
        7 => D3D12_BLEND_INV_DEST_ALPHA,
        8 if alpha => D3D12_BLEND_DEST_ALPHA,
        8 => D3D12_BLEND_DEST_COLOR,
        9 if alpha => D3D12_BLEND_INV_DEST_ALPHA,
        9 => D3D12_BLEND_INV_DEST_COLOR,
        10 => D3D12_BLEND_SRC_ALPHA_SAT,
        13 => D3D12_BLEND_BLEND_FACTOR,
        14 => D3D12_BLEND_INV_BLEND_FACTOR,
        15 if alpha => D3D12_BLEND_SRC1_ALPHA,
        15 => D3D12_BLEND_SRC1_COLOR,
        16 if alpha => D3D12_BLEND_INV_SRC1_ALPHA,
        16 => D3D12_BLEND_INV_SRC1_COLOR,
        17 => D3D12_BLEND_SRC1_ALPHA,
        18 => D3D12_BLEND_INV_SRC1_ALPHA,
        19 => D3D12_BLEND_ALPHA_FACTOR,
        20 => D3D12_BLEND_INV_ALPHA_FACTOR,
        _ => return None,
    };
    Some(d)
}

fn blend_op(f: u32) -> Option<D3D12_BLEND_OP> {
    Some(match f {
        0 => D3D12_BLEND_OP_ADD,
        1 => D3D12_BLEND_OP_SUBTRACT,
        2 => D3D12_BLEND_OP_MIN,
        3 => D3D12_BLEND_OP_MAX,
        4 => D3D12_BLEND_OP_REV_SUBTRACT,
        _ => return None,
    })
}

fn stencil_op(f: u32) -> Option<D3D12_STENCIL_OP> {
    Some(match f {
        0 => D3D12_STENCIL_OP_KEEP,
        1 => D3D12_STENCIL_OP_ZERO,
        3 | 4 => D3D12_STENCIL_OP_REPLACE,
        5 => D3D12_STENCIL_OP_INCR_SAT,
        6 => D3D12_STENCIL_OP_DECR_SAT,
        7 => D3D12_STENCIL_OP_INVERT,
        8 => D3D12_STENCIL_OP_INCR,
        9 => D3D12_STENCIL_OP_DECR,
        _ => return None,
    })
}

/// GFX10 compare functions are D3D12's less one.
fn compare(f: u32) -> D3D12_COMPARISON_FUNC {
    D3D12_COMPARISON_FUNC((f & 7) as i32 + 1)
}

/// Pair 0 read for a pipeline of `targets` render targets.
pub(crate) fn state(s: &[u8], targets: usize) -> Result<State, &'static str> {
    let base = layout(s)?;
    if s.len() < reg::END + base {
        return Err("the register state part is short");
    }
    let r = |at: usize| u32_at(s, base + at);
    let target_mask = r(reg::TARGET_MASK);
    let mut blend = D3D12_BLEND_DESC::default();
    for (i, t) in blend.RenderTarget.iter_mut().enumerate() {
        let c = r(reg::BLEND0_CONTROL + 4 * i);
        *t = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: (target_mask >> (4 * i) & 0xf) as u8,
            ..Default::default()
        };
        if i >= targets || c >> 30 & 1 == 0 {
            continue;
        }
        let separate = c >> 29 & 1 != 0;
        let (alpha_src, alpha_op, alpha_dst) = if separate { (c >> 16, c >> 21, c >> 24) } else { (c, c >> 5, c >> 8) };
        let bad = "a blend factor or function not known";
        t.BlendEnable = true.into();
        t.SrcBlend = factor(c & 0x1f, false).ok_or(bad)?;
        t.BlendOp = blend_op(c >> 5 & 7).ok_or(bad)?;
        t.DestBlend = factor(c >> 8 & 0x1f, false).ok_or(bad)?;
        t.SrcBlendAlpha = factor(alpha_src & 0x1f, true).ok_or(bad)?;
        t.BlendOpAlpha = blend_op(alpha_op & 7).ok_or(bad)?;
        t.DestBlendAlpha = factor(alpha_dst & 0x1f, true).ok_or(bad)?;
    }
    let first = blend.RenderTarget[0];
    blend.IndependentBlendEnable = blend.RenderTarget[1..targets.max(1)].iter().any(|t| {
        (t.BlendEnable, t.SrcBlend, t.DestBlend, t.BlendOp, t.SrcBlendAlpha, t.DestBlendAlpha, t.BlendOpAlpha, t.RenderTargetWriteMask)
            != (first.BlendEnable, first.SrcBlend, first.DestBlend, first.BlendOp, first.SrcBlendAlpha, first.DestBlendAlpha, first.BlendOpAlpha, first.RenderTargetWriteMask)
    }).into();

    let mode = r(reg::SC_MODE_CNTL);
    let cull = match mode & 3 {
        0 => D3D12_CULL_MODE_NONE,
        1 => D3D12_CULL_MODE_FRONT,
        2 => D3D12_CULL_MODE_BACK,
        _ => return Err("both faces culled"),
    };
    // POLY_MODE on: the front type says how (0 points, 1 lines, 2 triangles).
    let fill = match (mode >> 3 & 3, mode >> 5 & 7) {
        (0, _) | (_, 2) => D3D12_FILL_MODE_SOLID,
        (_, 1) => D3D12_FILL_MODE_WIREFRAME,
        _ => return Err("a polygon mode D3D12 has not"),
    };
    let clip = r(reg::CLIP_CNTL);
    let rasterizer = D3D12_RASTERIZER_DESC {
        FillMode: fill,
        CullMode: cull,
        FrontCounterClockwise: (mode >> 2 & 1 == 0).into(),
        DepthBias: f32::from_bits(r(reg::POLY_OFFSET_FRONT_OFFSET)).round() as i32,
        DepthBiasClamp: f32::from_bits(r(reg::POLY_OFFSET_CLAMP)),
        SlopeScaledDepthBias: f32::from_bits(r(reg::POLY_OFFSET_FRONT_SCALE)) / 16.0,
        // ZCLIP_NEAR_DISABLE, ZCLIP_FAR_DISABLE.
        DepthClipEnable: (clip >> 26 & 3 == 0).into(),
        MultisampleEnable: false.into(),
        AntialiasedLineEnable: false.into(),
        ForcedSampleCount: 0,
        ConservativeRaster: if r(reg::CONSERVATIVE_CNTL) & 1 != 0 {
            D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON
        } else {
            D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF
        },
    };

    let dc = r(reg::DEPTH_CONTROL);
    let sc = r(reg::STENCIL_CONTROL);
    let masks = r(reg::STENCILREFMASK);
    let bad = "a stencil operation D3D12 has not";
    let face = |func: u32, ops: u32| -> Result<D3D12_DEPTH_STENCILOP_DESC, &'static str> {
        Ok(D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: stencil_op(ops & 0xf).ok_or(bad)?,
            StencilPassOp: stencil_op(ops >> 4 & 0xf).ok_or(bad)?,
            StencilDepthFailOp: stencil_op(ops >> 8 & 0xf).ok_or(bad)?,
            StencilFunc: compare(func),
        })
    };
    let front = face(dc >> 8, sc)?;
    // BACKFACE_ENABLE: the back face has its own function and operations.
    let back = if dc >> 7 & 1 != 0 { face(dc >> 20, sc >> 12)? } else { front };
    let depth = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: (dc >> 1 & 1 != 0).into(),
        DepthWriteMask: if dc >> 2 & 1 != 0 { D3D12_DEPTH_WRITE_MASK_ALL } else { D3D12_DEPTH_WRITE_MASK_ZERO },
        DepthFunc: compare(dc >> 4),
        StencilEnable: (dc & 1 != 0).into(),
        StencilReadMask: (masks >> 8) as u8,
        StencilWriteMask: (masks >> 16) as u8,
        FrontFace: front,
        BackFace: back,
    };
    Ok(State { blend, rasterizer, depth })
}

/// A subobject as a stream holds it, for [`GraphicsState::read`].
#[repr(C)]
struct Sub<T> {
    kind: u32,
    data: T,
}
const _: () = assert!(std::mem::offset_of!(Sub<D3D12_INPUT_LAYOUT_DESC>, data) == 8);
const _: () = assert!(std::mem::offset_of!(Sub<D3D12_BLEND_DESC>, data) == 4);
const _: () = assert!(std::mem::offset_of!(Sub<D3D12_RASTERIZER_DESC>, data) == 4);

fn feed<T>(g: &mut GraphicsState, kind: u32, data: T) {
    let sub = Sub { kind, data };
    // SAFETY: a whole subobject of that kind.
    unsafe { g.read(kind, (&raw const sub).cast()) };
}

/// The graphics state of pairs 0 and 1, taken in as a stream's would be (formats converted
/// alike).
pub(crate) fn graphics_state(state_part: &[u8], meta_part: &[u8]) -> Result<GraphicsState, &'static str> {
    let m = meta(meta_part)?;
    let s = state(state_part, m.target_count())?;
    let mut g = GraphicsState::default();
    feed(&mut g, 8, s.blend);
    feed(&mut g, 9, m.sample_mask);
    feed(&mut g, 10, s.rasterizer);
    feed(&mut g, 11, s.depth);
    let elements: Vec<D3D12_INPUT_ELEMENT_DESC> = m
        .inputs
        .iter()
        .map(|e| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(e.name.as_ptr().cast()),
            SemanticIndex: e.numbers[0],
            Format: DXGI_FORMAT(e.numbers[1] as i32),
            InputSlot: e.numbers[2],
            AlignedByteOffset: e.numbers[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(e.numbers[4] as i32),
            InstanceDataStepRate: e.numbers[5],
        })
        .collect();
    if !elements.is_empty() {
        feed(&mut g, 12, D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: elements.len() as u32 });
    }
    feed(&mut g, 14, u32::from(m.topology));
    let mut targets = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: m.target_count() as u32, ..Default::default() };
    for (t, &f) in targets.RTFormats.iter_mut().zip(&m.targets) {
        t.0 = i32::from(f);
    }
    feed(&mut g, 15, targets);
    feed(&mut g, 16, u32::from(m.depth_format));
    feed(&mut g, 17, DXGI_SAMPLE_DESC { Count: m.samples[0], Quality: m.samples[1] });
    Ok(g)
}

/// Where a program of the containers met is: a container of this run, or one in the
/// pipeline book (stage number, place and length in its file).
#[derive(Clone)]
enum Source {
    Live(Arc<Shader>),
    Book { stage: u8, at: u64, len: u32 },
}

#[derive(Default)]
struct Index {
    heads: HashMap<(HwStage, Head), Source>,
    /// The book has been read into it.
    book: bool,
}

static INDEX: Mutex<Option<Index>> = Mutex::new(None);

/// The heads of a container's programs.
fn heads(container: &[u8]) -> Vec<(HwStage, Head)> {
    use victory_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else { return Vec::new() };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { return Vec::new() };
    let Ok(programs) = victory_shader::native_programs(part.data) else { return Vec::new() };
    programs.into_iter().filter_map(|p| Some((p.stage, p.code.get(..HEAD)?.try_into().ok()?))).collect()
}

/// A container the title passed (new this run): its programs can be found by their heads.
pub(crate) fn note(shader: &Arc<Shader>) {
    if !(graphics_on() || compute_on() || watching()) {
        return;
    }
    let found = heads(&shader.container);
    let mut index = INDEX.lock().unwrap_or_else(|e| e.into_inner());
    let index = index.get_or_insert_with(Index::default);
    for key in found {
        index.heads.insert(key, Source::Live(shader.clone()));
    }
}

/// The container holding the program of `stage` with these hash words.
fn find(stage: HwStage, head: &Head) -> Option<Arc<Shader>> {
    let source = {
        let mut index = INDEX.lock().unwrap_or_else(|e| e.into_inner());
        let index = index.get_or_insert_with(Index::default);
        if !index.book {
            index.book = true;
            let began = std::time::Instant::now();
            let mut containers = 0;
            super::known::each_container(|stage, at, bytes| {
                containers += 1;
                for key in heads(bytes) {
                    index.heads.entry(key).or_insert(Source::Book { stage, at, len: bytes.len() as u32 });
                }
            });
            tracing::info!(containers, programs = index.heads.len(), ms = began.elapsed().as_millis() as u64, "the pipeline book's programs indexed for deserialized pipelines");
        }
        index.heads.get(&(stage, *head)).cloned()?
    };
    match source {
        Source::Live(shader) => Some(shader),
        Source::Book { stage, at, len } => {
            let bytes = super::known::container_at(at, len)?;
            // The same bytes as the title's: shared with its pipelines, translated once.
            Some(super::shader(super::known::stage_name(stage)?, &bytes))
        }
    }
}

/// Made and refused, per method (graphics, compute).
static MADE: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
/// Reasons already logged.
static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

fn count(which: usize, made: Result<(), &'static str>) {
    let n = MADE[which][usize::from(made.is_err())].fetch_add(1, Ordering::Relaxed) + 1;
    let [ok, refused] = [&MADE[which][0], &MADE[which][1]].map(|n| n.load(Ordering::Relaxed));
    let method = ["DeserializeGraphicsPipelineStateX", "DeserializeComputePipelineStateX"][which];
    if let Err(why) = made {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&why) {
            said.push(why);
            tracing::warn!(method, why, "a deserialized pipeline refused: the title creates it from its containers");
        }
    }
    if n.is_power_of_two() {
        tracing::info!(method, ok, refused, "deserialized pipelines");
    }
}

/// Device method 0x1c8 with `VICTORY_DESERIALIZE_GFX=1`: the pipeline handed out, or `None`
/// (off, or refused) for the method's stub.
pub(crate) fn graphics(desc: *const u8, iid: *const Iid, out: *mut This) -> Option<HRESULT> {
    if !graphics_on() {
        return None;
    }
    let made = (|| {
        let d = Description::at(desc, PAIRS).ok_or("description not readable")?;
        let stages = graphics_stages(&d)?;
        let state = graphics_state(&d.part(STATE, 0x400)?, &d.part(META, 0x1000)?)?;
        let mut shaders = Vec::with_capacity(stages.len());
        for (pair, stage) in stages {
            shaders.push(find(stage, &d.head(pair)?).ok_or("a program in no container met")?);
        }
        Ok((shaders, state))
    })();
    count(0, made.as_ref().map(|_| ()).map_err(|&e| e));
    let (shaders, state) = made.ok()?;
    Some(super::hand_out(shaders, Some(Box::new(state)), iid, out))
}

/// Device method 0x218 with `VICTORY_DESERIALIZE_COMPUTE=1`: as [`graphics`]; the pipeline is the
/// title's container of that program.
pub(crate) fn compute(desc: *const u8, iid: *const Iid, out: *mut This) -> Option<HRESULT> {
    if !compute_on() {
        return None;
    }
    let made = (|| {
        let d = Description::at(desc, COMPUTE_PAIRS).ok_or("description not readable")?;
        find(HwStage::Cs, &d.head(COMPUTE_CODE)?).ok_or("a program in no container met")
    })();
    count(1, made.as_ref().map(|_| ()).map_err(|&e| e));
    Some(super::hand_out(vec![made.ok()?], None, iid, out))
}

/// `VICTORY_DESERIALIZE_WATCH=1` (or a dump): whether the title creates, on the same thread right
/// after a refused description, a pipeline of the same programs, counted and logged.
fn watching() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_DESERIALIZE_WATCH") || std::env::var_os("VICTORY_DESERIALIZE_DUMP").is_some())
}

thread_local! {
    /// The heads of this thread's last refused description.
    static REFUSED: std::cell::RefCell<Option<Vec<Head>>> = const { std::cell::RefCell::new(None) };
}

/// Followed by a pipeline of the same programs, and by another.
static FOLLOWED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Device method `slot` refused the description at `desc` (the stub).
pub(crate) fn refused(slot: usize, desc: *const u8) {
    if !watching() {
        return;
    }
    let Some(d) = Description::at(desc, if slot == 0x218 { COMPUTE_PAIRS } else { PAIRS }) else { return };
    let pairs: &[usize] = if slot == 0x218 { &[COMPUTE_CODE] } else { &[PIXEL, VERTEX, MESH] };
    let heads: Vec<Head> = pairs.iter().filter(|&&i| d.present(i)).filter_map(|&i| d.head(i).ok()).collect();
    REFUSED.with(|r| *r.borrow_mut() = Some(heads));
}

/// A pipeline is created from `shaders` (any method).
pub(crate) fn created(shaders: &[Arc<Shader>]) {
    if !watching() {
        return;
    }
    let Some(wanted) = REFUSED.with(|r| r.borrow_mut().take()) else { return };
    let have: Vec<Head> = shaders.iter().flat_map(|s| heads(&s.container)).map(|(_, h)| h).collect();
    let same = !wanted.is_empty() && wanted.iter().all(|h| have.contains(h));
    let n = FOLLOWED[usize::from(!same)].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let [same, other] = [&FOLLOWED[0], &FOLLOWED[1]].map(|n| n.load(Ordering::Relaxed));
        tracing::info!(same, other, "pipelines created right after a refused deserialization: of the same programs, of others (VICTORY_DESERIALIZE_WATCH)");
    }
}

/// `VICTORY_DESERIALIZE_DUMP=<dir>`: what call `call` (from 1) of device method `slot` passed, to
/// `<dir>/<slot>-<call>.bin`:
///
/// ```text
/// "VDSR" u32 slot, u32 call, u32 pairs (15), u32 root signature bytes, u32 0
/// u64 x31  the description's words as read
/// per pair u64 pointer, u64 size, then the bytes (size 0 and none if null or unreadable)
/// the root signature's serialized form
/// ```
///
/// The first `VICTORY_DESERIALIZE_DUMP_COUNT` calls of each method (4096 by default).
pub(crate) fn dump(slot: usize, call: u32, desc: *const u8) {
    static DIR: OnceLock<Option<(std::path::PathBuf, u32)>> = OnceLock::new();
    let Some((dir, most)) = DIR.get_or_init(|| {
        let dir = std::env::var_os("VICTORY_DESERIALIZE_DUMP")?;
        let most = std::env::var("VICTORY_DESERIALIZE_DUMP_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        let _ = std::fs::create_dir_all(&dir);
        tracing::info!(dir = ?dir, most, "deserialized pipeline descriptions are saved (VICTORY_DESERIALIZE_DUMP)");
        Some((dir.into(), most))
    }) else {
        return;
    };
    if call > *most {
        return;
    }
    let pairs = if slot == 0x218 { COMPUTE_PAIRS } else { PAIRS };
    let Some(mut words) = read(desc as u64, 8 + 16 * pairs) else { return };
    words.resize(DESCRIPTION, 0);
    let Some(d) = Description::parse(&words) else { return };
    let root = crate::root::blob_of(d.root as usize as This).unwrap_or_default();
    let mut out = b"VDSR".to_vec();
    for v in [slot as u32, call, PAIRS as u32, root.len() as u32, 0] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&words);
    for (at, size) in d.pairs {
        let bytes = usize::try_from(size).ok().filter(|_| at != 0).and_then(|s| read(at, s)).unwrap_or_default();
        out.extend_from_slice(&at.to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&bytes);
    }
    out.extend_from_slice(&root);
    let _ = std::fs::write(dir.join(format!("{slot:x}-{call}.bin")), out);
}

#[cfg(test)]
mod tests;
