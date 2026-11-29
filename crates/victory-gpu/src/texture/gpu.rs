//! Texture detiling on the host GPU (`VICTORY_GPU_DETILE`, off).
//!
//! `VICTORY_GPU_DETILE=1`: a title texture's staging buffer is a buffer in
//! write-back system memory that shaders may write ([`crate::host::Host::shared_buffer`]),
//! laid out as `[linear subresources | the tiled bytes | the layout's block
//! offset tables]`. A refresh that finds the texture changed copies the tiled
//! bytes in as they are (one straight copy, where the CPU detiler wrote
//! 8-32-byte pieces into write-combined memory), and the prelude that uploads
//! the texture first runs one compute dispatch per subresource that puts the
//! elements in their linear rows, then copies the rows into the host texture
//! as before. An upload recorded anywhere else (inside a title list, on the
//! copy queue of the uploads ahead, for a bake) detiles on the CPU from the
//! tiled bytes in the buffer (cached memory, so that read is cheap).
//!
//! `VICTORY_GPU_DETILE=wb`: the same write-back staging buffers, detiled on
//! the CPU as before (tells how much of the gain is the memory kind).
//!
//! Only linear-free, XOR-free single-sampled layouts the CPU detiler handles
//! (`Layout::block_offsets`), whole textures (not levels on demand). The
//! result is byte for byte the CPU detiler's (the tests below).

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

/// 0 off, 1 GPU, 2 write-back staging with the CPU detiler.
pub(crate) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_GPU_DETILE").as_deref() {
        Ok("1") => 1,
        Ok("wb") | Ok("2") => 2,
        _ => 0,
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=23, b0), UAV(u0)"
cbuffer C : register(b0) {
    uint tbase; uint slice_size; uint first_slice; uint b2;
    uint lbase; uint row_pitch; uint depth_pitch;
    uint width; uint height; uint depth;
    uint elog2; uint bwl; uint bhl; uint bpr; uint bl;
    uint tailx; uint taily; uint txat; uint tyat; uint tzat;
    uint lin; uint mpitch; uint dpr;
};
RWByteAddressBuffer buf : register(u0);
uint tiled(uint x, uint y, uint z) {
    uint zz = first_slice + z;
    uint s = zz / b2;
    uint inner = zz - s * b2;
    uint base = tbase + s * slice_size;
    if (lin != 0u) return base + ((y * mpitch + x) << elog2);
    uint xx = x + tailx, yy = y + taily;
    uint row = (((yy >> bhl) * bpr) << bl)
        + (buf.Load(tyat + ((yy & ((1u << bhl) - 1u)) << 2)) | buf.Load(tzat + (inner << 2)));
    uint col = ((xx >> bwl) << bl) + buf.Load(txat + ((xx & ((1u << bwl) - 1u)) << 2));
    return base + row + col;
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dpr) return;
    uint y = id.y, z = id.z;
    uint b = id.x * 4u;
    uint at = lbase + z * depth_pitch + y * row_pitch + b;
    uint n = 1u << elog2;
    if (elog2 >= 2u) {
        buf.Store(at, buf.Load(tiled(b >> elog2, y, z) + (b & (n - 1u))));
        return;
    }
    uint row_bytes = width << elog2;
    uint v = 0u, keep = 0u;
    [unroll] for (uint j = 0u; j < 4u; j++) {
        uint bj = b + j;
        if (bj < row_bytes) {
            uint a = tiled(bj >> elog2, y, z) + (bj & (n - 1u));
            v |= ((buf.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xffu) << (j * 8u);
        } else {
            keep |= 0xffu << (j * 8u);
        }
    }
    if (keep != 0u) v |= buf.Load(at) & keep;
    buf.Store(at, v);
}
"#;

const CONSTANTS: usize = 23;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = crate::host::host()?;
        let code = crate::host::compile(SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is in it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .ok()?;
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// One subresource of a staging buffer: the title's mip and array slice,
/// where its rows begin in the buffer, their pitch and count.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sub {
    pub mip: u32,
    pub slice: u32,
    pub offset: u64,
    pub row_pitch: u32,
    pub rows: u32,
    /// Bytes of the buffer from `offset` the CPU detiler may write.
    pub len: u64,
}

/// What the dispatches of one staging buffer need.
#[derive(Debug)]
pub(crate) struct Plan {
    /// Where the tiled bytes and the tables lie in the buffer, its size.
    pub tiled_at: u64,
    pub tables_at: u64,
    pub size: u64,
    tables: Vec<u32>,
    /// Per subresource: the constants and the group counts.
    dispatches: Vec<([u32; CONSTANTS], [u32; 3])>,
}

/// The plan for `layout`'s subresources `subs` in a buffer whose linear part
/// is `linear` bytes, `read` bytes of tiled memory; `None` where the CPU
/// detiler must do it (or would refuse it).
pub(crate) fn plan(layout: &victory_formats::texture::Layout, subs: &[Sub], linear: u64, read: u64) -> Option<Plan> {
    use victory_formats::texture::{Dimension, Swizzle};
    let d = &layout.desc;
    if d.samples != 1 || !layout.addressable() || layout.size >= 1 << 31 || linear + read >= 1 << 31 {
        return None;
    }
    let lin = d.swizzle == Swizzle::LINEAR;
    let (tx, ty, tz): (&[u32], &[u32], &[u32]) = match layout.block_offsets() {
        Some([x, y, z]) => (x, y, z),
        None if lin => (&[0], &[0], &[0]),
        None => return None,
    };
    let tiled_at = linear.next_multiple_of(256);
    let tables_at = (tiled_at + read).next_multiple_of(256);
    let mut tables = Vec::with_capacity(tx.len() + ty.len() + tz.len());
    let (txat, tyat, tzat) = (tables_at, tables_at + 4 * tx.len() as u64, tables_at + 4 * (tx.len() + ty.len()) as u64);
    tables.extend_from_slice(tx);
    tables.extend_from_slice(ty);
    tables.extend_from_slice(tz);
    let size = tables_at + 4 * tables.len() as u64;
    let elog2 = d.element_bytes.trailing_zeros();
    let [bw, bh, b2] = layout.block;
    let block_log2 = layout.alignment.trailing_zeros();
    let mut dispatches = Vec::with_capacity(subs.len());
    for s in subs {
        let m = *layout.mips.get(s.mip as usize)?;
        let three_d = d.dimension == Dimension::Tex3d;
        let first = if three_d { 0 } else { s.slice };
        if (three_d && s.slice != 0) || first >= layout.slices {
            return None;
        }
        // The CPU detiler's checks (`Layout::walk`).
        let row_bytes = u64::from(m.width) << elog2;
        let pitch = u64::from(s.row_pitch);
        let depth_pitch = pitch * u64::from(s.rows);
        let slice_bytes = u64::from(m.height - 1) * pitch + row_bytes;
        let need = u64::from(m.depth - 1) * depth_pitch + slice_bytes;
        if pitch < row_bytes || s.len < need || read < layout.bytes_from(s.mip) || (m.depth > 1 && depth_pitch < slice_bytes)
        {
            return None;
        }
        if !lin && (!bw.is_power_of_two() || !bh.is_power_of_two() || tx.len() != bw as usize || ty.len() != bh as usize) {
            return None;
        }
        let tail = m.tail.map_or((0, 0), |t| (t.x, t.y));
        let thick_b2 = if layout.thick { b2 } else { 1 };
        if layout.thick && tz.len() < b2 as usize {
            return None;
        }
        let dpr = row_bytes.div_ceil(4) as u32;
        let c = [
            (tiled_at + m.offset) as u32,
            layout.slice_size as u32,
            first,
            thick_b2,
            s.offset as u32,
            s.row_pitch,
            depth_pitch as u32,
            m.width,
            m.height,
            m.depth,
            elog2,
            bw.trailing_zeros(),
            bh.trailing_zeros(),
            if lin { 0 } else { m.pitch / bw },
            block_log2,
            tail.0,
            tail.1,
            txat as u32,
            tyat as u32,
            tzat as u32,
            u32::from(lin),
            m.pitch,
            dpr,
        ];
        dispatches.push((c, [dpr.div_ceil(64), m.height, m.depth]));
    }
    Some(Plan { tiled_at, tables_at, size, tables, dispatches })
}

impl Plan {
    /// Writes the tables into the buffer mapped at `data`.
    ///
    /// # Safety
    /// `data` maps at least [`Plan::size`] bytes.
    pub(crate) unsafe fn write_tables(&self, data: *mut u8) {
        // SAFETY: the caller's.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.tables.as_ptr().cast::<u8>(),
                data.add(self.tables_at as usize),
                self.tables.len() * 4,
            )
        };
    }

    /// Records the dispatches into `list`, which leave the buffer in the
    /// unordered-access state (`record_after` moves it on). `false`: no
    /// pipeline (nothing recorded).
    ///
    /// # Safety
    /// An open direct or compute list whose compute state may be replaced;
    /// `buffer` lives until it has run and is in the common state.
    pub(crate) unsafe fn record(&self, list: &ID3D12GraphicsCommandList, buffer: &ID3D12Resource, base: u64) -> bool {
        let Some(pass) = pass() else {
            return false;
        };
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRootUnorderedAccessView(1, buffer.GetGPUVirtualAddress() + base);
            for (c, [x, y, z]) in &self.dispatches {
                if *x == 0 || *y == 0 || *z == 0 {
                    continue;
                }
                list.SetComputeRoot32BitConstants(0, CONSTANTS as u32, c.as_ptr().cast(), 0);
                list.Dispatch(*x, *y, *z);
            }
        }
        true
    }

    /// Dispatches recorded per frame line (for the stats).
    pub(crate) fn dispatches(&self) -> usize {
        self.dispatches.len()
    }
}

/// The barrier from the dispatches' writes to the copies' reads.
pub(crate) fn to_copy(buffer: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    crate::host::transition(buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)
}

/// The barrier back to the common state once the copies are recorded.
pub(crate) fn to_common(buffer: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    crate::host::transition(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

    /// Footprints as D3D12 lays them out: rows 256-byte pitched, each
    /// subresource 512-byte aligned.
    fn subs(layout: &Layout) -> (Vec<Sub>, u64) {
        let d = &layout.desc;
        let n = u64::from(d.element_bytes);
        let three_d = d.dimension == Dimension::Tex3d;
        let slices = if three_d { 1 } else { d.depth };
        let mut out = Vec::new();
        let mut at = 0u64;
        for slice in 0..slices {
            for mip in 0..d.mips {
                let m = layout.mips[mip as usize];
                at = at.next_multiple_of(512);
                let pitch = (u64::from(m.width) * n).next_multiple_of(256);
                let len = pitch * u64::from(m.height) * u64::from(m.depth);
                out.push(Sub { mip, slice, offset: at, row_pitch: pitch as u32, rows: m.height, len });
                at += len;
            }
        }
        (out, at)
    }

    fn layouts() -> Vec<Layout> {
        let mut all = Vec::new();
        let sizes: [(u32, u32, u32); 8] = [(1, 1, 1), (7, 5, 1), (64, 64, 1), (100, 37, 1), (256, 256, 1), (333, 129, 2), (1024, 512, 1), (40, 24, 3)];
        for &swizzle in &[0u32, 1, 2, 5, 6, 9, 10] {
            for (eb, block) in [(1u32, 1u32), (2, 1), (4, 1), (8, 1), (16, 1), (8, 4), (16, 4)] {
                for &(w, h, a) in &sizes {
                    for mips in [1u32, 0] {
                        let full = 32 - w.max(h).leading_zeros();
                        let desc = Desc {
                            dimension: Dimension::Tex2d,
                            width: w,
                            height: h,
                            depth: a,
                            mips: if mips == 0 { full } else { 1 },
                            element_bytes: eb,
                            block,
                            samples: 1,
                            swizzle: Swizzle(swizzle),
                        };
                        if let Ok(l) = Layout::new(&desc) {
                            all.push(l);
                        }
                    }
                }
            }
        }
        // 3D: thick standard modes, thin Z, linear.
        for &swizzle in &[0u32, 5, 9] {
            for eb in [1u32, 4, 8, 16] {
                for (w, h, dd) in [(16, 16, 16), (37, 21, 9), (64, 32, 8)] {
                    for mips in [1u32, 3] {
                        let desc = Desc {
                            dimension: Dimension::Tex3d,
                            width: w,
                            height: h,
                            depth: dd,
                            mips,
                            element_bytes: eb,
                            block: 1,
                            samples: 1,
                            swizzle: Swizzle(swizzle),
                        };
                        if let Ok(l) = Layout::new(&desc) {
                            all.push(l);
                        }
                    }
                }
            }
        }
        all
    }

    /// Every layout the GPU path takes, detiled on the card, is byte for byte
    /// what the CPU detiler writes (padding bytes the CPU leaves alone too).
    #[test]
    fn gpu_detile_matches_the_cpu_detiler() {
        let Some(host) = crate::host::host() else {
            eprintln!("no host device: not run");
            return;
        };
        let all = layouts();
        let mut checked = 0;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for layout in &all {
            let (subs, linear) = subs(layout);
            let read = layout.size;
            let Some(plan) = plan(layout, &subs, linear, read) else {
                panic!("not planned: {:?}", layout.desc);
            };
            let tiled: Vec<u8> = (0..read).map(|_| next() as u8).collect();
            let garbage: Vec<u8> = (0..linear).map(|_| next() as u8).collect();
            let mut expected = garbage.clone();
            for s in &subs {
                let to = &mut expected[s.offset as usize..(s.offset + s.len) as usize];
                let rows = u64::from(s.rows) * u64::from(s.row_pitch);
                layout.detile(&tiled, s.mip, s.slice, to, s.row_pitch as usize, rows as usize).expect("cpu detile");
            }
            let (buffer, data) = host.shared_buffer(plan.size).expect("buffer");
            // SAFETY: the mapping of plan.size bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(garbage.as_ptr(), data, linear as usize);
                std::ptr::copy_nonoverlapping(tiled.as_ptr(), data.add(plan.tiled_at as usize), read as usize);
                plan.write_tables(data);
            }
            crate::host::run_and_wait(host, |list| {
                // SAFETY: an open list; the buffer is waited for.
                unsafe { assert!(plan.record(list, &buffer, 0), "no pipeline") };
            })
            .expect("ran");
            // SAFETY: the card has run.
            let got = unsafe { std::slice::from_raw_parts(data, linear as usize) };
            if let Some(k) = (0..linear as usize).find(|&k| got[k] != expected[k]) {
                panic!("{:?}: byte {k:#x} is {:#x}, the CPU's {:#x}", layout.desc, got[k], expected[k]);
            }
            checked += 1;
        }
        eprintln!("{checked} layouts detiled the same on the card");
        assert!(checked > 300);
    }
}
