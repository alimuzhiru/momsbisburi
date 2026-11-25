//! An offline GPU benchmark of translated mesh programs: the pipeline of a
//! mesh shader (and the title's pixel shader, or depth only), `DispatchMesh`
//! called again and again on the host GPU, timed with timestamps.
//!
//! The shaders must be translated with [`super::set_bench_bindings`]: every
//! view they read is then a slot of ours of the kind the code declares
//! ([`super::bench_slot`]), so the data can be anything without a read
//! leaving its view. The buffers hold one dword repeated (`pattern`), the
//! user data another; textures are null views. Data is the same in every
//! lane and group, so the work is the program's on one input (its branches
//! as that input takes them), not a frame's: comparisons between two
//! translations of one program on one pattern are what it is for.
//!
//! With a uniform pattern, every vertex of a group lands on the same point:
//! triangles have no area and the pixel shader does not run, so the time is
//! the mesh stage's (and primitive set-up's).

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::HostShader;
use super::host::{Host, err, sig, target_format};
use crate::dxbc::FourCC;

/// What to run.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    /// Groups per `DispatchMesh`.
    pub groups: u32,
    /// `DispatchMesh` calls per timed run.
    pub draws: u32,
    /// Timed runs (the first one more is not timed).
    pub runs: u32,
    /// The dword every buffer holds.
    pub pattern: u32,
    /// The dword every user-data constant holds.
    pub user: u32,
    /// A timestamp between every two calls (as a per-command timing run
    /// takes them), not only around the run.
    pub each: bool,
    /// Before every call, what the run does for an indirect mesh draw whose
    /// record it clamps alone (`victory-gpu`'s `indirect::bound`): a wait for
    /// earlier shader writes, a one-group compute dispatch of its own between
    /// two barriers, then the call through `ExecuteIndirect`.
    pub clamp: bool,
    /// With `clamp`: the most records one clamp pass takes ahead of the
    /// draws that read them (0 or 1: each its own pass), as indirect
    /// windows do: the first record alone, then 16, then twice as many each
    /// pass up to this.
    pub window: u32,
    /// A compute dispatch of ours (that touches no argument) after every
    /// `every` calls (0: none), as the title's passes between its draws.
    pub every: u32,
    /// Those dispatches end the window (window mode 1); else it stays open
    /// (mode 2).
    pub restart: bool,
}

/// Microseconds per `DispatchMesh` of each timed run.
pub type Timing = Vec<f64>;

const BUFFER: u64 = 32 << 20;
const TARGET: (u32, u32) = (1920, 1080);

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

fn barrier(
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier never releases.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// The class of a typed view's format: float, unsigned, signed.
fn typed_format(class: u32) -> DXGI_FORMAT {
    match class {
        1 => DXGI_FORMAT_R32G32B32A32_UINT,
        2 => DXGI_FORMAT_R32G32B32A32_SINT,
        _ => DXGI_FORMAT_R32G32B32A32_FLOAT,
    }
}

impl Host {
    /// Times `ms` (with `ps`, or depth only) as [`Shape`] says. Both must be
    /// translated with bench bindings ([`super::set_bench_bindings`]).
    pub fn bench_mesh(
        &self,
        ms: &HostShader,
        ps: Option<&HostShader>,
        shape: Shape,
    ) -> Result<Timing, String> {
        let dev = &self.device;
        let mut stages = vec![(ms, D3D12_SHADER_VISIBILITY_MESH)];
        if let Some(ps) = ps {
            stages.push((ps, D3D12_SHADER_VISIBILITY_PIXEL));
        }
        if stages.iter().any(|(s, _)| {
            !s.root_cbvs.is_empty() || !s.root_srvs.is_empty() || !s.root_uavs.is_empty()
        }) {
            return Err("root views: not translated with bench bindings".into());
        }
        let root = self.root_signature_for(&stages)?;
        let pso = self.mesh_pipeline_depth(&root, &ms.dxil, ps.map(|p| p.dxil.as_slice()))?;
        // SAFETY: D3D12 calls with descriptions that outlive them; resources
        // are kept alive until the fence says the GPU is done.
        unsafe {
            let make = |heap: D3D12_HEAP_TYPE,
                        desc: &D3D12_RESOURCE_DESC,
                        state: D3D12_RESOURCE_STATES,
                        clear: Option<&D3D12_CLEAR_VALUE>|
             -> Result<ID3D12Resource, String> {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    desc,
                    state,
                    clear.map(|c| c as *const _),
                    &mut r,
                )
                .map_err(err)?;
                r.ok_or_else(|| "no resource".to_string())
            };
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(err)?;
            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(err)?;
            let list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso)
                .map_err(err)?;
            let list6: ID3D12GraphicsCommandList6 = list.cast().map_err(err)?;
            // The data: one pattern buffer (read views), one scratch buffer (written views).
            let data = make(
                D3D12_HEAP_TYPE_DEFAULT,
                &buffer_desc(BUFFER, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
            )?;
            let scratch = make(
                D3D12_HEAP_TYPE_DEFAULT,
                &buffer_desc(BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
            )?;
            let upload = make(
                D3D12_HEAP_TYPE_UPLOAD,
                &buffer_desc(BUFFER, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
            )?;
            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p)).map_err(err)?;
            std::slice::from_raw_parts_mut(p.cast::<u32>(), (BUFFER / 4) as usize)
                .fill(shape.pattern);
            upload.Unmap(0, None);
            list.CopyBufferRegion(&data, 0, &upload, 0, BUFFER);
            list.ResourceBarrier(&[barrier(
                &data,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            )]);
            // The views, each at its bench slot.
            let slots = super::BENCH_SLOTS;
            let views: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: slots,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .map_err(err)?;
            let size = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let at = |slot: u32| {
                let mut h = views.GetCPUDescriptorHandleForHeapStart();
                h.ptr += (slot * size) as usize;
                h
            };
            for slot in 0..slots {
                let null_raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            NumElements: 1,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                dev.CreateShaderResourceView(None, Some(&null_raw), at(slot));
            }
            let srv = |slot: u32, desc: D3D12_SHADER_RESOURCE_VIEW_DESC, real: bool| {
                dev.CreateShaderResourceView(real.then_some(&data), Some(&desc), at(slot));
            };
            let uav = |slot: u32, desc: D3D12_UNORDERED_ACCESS_VIEW_DESC, real: bool| {
                dev.CreateUnorderedAccessView(
                    real.then_some(&scratch),
                    None,
                    Some(&desc),
                    at(slot),
                );
            };
            let srv_desc = |format, dim, anon| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: dim,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: anon,
            };
            for class in 0..3 {
                let f = typed_format(class);
                let slot = |kind: u32, u: u32| {
                    super::bench_slot(kind | u << 12, [9, 5, 4][class as usize])
                };
                // typed buffers
                srv(
                    slot(10, 0),
                    srv_desc(
                        f,
                        D3D12_SRV_DIMENSION_BUFFER,
                        D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                NumElements: (BUFFER / 16) as u32,
                                ..Default::default()
                            },
                        },
                    ),
                    true,
                );
                uav(
                    slot(10, 1),
                    D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: f,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV {
                                NumElements: (BUFFER / 16) as u32,
                                ..Default::default()
                            },
                        },
                    },
                    true,
                );
                // textures: null views of each dimension
                let tex = |kind: u32| -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
                    let (dim, anon) = match kind {
                        1 => (
                            D3D12_SRV_DIMENSION_TEXTURE1D,
                            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture1D: D3D12_TEX1D_SRV {
                                    MipLevels: 1,
                                    ..Default::default()
                                },
                            },
                        ),
                        2 => (
                            D3D12_SRV_DIMENSION_TEXTURE2D,
                            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_SRV {
                                    MipLevels: 1,
                                    ..Default::default()
                                },
                            },
                        ),
                        3 => (
                            D3D12_SRV_DIMENSION_TEXTURE2DMS,
                            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2DMS: D3D12_TEX2DMS_SRV::default(),
                            },
                        ),
                        4 => (
                            D3D12_SRV_DIMENSION_TEXTURE3D,
                            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture3D: D3D12_TEX3D_SRV {
                                    MipLevels: 1,
                                    ..Default::default()
                                },
                            },
                        ),
                        5 => (
                            D3D12_SRV_DIMENSION_TEXTURECUBE,
                            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                TextureCube: D3D12_TEXCUBE_SRV {
                                    MipLevels: 1,
                                    ..Default::default()
                                },
                            },
                        ),
                        6 => (
                            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                                    MipLevels: 1,
                                    ArraySize: 1,
                                    ..Default::default()
                                },
                            },
                        ),
                        7 => (
                            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                                    MipLevels: 1,
                                    ArraySize: 1,
                                    ..Default::default()
                                },
                            },
                        ),
                        8 => (
                            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
                            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV {
                                    ArraySize: 1,
                                    ..Default::default()
                                },
                            },
                        ),
                        9 => (
                            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
                                    MipLevels: 1,
                                    NumCubes: 1,
                                    ..Default::default()
                                },
                            },
                        ),
                        _ => return None,
                    };
                    Some(srv_desc(f, dim, anon))
                };
                for kind in 1..=9 {
                    if let Some(d) = tex(kind) {
                        srv(slot(kind, 0), d, false);
                    }
                }
                for (kind, dim, anon) in [
                    (
                        1,
                        D3D12_UAV_DIMENSION_TEXTURE1D,
                        D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture1D: D3D12_TEX1D_UAV::default(),
                        },
                    ),
                    (
                        2,
                        D3D12_UAV_DIMENSION_TEXTURE2D,
                        D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_UAV::default(),
                        },
                    ),
                    (
                        4,
                        D3D12_UAV_DIMENSION_TEXTURE3D,
                        D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture3D: D3D12_TEX3D_UAV {
                                WSize: 1,
                                ..Default::default()
                            },
                        },
                    ),
                    (
                        6,
                        D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
                        D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture1DArray: D3D12_TEX1D_ARRAY_UAV {
                                ArraySize: 1,
                                ..Default::default()
                            },
                        },
                    ),
                    (
                        7,
                        D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                        D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                                ArraySize: 1,
                                ..Default::default()
                            },
                        },
                    ),
                ] {
                    uav(
                        slot(kind, 1),
                        D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: f,
                            ViewDimension: dim,
                            Anonymous: anon,
                        },
                        false,
                    );
                }
            }
            // raw buffers
            srv(
                super::bench_slot(11, 0),
                srv_desc(
                    DXGI_FORMAT_R32_TYPELESS,
                    D3D12_SRV_DIMENSION_BUFFER,
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            NumElements: (BUFFER / 4) as u32,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                ),
                true,
            );
            uav(
                super::bench_slot(11 | 0x1000, 0),
                D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            NumElements: (BUFFER / 4) as u32,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                },
                true,
            );
            // structured buffers by stride
            for dwords in 1..=256u32 {
                let stride = dwords * 4;
                srv(
                    super::bench_slot(12, stride),
                    srv_desc(
                        DXGI_FORMAT_UNKNOWN,
                        D3D12_SRV_DIMENSION_BUFFER,
                        D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                NumElements: (BUFFER / u64::from(stride)) as u32,
                                StructureByteStride: stride,
                                ..Default::default()
                            },
                        },
                    ),
                    true,
                );
                uav(
                    super::bench_slot(12 | 0x1000, stride),
                    D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_UNKNOWN,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV {
                                NumElements: (BUFFER / u64::from(stride)) as u32,
                                StructureByteStride: stride,
                                ..Default::default()
                            },
                        },
                    },
                    true,
                );
            }
            // constant buffers
            dev.CreateConstantBufferView(
                Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    BufferLocation: data.GetGPUVirtualAddress(),
                    SizeInBytes: 65536,
                }),
                at(super::bench_slot(13, 0)),
            );
            // samplers: 0 plain, 1 comparison
            let samplers: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .map_err(err)?;
            let sampler_size =
                dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
            for (n, filter) in [
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
            ]
            .into_iter()
            .enumerate()
            {
                let mut h = samplers.GetCPUDescriptorHandleForHeapStart();
                h.ptr += n * sampler_size as usize;
                dev.CreateSampler(
                    &D3D12_SAMPLER_DESC {
                        Filter: filter,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        MaxAnisotropy: 1,
                        ComparisonFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    },
                    h,
                );
            }
            // Targets as the pipeline has them.
            let (w, h) = TARGET;
            let outputs = match ps {
                Some(ps) => sig(&ps.dxil, FourCC::OSG1)?,
                None => Vec::new(),
            };
            let rtv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 8,
                    ..Default::default()
                })
                .map_err(err)?;
            let rtv_size = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            let mut rtvs = Vec::new();
            let mut keep = Vec::new();
            let targets = outputs
                .iter()
                .filter(|o| o.kind == 16)
                .map(|o| o.row.unwrap_or(0))
                .max();
            for n in 0..targets.map_or(0, |t| t + 1) {
                let format = outputs
                    .iter()
                    .find(|o| o.kind == 16 && o.row == Some(n))
                    .map_or(DXGI_FORMAT_R32G32B32A32_FLOAT, target_format);
                let t = make(
                    D3D12_HEAP_TYPE_DEFAULT,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(w),
                        Height: h,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                )?;
                let mut at = rtv_heap.GetCPUDescriptorHandleForHeapStart();
                at.ptr += (n * rtv_size) as usize;
                dev.CreateRenderTargetView(&t, None, at);
                rtvs.push(at);
                keep.push(t);
            }
            let depth_format = if outputs.iter().any(|o| o.kind == 20) {
                Some(DXGI_FORMAT_D32_FLOAT_S8X24_UINT)
            } else if ps.is_none() || outputs.iter().any(|o| matches!(o.kind, 17..=19)) {
                Some(DXGI_FORMAT_D32_FLOAT)
            } else {
                None
            };
            let dsv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .map_err(err)?;
            let dsv = dsv_heap.GetCPUDescriptorHandleForHeapStart();
            if let Some(format) = depth_format {
                let t = make(
                    D3D12_HEAP_TYPE_DEFAULT,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(w),
                        Height: h,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                    Some(&D3D12_CLEAR_VALUE {
                        Format: format,
                        Anonymous: D3D12_CLEAR_VALUE_0 {
                            DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                                Depth: 1.0,
                                Stencil: 0,
                            },
                        },
                    }),
                )?;
                dev.CreateDepthStencilView(&t, None, dsv);
                keep.push(t);
            }
            // Timestamps.
            let per_run = if shape.each { shape.draws + 1 } else { 2 };
            let count = per_run * (shape.runs + 1);
            let queries: ID3D12QueryHeap = {
                let mut q: Option<ID3D12QueryHeap> = None;
                dev.CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: count,
                        NodeMask: 0,
                    },
                    &mut q,
                )
                .map_err(err)?;
                q.ok_or("no query heap")?
            };
            let readback = make(
                D3D12_HEAP_TYPE_READBACK,
                &buffer_desc(u64::from(count) * 8, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
            )?;
            // The stand-in for the clamp pass: a one-group compute program
            // storing a dword to a raw view at slot 0.
            let clamp = if shape.clamp {
                let cs = super::host::fmad_probe().map_err(|e| e.to_string())?;
                let (croot, cpso) = self.compute_pipeline(&cs)?;
                let out = make(
                    D3D12_HEAP_TYPE_DEFAULT,
                    &buffer_desc(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                )?;
                dev.CreateUnorderedAccessView(
                    &out,
                    None,
                    Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV {
                                NumElements: 64,
                                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                                ..Default::default()
                            },
                        },
                    }),
                    at(0),
                );
                // the arguments, in a buffer of their own moved between states as the run's are
                // (records 12 bytes apart, as many as a window takes)
                let bytes = 12 * u64::from(shape.window.max(1));
                let args = make(
                    D3D12_HEAP_TYPE_DEFAULT,
                    &buffer_desc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                )?;
                let up = make(
                    D3D12_HEAP_TYPE_UPLOAD,
                    &buffer_desc(bytes, D3D12_RESOURCE_FLAG_NONE),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                )?;
                let mut p = std::ptr::null_mut();
                up.Map(0, None, Some(&mut p)).map_err(err)?;
                let records = shape.window.max(1) as usize;
                for r in std::slice::from_raw_parts_mut(p.cast::<[u32; 3]>(), records) {
                    *r = [shape.groups, 1, 1];
                }
                up.Unmap(0, None);
                list.CopyBufferRegion(&args, 0, &up, 0, bytes);
                list.ResourceBarrier(&[barrier(
                    &args,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
                let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
                    ..Default::default()
                };
                let mut signature: Option<ID3D12CommandSignature> = None;
                dev.CreateCommandSignature(
                    &D3D12_COMMAND_SIGNATURE_DESC {
                        ByteStride: 12,
                        NumArgumentDescs: 1,
                        pArgumentDescs: &arg,
                        NodeMask: 0,
                    },
                    None,
                    &mut signature,
                )
                .map_err(err)?;
                let user = vec![0u32; cs.user_data_dwords().max(1) as usize];
                let signature = signature.ok_or("no command signature")?;
                Some((croot, cpso, out, args, up, signature, user))
            } else {
                None
            };
            let uav_wait = || D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            };
            list.SetDescriptorHeaps(&[Some(views.clone()), Some(samplers.clone())]);
            list.SetGraphicsRootSignature(&root);
            for (param, (s, _)) in stages.iter().enumerate() {
                let n = s.user_data_dwords().max(1);
                let user = vec![shape.user; n as usize];
                list.SetGraphicsRoot32BitConstants(param as u32, n, user.as_ptr().cast(), 0);
            }
            list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                depth_format.map(|_| &dsv as *const _),
            );
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: w as f32,
                Height: h as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                right: w as i32,
                bottom: h as i32,
                ..Default::default()
            }]);
            let mut q = 0;
            for _ in 0..=shape.runs {
                list.EndQuery(&queries, D3D12_QUERY_TYPE_TIMESTAMP, q);
                q += 1;
                // The window: the records the last pass took, how many of
                // them were drawn, and how many the next pass takes.
                let most = shape.window.max(1);
                let (mut taken, mut drawn, mut next) = (0u32, 0u32, 1u32);
                for d in 0..shape.draws {
                    if let Some((croot, cpso, _, args, _, signature, user)) = &clamp {
                        if drawn == taken {
                            let take = next.min(most);
                            list.ResourceBarrier(&[
                                uav_wait(),
                                barrier(
                                    args,
                                    D3D12_RESOURCE_STATE_COMMON,
                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                ),
                            ]);
                            list.SetComputeRootSignature(croot);
                            list.SetPipelineState(cpso);
                            list.SetComputeRoot32BitConstants(
                                0,
                                user.len() as u32,
                                user.as_ptr().cast(),
                                0,
                            );
                            list.Dispatch(take.div_ceil(64), 1, 1);
                            list.ResourceBarrier(&[
                                uav_wait(),
                                barrier(
                                    args,
                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                                ),
                            ]);
                            list.SetPipelineState(&pso);
                            (taken, drawn) = (take, 0);
                            next = if take == 1 { 16 } else { take * 2 };
                        }
                        // the window's records leave the indirect state after
                        // each draw and come back to it by promotion
                        let at = 12 * u64::from(drawn);
                        list.ExecuteIndirect(signature, 1, args, at, None, 0);
                        list.ResourceBarrier(&[barrier(
                            args,
                            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                            D3D12_RESOURCE_STATE_COMMON,
                        )]);
                        drawn += 1;
                        if shape.every > 0 && (d + 1) % shape.every == 0 {
                            // a pass of the title's between its draws
                            list.SetComputeRootSignature(croot);
                            list.SetPipelineState(cpso);
                            list.SetComputeRoot32BitConstants(
                                0,
                                user.len() as u32,
                                user.as_ptr().cast(),
                                0,
                            );
                            list.Dispatch(1, 1, 1);
                            list.SetPipelineState(&pso);
                            if shape.restart {
                                (taken, drawn, next) = (0, 0, 1);
                            }
                        }
                    } else {
                        list6.DispatchMesh(shape.groups, 1, 1);
                    }
                    if shape.each || d + 1 == shape.draws {
                        list.EndQuery(&queries, D3D12_QUERY_TYPE_TIMESTAMP, q);
                        q += 1;
                    }
                }
            }
            list.ResolveQueryData(&queries, D3D12_QUERY_TYPE_TIMESTAMP, 0, count, &readback, 0);
            list.Close().map_err(err)?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
            queue.Signal(&fence, 1).map_err(err)?;
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = dev.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {}", err(e)));
                }
                std::thread::yield_now();
            }
            if let Err(e) = dev.GetDeviceRemovedReason() {
                return Err(format!("device removed: {}", err(e)));
            }
            let freq = queue.GetTimestampFrequency().map_err(err)? as f64;
            let mut p = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut p)).map_err(err)?;
            let stamps = std::slice::from_raw_parts(p.cast::<u64>(), count as usize).to_vec();
            readback.Unmap(0, None);
            drop(keep);
            drop(clamp);
            let runs = stamps
                .chunks(per_run as usize)
                .skip(1)
                .map(|r| {
                    let ticks = r[r.len() - 1].saturating_sub(r[0]) as f64;
                    ticks / freq * 1e6 / f64::from(shape.draws)
                })
                .collect();
            Ok(runs)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BENCH_SLOTS, bench_slot};

    /// Every kind of view the emitter annotates has a slot of its own inside the heap the
    /// benchmark makes, apart from slot 0 (the clamp stand-in's).
    #[test]
    fn bench_slots_are_distinct_and_inside_the_heap() {
        let mut seen = std::collections::HashMap::new();
        let mut props = Vec::new();
        for kind in 1..=15u32 {
            for uav in [0, 0x1000] {
                if kind == 12 {
                    for stride in (4..=1024).step_by(4) {
                        props.push((kind | uav, stride));
                    }
                } else {
                    for comp in [9, 5, 4] {
                        props.push((kind | uav, comp));
                    }
                }
            }
        }
        for (p0, p1) in props {
            let slot = bench_slot(p0, p1);
            assert!(slot > 0 && slot < BENCH_SLOTS, "{p0:#x} {p1}: slot {slot}");
            if let Some(other) = seen.insert(slot, (p0, p1)) {
                panic!("{p0:#x} {p1} and {other:?} share slot {slot}");
            }
        }
    }
}
