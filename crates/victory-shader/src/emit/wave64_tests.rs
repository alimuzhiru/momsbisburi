//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// `native` lowered for a host of 32-lane waves with the branches closing `wide` taken
/// wave-wide, the halves of each console wave meeting by themselves when `pairs` is set
/// ([`lower::with_pair_meetings`]); with the wave size it asks of the host.
fn lowered_wave(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    pairs: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let parts = lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    };
    let lowered = if pairs {
        lower::with_pair_meetings(|| lower::lower(&parts))
    } else {
        lower::lower(&parts)
    };
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    let wave = lowered.wave_size;
    Ok((
        HostShader {
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: res.root_indexed_views,
        },
        wave,
    ))
}

/// Runs `shader` once (one group) with root constant s0 = `s0`; the first `n` dwords of the
/// UAV. None (and a line) without a device that takes it.
fn run_group(shader: &HostShader, s0: u32, n: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!(
                "the hardware device does not take this program (waves of 32?): {e}; not run"
            );
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = s0;
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(n)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][..n as usize].to_vec())
}

/// A group of `threads` (one, two or four console waves of 64). Every thread t sets LDS dword
/// t to -1; then `if (t < s0) { LDS[t] = lane; v4 = LDS[t ^ 32]; store v4 at dword t }` (the
/// lane by `v_mbcnt`). Thread t ^ 32 is in the other half of t's console wave, and the
/// console runs the write of every lane in the branch before any read, with no barrier:
/// inside, a thread reads its partner's lane if the partner is inside too, else -1. Two host waves of 32 must meet between the write
/// and the read, inside a branch only some lanes (and only some console waves) take: refused
/// per lane, right with the branch taken by each console wave together and the halves of
/// each console wave meeting by themselves – for groups of several console waves too, which
/// go different ways at the branch.
fn lds_partner_program(threads: u32) -> NativeProgram {
    let words = [
        0xD765_0006,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
        0xD766_0006,
        0x0002_0CC1, // v_mbcnt_hi_u32_b32 v6, -1, v6: the console lane
        0x7E0A_02C1, // v_mov_b32 v5, -1
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0xD834_0000,
        0x0000_0502, // ds_write_b32 v2, v5
        0x3A06_00A0, // v_xor_b32 v3, 32, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0008, // s_cbranch_execz to the restore of EXEC
        0xD834_0000,
        0x0000_0602, // ds_write_b32 v2, v6
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 4 << 8 | 2, // buffer_store_dword v4, v2, s[8:11], 0 offen
        0xBEFE_040C,                       // s_mov_b64 exec, s[12:13]
    ];
    let mut native = native_of(&words, true, threads);
    // LDS: a dword per thread (512-byte granules)
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | (threads * 4).div_ceil(512) << 15,
        threads: [threads, 1, 1],
    });
    native
}

#[test]
fn lds_written_and_read_across_halves_in_a_lane_branch_runs_with_the_halves_meeting_by_themselves()
{
    for threads in [64u32, 128, 256] {
        lds_partner(threads);
    }
}

fn lds_partner(threads: u32) {
    let native = lds_partner_program(threads);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| {
            p.blocks[b]
                .insts
                .last()
                .is_some_and(|i| i.name() == "s_cbranch_execz")
        })
        .expect("the branch");
    // per lane: the write and the read share a lane-branch region, so 64-lane waves stay
    lower::take_needs();
    let (_, wave) = lowered_wave(&native, &p, &HashSet::new(), false).expect("lower");
    assert_eq!(wave, Some(64));
    let st = structure::structure(&p).expect("structure");
    assert_eq!(
        lower::branches_around(&st, &lower::take_needs()),
        Some(vec![branch])
    );
    // the branch taken by the console wave, the halves meeting by themselves: waves of 32
    let wide = HashSet::from([branch]);
    let (shader, wave) = lowered_wave(&native, &p, &wide, true).expect("lower");
    assert_eq!(wave, Some(32), "{threads} threads");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // s0: all of the group, a console wave and a half, part of the first console wave only
    // (the others skip the branch), one lane, none
    for s0 in [threads, 96, 40, 1, 0] {
        for _ in 0..8 {
            let Some(got) = run_group(&shader, s0, threads) else {
                return;
            };
            for t in 0..threads {
                let expected = if t >= s0 {
                    0 // (no store)
                } else if t ^ 32 < s0 {
                    (t ^ 32) & 63
                } else {
                    u32::MAX
                };
                assert_eq!(
                    got[t as usize], expected,
                    "{threads} threads, s0 = {s0}: thread {t}"
                );
            }
        }
    }
    eprintln!(
        "ran on the hardware device ({threads} threads): every thread read its partner's write"
    );
}

/// A group of `threads`; every thread writes 1234 to LDS dword 0, then
/// `if (lane >= s0) { s20 = v_readfirstlane(LDS[0]); store s20 at dword t }`, as the structure
/// builder's prefix sums read a running total kept in LDS (`XboxBvhBuilder.dll`, 0x99160 at
/// 0x1ec). The first-lane read stands where not every lane runs, and the console's first lane
/// may be in the other host wave; but every lane read the same dword, so each host wave's own
/// first lane holds the console's value.
#[test]
fn a_first_lane_read_of_an_lds_dword_every_lane_reads_alike_needs_no_exchange() {
    let words = [
        0xD765_0006,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
        0xD766_0006,
        0x0002_0CC1, // v_mbcnt_hi_u32_b32 v6, -1, v6: the console lane
        0x7E14_0280, // v_mov_b32 v10, 0
        0x7E18_02FF,
        1234, // v_mov_b32 v12, 1234
        0xD834_0000,
        0x0000_0C0A, // ds_write_b32 v10, v12
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7D86_0C00, // v_cmp_le_u32 vcc, s0, v6
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0008, // s_cbranch_execz to the restore of EXEC
        0xD8D8_0000,
        0x0900_000A, // ds_read_b32 v9, v10
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E28_0509, // v_readfirstlane_b32 s20, v9
        0x7E16_0214, // v_mov_b32 v11, s20
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 11 << 8 | 2, // buffer_store_dword v11, v2, s[8:11], 0 offen
        0xBEFE_040C,                        // s_mov_b64 exec, s[12:13]
    ];
    for threads in [64u32, 128] {
        let mut native = native_of(&words, true, threads);
        native.io = StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 15,
            threads: [threads, 1, 1],
        });
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let (shader, wave) = lowered_wave(&native, &p, &HashSet::new(), false).expect("lower");
        assert_eq!(wave, Some(32), "{threads} threads");
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for s0 in [0u32, 20, 40, 63] {
            let Some(got) = run_group(&shader, s0, threads) else {
                return;
            };
            for t in 0..threads {
                let expected = if t & 63 >= s0 { 1234 } else { 0 };
                assert_eq!(
                    got[t as usize], expected,
                    "{threads} threads, s0 = {s0}: thread {t}"
                );
            }
        }
    }
    eprintln!("ran on the hardware device: every lane inside got the dword");
}


/// The ray-tracing builder's scans refuse on `v_readfirstlane_b32` under a
/// per-lane branch: the cross-lane retry ([`super::widen`]) has to take the
/// branch around it wave-wide so the two host waves meet at the exchange
/// barrier, instead of skipping the other half's value.
#[test]
fn a_first_lane_refusal_is_retried_wave_wide() {
    assert!(super::needs_wave_wide(
        crate::native::HwStage::Cs,
        "a first-lane read where not every lane runs"
    ));
    assert!(super::needs_wave_wide(
        crate::native::HwStage::Cs,
        "a lane read where not every lane runs"
    ));
    assert!(!super::needs_wave_wide(
        crate::native::HwStage::Ps,
        "a first-lane read where not every lane runs"
    ));
    assert!(!super::needs_wave_wide(
        crate::native::HwStage::Cs,
        "a descriptor chosen by control flow"
    ));
}

/// [`lowered_wave`] with the halves meeting by themselves, the branches around the code that
/// needs every lane taken wave-wide one after another as `widen` takes them, and the lean
/// meetings ([`lower::lean_meetings`]) on or off.
fn widened(native: &NativeProgram, p: &ir::Program, lean: bool) -> HostShader {
    let was = lower::TEST_LEAN_MEETINGS.replace(Some(lean));
    let mut wide = HashSet::new();
    let shader = loop {
        lower::take_needs();
        let r = lowered_wave(native, p, &wide, true);
        let needs = lower::take_needs();
        if let Ok((shader, Some(32))) = &r {
            break shader.clone();
        }
        let st = structure::structure_wide(p, &wide).expect("structure");
        let more: Vec<usize> = lower::branches_around(&st, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        assert!(!more.is_empty(), "no more branches to widen: {:?}", r.map(|x| x.1));
        wide.extend(more);
    };
    lower::TEST_LEAN_MEETINGS.set(was);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// A serial loop over the lanes of each console wave, as a heap's compaction walks its
/// blocks: in round r (0, 1, ...) every lane still there adds the first lane's number
/// (`v_readfirstlane`), then the lanes up to r + 1 (console lanes by `v_mbcnt`) leave. So the
/// first lane of round r > 0 is r + 1, and lane l ends with 0 + 2 + 3 + ... + l. From round 31
/// on the lower host wave has no lane left and the first lane is in the upper one. The loop is
/// one block left per lane: the lanes run it different numbers of times, so it is not a block
/// every lane runs (once refused as one, and the halves met a different number of times).
/// Right with the meetings lean or as before, on groups of one and two console waves.
#[test]
fn a_serial_loop_reading_the_first_lane_each_round_runs_with_lean_meetings() {
    let words = [
        0xD765_0006,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
        0xD766_0006,
        0x0002_0CC1, // v_mbcnt_hi_u32_b32 v6, -1, v6: the console lane
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE94_0380, // s_mov_b32 s20, 0
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        // round:
        0x7E2A_0506, // v_readfirstlane_b32 s21, v6
        0x4A0A_0A15, // v_add_nc_u32 v5, s21, v5
        0x8114_8114, // s_add_i32 s20, s20, 1
        0xBE92_047E, // s_mov_b64 s[18:19], exec
        0x7DAC_0C14, // v_cmpx_ge_u32 exec, s20, v6: the lanes that leave
        0x8A8E_7E0E, // s_andn2_b64 s[14:15], s[14:15], exec
        0xBF84_0002, // s_cbranch_scc0 to the end (no lane left)
        0x87FE_0E12, // s_and_b64 exec, s[18:19], s[14:15]
        0xBF82_FFF7, // s_branch to the round
        // end:
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 2, // buffer_store_dword v5, v2, s[8:11], 0 offen
    ];
    for threads in [64u32, 128] {
        let native = native_of(&words, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        for lean in [false, true] {
            let shader = widened(&native, &p, lean);
            let _one = super::valu_tests::ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for _ in 0..4 {
                let Some(got) = run_group(&shader, 0, threads) else {
                    return;
                };
                for t in 0..threads {
                    let l = t & 63;
                    assert_eq!(
                        got[t as usize],
                        (l * (l + 1) / 2).saturating_sub(1),
                        "{threads} threads, lean {lean}: thread {t}"
                    );
                }
            }
        }
    }
    eprintln!("ran on the hardware device: every lane summed the first lanes of its rounds");
}

/// A 64-lane console wave using only `v_permlane16_b32` / `v_permlanex16_b32` (no half-crossing
/// operations): lowers cleanly both split into 32-lane halves (`WaveSize(32)` on 32-lane hosts)
/// and natively in 64-lane waves (`WaveSize(64)`), including 64-bit EXEC masks.
#[test]
fn permlane16_and_permlanex16_match_on_wave64_in_halves_and_whole_waves() {
    let build_program = |op: u16, opsel: u8| -> NativeProgram {
        let words = [
            (0x1C << 25) | (5 << 17) | 0xFF,
            0xDEAD_0000, // v_or_b32 v5, 0xDEAD0000, v0 (old dst)
            (0x1C << 25) | (4 << 17) | 0xFF,
            0x1000_0000, // v_or_b32 v4, 0x10000000, v0 (src)
            0x7E04_0202, // v_mov_b32 v2, s2 (low 32 mask)
            0x7E06_0203, // v_mov_b32 v3, s3 (high 32 mask)
            0x7D88_00A0, // v_cmp_gt_u32 vcc, 32, v0 (v0 < 32)
            (0x01 << 25) | (3 << 17) | (2 << 9) | (256 + 3), // v_cndmask_b32 v3, v3, v2, vcc
            (0x1B << 25) | (6 << 17) | 0x9F, // v_and_b32 v6, 31, v0
            (0x16 << 25) | (6 << 17) | (3 << 9) | (256 + 6), // v_lshrrev_b32 v6, v6, v3
            (0x1B << 25) | (6 << 17) | (6 << 9) | 0x81, // v_and_b32 v6, 1, v6
            0x7D8A_0C80, // v_cmp_ne_u32 vcc, 0, v6
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            (0x35 << 26) | ((op as u32) << 16) | ((opsel as u32) << 11) | 5,
            (256 + 4) | (1 << 18), // v_permlane* v5, v4, s0, s1
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            (0x1A << 25) | (7 << 17) | 0x82, // v_lshlrev_b32 v7, 2, v0
            (0x38 << 26) | (0x1C << 18) | (1 << 12), // buffer_store_dword v5, v7, s[8:11], 0 offen
            (0x80 << 24) | (2 << 16) | (5 << 8) | 7,
        ];
        native(&words)
    };
    let lower_for = |native: &NativeProgram, host_wave: Option<u32>, want_wave: u32| -> HostShader {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let io = io::raise(&p, native).expect("io::raise");
        let was = lower::TEST_HOST_WAVE.replace(host_wave);
        let lowered = lower::lower(&lower::Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        });
        lower::TEST_HOST_WAVE.set(was);
        let lowered = lowered.expect("lower");
        // Our lowering leaves the wave size open for lane reads that stay inside
        // 32-lane halves (host lanes are console lanes modulo the host wave).
        assert!(lowered.wave_size.is_none_or(|w| w == want_wave), "{:?}", lowered.wave_size);
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: res.root_indexed_views,
        };
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    };

    let sel0 = 0x71E2_D304u32;
    let sel1 = 0xFA9B_856Cu32;
    let mask64: u64 = 0x5555_0FFF_00FF_AAAA;
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).ok();

    for &(label, host_wave, want_wave) in &[
        ("wave32-halves", Some(32), 32u32),
        ("wave64-native", None, 64u32),
    ] {
        for &(op, cross) in &[(0x377u16, false), (0x378u16, true)] {
            for opsel in 0..4u8 {
                let prog = build_program(op, opsel);
                let shader = lower_for(&prog, host_wave, want_wave);
                let Some(host) = host.as_ref() else {
                    continue;
                };
                let Ok((root, pso)) = host.compute_pipeline(&shader) else {
                    continue;
                };
                let inputs = [sel0, sel1, mask64 as u32, (mask64 >> 32) as u32];
                let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
                for u in &shader.user_data {
                    if let (RootType::Constants, 0) = (u.root, u.slot) {
                        ud[u.index as usize] = inputs[u.dword as usize];
                    }
                }
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud))],
                            views: &[View::RawUav(64)],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
                let fi = opsel & 1 != 0;
                let bc = opsel & 2 != 0;
                for lane in 0..64u32 {
                    let old = 0xDEAD_0000 | lane;
                    let want = if mask64 >> lane & 1 == 0 {
                        old
                    } else {
                        let sel = if lane & 8 != 0 { sel1 } else { sel0 };
                        let pick = sel >> (4 * (lane & 7)) & 15;
                        let base = (lane & !15) ^ if cross { 16 } else { 0 };
                        let src = base | pick;
                        if fi || mask64 >> src & 1 != 0 {
                            0x1000_0000 | src
                        } else if bc {
                            0
                        } else {
                            old
                        }
                    };
                    assert_eq!(
                        out[0][lane as usize], want,
                        "{label}: op={op:#x} opsel={opsel} lane={lane}",
                    );
                }
            }
        }
    }
}

/// A 64-lane console wave on a 32-lane host: inside a per-lane branch,
/// reading a wave-uniform LDS address (`ds_read_b32`, even into a VGPR that
/// previously held a per-lane value) and feeding the result to
/// `v_readfirstlane_b32` needs no cross-half exchange because every active
/// lane holds the same value. A divergent LDS read in the same branch must
/// still be refused. (VastyViz's fork, 241a4c58.)
#[test]
fn a_first_lane_read_of_a_uniform_lds_load_inside_a_lane_branch() {
    let make_program = |addr_inst: u32| {
        let words = [
            0xD765_0001,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0 (forces two-host-wave exchange)
            0x7E04_0280, // v_mov_b32 v2, 0
            0x7E06_0200, // v_mov_b32 v3, s0
            0xD834_0000,
            0x0000_0302, // ds_write_b32 v2, v3
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF8A_0000, // s_barrier
            0x7D88_0001, // v_cmp_gt_u32 vcc, s1, v0  (lanes < s1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_000A, // s_cbranch_execz +10 -> restore exec
            0x7E0A_0300, // v_mov_b32 v5, v0 (divergent old value in dst > addr)
            addr_inst,   // v4 = 0 (uniform) or v0 << 2 (divergent)
            0xD8D8_0000,
            0x0500_0004, // ds_read_b32 v5, v4
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A0A_0A00, // v_add_nc_u32 v5, s0, v5
            0x7E0E_0505, // v_readfirstlane_b32 s7, v5
            0x7E00_0207, // v_mov_b32 v0, s7
            0x38 << 26 | 0x1C << 18,
            0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
            0xBEFE_040C,          // s_mov_b64 exec, s[12:13]
        ];
        let mut n = native(&words);
        if let StageIo::Cs(cs) = &mut n.io {
            cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
        }
        n
    };

    // Divergent LDS address (v_lshlrev_b32 v4, 2, v0): must stay refused.
    let divergent = make_program(0x3408_0082);
    let p_div = ir::build(&divergent.code, divergent.wave64, divergent.vgprs).expect("ir::build");
    let err = lowered(&divergent, &p_div, &HashSet::new()).unwrap_err();
    assert!(
        matches!(err, ShaderError::Unsupported { what, .. } if what == "a first-lane read where not every lane runs"),
        "{err:?}"
    );

    // Uniform LDS address (v_mov_b32 v4, 0): lowers, validates, and runs on 32-lane hardware.
    let uniform = make_program(0x7E08_0280);
    let p_uni = ir::build(&uniform.code, uniform.wave64, uniform.vgprs).expect("ir::build");
    let shader = lowered(&uniform, &p_uni, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (val, below) in [(17u32, 64u32), (42, 40), (99, 10), (123, 1)] {
        let Some(got) = on_the_card(&shader, [val, below]) else { return };
        assert_eq!(got, val * 2, "val = {val}, below = {below}");
    }
    eprintln!("ran on the hardware device: first-lane read of a uniform LDS load inside a lane branch");
}

/// A barrier entered by only part of a console wave must complete on a
/// wave32 GPU without disabling uniform barriers or translation-added sync.
#[test]
fn an_automatic_barrier_inside_a_lane_branch_runs_on_narrow_hardware() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0001, // s_cbranch_execz over the barrier
        0xBF8A_0000, // s_barrier
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E00_0293, // v_mov_b32 v0, 19
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    let old_mode = super::TEST_GROUP_SYNC.replace(Some(3));
    let shader = lowered(&native, &p, &HashSet::new());
    super::TEST_GROUP_SYNC.set(old_mode);
    let shader = shader.expect("lower divergent barrier");
    if let Ok(mut validator) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut dxil = shader.dxil.clone();
        validator.validate(&mut dxil).expect("DXIL validation");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let mut waves = windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: a plain feature query on the live device.
    unsafe {
        host.device.CheckFeatureSupport(
            windows::Win32::Graphics::Direct3D12::D3D12_FEATURE_D3D12_OPTIONS1,
            (&raw mut waves).cast(), size_of_val(&waves) as u32,
        ).expect("host wave capabilities");
    }
    if waves.WaveLaneCountMax >= 64 || waves.WaveLaneCountMax == 0 {
        eprintln!("no narrow-wave hardware device; not run");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("pipeline on narrow-wave hardware");
    for below in [1, 10, 32, 33, 64] {
        let mut ud = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host.dispatch(&root, &pso, &Dispatch {
            roots: vec![(0, Root::Constants(ud))], views: &[View::RawUav(1)],
            samplers: &[], groups: [1, 1, 1],
        }).expect("divergent barrier dispatch completes");
        assert_eq!(out[0][0], 19, "{below} lanes enter the barrier");
    }
    eprintln!("ran automatic divergent barriers on hardware (max wave {}): 1, 10, 32, 33 and 64 active lanes", waves.WaveLaneCountMax);
}

/// Two console lanes per host lane, on this module's programs.
#[path = "pair_lanes_tests.rs"]
mod pair_lanes_tests;
