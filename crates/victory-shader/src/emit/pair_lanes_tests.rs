//! Two console lanes per host lane (`VICTORY_WAVE_PAIR_LANES`, `lower::pair_lanes`): console
//! wave64 programs run as one host wave of 32, checked against what the console computes, on
//! the host GPU when it takes waves of 32. A child of `wave64_tests`, whose programs it reuses.

use super::*;

/// `native` lowered as two console lanes per host lane on a host of 32-lane waves: its
/// wave-wide form ([`super::super::pair_structure`]), then the lowering with the pairs.
fn lowered_pair(native: &NativeProgram, p: &ir::Program) -> Result<(HostShader, Option<u32>), ShaderError> {
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let r = (|| {
        let (st, res) = super::super::pair_structure(native, p)?;
        let io = io::raise(p, native)?;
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
        let lowered = lower::pair_lanes::with_pair_lanes(|| lower::lower(&parts))?;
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
    })();
    lower::TEST_HOST_WAVE.set(was);
    r
}

fn validate(shader: &HostShader) {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

/// Runs `shader` once (one group) with root constants s0..s3 = `k`; the first `n` dwords of the
/// UAV. None (and a line) without a device that takes it.
fn run_consts(shader: &HostShader, k: [u32; 4], n: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=3) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = k[d as usize];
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

/// VOP3 `op vdst, src0, src1, src2` (operand codes: SGPR n, 128 + k for the integer k, 193 for
/// -1, 106/107 VCC, 126 EXEC, 256 + n for VGPR n).
const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | vdst, src0 | src1 << 9 | src2 << 18]
}
const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}
const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}
const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}
const fn sop1(sdst: u32, op: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | src0
}
/// `buffer_store_dwordx4 v[vdata:vdata+3], vaddr, s[8:11], 0 offen offset:off`.
const fn store4(vdata: u32, vaddr: u32, off: u32) -> [u32; 2] {
    [0xE000_0000 | 0x1E << 18 | 1 << 12 | off, 0x80 << 24 | 2 << 16 | vdata << 8 | vaddr]
}

/// A group of `threads` (whole console waves) whose every thread t (console lane L) stores 12
/// dwords at dword 16 t, made by the cross-lane instructions the structure builder's programs
/// use, with the root constants k, f, c, w (s0..s3): the lane (`v_mbcnt` of -1), `v_readlane` of
/// 3 L + 7 at lane 40 and at lane k, `v_readfirstlane` of it with EXEC the lanes past f, the
/// count of the lanes below c (`s_bcnt1` of VCC), VCC's two dwords, LDS dword t ^ 63 (another
/// lane's write of 3 L + 7, no barrier), `v_writelane` of w at lane 50, the count of EXEC's
/// lanes past f, `v_mbcnt` of VCC.
fn cross_lane_program(threads: u32) -> NativeProgram {
    let mut w: Vec<u32> = Vec::new();
    w.extend(vop3(0x365, 1, 193, 128, 0)); // v_mbcnt_lo_u32_b32 v1, -1, 0
    w.extend(vop3(0x366, 1, 193, 257, 0)); // v_mbcnt_hi_u32_b32 v1, -1, v1
    w.push(vop2(0x1A, 2, 129, 1)); // v_lshlrev_b32 v2, 1, v1
    w.push(vop2(0x25, 2, 258, 1)); // v_add_nc_u32 v2, v2, v1
    w.push(vop2(0x25, 2, 135, 2)); // v_add_nc_u32 v2, 7, v2
    w.extend(vop3(0x360, 12, 258, 168, 0)); // v_readlane_b32 s12, v2, 40
    w.extend(vop3(0x360, 13, 258, 0, 0)); // v_readlane_b32 s13, v2, s0
    w.push(vopc(0xD1, 1, 1)); // v_cmpx_lt_u32 exec, s1, v1
    w.push(vop1(2, 14, 258)); // v_readfirstlane_b32 s14, v2
    w.push(sop1(16, 0x10, 126)); // s_bcnt1_i32_b64 s16, exec
    w.push(sop1(126, 0x04, 193)); // s_mov_b64 exec, -1
    w.push(vopc(0xC4, 2, 1)); // v_cmp_gt_u32 vcc, s2, v1
    w.push(sop1(15, 0x10, 106)); // s_bcnt1_i32_b64 s15, vcc
    w.extend(vop3(0x365, 12, 106, 128, 0)); // v_mbcnt_lo_u32_b32 v12, vcc_lo, 0
    w.extend(vop3(0x366, 12, 107, 268, 0)); // v_mbcnt_hi_u32_b32 v12, vcc_hi, v12
    w.push(vop2(0x1A, 8, 130, 0)); // v_lshlrev_b32 v8, 2, v0
    w.extend([0xD834_0000, 0x0000_0208]); // ds_write_b32 v8, v2
    w.push(vop2(0x1D, 10, 191, 0)); // v_xor_b32 v10, 63, v0
    w.push(vop2(0x1A, 10, 130, 10)); // v_lshlrev_b32 v10, 2, v10
    w.extend([0xD8D8_0000, 0x0900_000A]); // ds_read_b32 v9, v10
    w.push(vop1(1, 11, 128)); // v_mov_b32 v11, 0
    w.extend(vop3(0x361, 11, 3, 178, 0)); // v_writelane_b32 v11, s3, 50
    w.push(vop2(0x1A, 7, 134, 0)); // v_lshlrev_b32 v7, 6, v0
    w.push(vop1(1, 3, 257)); // v_mov_b32 v3, v1
    w.push(vop1(1, 4, 12)); // v_mov_b32 v4, s12
    w.push(vop1(1, 5, 13)); // v_mov_b32 v5, s13
    w.push(vop1(1, 6, 14)); // v_mov_b32 v6, s14
    w.extend(store4(3, 7, 0));
    w.push(vop1(1, 3, 15)); // v_mov_b32 v3, s15
    w.push(vop1(1, 4, 106)); // v_mov_b32 v4, vcc_lo
    w.push(vop1(1, 5, 107)); // v_mov_b32 v5, vcc_hi
    w.push(vop1(1, 6, 265)); // v_mov_b32 v6, v9
    w.extend(store4(3, 7, 16));
    w.push(vop1(1, 3, 267)); // v_mov_b32 v3, v11
    w.push(vop1(1, 4, 16)); // v_mov_b32 v4, s16
    w.push(vop1(1, 5, 268)); // v_mov_b32 v5, v12
    w.push(vop1(1, 6, 128)); // v_mov_b32 v6, 0
    w.extend(store4(3, 7, 32));
    let mut native = native_of(&w, true, threads);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | (threads * 4).div_ceil(512) << 15,
        threads: [threads, 1, 1],
    });
    native
}

/// What the console stores for [`cross_lane_program`] (16 dwords per thread).
fn cross_lane_expected(threads: u32, [k, f, c, wl]: [u32; 4]) -> Vec<u32> {
    let mask = |below: u32| -> u64 { if below >= 64 { u64::MAX } else { (1u64 << below) - 1 } };
    let vcc = mask(c);
    let v2 = |l: u32| 3 * l + 7;
    let first = if f < 63 { v2(f + 1) } else { v2(0) };
    let mut out = vec![0u32; 16 * threads as usize];
    for t in 0..threads {
        let l = t & 63;
        out[16 * t as usize..][..12].copy_from_slice(&[
            l,
            v2(40),
            v2(k & 63),
            first,
            c.min(64),
            vcc as u32,
            (vcc >> 32) as u32,
            v2(63 - l),
            if l == 50 { wl } else { 0 },
            63u32.saturating_sub(f),
            l.min(c),
            0,
        ]);
    }
    out
}

const CROSS_LANE_CONSTANTS: [[u32; 4]; 5] = [[5, 3, 20, 77], [40, 31, 33, 5], [63, 40, 64, 9], [33, 63, 0, 1], [0, 0, 32, 2]];

#[test]
fn pair_lanes_run_the_builders_cross_lane_instructions_as_the_console() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for threads in [64u32, 128] {
        let native = cross_lane_program(threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let (shader, wave) = lowered_pair(&native, &p).expect("lower as pair lanes");
        assert_eq!(wave, Some(32));
        validate(&shader);
        for k in CROSS_LANE_CONSTANTS {
            let Some(got) = run_consts(&shader, k, 16 * threads) else {
                return;
            };
            let expected = cross_lane_expected(threads, k);
            for t in 0..threads as usize {
                assert_eq!(&got[16 * t..][..12], &expected[16 * t..][..12], "{threads} threads, constants {k:?}: thread {t}");
            }
        }
        eprintln!("ran on the hardware device ({threads} threads): pair lanes give the console's cross-lane results");
    }
}

/// The same program in today's forms (two host waves per console wave), for comparison: its
/// results are listed, not asserted.
#[test]
fn pair_lanes_compared_with_the_two_host_wave_emulation() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let native = cross_lane_program(64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let emulated = lowered_wave(&native, &p, &HashSet::new(), false);
    let Ok((shader, wave)) = emulated else {
        eprintln!("the two-host-wave emulation refuses it: {:?}", emulated.err());
        return;
    };
    if wave == Some(64) {
        eprintln!("the two-host-wave emulation keeps 64-lane waves (refused on this card)");
        return;
    }
    for k in CROSS_LANE_CONSTANTS {
        let Some(got) = run_consts(&shader, k, 16 * 64) else {
            return;
        };
        let expected = cross_lane_expected(64, k);
        let wrong = (0..64).filter(|&t| got[16 * t..][..12] != expected[16 * t..][..12]).count();
        eprintln!("two-host-wave emulation, constants {k:?}: {wrong} of 64 threads differ from the console");
    }
}

#[test]
fn pair_lanes_take_a_wave_or_inside_a_lane_branch_as_the_console() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        let native = program(skip);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let (shader, wave) = lowered_pair(&native, &p).expect("lower as pair lanes");
        assert_eq!(wave, Some(32));
        validate(&shader);
        for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
            let Some(got) = on_the_card(&shader, [below, 0]) else {
                return;
            };
            assert_eq!(got, expected, "{name}: {below} threads in the branch");
        }
        eprintln!("ran on the hardware device ({name}): pair lanes give the OR of the console wave");
    }
}

#[test]
fn pair_lanes_read_lds_another_lane_wrote_in_a_lane_branch() {
    let _one = super::super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for threads in [64u32, 128, 256] {
        let native = lds_partner_program(threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let (shader, wave) = lowered_pair(&native, &p).expect("lower as pair lanes");
        assert_eq!(wave, Some(32));
        validate(&shader);
        for s0 in [threads, 96, 40, 1, 0] {
            for _ in 0..4 {
                let Some(got) = run_group(&shader, s0, threads) else {
                    return;
                };
                for t in 0..threads {
                    let expected = if t >= s0 {
                        0
                    } else if t ^ 32 < s0 {
                        (t ^ 32) & 63
                    } else {
                        u32::MAX
                    };
                    assert_eq!(got[t as usize], expected, "{threads} threads, s0 = {s0}: thread {t}");
                }
            }
        }
        eprintln!("ran on the hardware device ({threads} threads): pair lanes read every partner's write");
    }
}

/// The structure builder's prefix sum (`XboxBvhBuilder.dll` at 0x99160, a group of 512: eight
/// dwords a thread, a scan over the console wave with `ds_swizzle` and `v_readlane` across its
/// halves, the waves' totals through LDS and a first-lane loop): what it leaves in its buffer
/// is the exclusive prefix sum of the dwords, and the group's total in the second buffer.
/// Needs the title's DLL (`VICTORY_BVH_DLL`, else the usual install path): skipped without it.
#[test]
fn pair_lanes_run_the_builders_prefix_sum_exactly() {
    let path = std::env::var("VICTORY_BVH_DLL").unwrap_or_else(|_| r"D:\My game\Test Game\XboxBvhBuilder.dll".into());
    let Ok(file) = std::fs::read(&path) else {
        eprintln!("no {path}; not run");
        return;
    };
    let at = 0x99160usize;
    let Some(size) = file
        .get(at + 0x18..at + 0x1C)
        .map(|b| u32::from_le_bytes(b.try_into().expect("4")) as usize)
    else {
        return;
    };
    let container = &file[at..(at + size).min(file.len())];
    let _one = super::super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let translate = |pairs: bool| {
        let was_wave = lower::TEST_HOST_WAVE.replace(Some(32));
        let was_pairs = lower::pair_lanes::TEST_PAIR_LANES.replace(Some(pairs));
        let r = super::super::translate(container);
        let form = super::super::last_form();
        lower::TEST_HOST_WAVE.set(was_wave);
        lower::pair_lanes::TEST_PAIR_LANES.set(was_pairs);
        (r, form)
    };
    // 512 threads x 8 dwords of small numbers
    let input: Vec<u32> = (0..4096u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 27) & 7).collect();
    let mut expected = Vec::with_capacity(4096);
    let mut sum = 0u32;
    for &x in &input {
        expected.push(sum);
        sum = sum.wrapping_add(x);
    }
    let run = |shader: &HostShader| -> Option<(Vec<u32>, u32)> {
        let host = Host::new(false).ok()?;
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("pipeline refused: {e}");
                return None;
            }
        };
        assert!(shader.root_cbvs.is_empty() && shader.root_srvs.is_empty(), "root views besides UAVs");
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0) = (u.root, u.dword) {
                ud[u.index as usize] = 1; // bit 0: store the group's total
            }
        }
        let mut roots = vec![(0, Root::Constants(ud))];
        for (n, &slot) in shader.root_uavs.iter().enumerate() {
            let r = if slot == 0 { Root::UavData(input.clone()) } else { Root::Uav(16) };
            roots.push((1 + n as u32, r));
        }
        let out = host
            .dispatch(&root, &pso, &Dispatch { roots, views: &[], samplers: &[], groups: [1, 1, 1] })
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let at0 = shader.root_uavs.iter().position(|&s| s == 0)?;
        let total = shader.root_uavs.iter().position(|&s| s == 1).map_or(0, |i| out[i][0]);
        Some((out[at0].clone(), total))
    };
    let (paired, form) = translate(true);
    let paired = paired.expect("the builder's prefix sum as pair lanes");
    assert_eq!(form, "pair lanes");
    validate(&paired);
    let Some((got, total)) = run(&paired) else {
        return;
    };
    let wrong = (0..4096).filter(|&i| got[i] != expected[i]).count();
    assert_eq!(
        wrong,
        0,
        "pair lanes: {wrong} of 4096 dwords differ; first {:?}",
        (0..4096).find(|&i| got[i] != expected[i]).map(|i| (i, got[i], expected[i]))
    );
    assert_eq!(total, sum, "the group's total");
    eprintln!("ran on the hardware device: the builder's prefix sum as pair lanes is exact (total {sum})");
    let (today, form) = translate(false);
    match today {
        Ok(shader) => match run(&shader) {
            Some((got, total)) => {
                let wrong = (0..4096).filter(|&i| got[i] != expected[i]).count();
                eprintln!("today's form ({form}): {wrong} of 4096 dwords differ, total {total} (exact {sum})");
            }
            None => eprintln!("today's form ({form}): no pipeline"),
        },
        Err(e) => eprintln!("today's form: {e}"),
    }
}
