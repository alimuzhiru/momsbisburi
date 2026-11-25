//! Write marks (`VICTORY_VIEW_MARKS=1`, `shader::SLOT_MARKS`; ported from
//! upstream VIctory cd94d35): a synthetic GFX10 program that stores and
//! adds through two raw UAVs from tables, lowered with and without marks,
//! validated by `dxil.dll` when present, and run on the host GPU and WARP.

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, MARK_PAGES, SLOT_MARKS, SLOT_WRITES, StaticSampler, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const VALUE: u32 = 0x1234_5678;

/// User data: s0 a table with raw UAV A, s1 a table with raw UAV B. Stores
/// a dword at byte 0 of A, four dwords at bytes 12-27 of A, a dword at byte
/// 0 of B, and adds to the dword at byte 8 of B.
const PROGRAM: &[u32] = &[
    0xBE8C_0300, // s_mov_b32 s12, s0
    0xBE8D_0380, // s_mov_b32 s13, 0
    0xF408_0406,
    0xFA00_0000, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0xBE8E_0301, // s_mov_b32 s14, s1
    0xBE8F_0380, // s_mov_b32 s15, 0
    0xF408_0507,
    0xFA00_0000, // s_load_dwordx4 s[20:23], s[14:15], 0x0
    0x7E02_0280, // v_mov_b32 v1, 0
    0x7E04_02FF,
    VALUE, // v_mov_b32 v2, VALUE
    0x7E06_02FF,
    VALUE, // v_mov_b32 v3, VALUE
    0x7E08_02FF,
    VALUE, // v_mov_b32 v4, VALUE
    0x7E0A_02FF,
    VALUE,       // v_mov_b32 v5, VALUE
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE070_1000,
    0x8004_0201, // buffer_store_dword v2, v1, s[16:19], 0 offen
    0xE078_100C,
    0x8004_0201, // buffer_store_dwordx4 v[2:5], v1, s[16:19], 0 offen offset:12
    0xE070_1000,
    0x8005_0201, // buffer_store_dword v2, v1, s[20:23], 0 offen
    0xE0C8_1008,
    0x8005_0201, // buffer_atomic_add v2, v1, s[20:23], 0 offen offset:8
    0xBF81_0000, // s_endpgm
];

fn param(user_data: u8) -> RootParam {
    RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: user_data,
    }
}

fn entry(user_data: u8) -> UsedResource {
    UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data,
        slot: user_data,
    }
}

/// The program lowered with marks on or off (on this thread).
fn build(marks: bool) -> HostShader {
    super::MARKS_FOR_TEST.with(|m| m.set(Some(marks)));
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![param(0), param(1)],
        used: vec![entry(0), entry(1)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    super::MARKS_FOR_TEST.with(|m| m.set(None));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        static_samplers: lowered
            .samplers
            .iter()
            .map(|&w| StaticSampler::from_words(w))
            .collect(),
        samplers: lowered.samplers,
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    shader
}

/// Off, the translation binds nothing of the marks and is the same each
/// time; on, it binds the table and the bitmap.
#[test]
fn marks_off_leave_the_translation_alone() {
    let off = build(false);
    assert!(
        off.root_srvs.is_empty() && off.root_uavs.is_empty(),
        "nothing of the marks"
    );
    assert_eq!(off.dxil, build(false).dxil);
    let on = build(true);
    assert_eq!(
        (on.root_srvs.as_slice(), on.root_uavs.as_slice()),
        (&[SLOT_MARKS][..], &[SLOT_WRITES][..])
    );
    assert_ne!(on.dxil, off.dxil);
}

/// The stores and the atomic land as without marks; the pages they write
/// are marked: view A's first byte is 16 bytes before the end of title page
/// 100 (so the four dwords at 12-27 reach page 101), view B's is the start
/// of page 200.
#[test]
fn writes_through_views_mark_their_pages() {
    let shader = build(true);
    // Root parameters: user data, then the root views by slot.
    let mut views: Vec<(u8, bool)> = shader
        .root_srvs
        .iter()
        .map(|&s| (s, true))
        .chain(shader.root_uavs.iter().map(|&s| (s, false)))
        .collect();
    views.sort_unstable();
    let at = |slot: u8| 1 + views.iter().position(|v| v.0 == slot).expect("bound") as u32;
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            // Table A at heap index 0, table B at 1 (as byte offsets of
            // 32-byte descriptors).
            ud[u.index as usize] = 32 * u32::from(u.slot);
        }
        // The entries as the host makes them, then ones pointing past the
        // bitmap: their marks go to its last bit, never outside it.
        let last = MARK_PAGES as usize - 1;
        let cases: [(Vec<u32>, Vec<usize>); 2] = [
            (vec![100, 0xFFF0, 200, 0], vec![100, 101, 200]),
            (vec![MARK_PAGES - 1, 0xFFF0, 0x7FFF_FFF0, 0], vec![last]),
        ];
        for (entries, pages) in cases {
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(ud.clone())),
                            (
                                at(SLOT_MARKS),
                                Root::View {
                                    srv: true,
                                    data: entries.clone(),
                                },
                            ),
                            (at(SLOT_WRITES), Root::Uav(MARK_PAGES / 32)),
                        ],
                        views: &[View::RawUav(8), View::RawUav(8)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            assert_eq!(
                out[0],
                [VALUE, 0, 0, VALUE, VALUE, VALUE, VALUE, 0],
                "{label}: view A"
            );
            assert_eq!((out[1][0], out[1][2]), (VALUE, VALUE), "{label}: view B");
            let marked: Vec<usize> = (0..out[2].len() * 32)
                .filter(|&b| out[2][b / 32] >> (b % 32) & 1 != 0)
                .collect();
            assert_eq!(marked, pages, "{label}: pages");
        }
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
}

/// The host's own probe (`host::fmad_probe`) binds only its user data and
/// its table: it is lowered without marks whatever the switch says (with
/// them its dispatch read and wrote unbound root views: a TDR at every
/// device start with `VICTORY_VIEW_MARKS=1`).
#[test]
fn the_fmad_probe_has_no_marks() {
    super::MARKS_FOR_TEST.with(|m| m.set(Some(true)));
    let probe = super::host::fmad_probe().expect("the probe lowers");
    let still = super::view_marks();
    super::MARKS_FOR_TEST.with(|m| m.set(None));
    assert!(still, "the switch is as it was after the probe");
    assert!(
        probe.root_srvs.is_empty() && probe.root_uavs.is_empty(),
        "no root views"
    );
}
