//! Console wave64 compute programs as ONE host wave of 32 lanes, each host lane carrying two
//! console lanes (`VICTORY_WAVE_PAIR_LANES=1`, off by default): host lane n runs console lanes
//! n (the lower half, `half` 0) and n + 32 (the upper half, `half` 1), so the console wave stays
//! one host wave, in step. A child module of the lowering, sharing its state.
//!
//! The program is taken in its wave-wide form ([`crate::structure::structure_wide`] with every
//! per-lane branch the wave's): the host wave follows the console wave's control flow and EXEC
//! stays a guard on each vector instruction, so every host lane runs every block the console
//! wave runs, and no host lane is ever apart from the others. Then:
//!
//! - every vector instruction is lowered twice, once per half, with each half's own values
//!   ([`Half`]: VGPRs, lane booleans, mask phis), its guard the half's EXEC bit;
//! - scalar instructions are lowered once and their results given to both halves;
//! - a lane mask as a number is the ballot of the lower half's bits (bits 0..31) and of the
//!   upper half's (bits 32..63), [`Lower::pair_mask_dword`]; a number as a lane mask is the
//!   bit of the half's console lane (`console_lane` is n or n + 32);
//! - `v_readlane` / `v_readfirstlane` read the half that holds the console lane; `v_mbcnt` and
//!   `v_writelane` work per half from the console lane; DPP, `ds_swizzle` and `v_permlane*`
//!   stay inside 32-lane halves on the console, so each half reads its own value of the host
//!   lane they name;
//! - a branch the console wave takes on its mask asks both halves of every host lane
//!   ([`Lower::pair_wave_wide`]);
//! - LDS is accessed per console lane (lower half first, as the console orders lanes), with a
//!   group-shared fence before each access so the host compiler keeps their order between
//!   lanes; group barriers stay as they are.
//!
//! The host group has half the console's threads (one 1D row); each host wave takes the next
//! console wave through an LDS counter (`wave_base`), and the console thread ids follow from it.
//! What this does not handle (`ds_(b)permute`, GDS, whole-wave sections the simulation would
//! give as wave operations, groups that do not fill their waves) refuses the form, and the
//! program is translated as before.

use super::*;

thread_local! {
    /// See [`with_pair_lanes`].
    static PAIR_LANES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// What the last lowering on this thread did with a console wave64 program on a host of
    /// 32-lane waves ([`take_form`]).
    static FORM: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// [`take_form`]: two host waves of 32 exchanging through LDS.
pub(in crate::emit) const FORM_EXCHANGE: u8 = 1;
/// [`take_form`]: a group barrier (or meeting) before LDS accesses.
pub(in crate::emit) const FORM_SPLIT_LDS: u8 = 2;
/// [`take_form`]: each host wave as a wave of its own (approximate unless the idiom).
pub(in crate::emit) const FORM_LOCAL: u8 = 4;
/// [`take_form`]: the halves meeting by themselves.
pub(in crate::emit) const FORM_MEET: u8 = 8;
/// [`take_form`]: two console lanes per host lane.
pub(in crate::emit) const FORM_PAIR_LANES: u8 = 16;

/// What the last lowering on this thread did with a console wave64 program on a host of
/// 32-lane waves (`FORM_*` bits; 0: nothing of that), which it forgets.
pub(in crate::emit) fn take_form() -> u8 {
    FORM.replace(0)
}

pub(in crate::emit) fn note_form(bits: u8) {
    FORM.set(bits);
}

/// Runs `f` with console wave64 compute programs lowered as two console lanes per host lane
/// (see the module).
pub(in crate::emit) fn with_pair_lanes<R>(f: impl FnOnce() -> R) -> R {
    let was = PAIR_LANES.replace(true);
    let r = f();
    PAIR_LANES.set(was);
    r
}

/// Whether [`with_pair_lanes`] is in force on this thread.
pub(super) fn pair_lanes() -> bool {
    PAIR_LANES.get()
}

/// `VICTORY_WAVE_PAIR_LANES=1`: console wave64 compute programs whose cross-lane work a host of
/// 32-lane waves cannot split in two host waves are first tried as two console lanes per host
/// lane. Off by default. Part of the translation (the shader cache keys on it).
pub(in crate::emit) fn pair_lanes_asked() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PAIR_LANES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_PAIR_LANES").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`pair_lanes_asked`], for its thread only.
    pub(in crate::emit) static TEST_PAIR_LANES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether a program can take the form at all: a console wave64 compute program on a host of
/// 32-lane waves whose thread group is a whole number of console waves (1024 threads at most).
pub(in crate::emit) fn pair_lanes_fit(native: &NativeProgram) -> Result<(), Why> {
    let StageIo::Cs(cs) = &native.io else {
        return Err("pair lanes: not a compute program");
    };
    if !native.wave64 || host_max_wave() != 32 {
        return Err("pair lanes: not a console wave64 program on a host of 32-lane waves");
    }
    let group = cs.threads.iter().product::<u32>();
    if group == 0 || group % 64 != 0 || group > 1024 {
        return Err("pair lanes: a thread group that is not a whole number of console waves");
    }
    Ok(())
}

/// What each half of a host lane (console lane n or n + 32) has of its own while the program
/// is lowered: what [`Lower`] holds for the half being lowered, the other half's here.
#[derive(Default)]
pub(super) struct Half {
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    low16: HashMap<Value, V>,
    lane_fail: HashMap<Value, Why>,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    read_phis: HashSet<Value>,
    clane: Option<V>,
}

impl<'a> Lower<'a> {
    /// Whether the program is lowered as two console lanes per host lane.
    pub(super) fn paired(&self) -> bool {
        self.twin.is_some()
    }

    /// Exchanges the half being lowered with the other one.
    pub(super) fn swap_half(&mut self) {
        let mut t = self.twin.take().expect("pair lanes");
        std::mem::swap(&mut self.vals, &mut t.vals);
        std::mem::swap(&mut self.floats, &mut t.floats);
        std::mem::swap(&mut self.low16, &mut t.low16);
        std::mem::swap(&mut self.lane_fail, &mut t.lane_fail);
        std::mem::swap(&mut self.bools, &mut t.bools);
        std::mem::swap(&mut self.lane_bits, &mut t.lane_bits);
        std::mem::swap(&mut self.mask_phis, &mut t.mask_phis);
        std::mem::swap(&mut self.pending_masks, &mut t.pending_masks);
        std::mem::swap(&mut self.data_phis, &mut t.data_phis);
        std::mem::swap(&mut self.read_phis, &mut t.read_phis);
        std::mem::swap(&mut self.clane, &mut t.clane);
        self.twin = Some(t);
        self.half ^= 1;
    }

    /// `f` in half `h`, then back in the half lowered before.
    pub(super) fn in_half<R>(&mut self, h: u8, f: impl FnOnce(&mut Self) -> R) -> R {
        let swap = self.half != h;
        if swap {
            self.swap_half();
        }
        let r = f(self);
        if swap {
            self.swap_half();
        }
        r
    }

    /// `f` once in each half, the lower one first; the first error stops.
    pub(super) fn both_halves<E>(&mut self, mut f: impl FnMut(&mut Self) -> Result<(), E>) -> Result<(), E> {
        debug_assert_eq!(self.half, 0);
        f(self)?;
        self.swap_half();
        let r = f(self);
        self.swap_half();
        r
    }

    /// IR instruction `i` of block `b` with two console lanes per host lane (see the module).
    pub(super) fn pair_inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        let name = inst.name();
        match &inst.fields {
            // Scalar: once, for both halves (the wave's one value).
            Fields::Sop { .. } | Fields::Smem { .. } | Fields::Sopp { .. } => {
                self.inst(b, i)?;
                self.share_writes(inst);
                Ok(())
            }
            Fields::Valu(_) if name == "v_readlane_b32" || name == "v_readfirstlane_b32" => {
                let waterfall = name == "v_readfirstlane_b32"
                    && inst
                        .writes
                        .first()
                        .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1));
                if waterfall {
                    // a waterfall loop's read of a descriptor dword: each lane's own
                    return self.both_halves(|l| l.inst(b, i));
                }
                match self.pair_read(inst, b, i) {
                    Ok(x) => {
                        self.both_halves(|l| l.write_i(inst, x, None).map_err(|w| unsupported(offset, w)))?;
                    }
                    Err(why) => {
                        self.both_halves(|l| {
                            for &(_, w) in &inst.writes {
                                l.vals.insert(w, Val::Missing(why));
                            }
                            Ok::<(), Stop>(())
                        })?;
                    }
                }
                Ok(())
            }
            Fields::Ds { gds: true, .. } => Err(unsupported(offset, "pair lanes: GDS")),
            Fields::Ds { .. } if name.contains("permute") => {
                Err(unsupported(offset, "pair lanes: a lane permute"))
            }
            Fields::Ds { .. } if !name.starts_with("ds_swizzle") => {
                // (what other lanes wrote before is read after, in program order: the host
                // compiler may not keep an earlier read of a dword across it)
                let fence = self.s.m.i32(8);
                let void = self.s.t.void;
                self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
                self.both_halves(|l| l.inst(b, i))
            }
            Fields::Exp { .. } | Fields::Vintrp { .. } => Err(unsupported(offset, "pair lanes: a graphics instruction")),
            _ => self.both_halves(|l| l.inst(b, i)),
        }
    }

    /// After a scalar instruction lowered in the lower half: the upper half gets its results.
    fn share_writes(&mut self, inst: &Inst) {
        debug_assert_eq!(self.half, 0);
        let mut t = self.twin.take().expect("pair lanes");
        for &(_, w) in &inst.writes {
            if let Some(&val) = self.vals.get(&w) {
                t.vals.insert(w, val);
            }
            if let Some(&f) = self.floats.get(&w) {
                t.floats.insert(w, f);
            }
            if let Some(&x) = self.low16.get(&w) {
                t.low16.insert(w, x);
            }
        }
        self.twin = Some(t);
    }

    /// The scalar `v_readlane_b32` or `v_readfirstlane_b32` reads, from the half holding the
    /// console lane it names.
    fn pair_read(&mut self, inst: &'a Inst, b: usize, i: usize) -> Result<V, Why> {
        let name = inst.name();
        self.s.flags |= flags::WAVE_OPS;
        if name == "v_readlane_b32" {
            // An SGPR spilled to a VGPR lane and read back is the SGPR.
            if let Some(w) = inst.writes.first()
                && let Some(&r) = self.x.st.restored.get(&w.1)
            {
                return self.i32_of(r);
            }
            let lane = self.src(inst, 1)?;
            let a0 = self.in_half(0, |l| l.src(inst, 0))?;
            let a1 = self.in_half(1, |l| l.src(inst, 0))?;
            let c = self.cur;
            if let Some(k) = self.s.m.int_value(lane) {
                let k = (k as u32) & 63;
                let at = self.s.m.i32(k & 31);
                return Ok(self.read_lane(if k >= 32 { a1 } else { a0 }, at));
            }
            let (k31, k32, z) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(0));
            let at = self.s.m.bin(c, Bin::And, lane, k31);
            let upper = self.s.m.bin(c, Bin::And, lane, k32);
            let upper = self.s.m.cmp(c, pred::NE, upper, z);
            let lo = self.read_lane(a0, at);
            let hi = self.read_lane(a1, at);
            return Ok(self.s.m.select(c, upper, hi, lo));
        }
        // v_readfirstlane_b32: the first console lane in EXEC (lane 0 if none is)
        let g0 = self.in_half(0, |l| l.guard(b, i))?;
        let g1 = self.in_half(1, |l| l.guard(b, i))?;
        let a0 = self.in_half(0, |l| l.src(inst, 0))?;
        let a1 = self.in_half(1, |l| l.src(inst, 0))?;
        let c = self.cur;
        let z = self.s.m.i32(0);
        if g0.is_none() && g1.is_none() {
            // every lane is in EXEC: console lane 0, the lower half of host lane 0
            return Ok(self.read_lane(a0, z));
        }
        let t = self.s.m.bool(true);
        let lo = self.ballot_low(g0.unwrap_or(t));
        let hi = self.ballot_low(g1.unwrap_or(t));
        let i32t = self.s.t.i32;
        let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let in_lo = self.s.m.cmp(c, pred::NE, lo, z);
        let in_hi = self.s.m.cmp(c, pred::NE, hi, z);
        let flo = self.s.m.select(c, in_lo, flo, z);
        let fhi = self.s.m.select(c, in_hi, fhi, z);
        let from_lo = self.read_lane(a0, flo);
        let from_hi = self.read_lane(a1, fhi);
        let r = self.s.m.select(c, in_hi, from_hi, from_lo);
        Ok(self.s.m.select(c, in_lo, from_lo, r))
    }

    /// The ballot of `bit` over the host wave of 32: its low dword.
    fn ballot_low(&mut self, bit: V) -> V {
        let c = self.cur;
        self.ballot_low_at(c, bit)
    }

    fn ballot_low_at(&mut self, at: usize, bit: V) -> V {
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self.s.op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        self.s.m.extract(at, r, 0)
    }

    /// A dword of a lane mask as the console's number: bit k of the low dword is console lane
    /// k's (the lower half of host lane k), of the high dword console lane 32 + k's. Every host
    /// lane runs every block the console wave runs, so each half's ballot where the mask is
    /// written misses no lane.
    pub(super) fn pair_mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        if let Some(&(x, y)) = self.ballots.get(&lo) {
            return Ok(if high { y } else { x });
        }
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // A mask the scalar unit makes from numbers (a complement, a copy, an AND with a
        // number...) is that operation on them, as the console computes it: also where its
        // lanes' bits depend on its own value (no ballot can give that one).
        if !self.x.st.active.contains(&lo)
            && let Ok(xy) = self.mask_number(lo)
        {
            self.ballots.insert(lo, xy);
            return Ok(if high { xy.1 } else { xy.0 });
        }
        let at = match self.def_block.get(&lo) {
            None => self.s.entry,
            Some(&b) if b == self.cur_ir => self.cur,
            Some(&b) => self.tail[b].ok_or("a lane mask written after its use")?,
        };
        if !self.balloting.insert(lo) {
            return Err("a lane mask whose lanes depend on its own value");
        }
        let b0 = self.in_half(0, |l| l.boolean(m, at));
        let b1 = self.in_half(1, |l| l.boolean(m, at));
        self.balloting.remove(&lo);
        let (b0, b1) = (b0?, b1?);
        let x = self.ballot_low_at(at, b0);
        let y = self.ballot_low_at(at, b1);
        self.ballots.insert(lo, (x, y));
        Ok(if high { y } else { x })
    }

    /// The console wave's decision of the branch closing IR block `b` ([`Lower::wave_wide`]):
    /// some console lane's `when` holds (`any`), or every lane's does.
    pub(super) fn pair_wave_wide(&mut self, b: usize, when: Bool) -> Result<V, Why> {
        let any = self.x.st.wave_any.get(b).copied().flatten().ok_or("a wave-wide branch on a scalar condition")?;
        let c = self.cur;
        let w0 = self.in_half(0, |l| l.boolean(when, c))?;
        let w1 = self.in_half(1, |l| l.boolean(when, c))?;
        let i1t = self.s.t.i1;
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        Ok(if any {
            let both = self.s.m.bin(c, Bin::Or, w0, w1);
            self.s.op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[both])
        } else {
            let both = self.s.m.bin(c, Bin::And, w0, w1);
            self.s.op(c, "waveAllTrue", Attr::NoUnwind, i1t, 114, &[both])
        })
    }

    /// SCC of a mask operation as data ([`Lower::scc_some`]): whether some console lane has
    /// its bit of the result, asked where the operation stands.
    pub(super) fn pair_scc_some(&mut self, scc: Value) -> Result<V, Why> {
        let &m = self.x.st.scc_some.get(&scc).ok_or(LANE_MASK)?;
        let at = match self.def_block.get(&scc).copied() {
            None => self.s.entry,
            Some(b) if b == self.cur_ir => self.cur,
            Some(b) => self.tail[b].ok_or("a lane mask written after its use")?,
        };
        let b0 = self.in_half(0, |l| l.boolean(m, at))?;
        let b1 = self.in_half(1, |l| l.boolean(m, at))?;
        let i1t = self.s.t.i1;
        self.s.flags |= flags::WAVE_OPS;
        let both = self.s.m.bin(at, Bin::Or, b0, b1);
        Ok(self.s.op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[both]))
    }

    /// The console lane of the half being lowered: the host lane, plus 32 in the upper half
    /// (made in the entry block).
    pub(super) fn pair_console_lane(&mut self) -> V {
        if let Some(v) = self.clane {
            return v;
        }
        let e = self.s.entry;
        let i32t = self.s.t.i32;
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        self.s.flags |= flags::WAVE_OPS;
        let v = if self.half == 1 {
            let k32 = self.s.m.i32(32);
            self.s.m.bin(e, Bin::Add, lane, k32)
        } else {
            lane
        };
        self.clane = Some(v);
        v
    }

    /// Component `c` of the console thread id of the half being lowered: the host wave is
    /// console wave `wave_base / 32` of the group, its lane the console lane.
    pub(super) fn pair_thread_id(&mut self, c: u8) -> Val {
        let [x, y, _] = match &self.x.native.io {
            StageIo::Cs(cs) => cs.threads,
            _ => return Val::Missing("pair lanes outside compute"),
        };
        let e = self.s.entry;
        let Some(base) = self.wave_base() else {
            return Val::Missing("pair lanes without a wave counter");
        };
        let lane = self.pair_console_lane();
        let one = self.s.m.i32(1);
        let first = self.s.m.bin(e, Bin::Shl, base, one);
        let f = self.s.m.bin(e, Bin::Add, first, lane);
        let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
        Val::I32(match c {
            0 => self.s.m.bin(e, Bin::URem, f, xk),
            1 => {
                let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                self.s.m.bin(e, Bin::URem, t, yk)
            }
            _ => self.s.m.bin(e, Bin::UDiv, f, xy),
        })
    }

    /// [`Lower::fill_phis`] for both halves: each half's joins, until what one half's edges
    /// asked of the other (a mask's ballot needs both halves' bits) is filled too.
    pub(super) fn pair_fill_phis(&mut self) -> Result<(), Stop> {
        for _ in 0..8 {
            self.fill_phis_one()?;
            self.swap_half();
            let r = self.fill_phis_one();
            self.swap_half();
            r?;
            let t = self.twin.as_ref().expect("pair lanes");
            if self.pending_masks.is_empty() && t.pending_masks.is_empty() && self.data_phis.is_empty() && t.data_phis.is_empty() {
                return Ok(());
            }
        }
        Err(unsupported(0, "pair lanes: joins that do not settle"))
    }
}
