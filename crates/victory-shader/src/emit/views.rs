//! Buffer view addresses read as data (a ray-tracing structure's address
//! out of its descriptor), a child module of the lowering so it shares the
//! emitter's state without growing that file.

use super::*;

impl<'a> Lower<'a> {
    /// The title address (low dword, bits from 32 up) of the buffer view
    /// whose descriptor the scalar load at `site` reads from the start of
    /// a table entry, as the host tells it when it binds (`shader.rs`
    /// `USER_VIEW_ADDRESS`); none for anything else. (The console's
    /// descriptor holds more in the second dword, the stride from bit 16
    /// up; code that takes the address masks those away.)
    pub(super) fn view_address(&mut self, site: Site) -> Option<(V, V)> {
        use super::super::shader::USER_VIEW_ADDRESS;
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return None;
        }
        let dword = a.offset / 4;
        let used = self
            .x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)?;
        if !matches!(used.dwords, 4 | 8) || !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_VIEW_ADDRESS), rp.slot, dword);
        let hi = self.host_word(RootType::Other(USER_VIEW_ADDRESS + 1), rp.slot, dword);
        Some((lo, hi))
    }

    /// [`view_address`] for a table entry chosen at run time (a computed
    /// index into a descriptor table or the resource heap): the host's table
    /// of the buffer views' title addresses by heap slot
    /// ([`shader::SLOT_VIEWS`]).
    pub(super) fn view_address_indexed(&mut self, site: Site, first: u8) -> Result<Option<(V, V, V, V)>, Why> {
        let a = *self
            .scalar
            .get(&site)
            .ok_or("an untracked descriptor load")?;
        let root = self
            .x
            .native
            .layout
            .get(a.param)
            .map(|p| p.root)
            .ok_or("a descriptor outside the tables")?;
        if !matches!(root, RootType::Table | RootType::ResourceHeap) || a.dynamic.is_none() {
            return Ok(None);
        }
        let c = self.cur;
        let slot = self.heap_index(site, first, false)?;
        let r = self.s.read_view_slot(c, slot);
        let lo = self.s.m.extract(c, r, 0);
        let hi = self.s.m.extract(c, r, 1);
        let len = self.s.m.extract(c, r, 2);
        let stride = self.s.m.extract(c, r, 3);
        let (lo, hi, len, stride) = (
            self.as_int(lo),
            self.as_int(hi),
            self.as_int(len),
            self.as_int(stride),
        );
        let off = a.offset as i32;
        let (lo, hi) = self.address_plus(lo, hi, off);
        Ok(Some((lo, hi, len, stride)))
    }

    /// `lo`, `hi` plus the instruction's byte offset `off`, with the carry.
    pub(super) fn address_plus(&mut self, lo: V, hi: V, off: i32) -> (V, V) {
        if off == 0 {
            return (lo, hi);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = self.s.m.i32(off as u32);
        let sum = self.s.m.bin(c, Bin::Add, lo, k);
        // Up: a carry when the sum wrapped below `lo`. Down: a borrow when
        // it wrapped above.
        let wrapped = self
            .s
            .m
            .cmp(c, if off > 0 { pred::IULT } else { pred::IUGT }, sum, lo);
        let one = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let hi = self.s.m.bin(c, if off > 0 { Bin::Add } else { Bin::Sub }, hi, one);
        (sum, hi)
    }

    /// Dwords 0 and 1 of the buffer descriptor the scalar load at `load` reads from the
    /// resource heap, as the console has them: the view's title address (bits 0-31, then
    /// 32-47) and its stride in bits 16-29 of dword 1; from the host's table by slot
    /// ([`super::super::shader::SLOT_STRIDES`]).
    pub(super) fn heap_view_address(&mut self, load: Site) -> Result<(V, V), Why> {
        let index = self.heap_index(load, 0, false)?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let last = self.s.m.i32(super::super::shader::SLOT_STRIDES_COUNT - 1);
        let index = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
        self.s.m.tag(index, Tag::Clamp);
        let table = self.s.root_srv_handle(super::super::shader::SLOT_STRIDES);
        let (iu, four) = (self.s.m.undef(i32t), self.s.m.i32(4));
        let load_at = |l: &mut Self, at: V, n: u8| {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let rt = l.s.t.res_ret;
            l.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, rt, 139, &[table, at, iu, mask, four])
        };
        let at = self.s.m.bin(c, Bin::Mul, index, four);
        let r = load_at(self, at, 1);
        let stride = self.s.m.extract(c, r, 0);
        let stride = self.as_int(stride);
        let eight = self.s.m.i32(8);
        let at = self.s.m.bin(c, Bin::Mul, index, eight);
        let past = self.s.m.i32(super::super::shader::SLOT_STRIDES_COUNT * 4);
        let at = self.s.m.bin(c, Bin::Add, at, past);
        let r = load_at(self, at, 3);
        let (lo, hi) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        let (lo, hi) = (self.as_int(lo), self.as_int(hi));
        let (k16, low16, k14) = (self.s.m.i32(16), self.s.m.i32(0xFFFF), self.s.m.i32(0x3FFF));
        let hi = self.s.m.bin(c, Bin::And, hi, low16);
        let stride = self.s.m.bin(c, Bin::And, stride, k14);
        let stride = self.s.m.bin(c, Bin::Shl, stride, k16);
        let hi = self.s.m.bin(c, Bin::Or, hi, stride);
        Ok((lo, hi))
    }
}
