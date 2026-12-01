//! A traversal loop of the title's replaced by one host ray query
//! (`crate::trace`, [`Fields::Trace`]).
//!
//! The title's structure is named by its address; the host keeps one
//! structure of its own for each (`victory-gpu` `rtx::game`), a view of it
//! in a slot of the view heap reserved for them ([`RTX_SLOTS`] below the
//! null slot), and a table in the first of those slots: [`TABLE_ENTRIES`]
//! pairs (the title structure's address / 256, the slot past the table),
//! the pair of an address at its hash or one of the [`PROBES`] after. A
//! structure not in the table is traced as empty.
//!
//! Every hit counts (the ray is opaque: the title's own any-hit test, an
//! alpha test in the loop, is left out). The hit's registers take, as the
//! loop's commit gives them: barycentrics J and I, the instance and the
//! triangle (only whether they are 0 is read after the loop), the hit kind
//! (front face) and the hit distance; a lane whose ray hits nothing takes
//! zeros and keeps its distance (the ray's extent).

use super::{Attr, Bin, Cast, Fields, Inst, Lower, Reg, Why, flags, pred};
use crate::emit::view_heap_limit;

/// View heap slots reserved below the null slot: the table, then the host's
/// structures.
pub const RTX_SLOTS: u32 = 1024;
/// Entries of the table (a power of two) and how far a lookup looks.
pub const TABLE_ENTRIES: u32 = 512;
pub const PROBES: u32 = 8;

/// Traversal loops translated as ray queries so far, and of them those
/// with a table to look structures up in.
pub static TRACES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `VICTORY_RAYQUERY_STATS=1`: every lane's ray query counts itself, its
/// structure found in the table, and a hit, into a raw view in the last
/// reserved slot (three dwords).
pub fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RAYQUERY_STATS").is_ok_and(|v| v == "1"))
}

/// The table's slot (0: no heap limit, no table).
pub fn table_slot() -> u32 {
    view_heap_limit().saturating_sub(RTX_SLOTS)
}

/// Where the table looks first for a structure's address / 256.
pub fn table_hash(key: u32) -> u32 {
    key.wrapping_mul(2_654_435_761) >> 23 & (TABLE_ENTRIES - 1)
}

impl<'a> Lower<'a> {
    pub(super) fn trace(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Trace { address, shifted, ray, commit, mask, per_lane, .. } = &inst.fields else {
            unreachable!()
        };
        let guard = self.guard(b, i)?;
        let extent = ray[1];
        let read = |l: &mut Self, reg: Reg| -> Result<_, Why> {
            let v = inst.read(reg).ok_or("a trace register not read")?;
            l.i32_of(v)
        };
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The miss: zeros, the distance kept.
        let old_t = read(self, Reg::V(extent))?;
        let table = table_slot();
        TRACES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        TRACES[1].fetch_add(u64::from(table != 0), std::sync::atomic::Ordering::Relaxed);
        let hit = if table == 0 {
            None
        } else {
            // Without barycentrics in the commit the loop only asks whether
            // (and about where) something is hit: the first hit ends it.
            let first = commit.len() < 5;
            Some(self.ray_query(inst, *address, *shifted, *per_lane, ray, *mask, first, table)?)
        };
        let n = commit.len();
        for (j, &(d, _)) in commit.iter().enumerate() {
            let zero = k(self, 0);
            let miss = if d == extent {
                old_t
            } else if *per_lane {
                let o = inst.read(Reg::V(d)).ok_or("a trace register not read")?;
                self.i32_of(o)?
            } else {
                zero
            };
            let x = match &hit {
                None => miss,
                Some((found, [bj, bi, t])) => {
                    // 6: J, I, instance, triangle, kind, t; 5: no kind.
                    // 3 (and others): the distance where it was, the
                    // rest only read as 0 or not.
                    let value = match (n, j) {
                        _ if d == extent => *t,
                        (5 | 6, 0) => *bj,
                        (5 | 6, 1) => *bi,
                        (5 | 6, 2) => k(self, 1),
                        (6, 4) => k(self, 0xfe),
                        _ => k(self, 8),
                    };
                    self.s.m.select(self.cur, *found, value, miss)
                }
            };
            self.write_placed(inst, Reg::V(d), x, guard);
        }
        Ok(())
    }

    /// The host's ray query for the ray of `ray` through the host's
    /// structure for the title's at `address`: whether it hit, and the
    /// barycentrics J and I and the distance as integers.
    #[allow(clippy::too_many_arguments)]
    fn ray_query(&mut self, inst: &Inst, address: u8, shifted: bool, per_lane: bool, ray: &[u8], instance_mask: u8, first_hit: bool, table: u32) -> Result<(super::V, [super::V; 3]), Why> {
        let c = self.cur;
        let read = |l: &mut Self, reg: Reg| -> Result<_, Why> {
            let v = inst.read(reg).ok_or("a trace register not read")?;
            l.i32_of(v)
        };
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (i32t, f32t, void, res) = (self.s.t.i32, self.s.t.f32, self.s.t.void, self.s.t.res_ret);
        // The title structure's address / 256.
        let lo = read(self, if per_lane { Reg::V(address) } else { Reg::S(address) })?;
        let key = if shifted {
            lo
        } else {
            let hi = read(self, Reg::S(address + 1))?;
            let k8 = k(self, 8);
            let k24 = k(self, 24);
            let low = self.s.m.bin(c, Bin::LShr, lo, k8);
            let high = self.s.m.bin(c, Bin::Shl, hi, k24);
            self.s.m.bin(c, Bin::Or, low, high)
        };
        // Its slot: the table's pairs at the hash and after.
        let mul = k(self, 2_654_435_761);
        let h = self.s.m.bin(c, Bin::Mul, key, mul);
        let k23 = k(self, 23);
        let h = self.s.m.bin(c, Bin::LShr, h, k23);
        let table_index = k(self, table);
        let handle = self.s.heap_handle_at(c, table_index, false, false, (11, 0), true);
        let none = k(self, u32::MAX);
        let mut slot = none;
        for p in 0..PROBES {
            let kp = k(self, p);
            let e = self.s.m.bin(c, Bin::Add, h, kp);
            let mask = k(self, TABLE_ENTRIES - 1);
            let e = self.s.m.bin(c, Bin::And, e, mask);
            let k3 = k(self, 3);
            let at = self.s.m.bin(c, Bin::Shl, e, k3);
            let (iu, both, align) = (self.s.m.undef(i32t), self.s.m.i8(3), k(self, 4));
            let pair = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[handle, at, iu, both, align]);
            let (fk, fs) = (self.s.m.extract(c, pair, 0), self.s.m.extract(c, pair, 1));
            let (ek, es) = (self.as_int(fk), self.as_int(fs));
            let same = self.s.m.cmp(c, pred::EQ, ek, key);
            let open = self.s.m.cmp(c, pred::EQ, slot, none);
            let take = self.s.m.bin(c, Bin::And, same, open);
            slot = self.s.m.select(c, take, es, slot);
        }
        let found = self.s.m.cmp(c, pred::NE, slot, none);
        // A slot past the reserved ones (or none) reads the first: the
        // table itself is no structure, so it reads one past it, kept null.
        let first = k(self, table + 1);
        let most = k(self, RTX_SLOTS - 3);
        let s = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, most]);
        let index = self.s.m.bin(c, Bin::Add, first, s);
        let structure = self.s.heap_handle_at(c, index, false, true, (16, 0), true);
        self.s.flags |= flags::RAYTRACING_1_1;
        // The ray.
        let f = |l: &mut Self, r: u8| -> Result<super::V, Why> {
            let x = read(l, Reg::V(r))?;
            Ok(l.as_float(x))
        };
        let tmax = f(self, ray[1])?;
        let (ox, oy, oz) = (f(self, ray[2])?, f(self, ray[3])?, f(self, ray[4])?);
        let (dx, dy, dz) = (f(self, ray[5])?, f(self, ray[6])?, f(self, ray[7])?);
        // RAY_FLAG_FORCE_OPAQUE, and ACCEPT_FIRST_HIT_AND_END_SEARCH.
        let opaque = k(self, if first_hit { 1 | 4 } else { 1 });
        let q = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[opaque]);
        let (none_flags, mask) = (k(self, 0), k(self, u32::from(instance_mask)));
        let tmin = self.s.m.f32(0);
        self.s.op(c, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &[q, structure, none_flags, mask, ox, oy, oz, tmin, dx, dy, dz, tmax]);
        // Opaque only: one step ends the search.
        let i1 = self.s.t.i1;
        self.s.op(c, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[q]);
        let status = self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[q]);
        let one = k(self, 1);
        let hit = self.s.m.cmp(c, pred::EQ, status, one);
        let hit = self.s.m.bin(c, Bin::And, hit, found);
        if stats_on() {
            let at = k(self, table + RTX_SLOTS - 1);
            let uav = self.s.heap_handle_at(c, at, false, false, (4107, 0), true);
            let iu = self.s.m.undef(i32t);
            let add = k(self, 0);
            for (offset, what) in [(0u32, None), (4, Some(found)), (8, Some(hit))] {
                let one = k(self, 1);
                let zero = k(self, 0);
                let x = match what {
                    None => one,
                    Some(w) => self.s.m.select(c, w, one, zero),
                };
                let byte = k(self, offset);
                self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[uav, add, byte, iu, iu, x]);
            }
        }
        let t = self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[q]);
        let (c0, c1) = (self.s.m.i8(0), self.s.m.i8(1));
        let bu = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 194, &[q, c0]);
        let bv = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 194, &[q, c1]);
        let as_i = |l: &mut Self, x| l.s.m.cast(c, Cast::Bitcast, x, i32t);
        let (t, bi, bj) = (as_i(self, t), as_i(self, bu), as_i(self, bv));
        Ok((hit, [bj, bi, t]))
    }
}
