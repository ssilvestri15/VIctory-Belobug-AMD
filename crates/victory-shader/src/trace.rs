//! The title's ray traversal loops, found in its trace programs so that each
//! can be run as one host ray query (`RayQuery`) over the host's own
//! acceleration structures in place of the loop over the console's node
//! memory.
//!
//! The title's compiler gives every traversal loop one shape (all 256 loops
//! of the 64 trace programs of `shaders.rpf` have it; the shadow programs
//! hold nothing else):
//!
//! ```text
//! s_lshl_b64 s[8:9], s[T:T+1], 8     the structure's address (256-byte units)
//! s_or_b32 s8, s8, 48                its root pointer's place in the header
//! s_load_dword sR, s[8:9]            the root pointer
//! ...
//! s_cmp_gt_i32 sR, 0                 an empty structure is skipped
//! s_cbranch_scc0 SKIP
//! s_and_b32 sM, sW, exec_lo          the lanes that ask for a ray (sW)
//! HEAD: ...                          the loop: a stack in LDS, two node tests
//! v_mov_b32 vD, vS  (5 or 6)         the commit of an accepted hit
//! s_cbranch_scc0 HEAD
//! s_branch JOIN
//! SKIP: v_mov_b32 ... (no hit)
//! JOIN:
//! ```
//!
//! The first node test's operands are the ray: node, extent (the hit
//! distance on the way out), origin, direction, inverse direction. The
//! commit's last destination is the hit distance, the extent's register.

use crate::gfx10::Instruction;

/// One traversal loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loop {
    /// The root pointer's load: its byte offset and the scalar pair holding
    /// the structure's address plus 48 there.
    pub root: usize,
    pub address: u8,
    /// Whether `address` holds the structure's address in 256-byte units
    /// (the source of the shift before the root's load), else the address
    /// plus 48 (the load's own pair).
    pub shifted: bool,
    /// The comparison that starts the region a ray query replaces, and the
    /// branch past an empty structure.
    pub start: usize,
    pub skip: usize,
    /// The loop's head: where the ray query's instruction starts (what
    /// comes before it, the ray's last pieces among it, is kept; branches
    /// from there past the head go to the join).
    pub head: usize,
    /// Where the loop and the skip path meet: the region's end.
    pub join: usize,
    /// The scalar holding the lanes that ask for a ray, if found.
    pub wants: Option<u8>,
    /// The first node test's address registers (VGPR numbers): node,
    /// extent, origin xyz, direction xyz, inverse direction xyz.
    pub ray: Vec<u8>,
    /// The commit of an accepted hit: (destination, source) VGPRs.
    pub commit: Vec<(u8, u8)>,
    /// Node tests inside the loop.
    pub tests: usize,
    /// The instance mask the loop tests instances against (the top byte
    /// of `s_and_b32 sX, sX, 0xMM000000` on the instance node), else 0xff.
    pub mask: u8,
    /// Whether the address pair is left alone between the root's load and
    /// the region's start (so the ray query can read it there).
    pub address_kept: bool,
    /// The structure's address / 256 is in a VGPR (`address`), per lane:
    /// the third shape, a loop per lane (`image_bvh64_intersect_ray`).
    pub per_lane: bool,
}

fn vgpr(s: &str) -> Option<u8> {
    s.trim().strip_prefix('v')?.parse().ok()
}

fn sgpr(s: &str) -> Option<u8> {
    s.trim().strip_prefix('s')?.parse().ok()
}

/// The first register of a scalar pair `s[a:b]`.
fn pair(s: &str) -> Option<u8> {
    s.trim().strip_prefix("s[")?.split(':').next()?.parse().ok()
}

/// The traversal loops of a decoded program: both shapes of whole-wave
/// loops, and the loops per lane.
pub fn loops(insts: &[Instruction], wave64: bool) -> Vec<Loop> {
    let mut out = wave_loops(insts, wave64);
    out.extend(lane_loops(insts, wave64));
    out.sort_by_key(|l| l.head);
    out
}

/// The third shape: a loop each lane runs on its own over 64-bit node
/// pointers, entered by `s_branch` past its head, whose head is
/// `s_and_b32 exec_lo, sA, sB` and whose back edge `s_cbranch_scc1 HEAD`
/// falls through to the code after it.
///
/// ```text
/// v_mov_b32 vK, s..                 the structure's address / 256 (per lane)
/// s_branch HEAD+8
/// HEAD: s_and_b32 exec_lo, s0, sB
/// ... v_lshlrev_b64 v[a:a+1], 5, v[K:K+1]; image_bvh64_intersect_ray ...
/// ... v_cndmask_b32 vD, vX, vD       the hit's registers
/// s_cbranch_scc1 HEAD
/// ```
fn lane_loops(insts: &[Instruction], wave64: bool) -> Vec<Loop> {
    let text: Vec<String> = insts.iter().map(|i| if i.name().is_some() { i.text(wave64) } else { String::new() }).collect();
    let target = |t: &str| t.rsplit("label_").next().and_then(|h| usize::from_str_radix(h.trim(), 16).ok());
    let mut out = Vec::new();
    for (e, t) in text.iter().enumerate() {
        if !t.starts_with("s_cbranch_scc1") {
            continue;
        }
        let Some(head) = target(t) else { continue };
        if head >= insts[e].offset {
            continue;
        }
        let h = insts.partition_point(|i| i.offset < head);
        if h == 0 || h >= e || !text[h].starts_with("s_and_b32 exec_lo,") || !text[h - 1].starts_with("s_branch") {
            continue;
        }
        let Some(first) = (h..e).find(|&j| text[j].starts_with("image_bvh64_intersect_ray")) else { continue };
        let ops: Option<Vec<u8>> = (|| {
            let inside = text[first].split('[').nth(2)?.split(']').next()?;
            inside.split(',').map(vgpr).collect()
        })();
        let Some(ops) = ops.filter(|o| o.len() == 12) else { continue };
        // Node (low half), extent, origin, direction, inverse direction.
        let ray: Vec<u8> = std::iter::once(ops[0]).chain(ops[2..].iter().copied()).collect();
        // The structure's address / 256: shifted into a node pointer.
        let key = (h..first).rev().find_map(|j| {
            let t = text[j].strip_prefix("v_lshlrev_b64 ")?;
            let o: Vec<&str> = t.split(", ").collect();
            (o.len() == 3 && o[1] == "5").then(|| o[2].strip_prefix("v[")?.split(':').next()?.parse::<u8>().ok()).flatten()
        });
        let Some(key) = key else { continue };
        // The hit's registers: chosen in the loop as `v_cndmask_b32 vD, vX,
        // vD` and read right after it.
        let after: Vec<&String> = text[e + 1..(e + 9).min(text.len())].iter().collect();
        let mut commit: Vec<(u8, u8)> = Vec::new();
        for j in h..e {
            let Some(t) = text[j].strip_prefix("v_cndmask_b32 ") else { continue };
            let o: Vec<&str> = t.split(", ").collect();
            if o.len() >= 3 && o[0] == o[2] && let (Some(d), Some(x)) = (vgpr(o[0]), vgpr(o[1])) {
                let name = format!("v{d}");
                // Read: among the sources (a compare's operands are all
                // sources; another instruction's first is what it writes).
                // Read before written again.
                let mut read = false;
                for a in &after {
                    let (op, rest) = a.split_once(' ').unwrap_or((a.as_str(), ""));
                    let ops: Vec<&str> = rest.split(", ").map(str::trim).collect();
                    let all = op.starts_with("v_cmp") || op.starts_with("s_");
                    let sources = if all { &ops[..] } else { &ops[ops.len().min(1)..] };
                    if sources.iter().any(|w| *w == name) {
                        read = true;
                        break;
                    }
                    if !all && op.starts_with("v_") && ops.first() == Some(&name.as_str()) {
                        break;
                    }
                }
                if read && !commit.iter().any(|c| c.0 == d) {
                    commit.push((d, x));
                }
            }
        }
        let mask = (h..e)
            .find_map(|j| {
                let t = text[j].strip_prefix("s_and_b32 ").or(text[j].strip_prefix("v_and_b32 "))?;
                let lit = t.split("lit(0x").nth(1)?.trim_end_matches(')');
                let v = u32::from_str_radix(lit, 16).ok()?;
                (v & 0x00ff_ffff == 0 && v != 0).then_some((v >> 24) as u8)
            })
            .unwrap_or(0xff);
        let tests = (h..e).filter(|&j| text[j].starts_with("image_bvh")).count();
        out.push(Loop {
            per_lane: true,
            mask,
            root: insts[h - 1].offset,
            address: key,
            shifted: true,
            start: insts[h - 1].offset,
            skip: 0,
            head,
            join: insts[e].offset + 4,
            wants: None,
            ray,
            commit,
            tests,
            address_kept: true,
        });
    }
    out
}

/// The whole-wave loops (the first two shapes).
fn wave_loops(insts: &[Instruction], wave64: bool) -> Vec<Loop> {
    let text: Vec<String> = insts.iter().map(|i| if i.name().is_some() { i.text(wave64) } else { String::new() }).collect();
    let target = |t: &str| t.rsplit("label_").next().and_then(|h| usize::from_str_radix(h.trim(), 16).ok());
    let at = |offset: usize| insts.partition_point(|i| i.offset < offset);
    let mut out = Vec::new();
    let mut k = 0;
    while k < insts.len() {
        let t = &text[k];
        if !(t.starts_with("s_or_b32") && t.ends_with(", 48")) {
            k += 1;
            continue;
        }
        let Some(load) = (k + 1..(k + 4).min(insts.len())).find(|&j| text[j].starts_with("s_load_dword s")) else {
            k += 1;
            continue;
        };
        let mut parts = text[load].trim_start_matches("s_load_dword ").split(", ");
        let reg = parts.next().unwrap_or("").to_owned();
        let Some(address) = parts.next().and_then(pair) else {
            k += 1;
            continue;
        };
        let Some(cmp) = (load + 1..(load + 40).min(insts.len())).find(|&j| text[j] == format!("s_cmp_gt_i32 {reg}, 0")) else {
            k += 1;
            continue;
        };
        let Some(sk) = (cmp + 1..(cmp + 12).min(insts.len())).find(|&j| text[j].starts_with("s_cbranch_scc0") || text[j].starts_with("s_cbranch_scc1")) else {
            k += 1;
            continue;
        };
        let skip = target(&text[sk]).unwrap_or(0);
        let root = insts[load].offset;
        let mut found = None;
        for j in sk + 1..insts.len() {
            if insts[j].offset >= skip {
                break;
            }
            if text[j].starts_with("s_cbranch")
                && let Some(h) = target(&text[j])
                && h > root
                && h < insts[j].offset
                && h < insts[sk].offset + 0x100
                && j + 1 < insts.len()
                && text[j + 1].starts_with("s_branch")
            {
                found = Some((target(&text[j + 1]).unwrap_or(0), j, h));
            }
        }
        let Some((join, back, head)) = found else {
            k += 1;
            continue;
        };
        // The lanes that ask: `s_and_b32 sM, sW, exec_lo` right after.
        let wants = (cmp + 1..(cmp + 8).min(insts.len())).find_map(|j| {
            let t = text[j].strip_prefix("s_and_b32 ")?;
            let ops: Vec<&str> = t.split(", ").collect();
            (ops.len() == 3 && ops[2] == "exec_lo" && ops[1] != "exec_lo").then(|| sgpr(ops[1])).flatten()
        });
        let first = (load..back).find(|&j| text[j].starts_with("image_bvh"));
        let ray = first
            .and_then(|j| {
                let inside = text[j].split('[').nth(2)?.split(']').next()?;
                inside.split(',').map(vgpr).collect::<Option<Vec<u8>>>()
            })
            .unwrap_or_default();
        let mut commit = Vec::new();
        let mut j = load;
        while j < back {
            let run: Vec<usize> = (j..back)
                .take_while(|&m| text[m].starts_with("v_mov_b32 v") && text[m].split(", ").nth(1).is_some_and(|x| x.starts_with('v')))
                .collect();
            let has_t = |m: &usize| text[*m].trim_start_matches("v_mov_b32 ").split(", ").next().and_then(vgpr) == ray.get(1).copied();
            if run.len() >= 3 && run.iter().any(has_t) {
                commit = run
                    .iter()
                    .filter_map(|&m| {
                        let mut o = text[m].trim_start_matches("v_mov_b32 ").split(", ");
                        Some((vgpr(o.next()?)?, vgpr(o.next()?)?))
                    })
                    .collect();
            }
            j += run.len().max(1);
        }
        // Without a run of moves that holds the distance (a loop that only
        // asks whether anything is hit): the last moves `v_mov_b32 vD, vS`
        // whose source a `v_cndmask_b32 vS, vD, ...` just before chose
        // between the old value and the hit's.
        if commit.is_empty() {
            let chosen = |m: usize| -> Option<(u8, u8)> {
                let mut o = text[m].strip_prefix("v_mov_b32 ")?.split(", ");
                let (d, src) = (vgpr(o.next()?)?, vgpr(o.next()?)?);
                (m.saturating_sub(12)..m)
                    .any(|j| text[j].strip_prefix("v_cndmask_b32 ").is_some_and(|t| {
                        let ops: Vec<&str> = t.split(", ").collect();
                        ops.len() >= 3 && vgpr(ops[0]) == Some(src) && vgpr(ops[1]) == Some(d)
                    }))
                    .then_some((d, src))
            };
            if let Some(last) = (load..back).rev().find(|&m| chosen(m).is_some()) {
                let mut from = last;
                while from > load && chosen(from - 1).is_some() {
                    from -= 1;
                }
                commit = (from..=last).filter_map(chosen).collect();
            }
        }
        // Nor that: the hit's registers chosen in place,
        // `v_cndmask_b32 vD, vD, vS` (the last ones close together). Only
        // with `VICTORY_RAYQUERY_INPLACE=1`: what those programs read of the
        // hit's register after the loop is not known yet (run 246: the
        // sun's shadow mask came out lit where it is shadowed).
        if commit.is_empty() && std::env::var("VICTORY_RAYQUERY_INPLACE").is_ok_and(|v| v == "1") {
            let own = |m: usize| -> Option<(u8, u8)> {
                let ops: Vec<&str> = text[m].strip_prefix("v_cndmask_b32 ")?.split(", ").collect();
                (ops.len() >= 3 && ops[0] == ops[1]).then(|| Some((vgpr(ops[0])?, vgpr(ops[2])?))).flatten()
            };
            if let Some(last) = (load..back).rev().find(|&m| own(m).is_some()) {
                let group: Vec<(u8, u8)> = (last.saturating_sub(6)..=last).filter_map(own).collect();
                if group.iter().any(|c| Some(c.0) == ray.get(1).copied()) {
                    commit = group;
                }
            }
        }
        // Nothing between `from` and the comparison writes the pair `p`.
        let kept = |p: u8, from: usize| {
            let names = [format!("s{p}"), format!("s{}", p + 1), format!("s[{p}:{}]", p + 1)];
            (from + 1..cmp).all(|j| {
                let dst = text[j].split_whitespace().nth(1).unwrap_or("").trim_end_matches(',');
                !text[j].starts_with('s') || !names.iter().any(|n| n == dst)
            })
        };
        // The shift's source pair, if the shift is right before.
        let shift = (k.saturating_sub(3)..k).rev().find_map(|j| {
            let t = text[j].strip_prefix("s_lshl_b64 ")?;
            let ops: Vec<&str> = t.split(", ").collect();
            (ops.len() == 3 && ops[2] == "8" && pair(ops[0]) == Some(address)).then(|| pair(ops[1]).map(|src| (src, j))).flatten()
        });
        // Better: the source of the node test's descriptor's first dword
        // (the structure's address / 256), followed back through moves to
        // a scalar the region does not write before the test.
        let writes = |j: usize, x: u8| {
            if !text[j].starts_with('s') && !text[j].starts_with("v_readfirstlane") && !text[j].starts_with("v_readlane") {
                return false;
            }
            let dst = text[j].split_whitespace().nth(1).unwrap_or("").trim_end_matches(',');
            if let Some(r) = sgpr(dst) {
                return r == x;
            }
            if let Some(range) = dst.strip_prefix("s[").and_then(|d| d.strip_suffix(']')) {
                let mut it = range.split(':').filter_map(|v| v.parse::<u8>().ok());
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    return (a..=b).contains(&x);
                }
            }
            false
        };
        let by_descriptor = first.and_then(|f| {
            let d0 = text[f].rsplit("], s[").next()?.split(':').next()?.parse::<u8>().ok()?;
            let mut reg = d0;
            let mut upto = f;
            for _ in 0..4 {
                let last = (cmp..upto).rev().find(|&j| writes(j, reg));
                let Some(j) = last else { return Some(reg) };
                let src = text[j].strip_prefix("s_mov_b32 ")?.split(", ").nth(1)?;
                reg = sgpr(src)?;
                upto = j;
            }
            None
        });
        let (address, shifted, address_kept) = match (by_descriptor, shift) {
            (Some(r), _) => (r, true, true),
            (None, Some((src, j))) if kept(src, j) => (src, true, true),
            _ => (address, false, kept(address, load)),
        };
        let tests = (load..back).filter(|&j| text[j].starts_with("image_bvh")).count();
        let mask = (load..back)
            .find_map(|j| {
                let t = text[j].strip_prefix("s_and_b32 ")?;
                let lit = t.split("lit(0x").nth(1)?.trim_end_matches(')');
                let v = u32::from_str_radix(lit, 16).ok()?;
                (v & 0x00ff_ffff == 0 && v != 0).then_some((v >> 24) as u8)
            })
            .unwrap_or(0xff);
        out.push(Loop { per_lane: false, mask, root, address, shifted, start: insts[cmp].offset, skip, head, join, wants, ray, commit, tests, address_kept });
        k = at(join).max(back + 1);
    }
    out
}

impl Loop {
    /// Whether a ray query can stand for this loop.
    pub fn complete(&self) -> bool {
        let commit = if self.per_lane {
            // Per lane: only loops that ask whether something is hit (one
            // register; the light-gathering ones read the hit's ids).
            self.commit.len() == 1
        } else {
            (1..=6).contains(&self.commit.len()) && (self.commit.len() < 3 || self.commit.iter().any(|c| Some(c.0) == self.ray.get(1).copied()))
        };
        self.address_kept && self.ray.len() == 11 && commit
    }

    /// The words of the instruction standing for the loop: its registers,
    /// padded to the loop's length.
    pub fn words(&self) -> Vec<u32> {
        let mut w = vec![u32::from(self.address) | u32::from(self.shifted) << 8 | u32::from(self.per_lane) << 9 | u32::from(self.wants.unwrap_or(0)) << 16 | (self.commit.len() as u32) << 24];
        let mut ray = self.ray.clone();
        ray.resize(12, 0);
        w.extend(ray.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        let mut commit: Vec<u8> = self.commit.iter().flat_map(|c| [c.0, c.1]).collect();
        commit.resize(12, 0);
        w.extend(commit.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        w.push(u32::from(self.mask));
        w.resize((self.join - self.head) / 4, 0);
        w
    }

    /// The registers back from [`Self::words`].
    pub fn from_words(words: &[u32]) -> Loop {
        let w = |i: usize| words.get(i).copied().unwrap_or(0);
        let bytes = |from: usize| -> Vec<u8> { (from..from + 3).flat_map(|i| w(i).to_le_bytes()).collect() };
        let ray = bytes(1)[..11].to_vec();
        let n = (w(0) >> 24) as usize;
        let c = bytes(4);
        Loop {
            root: 0,
            address: w(0) as u8,
            shifted: w(0) >> 8 & 1 != 0,
            start: 0,
            skip: 0,
            head: 0,
            join: 0,
            wants: Some((w(0) >> 16) as u8),
            ray,
            commit: (0..n.min(6)).map(|i| (c[2 * i], c[2 * i + 1])).collect(),
            tests: 0,
            mask: if w(7) == 0 { 0xff } else { w(7) as u8 },
            address_kept: true,
            per_lane: w(0) >> 9 & 1 != 0,
        }
    }
}

/// Whether traversal loops are replaced by host ray queries
/// (`VICTORY_RAYQUERY=1`; part of the shader cache's key).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RAYQUERY").is_ok_and(|v| v == "1"))
}

/// `list` with each complete traversal loop replaced by one instruction
/// that spans it ([`crate::gfx10::Encoding::Trace`]).
pub fn substitute(list: Vec<Instruction>, wave64: bool) -> Vec<Instruction> {
    // A branch's target, for the SOPP branches.
    let target = |i: &Instruction| -> Option<i64> {
        (i.encoding == crate::gfx10::Encoding::Sopp && i.name().is_some_and(|n| n.starts_with("s_cbranch") || n == "s_branch"))
            .then(|| i.offset as i64 + 4 + 4 * i64::from(i.words[0] as u16 as i16))
    };
    // Only a loop that is a region: no branch inside leaves it but to its
    // join, and none from outside comes in but those before its head.
    let closed = |l: &Loop| {
        list.iter().all(|i| {
            let Some(t) = target(i) else { return true };
            let (h, j) = (l.head as i64, l.join as i64);
            let inside = (i.offset as i64) >= h && (i.offset as i64) < j;
            if inside {
                (h..=j).contains(&t)
            } else {
                !(t > h && t < j) || (i.offset >= l.start && i.offset < l.head)
            }
        })
    };
    let found: Vec<Loop> = loops(&list, wave64).into_iter().filter(|l| l.complete() && closed(l)).collect();
    if found.is_empty() {
        return list;
    }
    let mut out = Vec::with_capacity(list.len());
    let mut it = found.iter().peekable();
    for mut inst in list {
        while it.peek().is_some_and(|l| inst.offset >= l.join) {
            it.next();
        }
        match it.peek() {
            Some(l) if inst.offset == l.head => out.push(Instruction::new(l.head, crate::gfx10::Encoding::Trace, 0, l.words())),
            Some(l) if inst.offset > l.head && inst.offset < l.join => {}
            Some(l) if inst.offset >= l.start && inst.offset < l.head => {
                // A branch from before the head past the loop (the title's
                // own structure empty: with its builder off, always) goes
                // on to the head instead: the ray query asks the host's.
                if inst.encoding == crate::gfx10::Encoding::Sopp
                    && inst.name().is_some_and(|n| n.starts_with("s_cbranch") || n == "s_branch")
                {
                    let next = inst.offset as i64 + 4;
                    let target = next + 4 * i64::from(inst.words[0] as u16 as i16);
                    if target > l.head as i64 && target < l.join as i64 {
                        // (A per-lane loop's entry, past its head, goes to
                        // the head: the ray query there.)
                        let delta = if l.per_lane { ((l.head as i64 - next) / 4) as i16 as u16 } else { 0u16 };
                        inst.words[0] = inst.words[0] & 0xffff_0000 | u32::from(delta);
                        inst = Instruction::new(inst.offset, inst.encoding, inst.opcode, inst.words.clone());
                    }
                }
                out.push(inst);
            }
            _ => out.push(inst),
        }
    }
    out
}
