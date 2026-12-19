//! Parallel-move sequentialization.
//!
//! A parallel move `{d1 <- s1, d2 <- s2, ...}` reads every source before
//! writing any destination. [`sequentialize`] turns it into an equivalent
//! sequence of ordinary moves, breaking cycles with a single scratch
//! location ([`Loc::Scratch`], a register the ISA reserves for this). Each
//! move carries a tag (the register allocator uses the value's
//! [`crate::RegClass`], so the ISA knows how many bits to copy); the move
//! saving a location into the scratch gets the tag of the value it saves.

use crate::reg::{PReg, RegClass};

/// Tag metadata used by [`sequentialize_with_fanout`] to choose cheaper
/// cycle-break victims.
pub(crate) trait MoveTag: Copy + std::fmt::Debug + Eq {
    /// Whether saving a value with this tag to [`Loc::Scratch`] requires a
    /// wide (16-byte) stack scratch slot.
    fn is_wide(self) -> bool {
        false
    }
}

impl MoveTag for RegClass {
    #[inline]
    fn is_wide(self) -> bool {
        self == RegClass::Vector
    }
}

/// A value location after register allocation.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Loc {
    Reg(PReg),
    /// A spill slot: offset in 8-byte units from the start of the spill
    /// area (which the ISA aligns to 16 bytes). Values of class
    /// [`crate::RegClass::Vector`] take two units at an even index.
    Stack(u32),
    /// The ISA's reserved scratch register (an integer register wide enough
    /// to hold any 64-bit value). The register allocator never leaves a
    /// `Vector`-class move with this location: it breaks 128-bit cycles
    /// through a dedicated 16-byte spill slot instead.
    Scratch,
    /// A spilled rematerializable value (vreg number): a "load" from it
    /// recomputes the value (e.g. re-materializes a constant). Only ever a
    /// move source.
    Remat(u32),
    /// A spilled 1-input rematerializable value (vreg number, e.g. `AddImm` /
    /// `Lea`), recomputed from its base register (`Some(r)` = physical
    /// register `r`, `None` = [`Loc::Scratch`]). Only ever a move source.
    RematBase(u32, Option<PReg>),
}

impl Loc {
    /// The physical register read by this source location, if any.
    #[inline]
    pub fn read_reg(self) -> Option<PReg> {
        match self {
            Loc::Reg(r) | Loc::RematBase(_, Some(r)) => Some(r),
            _ => None,
        }
    }

    /// Whether this location reads or writes [`Loc::Scratch`].
    #[inline]
    pub fn uses_scratch(self) -> bool {
        matches!(self, Loc::Scratch | Loc::RematBase(_, None))
    }

    #[inline]
    fn reads(self, loc: Loc) -> bool {
        self == loc
            || match (self, loc) {
                (Loc::RematBase(_, Some(r)), Loc::Reg(d)) => r == d,
                (Loc::RematBase(_, None), Loc::Scratch) => true,
                _ => false,
            }
    }
}

/// Sequentializes the parallel move `moves` (`(src, dst, tag)` triples with
/// distinct destinations) and appends the result to `out`. `work` is
/// scratch space.
pub fn sequentialize<T: Copy + std::fmt::Debug>(
    moves: &[(Loc, Loc, T)],
    work: &mut Vec<(Loc, Loc, T)>,
    out: &mut Vec<(Loc, Loc, T)>,
) {
    sequence(moves, work, out, |_, _| false, |_| false);
}

/// As in [`sequentialize`], with permission to reuse a completed register
/// copy when its tag describes the same value width as the pending read.
pub(crate) fn sequentialize_with_fanout<T: MoveTag>(
    moves: &[(Loc, Loc, T)],
    work: &mut Vec<(Loc, Loc, T)>,
    out: &mut Vec<(Loc, Loc, T)>,
) {
    sequence(moves, work, out, |a, b| a == b, T::is_wide);
}

fn sequence<T: Copy + std::fmt::Debug>(
    moves: &[(Loc, Loc, T)],
    work: &mut Vec<(Loc, Loc, T)>,
    out: &mut Vec<(Loc, Loc, T)>,
    can_reuse: impl Fn(T, T) -> bool,
    is_wide: impl Fn(T) -> bool,
) {
    let start = out.len();
    work.clear();
    work.extend(moves.iter().copied().filter(|(s, d, _)| s != d));
    debug_assert!(
        {
            let mut ds: Vec<Loc> = work.iter().map(|m| m.1).collect();
            let n = ds.len();
            ds.sort_by_key(|l| format!("{l:?}"));
            ds.dedup();
            ds.len() == n
        },
        "parallel move with duplicate destinations: {moves:?}"
    );
    while !work.is_empty() {
        // Emit any move whose destination is not read by another pending move.
        let mut progressed = false;
        let mut i = 0;
        while i < work.len() {
            let d = work[i].1;
            if !work.iter().any(|m| m.0.reads(d)) {
                out.push(work.swap_remove(i));
                progressed = true;
            } else {
                i += 1;
            }
        }
        if progressed {
            continue;
        }
        // The remaining moves are cycles with one reader of each
        // destination. A completed fanout still holds the initial value
        // of that source, and its destination will not be written again.
        // Only search small bundles to bound the extra work.
        if moves.len() <= 32
            && let Some((reader, backup)) = out[start..].iter().find_map(|&(src, dst, tag)| {
                if !matches!(dst, Loc::Reg(_)) {
                    return None;
                }
                let reader = work.iter().position(|m| m.0 == src && can_reuse(tag, m.2))?;
                Some((reader, dst))
            })
        {
            work[reader].0 = backup;
            continue;
        }
        // Only cycles remain: save one destination in the scratch location
        // (with the tag of the value it holds, i.e. of a move reading it)
        // and redirect its readers.
        // Choose the victim prioritizing:
        //   (a) a destination whose readers are not wide (`tag != Vector`),
        //       avoiding a 16B stack scratch slot on mixed Float/Vector cycles;
        //   (b) a `Loc::Stack(s)` that is the source of a `Stack -> Stack`
        //       move, eliminating a mem-to-mem copy.
        let mut d = work[0].1;
        let mut best_score = (false, false);
        for &(_, cand, _) in work.iter() {
            let not_wide = !work.iter().any(|m| m.0.reads(cand) && is_wide(m.2));
            let breaks_stack_to_stack = matches!(cand, Loc::Stack(_))
                && work.iter().any(|m| m.0 == cand && matches!(m.1, Loc::Stack(_)));
            let score = (not_wide, breaks_stack_to_stack);
            if score > best_score {
                best_score = score;
                d = cand;
                if score == (true, true) {
                    break;
                }
            }
        }
        let tag = work
            .iter()
            .find(|m| m.0.reads(d) && is_wide(m.2))
            .or_else(|| work.iter().find(|m| m.0.reads(d)))
            .map_or(work[0].2, |m| m.2);
        out.push((d, Loc::Scratch, tag));
        for m in work.iter_mut() {
            if m.0 == d {
                m.0 = Loc::Scratch;
            } else if let (Loc::RematBase(v, Some(r)), Loc::Reg(dr)) = (m.0, d)
                && r == dr
            {
                m.0 = Loc::RematBase(v, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl MoveTag for () {}
    impl MoveTag for bool {
        fn is_wide(self) -> bool {
            self
        }
    }

    fn run(moves: &[(Loc, Loc)]) -> Vec<(Loc, Loc, ())> {
        let mut out = Vec::new();
        let mut work = Vec::new();
        let tagged: Vec<(Loc, Loc, ())> = moves.iter().map(|&(s, d)| (s, d, ())).collect();
        sequentialize_with_fanout(&tagged, &mut work, &mut out);
        // Simulate.
        let key = |l: Loc| match l {
            Loc::Reg(p) => p.0 as usize,
            Loc::Stack(s) => 100 + s as usize,
            Loc::Scratch => 999,
            Loc::Remat(v) => 500 + v as usize,
            Loc::RematBase(_, _) => unreachable!("RematBase tested separately"),
        };
        let mut st: Vec<i64> = (0..1000).map(|i| i as i64).collect();
        let init = st.clone();
        for (s, d, _) in &out {
            st[key(*d)] = st[key(*s)];
        }
        for (s, d) in moves {
            assert_eq!(st[key(*d)], init[key(*s)], "{moves:?} -> {out:?}");
        }
        out
    }

    #[test]
    fn cycles_and_fanout() {
        let r = |n| Loc::Reg(PReg(n));
        run(&[(r(0), r(1)), (r(1), r(2)), (r(2), r(0))]);
        run(&[(r(0), r(1)), (r(1), r(0))]);
        run(&[(r(0), r(1)), (r(0), r(2)), (r(1), r(3)), (r(3), r(0))]);
        run(&[(Loc::Stack(1), Loc::Stack(2)), (Loc::Stack(2), Loc::Stack(1)), (r(4), r(5))]);
        run(&[(r(0), r(1)), (r(1), r(0)), (r(2), r(3)), (r(3), r(2)), (r(4), r(2))].iter().copied().filter(|m| m.1 != r(2) || m.0 == r(3)).collect::<Vec<_>>());
    }

    #[test]
    fn scratch_save_takes_the_saved_value_tag() {
        // r0 holds a "wide" value moving to r1; r1 holds a narrow value
        // moving to r0. Whatever is saved in the scratch keeps its own tag.
        let r = |n| Loc::Reg(PReg(n));
        let moves = [(r(0), r(1), true), (r(1), r(0), false)];
        let (mut work, mut out) = (Vec::new(), Vec::new());
        sequentialize(&moves, &mut work, &mut out);
        let wide_of = |l: Loc| moves.iter().find(|m| m.0 == l).unwrap().2;
        for &(s, d, t) in &out {
            if d == Loc::Scratch {
                assert_eq!(t, wide_of(s), "{out:?}");
            } else {
                assert_eq!(t, moves.iter().find(|m| m.1 == d).unwrap().2, "{out:?}");
            }
        }
    }

    #[test]
    fn cycle_reuses_fanout_destination() {
        let r = |n| Loc::Reg(PReg(n));
        assert_eq!(
            run(&[(r(0), r(1)), (r(1), r(0)), (r(0), r(2))]),
            [(r(0), r(2), ()), (r(1), r(0), ()), (r(2), r(1), ())]
        );
        let moves = [(r(0), r(1)), (r(1), r(2)), (r(2), r(0)), (r(1), r(3))];
        assert_eq!(run(&moves).len(), moves.len());
    }

    #[test]
    fn cycle_does_not_reuse_narrower_fanout_or_previous_bundle() {
        let r = |n| Loc::Reg(PReg(n));
        let cycle = [(r(0), r(1), true), (r(1), r(0), true)];
        let mut work = Vec::new();
        let prior = (r(0), r(3), true);
        let mut out = vec![prior];
        sequentialize_with_fanout(&[cycle[0], cycle[1], (r(0), r(2), false)], &mut work, &mut out);
        assert_eq!(out[0], prior);
        assert_eq!(out[1], (r(0), r(2), false));
        assert_eq!(out.len(), 5);
        assert!(out[2..].iter().any(|&(_, d, tag)| d == Loc::Scratch && tag));
    }

    #[test]
    fn remat_base_respects_read_dependencies_and_cycles() {
        assert_eq!(std::mem::size_of::<Loc>(), 8);
        let r = |n| Loc::Reg(PReg(n));
        let sim = |moves: &[(Loc, Loc, ())], addends: &[i64]| {
            let mut work = Vec::new();
            let mut out = Vec::new();
            sequentialize_with_fanout(moves, &mut work, &mut out);
            let mut regs = [0i64; 16];
            for (i, reg) in regs.iter_mut().enumerate() {
                *reg = 100 + i as i64;
            }
            let init = regs;
            let mut scratch = -1i64;
            for &(s, d, _) in &out {
                let val = match s {
                    Loc::Reg(p) => regs[p.0 as usize],
                    Loc::Scratch => scratch,
                    Loc::RematBase(v, Some(p)) => regs[p.0 as usize] + addends[v as usize],
                    Loc::RematBase(v, None) => scratch + addends[v as usize],
                    _ => unreachable!(),
                };
                match d {
                    Loc::Reg(p) => regs[p.0 as usize] = val,
                    Loc::Scratch => scratch = val,
                    _ => unreachable!(),
                }
            }
            for &(s, d, _) in moves {
                let want = match s {
                    Loc::Reg(p) => init[p.0 as usize],
                    Loc::RematBase(v, Some(p)) => init[p.0 as usize] + addends[v as usize],
                    _ => unreachable!(),
                };
                let Loc::Reg(p) = d else { unreachable!() };
                assert_eq!(regs[p.0 as usize], want, "{moves:?} -> {out:?}");
            }
        };
        // Non-cyclic: r1 is overwritten while r4 reads r1 via RematBase.
        sim(&[(r(3), r(1), ()), (Loc::RematBase(0, Some(PReg(1))), r(4), ())], &[16]);
        // Cycle: r1 <- r2 + 16, r2 <- r1 + 32.
        sim(
            &[
                (Loc::RematBase(0, Some(PReg(2))), r(1), ()),
                (Loc::RematBase(1, Some(PReg(1))), r(2), ()),
            ],
            &[16, 32],
        );
        // Mixed cycle: r1 <- r2 + 8, r2 <- r1.
        sim(&[(Loc::RematBase(0, Some(PReg(2))), r(1), ()), (r(1), r(2), ())], &[8]);
    }

    fn sim_regclass(moves: &[(Loc, Loc, RegClass)]) -> Vec<(Loc, Loc, RegClass)> {
        let mut work = Vec::new();
        let mut out = Vec::new();
        sequentialize_with_fanout(moves, &mut work, &mut out);
        let key = |l: Loc| match l {
            Loc::Reg(p) => p.0 as usize,
            Loc::Stack(s) => 100 + s as usize,
            Loc::Scratch => 999,
            Loc::Remat(v) => 500 + v as usize,
            Loc::RematBase(_, _) => unreachable!(),
        };
        // Track (lo, hi) 128-bit state so Float (64-bit) vs Vector (128-bit)
        // width preservation is verified as well as permutation equivalence.
        let mut st: Vec<(u64, u64)> = (0..1000).map(|i| (i as u64, (i as u64) + 10_000)).collect();
        let init = st.clone();
        for &(s, d, cls) in &out {
            let v = st[key(s)];
            st[key(d)] = match cls {
                RegClass::Vector => v,
                RegClass::Int | RegClass::Float => (v.0, 0),
            };
        }
        for &(s, d, cls) in moves {
            let want = init[key(s)];
            match cls {
                RegClass::Vector => assert_eq!(st[key(d)], want, "{moves:?} -> {out:?}"),
                RegClass::Int | RegClass::Float => assert_eq!(st[key(d)].0, want.0, "{moves:?} -> {out:?}"),
            }
        }
        out
    }

    #[test]
    fn cycle_break_avoids_vector_scratch_on_mixed_float_vector_cycles() {
        let r = |n| Loc::Reg(PReg(n));
        // Put the Vector-read destination first (`r(0)` is read by `r(0) -> r(1)`
        // with RegClass::Vector, whereas `r(1)` is read with RegClass::Float).
        let moves2 = [(r(1), r(0), RegClass::Float), (r(0), r(1), RegClass::Vector)];
        let out2 = sim_regclass(&moves2);
        assert!(
            out2.iter().all(|&(s, d, cls)| !(cls == RegClass::Vector && (s == Loc::Scratch || d == Loc::Scratch))),
            "2-cycle must not spill Vector to Scratch: {out2:?}"
        );

        // 3-cycle with two Vector edges and one Float edge last in input order.
        let moves3 = [
            (r(2), r(0), RegClass::Float),
            (r(0), r(1), RegClass::Vector),
            (r(1), r(2), RegClass::Vector),
        ];
        let out3 = sim_regclass(&moves3);
        assert!(
            out3.iter().all(|&(s, d, cls)| !(cls == RegClass::Vector && (s == Loc::Scratch || d == Loc::Scratch))),
            "3-cycle must pick Float-read victim r(2) to avoid Vector scratch: {out3:?}"
        );
    }

    #[test]
    fn cycle_break_prefers_stack_source_of_stack_to_stack_move() {
        let r = |n| Loc::Reg(PReg(n));
        // Cycle: Reg(0) -> Stack(0) -> Stack(1) -> Reg(0).
        // Put Stack(1) -> Reg(0) first so naive work[0].1 would pick Reg(0)
        // and leave the mem-to-mem move Stack(0) -> Stack(1) intact.
        let moves = [
            (Loc::Stack(1), r(0), RegClass::Int),
            (r(0), Loc::Stack(0), RegClass::Int),
            (Loc::Stack(0), Loc::Stack(1), RegClass::Int),
        ];
        let out = sim_regclass(&moves);
        assert!(
            !out.iter().any(|&(s, d, _)| matches!((s, d), (Loc::Stack(_), Loc::Stack(_)))),
            "picking Stack(0) as victim must eliminate all Stack->Stack copies: {out:?}"
        );

        // Priority check: avoiding Vector scratch outranks breaking a Vector
        // Stack->Stack edge when a non-Vector victim exists in the same cycle.
        let mixed = [
            (Loc::Stack(0), Loc::Stack(1), RegClass::Vector),
            (Loc::Stack(1), r(0), RegClass::Float),
            (r(0), Loc::Stack(0), RegClass::Vector),
        ];
        let out_mixed = sim_regclass(&mixed);
        assert!(
            out_mixed.iter().all(|&(s, d, cls)| !(cls == RegClass::Vector && (s == Loc::Scratch || d == Loc::Scratch))),
            "avoiding Vector scratch must outrank breaking a Vector Stack->Stack move: {out_mixed:?}"
        );
    }
}
