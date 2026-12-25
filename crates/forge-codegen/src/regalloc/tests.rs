//! Randomized differential tests of the register allocator: random SSA
//! programs (with loops, calls that clobber registers, fixed-register ABI
//! moves and few registers to force spilling) are executed once on virtual
//! registers and once on the allocated machine state; outputs must match.

use super::*;

thread_local! {
    /// Turns [`RegAllocator::reload_after_call`] off on this thread.
    pub(super) static RAC_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Negative control: `reload_after_call` without its `blocked` guard.
    pub(super) static RAC_IGNORE_BLOCKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[derive(Clone, Debug)]
enum TI {
    Const(VReg, u64),
    AddImm(VReg, VReg, u64),
    Op(VReg, VReg, VReg, u8),
    /// dst (early def) = a op b
    OpEarly(VReg, VReg, VReg),
    Mov(VReg, VReg),
    Out(VReg),
    /// Clobbers caller-saved registers.
    Call,
    /// Reads a vreg in a register, as an indirect call reads its target,
    /// and clobbers caller-saved registers; outputs the value it read.
    CallR(VReg),
    /// preg <- vreg
    ToPreg(PReg, VReg),
    /// Uses preg a, defines preg b = f(a); clobbers caller-saved.
    CallP(PReg, PReg),
    FromPreg(VReg, PReg),
    CondBr(VReg),
    Jump,
    Ret,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn op(a: u64, b: u64, k: u8) -> u64 {
    match k % 4 {
        0 => a.wrapping_add(b),
        1 => a.wrapping_mul(31) ^ b,
        2 => a.wrapping_sub(b).rotate_left(7),
        _ => a ^ b.wrapping_mul(0x9e3779b97f4a7c15),
    }
}

struct Prog {
    f: RaFunc,
    insts: Vec<TI>,
}

fn gen_prog(seed: u64, nregs: usize) -> Prog {
    let mut rng = Rng(seed.wrapping_mul(0x2545F4914F6CDD1D) | 1);
    let mut f = RaFunc::default();
    let mut insts = Vec::new();
    let k = 2 + rng.below(4) as usize; // state values
    let nmain = 2 + rng.below(6) as usize;
    let nglob = rng.below(6) as usize;
    // Layout: main blocks M0..Mn-1, each followed by its two edge blocks;
    // then the exit block. Index of main block i = 3*i, edges 3*i+1, 3*i+2,
    // exit = 3*nmain.
    let exit = 3 * nmain as u32;
    let mut params: Vec<Vec<VReg>> = Vec::new();
    for b in 0..nmain + 1 {
        let n = if b == 0 { 0 } else { k + 1 };
        params.push((0..n).map(|_| f.new_vreg(RegClass::Int)).collect());
    }
    let mut globals = Vec::new();
    let emit = |f: &mut RaFunc, insts: &mut Vec<TI>, t: TI| {
        let s = f.operands.len() as u32;
        let mut flags = 0;
        let mut clob = NO_CLOBBER;
        let caller: PRegSet = (0..nregs - 2).fold(PRegSet::EMPTY, |s, r| s.with(PReg(r as u8)));
        match &t {
            TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
            TI::AddImm(d, a, _) => {
                f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
            }
            TI::Op(d, a, b, k) => {
                f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                f.operands.push(Operand::new(Reg::vreg(*b), OperandKind::Use));
                // Two-address hints, some commuting: only hints, whatever
                // the operation is.
                flags = match k >> 5 {
                    0..=2 => INST_REUSE_HINT | INST_REUSE_COMMUTES,
                    3 => INST_REUSE_HINT,
                    _ => 0,
                };
            }
            TI::OpEarly(d, a, b) => {
                f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::EarlyDef));
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                f.operands.push(Operand::new(Reg::vreg(*b), OperandKind::Use));
            }
            TI::Mov(d, a) => {
                f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                flags = INST_IS_MOVE;
            }
            TI::Out(a) | TI::CondBr(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
            TI::Call => clob = f.add_clobber_set(caller),
            TI::CallR(a) => {
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                clob = f.add_clobber_set(caller);
            }
            TI::ToPreg(p, v) => {
                f.operands.push(Operand::new(Reg::preg(*p), OperandKind::Def));
                f.operands.push(Operand::new(Reg::vreg(*v), OperandKind::Use));
                flags = INST_IS_MOVE;
            }
            TI::CallP(a, b) => {
                f.operands.push(Operand::new(Reg::preg(*b), OperandKind::Def));
                f.operands.push(Operand::new(Reg::preg(*a), OperandKind::Use));
                f.operands.push(Operand::new(Reg::preg(PReg(1)), OperandKind::Use));
                clob = f.add_clobber_set(caller);
            }
            TI::FromPreg(v, p) => {
                f.operands.push(Operand::new(Reg::vreg(*v), OperandKind::Def));
                f.operands.push(Operand::new(Reg::preg(*p), OperandKind::Use));
                flags = INST_IS_MOVE;
            }
            TI::Jump | TI::Ret => {}
        }
        f.add_inst(s, flags, clob);
        insts.push(t);
    };
    for (b, block_params) in params[..nmain].iter().enumerate() {
        f.begin_block();
        for &p in block_params {
            f.add_param(p);
        }
        let mut avail: Vec<VReg> = globals.clone();
        avail.extend_from_slice(block_params);
        if b == 0 {
            for _ in 0..nglob {
                let v = f.new_vreg(RegClass::Int);
                emit(&mut f, &mut insts, TI::Const(v, rng.next()));
                globals.push(v);
                avail.push(v);
            }
        }
        let fuel = if b == 0 {
            let v = f.new_vreg(RegClass::Int);
            emit(&mut f, &mut insts, TI::Const(v, 3 + rng.below(25)));
            v
        } else {
            block_params[0]
        };
        if avail.is_empty() {
            let v = f.new_vreg(RegClass::Int);
            emit(&mut f, &mut insts, TI::Const(v, rng.next()));
            avail.push(v);
        }
        let nops = rng.below(14);
        for _ in 0..nops {
            let pick = |rng: &mut Rng, avail: &Vec<VReg>| avail[rng.below(avail.len() as u64) as usize];
            match rng.below(12) {
                0 => {
                    let v = f.new_vreg(RegClass::Int);
                    emit(&mut f, &mut insts, TI::Const(v, rng.next()));
                    avail.push(v);
                }
                1 => emit(&mut f, &mut insts, TI::Call),
                2 => {
                    let a = pick(&mut rng, &avail);
                    emit(&mut f, &mut insts, TI::Out(a));
                }
                3 => {
                    let a = pick(&mut rng, &avail);
                    let d = f.new_vreg(RegClass::Int);
                    emit(&mut f, &mut insts, TI::Mov(d, a));
                    avail.push(d);
                }
                4 => {
                    // ABI-style call: args in p0/p1, result in p0.
                    let a = pick(&mut rng, &avail);
                    let b2 = pick(&mut rng, &avail);
                    emit(&mut f, &mut insts, TI::ToPreg(PReg(0), a));
                    emit(&mut f, &mut insts, TI::ToPreg(PReg(1), b2));
                    emit(&mut f, &mut insts, TI::CallP(PReg(0), PReg(0)));
                    let d = f.new_vreg(RegClass::Int);
                    emit(&mut f, &mut insts, TI::FromPreg(d, PReg(0)));
                    avail.push(d);
                }
                5 => {
                    let a = pick(&mut rng, &avail);
                    let b2 = pick(&mut rng, &avail);
                    let d = f.new_vreg(RegClass::Int);
                    emit(&mut f, &mut insts, TI::OpEarly(d, a, b2));
                    avail.push(d);
                }
                6 => {
                    let a = pick(&mut rng, &avail);
                    let d = f.new_vreg(RegClass::Int);
                    emit(&mut f, &mut insts, TI::AddImm(d, a, (rng.next() & 0xff) + 1));
                    avail.push(d);
                }
                7 => {
                    // A call that reads a value (an indirect call's target),
                    // often the same one twice in a row.
                    let a = pick(&mut rng, &avail);
                    emit(&mut f, &mut insts, TI::CallR(a));
                    if rng.below(2) == 0 {
                        emit(&mut f, &mut insts, TI::CallR(a));
                    }
                }
                _ => {
                    let a = pick(&mut rng, &avail);
                    let b2 = pick(&mut rng, &avail);
                    let d = f.new_vreg(RegClass::Int);
                    emit(&mut f, &mut insts, TI::Op(d, a, b2, rng.next() as u8));
                    avail.push(d);
                }
            }
        }
        // t = fuel - 1 (op 2 with b = const 1 is rotate; use a dedicated encoding)
        let one = f.new_vreg(RegClass::Int);
        emit(&mut f, &mut insts, TI::Const(one, u64::MAX));
        let t = f.new_vreg(RegClass::Int);
        emit(&mut f, &mut insts, TI::Op(t, fuel, one, 0)); // fuel + (-1)
        emit(&mut f, &mut insts, TI::CondBr(t));
        let target = rng.below(nmain as u64 - 1) as usize + 1;
        f.add_succ((3 * b + 1) as u32);
        f.add_succ((3 * b + 2) as u32);
        // Edge blocks: pass [t, k state values].
        for (ei, dest) in [(1, 3 * target as u32), (2, exit)] {
            let _ = ei;
            f.begin_block();
            let mut args = vec![t];
            for _ in 0..k {
                args.push(avail[rng.below(avail.len() as u64) as usize]);
            }
            emit(&mut f, &mut insts, TI::Jump);
            f.add_succ(dest);
            for a in args {
                f.add_arg(a);
            }
        }
    }
    // Exit block.
    f.begin_block();
    for &p in &params[nmain] {
        f.add_param(p);
    }
    for &p in &params[nmain].clone() {
        emit(&mut f, &mut insts, TI::Out(p));
    }
    emit(&mut f, &mut insts, TI::Ret);
    // Constants may be rematerialized instead of spilled.
    if seed % 3 != 0 {
        // Some of them never cross a call in a register.
        f.cheap_remat = seed % 4 == 1;
        f.remat.resize(f.vreg_class.len(), false);
        for t in &insts {
            if let TI::Const(d, _) = t {
                f.remat[d.index()] = true;
            }
        }
    }
    // AddImm instructions may be 1-input rematerialized when their base stays live.
    if seed % 2 == 0 {
        f.remat_base.resize(f.vreg_class.len(), VReg(NONE));
        for t in &insts {
            if let TI::AddImm(d, a, _) = t {
                f.remat_base[d.index()] = *a;
            }
        }
    }
    Prog { f, insts }
}

/// Permutes the linear block order (entry stays first): the allocator must
/// not assume blocks are laid out in dominance order.
fn shuffle(p: &Prog, seed: u64) -> Prog {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let nb = p.f.blocks.len();
    let mut perm: Vec<usize> = (0..nb).collect();
    for i in (2..nb).rev() {
        let j = 1 + (rng.next() as usize) % i;
        perm.swap(i, j);
    }
    let mut inv = vec![0u32; nb];
    for (newi, &oldi) in perm.iter().enumerate() {
        inv[oldi] = newi as u32;
    }
    let mut f = RaFunc::default();
    f.vreg_class = p.f.vreg_class.clone();
    f.clobbers = p.f.clobbers.clone();
    f.remat = p.f.remat.clone();
    f.cheap_remat = p.f.cheap_remat;
    f.remat_base = p.f.remat_base.clone();
    let mut insts = Vec::new();
    for &ob in &perm {
        let bl = p.f.blocks[ob];
        f.begin_block();
        for &v in p.f.block_params(ob) {
            f.add_param(v);
        }
        for i in bl.inst_start..bl.inst_end {
            let ri = p.f.insts[i as usize];
            let s0 = f.operands.len() as u32;
            f.operands.extend_from_slice(p.f.inst_operands(i as usize));
            f.add_inst(s0, ri.flags, ri.clobber);
            insts.push(p.insts[i as usize].clone());
        }
        for &sb in p.f.block_succs(ob) {
            f.add_succ(inv[sb as usize]);
        }
        for &a in p.f.block_args(ob) {
            f.add_arg(a);
        }
    }
    Prog { f, insts }
}

fn run_ref(p: &Prog) -> Vec<u64> {
    let f = &p.f;
    let mut vals = vec![0u64; f.vreg_class.len()];
    let mut out = Vec::new();
    let mut b = 0usize;
    let mut preg = [0u64; 4];
    let mut steps = 0;
    loop {
        steps += 1;
        assert!(steps < 100_000);
        let bl = f.blocks[b];
        let mut next = None;
        for i in bl.inst_start..bl.inst_end {
            match p.insts[i as usize] {
                TI::Const(d, c) => vals[d.index()] = c,
                TI::AddImm(d, a, k) => vals[d.index()] = vals[a.index()].wrapping_add(k),
                TI::Op(d, a, x, k) => vals[d.index()] = op(vals[a.index()], vals[x.index()], k),
                TI::OpEarly(d, a, x) => vals[d.index()] = op(vals[a.index()], vals[x.index()], 3),
                TI::Mov(d, a) => vals[d.index()] = vals[a.index()],
                TI::Out(a) => out.push(vals[a.index()]),
                TI::Call => {}
                TI::CallR(a) => out.push(vals[a.index()]),
                TI::ToPreg(r, v) => preg[r.index()] = vals[v.index()],
                TI::CallP(a, r) => preg[r.index()] = preg[a.index()].wrapping_mul(3) ^ preg[1],
                TI::FromPreg(v, r) => vals[v.index()] = preg[r.index()],
                TI::CondBr(a) => {
                    let s = f.block_succs(b);
                    next = Some(if vals[a.index()] != 0 { s[0] } else { s[1] } as usize);
                }
                TI::Jump => next = Some(f.block_succs(b)[0] as usize),
                TI::Ret => return out,
            }
        }
        let nb = next.unwrap();
        let args: Vec<u64> = f.block_args(b).iter().map(|a| vals[a.index()]).collect();
        for (p, v) in f.block_params(nb).iter().zip(args) {
            vals[p.index()] = v;
        }
        b = nb;
    }
}

fn run_alloc(p: &Prog, o: &RaOutput, env: &RegEnv, seed: u64) -> Vec<u64> {
    let f = &p.f;
    let mut rng = Rng(seed | 1);
    let mut regs = [0xdead_beef_u64; 128];
    let mut stack = vec![0xbad_u64; o.num_spill_slots as usize];
    let mut scratch = 0u64;
    let mut out = Vec::new();
    let mut b = 0usize;
    let mut ei = 0usize;
    let caller: Vec<PReg> = env.allocatable[0].iter().copied().filter(|r| !env.callee_saved.contains(*r)).collect();
    let mut steps = 0;
    let consts: std::collections::HashMap<u32, u64> =
        p.insts.iter().filter_map(|t| if let TI::Const(d, c) = t { Some((d.0, *c)) } else { None }).collect();
    let add_imms: std::collections::HashMap<u32, u64> =
        p.insts.iter().filter_map(|t| if let TI::AddImm(d, _, k) = t { Some((d.0, *k)) } else { None }).collect();
    let load = |l: Loc, regs: &[u64; 128], stack: &Vec<u64>, scratch: u64| match l {
        Loc::Reg(r) => regs[r.index()],
        Loc::Stack(s) => stack[s as usize],
        Loc::Scratch => scratch,
        Loc::Remat(v) => consts[&v],
        Loc::RematBase(v, base) => {
            let bv = match base {
                Some(r) => regs[r.index()],
                None => scratch,
            };
            bv.wrapping_add(add_imms[&v])
        }
    };
    loop {
        steps += 1;
        assert!(steps < 100_000);
        let bl = f.blocks[b];
        let mut next = None;
        for i in bl.inst_start..bl.inst_end {
            // Edits at gap i.
            ei = o.edits.partition_point(|e| e.gap < i);
            while ei < o.edits.len() && o.edits[ei].gap == i {
                let e = o.edits[ei];
                let v = load(e.from, &regs, &stack, scratch);
                match e.to {
                    Loc::Reg(r) => regs[r.index()] = v,
                    Loc::Stack(s) => stack[s as usize] = v,
                    Loc::Scratch => scratch = v,
                    Loc::Remat(_) | Loc::RematBase(_, _) => panic!("move into a remat location"),
                }
                ei += 1;
            }
            let ri = f.insts[i as usize];
            let al = |k: usize| o.allocs[ri.op_start as usize + k].index();
            if o.dead_remat_defs.iter().any(|&(_, d)| d == i) {
                continue;
            }
            match p.insts[i as usize] {
                TI::Const(_, c) => regs[al(0)] = c,
                TI::AddImm(_, _, k) => regs[al(0)] = regs[al(1)].wrapping_add(k),
                TI::Op(_, _, _, k) => regs[al(0)] = op(regs[al(1)], regs[al(2)], k),
                TI::OpEarly(..) => {
                    let (a, x) = (regs[al(1)], regs[al(2)]);
                    regs[al(0)] = 0x5555; // early clobber
                    assert!(al(0) != al(1) && al(0) != al(2), "early def shares a register with a use");
                    regs[al(0)] = op(a, x, 3)
                }
                TI::Mov(..) | TI::ToPreg(..) | TI::FromPreg(..) => regs[al(0)] = regs[al(1)],
                TI::Out(_) => out.push(regs[al(0)]),
                TI::Call => {
                    for r in &caller {
                        regs[r.index()] = rng.next();
                    }
                }
                TI::CallR(_) => {
                    out.push(regs[al(0)]);
                    for r in &caller {
                        regs[r.index()] = rng.next();
                    }
                }
                TI::CallP(..) => {
                    let v = regs[al(1)].wrapping_mul(3) ^ regs[al(2)];
                    for r in &caller {
                        regs[r.index()] = rng.next();
                    }
                    regs[al(0)] = v;
                }
                TI::CondBr(_) => {
                    let s = f.block_succs(b);
                    next = Some(if regs[al(0)] != 0 { s[0] } else { s[1] } as usize);
                }
                TI::Jump => next = Some(f.block_succs(b)[0] as usize),
                TI::Ret => return out,
            }
        }
        b = next.unwrap();
        let _ = ei;
    }
}

fn env(nregs: usize) -> RegEnv {
    let mut callee = PRegSet::EMPTY;
    callee.insert(PReg(nregs as u8 - 2));
    callee.insert(PReg(nregs as u8 - 1));
    RegEnv {
        allocatable: [(0..nregs as u8).map(PReg).collect(), vec![PReg(100), PReg(101)]],
        callee_saved: callee,
        partially_saved: PRegSet::EMPTY,
        vector_units: 2,
    }
}

/// Number of random programs: `FORGE_RA_SEEDS`, or `default`.
fn seeds(default: u64) -> u64 {
    std::env::var("FORGE_RA_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

#[test]
fn random_programs() {
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    for seed in 1..seeds(5000) {
        let nregs = 4 + (seed % 5) as usize;
        let p = gen_prog(seed, nregs);
        let p = if seed % 2 == 0 { shuffle(&p, seed) } else { p };
        let e = env(nregs);
        ra.set_loop_spill_costs(seed % 4 < 2);
        if let Err(err) = ra.run(&p.f, &e, &mut o) {
            let listing: Vec<String> = p.insts.iter().enumerate().map(|(i, t)| format!("{i}: {t:?}")).collect();
            panic!("seed {seed}: {err}\n{}\nblocks {:?}\n{}", listing.join("\n"), p.f.blocks, ra.dump());
        }
        let want = run_ref(&p);
        let got = run_alloc(&p, &o, &e, seed);
        assert_eq!(want, got, "seed {seed} nregs {nregs}\nprog {:?}\nallocs {:?}\nedits {:?}", p.insts, o.allocs, o.edits);
    }
}

#[test]
fn random_programs_with_cost_eviction() {
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    ra.set_evict_policy(EvictPolicy::Cost);
    for seed in 1..seeds(5000) {
        let nregs = 4 + (seed % 5) as usize;
        let p = gen_prog(seed, nregs);
        let mut p = if seed % 2 == 0 { shuffle(&p, seed) } else { p };
        if seed % 3 == 0 {
            let mut rng = Rng(seed ^ 0x517c_c1b7_2722_0a95);
            p.f.block_cold = (0..p.f.blocks.len()).map(|b| b != 0 && rng.below(4) == 0).collect();
        }
        let e = env(nregs);
        ra.set_loop_spill_costs(seed % 4 < 2);
        ra.set_reforward(seed % 5 < 2);
        if let Err(err) = ra.run(&p.f, &e, &mut o) {
            let listing: Vec<String> = p.insts.iter().enumerate().map(|(i, t)| format!("{i}: {t:?}")).collect();
            panic!("seed {seed}: {err}\n{}\nblocks {:?}\n{}", listing.join("\n"), p.f.blocks, ra.dump());
        }
        let want = run_ref(&p);
        let got = run_alloc(&p, &o, &e, seed);
        assert_eq!(want, got, "seed {seed} nregs {nregs}\nprog {:?}\nallocs {:?}\nedits {:?}", p.insts, o.allocs, o.edits);
    }
}

#[test]
fn random_programs_with_cold_blocks() {
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    for seed in 1..seeds(2000) {
        let nregs = 4 + (seed % 5) as usize;
        let p = gen_prog(seed, nregs);
        let mut p = if seed % 2 == 0 { shuffle(&p, seed) } else { p };
        let mut rng = Rng(seed ^ 0x517c_c1b7_2722_0a95);
        p.f.block_cold = (0..p.f.blocks.len()).map(|b| b != 0 && rng.below(4) == 0).collect();
        let e = env(nregs);
        ra.set_loop_spill_costs(seed % 4 < 2);
        if let Err(err) = ra.run(&p.f, &e, &mut o) {
            let listing: Vec<String> = p.insts.iter().enumerate().map(|(i, t)| format!("{i}: {t:?}")).collect();
            panic!("seed {seed}: {err}\n{}\nblocks {:?}\ncold {:?}\n{}", listing.join("\n"), p.f.blocks, p.f.block_cold, ra.dump());
        }
        let want = run_ref(&p);
        let got = run_alloc(&p, &o, &e, seed);
        assert_eq!(want, got, "seed {seed} nregs {nregs}\ncold {:?}\nprog {:?}\nallocs {:?}\nedits {:?}", p.f.block_cold, p.insts, o.allocs, o.edits);
    }
}

/// Reloads from the stack in `o`.
fn reloads(o: &RaOutput) -> usize {
    o.edits.iter().filter(|e| matches!((e.from, e.to), (Loc::Stack(_), Loc::Reg(_)))).count()
}

#[test]
fn reforward_after_slot_coloring_only_removes_reloads() {
    let (mut ra, mut o, mut o2) = (RegAllocator::new(), RaOutput::default(), RaOutput::default());
    let (mut before, mut after) = (0, 0);
    for seed in 1..seeds(3000) {
        let nregs = 4 + (seed % 5) as usize;
        let p = gen_prog(seed, nregs);
        let p = if seed % 2 == 0 { shuffle(&p, seed) } else { p };
        let e = env(nregs);
        ra.set_loop_spill_costs(seed % 4 < 2);
        ra.set_reforward(false);
        ra.run(&p.f, &e, &mut o).unwrap_or_else(|err| panic!("seed {seed}: {err}"));
        ra.set_reforward(true);
        ra.run(&p.f, &e, &mut o2).unwrap_or_else(|err| panic!("seed {seed}: {err}"));
        assert_eq!(run_ref(&p), run_alloc(&p, &o2, &e, seed), "seed {seed} nregs {nregs}\nprog {:?}\nedits {:?}", p.insts, o2.edits);
        assert!(reloads(&o2) <= reloads(&o), "seed {seed}: {:?}\n{:?}", o.edits, o2.edits);
        before += reloads(&o);
        after += reloads(&o2);
    }
    assert!(after < before, "{before} -> {after}");
}

#[test]
fn simple_straight_line() {
    // v0 = 1; v1 = 2; v2 = v0 + v1; out v2
    let mut f = RaFunc::default();
    let v: Vec<VReg> = (0..3).map(|_| f.new_vreg(RegClass::Int)).collect();
    f.begin_block();
    let insts = vec![TI::Const(v[0], 1), TI::Const(v[1], 2), TI::Op(v[2], v[0], v[1], 0), TI::Out(v[2]), TI::Ret];
    for t in &insts {
        let s = f.operands.len() as u32;
        match t {
            TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
            TI::Op(d, a, b, _) => {
                f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                f.operands.push(Operand::new(Reg::vreg(*b), OperandKind::Use));
            }
            TI::Out(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
            _ => {}
        }
        f.add_inst(s, 0, NO_CLOBBER);
    }
    let p = Prog { f, insts };
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    let e = env(4);
    ra.run(&p.f, &e, &mut o).unwrap();
    assert!(o.edits.is_empty(), "{:?}", o.edits);
    assert_eq!(run_alloc(&p, &o, &e, 1), vec![3]);
}

#[test]
fn spilled_param_and_argument_share_a_slot() {
    // A value carried around a loop through two block params (the header's
    // and a merge's), never used in the loop, with a call in the loop: it
    // waits in memory. Its two params get one slot, so no edge copies it
    // from slot to slot.
    //
    // B0: a = 3; m1 = -1; x = 7; n = 4; jump B1(x, n)
    // B1(p, i): call; t = a + i; brif t, B2, B3
    // B2: jump B4(p, i)        B3: jump B4(p, i)
    // B4(q, j): j2 = j - 1; w = a + j2; z = w - 1; out z; brif j2, B5, B6
    //           (a, m1, j2 and w need the four registers: q waits in memory)
    // B5: jump B1(q, j2)       B6: out q; out a; ret
    let mut f = RaFunc::default();
    let v: Vec<VReg> = (0..12).map(|_| f.new_vreg(RegClass::Int)).collect();
    let (a, m1, x, n, p, i, t, q, j, j2) = (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]);
    let (w, z) = (v[10], v[11]);
    let mut insts: Vec<TI> = Vec::new();
    let caller: PRegSet = PRegSet::EMPTY.with(PReg(0)).with(PReg(1));
    let mut emit = |f: &mut RaFunc, t: TI| {
        let s = f.operands.len() as u32;
        let mut clob = NO_CLOBBER;
        match &t {
            TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
            TI::Op(d, a, b, _) => {
                f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                f.operands.push(Operand::new(Reg::vreg(*b), OperandKind::Use));
            }
            TI::Out(a) | TI::CondBr(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
            TI::Call => clob = f.add_clobber_set(caller),
            _ => {}
        }
        f.add_inst(s, 0, clob);
        insts.push(t);
    };
    // B0
    f.begin_block();
    for t in [TI::Const(a, 3), TI::Const(m1, u64::MAX), TI::Const(x, 7), TI::Const(n, 4), TI::Jump] {
        emit(&mut f, t);
    }
    f.add_succ(1);
    f.add_arg(x);
    f.add_arg(n);
    // B1
    f.begin_block();
    f.add_param(p);
    f.add_param(i);
    for t in [TI::Call, TI::Op(t, a, i, 0), TI::CondBr(t)] {
        emit(&mut f, t);
    }
    f.add_succ(2);
    f.add_succ(3);
    // B2, B3
    for _ in 0..2 {
        f.begin_block();
        emit(&mut f, TI::Jump);
        f.add_succ(4);
        f.add_arg(p);
        f.add_arg(i);
    }
    // B4
    f.begin_block();
    f.add_param(q);
    f.add_param(j);
    for t in [TI::Op(j2, j, m1, 0), TI::Op(w, a, j2, 0), TI::Op(z, w, m1, 0), TI::Out(z), TI::CondBr(j2)] {
        emit(&mut f, t);
    }
    f.add_succ(5);
    f.add_succ(6);
    // B5
    f.begin_block();
    emit(&mut f, TI::Jump);
    f.add_succ(1);
    f.add_arg(q);
    f.add_arg(j2);
    // B6
    f.begin_block();
    for t in [TI::Out(q), TI::Out(a), TI::Ret] {
        emit(&mut f, t);
    }
    let prog = Prog { f, insts };
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    let e = env(4);
    ra.run(&prog.f, &e, &mut o).unwrap();
    let want = run_ref(&prog);
    assert_eq!(want.len(), 6, "{want:?}");
    assert_eq!(run_alloc(&prog, &o, &e, 1), want);
    // p and q are both spilled, in one slot: no edge moves them.
    let slot_to_slot = o.edits.iter().filter(|m| matches!((m.from, m.to), (Loc::Stack(_), Loc::Stack(_)))).count();
    assert_eq!(slot_to_slot, 0, "{:?}\n{}", o.edits, ra.dump());
}

fn copy_test_inst(f: &mut RaFunc, ops: &[(Reg, OperandKind)], flags: u8, clobber: u16) {
    let start = f.operands.len() as u32;
    f.operands.extend(ops.iter().map(|&(reg, kind)| Operand::new(reg, kind)));
    f.add_inst(start, flags, clobber);
}

#[test]
fn split_value_matches_most_switch_edges() {
    use OperandKind::{Def, Use};
    let mut f = RaFunc::default();
    let value = f.new_vreg(RegClass::Int);
    let p1 = f.add_clobber_set(PRegSet::EMPTY.with(PReg(1)));
    let p02 = f.add_clobber_set(PRegSet::EMPTY.with(PReg(0)).with(PReg(2)));
    let p01 = f.add_clobber_set(PRegSet::EMPTY.with(PReg(0)).with(PReg(1)));
    let env = RegEnv {
        allocatable: [vec![PReg(0), PReg(1), PReg(2)], vec![]],
        callee_saved: PRegSet::EMPTY,
        partially_saved: PRegSet::EMPTY,
        vector_units: 2,
    };

    // All three arms read the same value after calls. Layout puts the
    // arm that needs p1 immediately after the switch, but the other two
    // arms need p2. The first piece can use p2 across the switch.
    f.begin_block();
    copy_test_inst(&mut f, &[(value.into(), Def)], 0, NO_CLOBBER);
    copy_test_inst(&mut f, &[], 0, p1);
    copy_test_inst(&mut f, &[], 0, NO_CLOBBER);
    for block in 1..=3 {
        f.add_succ(block);
    }
    for clobber in [p02, p01, p01] {
        f.begin_block();
        copy_test_inst(&mut f, &[], 0, clobber);
        copy_test_inst(&mut f, &[(value.into(), Use)], 0, NO_CLOBBER);
        copy_test_inst(&mut f, &[], 0, NO_CLOBBER);
    }

    let mut out = RaOutput::default();
    RegAllocator::new().run(&f, &env, &mut out).unwrap();
    assert_eq!(out.allocs, [PReg(2), PReg(1), PReg(2), PReg(2)]);
    assert_eq!(
        out.edits,
        [Edit { gap: f.blocks[1].inst_start, from: Loc::Reg(PReg(2)), to: Loc::Reg(PReg(1)), class: RegClass::Int }],
    );
    assert_eq!(out.num_spill_slots, 0);
}

#[test]
fn merge_coalesces_three_of_four_predecessors() {
    use OperandKind::{Def, Use};
    let mut f = RaFunc::default();
    let param = f.new_vreg(RegClass::Int);
    let p0 = f.add_clobber_set(PRegSet::EMPTY.with(PReg(1)));
    let p1 = f.add_clobber_set(PRegSet::EMPTY.with(PReg(0)));
    let env = RegEnv {
        allocatable: [vec![PReg(0), PReg(1)], vec![]],
        callee_saved: PRegSet::EMPTY,
        partially_saved: PRegSet::EMPTY,
        vector_units: 2,
    };

    f.begin_block();
    copy_test_inst(&mut f, &[], 0, NO_CLOBBER);
    for block in 1..=4 {
        f.add_succ(block);
    }
    // Each argument must survive a call in the only register it preserves.
    for clobber in [p0, p1, p1, p1] {
        f.begin_block();
        let arg = f.new_vreg(RegClass::Int);
        copy_test_inst(&mut f, &[(arg.into(), Def)], 0, NO_CLOBBER);
        copy_test_inst(&mut f, &[], 0, clobber);
        copy_test_inst(&mut f, &[], 0, NO_CLOBBER);
        f.add_succ(5);
        f.add_arg(arg);
    }
    f.begin_block();
    f.add_param(param);
    copy_test_inst(&mut f, &[(param.into(), Use)], 0, NO_CLOBBER);

    let mut out = RaOutput::default();
    RegAllocator::new().run(&f, &env, &mut out).unwrap();
    assert_eq!(out.allocs, [PReg(0), PReg(1), PReg(1), PReg(1), PReg(1)]);
    assert_eq!(
        out.edits,
        [Edit { gap: f.blocks[1].inst_end - 1, from: Loc::Reg(PReg(0)), to: Loc::Reg(PReg(1)), class: RegClass::Int }],
    );
    assert_eq!(out.num_spill_slots, 0);
}

#[test]
fn reuse_hint_cannot_introduce_a_callee_saved_register() {
    use OperandKind::{Def, Use};
    let mut f = RaFunc::default();
    let value = f.new_vreg(RegClass::Int);
    let env = env(4);

    f.begin_block();
    copy_test_inst(&mut f, &[(value.into(), Def), (PReg(3).into(), Use)], INST_REUSE_HINT, NO_CLOBBER);
    copy_test_inst(&mut f, &[(value.into(), Use)], 0, NO_CLOBBER);

    let mut out = RaOutput::default();
    RegAllocator::new().run(&f, &env, &mut out).unwrap();
    assert!(out.used.intersect(env.callee_saved).is_empty());
    assert_eq!(out.allocs, [PReg(0), PReg(3), PReg(0)]);
}

#[test]
fn vector_recolor_respects_partial_call_clobbers() {
    use OperandKind::{Def, Use};
    let mut f = RaFunc::default();
    let scalar = f.new_vreg(RegClass::Float);
    let vector = f.new_vreg(RegClass::Vector);
    let (caller, partial, full) = (PReg(64), PReg(65), PReg(66));
    let env = RegEnv {
        allocatable: [vec![], vec![caller, partial, full]],
        callee_saved: PRegSet::EMPTY.with(partial).with(full),
        partially_saved: PRegSet::EMPTY.with(partial),
        vector_units: 2,
    };
    let call = f.add_clobber_set(PRegSet::EMPTY.with(caller));

    f.begin_block();
    // Make the partially preserved register available to recoloring
    // by using it for a scalar.
    copy_test_inst(&mut f, &[(scalar.into(), Def), (partial.into(), Use)], INST_IS_MOVE, NO_CLOBBER);
    copy_test_inst(&mut f, &[(scalar.into(), Use)], 0, NO_CLOBBER);
    copy_test_inst(&mut f, &[], 0, NO_CLOBBER);
    f.add_succ(1);
    f.begin_block();
    copy_test_inst(&mut f, &[(partial.into(), Def)], 0, NO_CLOBBER);
    copy_test_inst(&mut f, &[(vector.into(), Def), (partial.into(), Use)], INST_REUSE_HINT, NO_CLOBBER);
    copy_test_inst(&mut f, &[], 0, call);
    copy_test_inst(&mut f, &[(vector.into(), Use)], 0, NO_CLOBBER);

    let mut out = RaOutput::default();
    RegAllocator::new().run(&f, &env, &mut out).unwrap();
    assert_eq!(out.allocs, [partial, partial, partial, partial, full, partial, full]);
    assert_eq!(out.num_spill_slots, 0);
}

#[test]
fn recoloring_does_not_add_vector_cycle_spills() {
    use OperandKind::{Def, Use};
    let mut f = RaFunc::default();
    let [a, b, x, y] = std::array::from_fn(|_| f.new_vreg(RegClass::Vector));
    let (r0, r1, r2) = (PReg(64), PReg(65), PReg(66));
    let env = RegEnv {
        allocatable: [vec![], vec![r0, r1, r2]],
        callee_saved: PRegSet::EMPTY,
        partially_saved: PRegSet::EMPTY,
        vector_units: 2,
    };
    f.begin_block();
    copy_test_inst(&mut f, &[(a.into(), Def)], 0, NO_CLOBBER);
    copy_test_inst(&mut f, &[(b.into(), Def)], 0, NO_CLOBBER);
    copy_test_inst(&mut f, &[], 0, NO_CLOBBER);
    f.add_succ(1);
    f.add_arg(a);
    f.add_arg(b);
    let jump = f.blocks[0].inst_end - 1;
    f.begin_block();
    f.add_param(x);
    f.add_param(y);
    copy_test_inst(&mut f, &[(x.into(), Use), (y.into(), Use)], 0, NO_CLOBBER);

    let mut ra = RegAllocator::new();
    ra.prepare(&f, &env).unwrap();
    ra.find_loops(&f, &env);
    ra.build_intervals(&f, &env).unwrap();
    ra.group_pieces(f.vreg_class.len());
    // With b in r2 the edge is r0 -> r1, r2 -> r0. A tentative
    // recolor of b to r1 would turn it into a 128-bit swap.
    for (it, reg) in ra.intervals.iter_mut().zip([r0, r1, r1, r0]) {
        it.reg = reg.0;
    }
    ra.before_float_recolor.push((b.0, r2.0));
    ra.collect_transfers(&f);
    let mut edits = Vec::new();
    ra.resolve_edits(&f, &mut edits).unwrap();
    assert_eq!(ra.intervals[b.index()].reg, r2.0);
    assert_eq!(ra.num_slots, 0);
    assert_eq!(
        edits,
        [
            Edit { gap: jump, from: Loc::Reg(r0), to: Loc::Reg(r1), class: RegClass::Vector },
            Edit { gap: jump, from: Loc::Reg(r2), to: Loc::Reg(r0), class: RegClass::Vector },
        ],
    );
}

#[test]
fn value_that_changes_register_at_a_call_is_put_in_one() {
    // y and z take the two callee-saved registers across the first call.
    // x starts in a caller-saved one; at the call in B1 it needs a
    // callee-saved one and z, used last, is evicted back to its
    // definition. x then has two pieces in two registers, with a move
    // before the call and one on the edge B0 -> B2 that jumps over it:
    // its first piece goes to the register of the second, free since z
    // left it, and nothing moves.
    //
    // B0: y = 1; z = 2; call; x = 5; c = 1; brif c, B1, B2
    // B1: call; jump B3        B2: jump B3
    // B3: out x; out y; out z; ret
    let mut f = RaFunc::default();
    let v: Vec<VReg> = (0..4).map(|_| f.new_vreg(RegClass::Int)).collect();
    let (y, z, x, c) = (v[0], v[1], v[2], v[3]);
    let mut insts: Vec<TI> = Vec::new();
    let caller: PRegSet = PRegSet::EMPTY.with(PReg(0)).with(PReg(1));
    let mut emit = |f: &mut RaFunc, t: TI| {
        let s = f.operands.len() as u32;
        let mut clob = NO_CLOBBER;
        match &t {
            TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
            TI::Out(a) | TI::CondBr(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
            TI::Call => clob = f.add_clobber_set(caller),
            _ => {}
        }
        f.add_inst(s, 0, clob);
        insts.push(t);
    };
    // B0
    f.begin_block();
    for t in [TI::Const(y, 1), TI::Const(z, 2), TI::Call, TI::Const(x, 5), TI::Const(c, 1), TI::CondBr(c)] {
        emit(&mut f, t);
    }
    f.add_succ(1);
    f.add_succ(2);
    // B1
    f.begin_block();
    for t in [TI::Call, TI::Jump] {
        emit(&mut f, t);
    }
    f.add_succ(3);
    // B2
    f.begin_block();
    emit(&mut f, TI::Jump);
    f.add_succ(3);
    // B3
    f.begin_block();
    for t in [TI::Out(x), TI::Out(y), TI::Out(z), TI::Ret] {
        emit(&mut f, t);
    }
    let prog = Prog { f, insts };
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    let e = env(4);
    ra.run(&prog.f, &e, &mut o).unwrap();
    let want = run_ref(&prog);
    assert_eq!(want, vec![5, 1, 2]);
    assert_eq!(run_alloc(&prog, &o, &e, 1), want);
    let reg_to_reg = o.edits.iter().filter(|m| matches!((m.from, m.to), (Loc::Reg(_), Loc::Reg(_)))).count();
    assert_eq!(reg_to_reg, 0, "{:?}\n{}", o.edits, ra.dump());
}

#[test]
fn value_evicted_before_a_loop_is_reloaded_on_its_entry() {
    // `a` loses its register before the loop (b, c, d and e need the four)
    // and is next used in the loop, which has a register to spare: it is
    // reloaded on the edge entering the loop, not on every turn.
    //
    // B0: a = 5; b = 6; c = 7; d = 8; e = b + c; out e; out b; out c; out d;
    //     n = 3; m1 = -1; jump B1(n)
    // B1(i): i2 = i + m1; t = a + i2; out t; brif i2, B2, B3
    // B2: jump B1(i2)          B3: ret
    let mut f = RaFunc::default();
    let v: Vec<VReg> = (0..10).map(|_| f.new_vreg(RegClass::Int)).collect();
    let (a, b, c, d, e, n, m1, i, t, i2) = (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]);
    let mut insts: Vec<TI> = Vec::new();
    let mut emit = |f: &mut RaFunc, t: TI| {
        let s = f.operands.len() as u32;
        match &t {
            TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
            TI::Op(d, a, b, _) => {
                f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                f.operands.push(Operand::new(Reg::vreg(*b), OperandKind::Use));
            }
            TI::Out(a) | TI::CondBr(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
            _ => {}
        }
        f.add_inst(s, 0, NO_CLOBBER);
        insts.push(t);
    };
    // B0
    f.begin_block();
    for t in [
        TI::Const(a, 5),
        TI::Const(b, 6),
        TI::Const(c, 7),
        TI::Const(d, 8),
        TI::Op(e, b, c, 0),
        TI::Out(e),
        TI::Out(b),
        TI::Out(c),
        TI::Out(d),
        TI::Const(n, 3),
        TI::Const(m1, u64::MAX),
        TI::Jump,
    ] {
        emit(&mut f, t);
    }
    f.add_succ(1);
    f.add_arg(n);
    // B1
    f.begin_block();
    f.add_param(i);
    for t in [TI::Op(i2, i, m1, 0), TI::Op(t, a, i2, 0), TI::Out(t), TI::CondBr(i2)] {
        emit(&mut f, t);
    }
    f.add_succ(2);
    f.add_succ(3);
    // B2
    f.begin_block();
    emit(&mut f, TI::Jump);
    f.add_succ(1);
    f.add_arg(i2);
    // B3
    f.begin_block();
    emit(&mut f, TI::Ret);
    let loop_start = f.blocks[1].inst_start;
    let prog = Prog { f, insts };
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    let env = env(4);
    ra.run(&prog.f, &env, &mut o).unwrap();
    let want = run_ref(&prog);
    assert_eq!(want.len(), 7, "{want:?}");
    assert_eq!(run_alloc(&prog, &o, &env, 1), want);
    let reloads: Vec<u32> = o.edits.iter().filter(|m| matches!(m.from, Loc::Stack(_))).map(|m| m.gap).collect();
    assert_eq!(reloads.len(), 1, "{:?}\n{}", o.edits, ra.dump());
    assert!(reloads[0] < loop_start, "{:?}\n{}", o.edits, ra.dump());
}

#[test]
fn reloaded_value_waits_in_its_slot_for_a_use_past_a_join() {
    // `a` loses its register in B0 (b, c, d and e need the four) and is
    // reloaded for its use in B2. In the linear order it would keep that
    // register up to its last use in B5, and B3 and B4, entered from B1
    // where it is in its slot, would each reload it. It goes back to its
    // slot after B2 instead, and B5 reloads it once.
    //
    // B0: a = 5; b = 6; c = 7; d = 8; e = b + c; out e; out b; out c; out d;
    //     k = ..; brif k, B1, B2
    // B1: brif k, B3, B4        B2: out a; jump B5
    // B3: jump B5               B4: jump B5
    // B5: out a; ret
    for kv in [0, 1] {
        let mut f = RaFunc::default();
        let v: Vec<VReg> = (0..6).map(|_| f.new_vreg(RegClass::Int)).collect();
        let (a, b, c, d, e, k) = (v[0], v[1], v[2], v[3], v[4], v[5]);
        let mut insts: Vec<TI> = Vec::new();
        let mut emit = |f: &mut RaFunc, t: TI| {
            let s = f.operands.len() as u32;
            match &t {
                TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
                TI::Op(d, a, b, _) => {
                    f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                    f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                    f.operands.push(Operand::new(Reg::vreg(*b), OperandKind::Use));
                }
                TI::Out(a) | TI::CondBr(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
                _ => {}
            }
            f.add_inst(s, 0, NO_CLOBBER);
            insts.push(t);
        };
        // B0
        f.begin_block();
        for t in [
            TI::Const(a, 5),
            TI::Const(b, 6),
            TI::Const(c, 7),
            TI::Const(d, 8),
            TI::Op(e, b, c, 0),
            TI::Out(e),
            TI::Out(b),
            TI::Out(c),
            TI::Out(d),
            TI::Const(k, kv),
            TI::CondBr(k),
        ] {
            emit(&mut f, t);
        }
        f.add_succ(1);
        f.add_succ(2);
        // B1
        f.begin_block();
        emit(&mut f, TI::CondBr(k));
        f.add_succ(3);
        f.add_succ(4);
        // B2
        f.begin_block();
        for t in [TI::Out(a), TI::Jump] {
            emit(&mut f, t);
        }
        f.add_succ(5);
        // B3, B4
        for _ in 0..2 {
            f.begin_block();
            emit(&mut f, TI::Jump);
            f.add_succ(5);
        }
        // B5
        f.begin_block();
        for t in [TI::Out(a), TI::Ret] {
            emit(&mut f, t);
        }
        let (use_in_b2, join) = (f.blocks[2].inst_start, f.blocks[5].inst_start);
        let prog = Prog { f, insts };
        let mut ra = RegAllocator::new();
        let mut o = RaOutput::default();
        let env = env(4);
        ra.run(&prog.f, &env, &mut o).unwrap();
        let want = run_ref(&prog);
        assert_eq!(want.len(), if kv == 0 { 6 } else { 5 }, "{want:?}");
        assert_eq!(run_alloc(&prog, &o, &env, 1), want);
        let reloads: Vec<u32> = o.edits.iter().filter(|m| matches!(m.from, Loc::Stack(_))).map(|m| m.gap).collect();
        assert_eq!(reloads, vec![use_in_b2, join], "{:?}\n{}", o.edits, ra.dump());
    }
}

// ---------------------------------------------------------------------------
// Vector (128-bit) values sharing the float bank with 64-bit floats.
//
// Machine model: every register and every value is a (lo, hi) pair. A
// `Float` value only defines `lo` (moves and ops of floats leave garbage in
// `hi`); a `Vector` value needs both halves. Calls clobber caller-saved
// registers completely and the *high* half of `partially_saved` registers.
// Spill slots are 8-byte units; a vector slot is two units at an even index.

#[derive(Clone, Debug)]
enum VI {
    Const(VReg, u64),
    Op(VReg, VReg, VReg, u8),
    Mov(VReg, VReg),
    Out(VReg),
    Call,
    /// Vector ABI-style call: argument in preg a, result in preg r.
    CallP(PReg, PReg),
    ToPreg(PReg, VReg),
    FromPreg(VReg, PReg),
    CondBr(VReg),
    Jump,
    Ret,
}

struct VProg {
    f: RaFunc,
    insts: Vec<VI>,
}

const FB: u8 = 64; // first float-bank register number

fn venv(nf: usize) -> (RegEnv, PRegSet, PRegSet) {
    // ints: p0..p3 (p3 callee-saved); floats: p64.. with the upper half
    // callee-saved, all but the last of those only partially.
    let ints: Vec<PReg> = (0..4).map(PReg).collect();
    let floats: Vec<PReg> = (0..nf as u8).map(|i| PReg(FB + i)).collect();
    let mut callee = PRegSet::EMPTY.with(PReg(3));
    let mut partial = PRegSet::EMPTY;
    for (i, &r) in floats.iter().enumerate() {
        if i >= nf / 2 {
            callee.insert(r);
            if i + 1 < nf {
                partial.insert(r);
            }
        }
    }
    let mut clob = PRegSet::EMPTY;
    for r in ints.iter().chain(&floats) {
        if !callee.contains(*r) {
            clob.insert(*r);
        }
    }
    (RegEnv { allocatable: [ints, floats], callee_saved: callee, partially_saved: partial, vector_units: 2 }, clob, partial)
}

fn gen_vec_prog(seed: u64, nf: usize) -> VProg {
    let mut rng = Rng(seed.wrapping_mul(0x2545F4914F6CDD1D) | 1);
    let (_, clob_set, _) = venv(nf);
    let mut f = RaFunc::default();
    let mut insts = Vec::new();
    let k = 2 + rng.below(5) as usize;
    // Block-parameter classes (state values), fixed per program.
    let pclass: Vec<RegClass> =
        (0..k).map(|_| if rng.below(3) == 0 { RegClass::Float } else { RegClass::Vector }).collect();
    let nmain = 2 + rng.below(5) as usize;
    let exit = 3 * nmain as u32;
    let mut params: Vec<Vec<VReg>> = Vec::new();
    for b in 0..nmain + 1 {
        let mut ps = Vec::new();
        if b != 0 {
            ps.push(f.new_vreg(RegClass::Int));
            for &c in &pclass {
                ps.push(f.new_vreg(c));
            }
        }
        params.push(ps);
    }
    let a_reg = PReg(FB); // caller-saved float-bank ABI register
    let emit = |f: &mut RaFunc, insts: &mut Vec<VI>, t: VI| {
        let s = f.operands.len() as u32;
        let mut flags = 0;
        let mut clob = NO_CLOBBER;
        let push = |f: &mut RaFunc, r: Reg, k: OperandKind| f.operands.push(Operand::new(r, k));
        match &t {
            VI::Const(d, _) => push(f, Reg::vreg(*d), OperandKind::Def),
            VI::Op(d, a, b, k) => {
                push(f, Reg::vreg(*d), OperandKind::Def);
                push(f, Reg::vreg(*a), OperandKind::Use);
                push(f, Reg::vreg(*b), OperandKind::Use);
                if *k >> 6 == 0 {
                    flags = INST_REUSE_HINT | INST_REUSE_COMMUTES;
                }
            }
            VI::Mov(d, a) => {
                push(f, Reg::vreg(*d), OperandKind::Def);
                push(f, Reg::vreg(*a), OperandKind::Use);
                flags = INST_IS_MOVE;
            }
            VI::Out(a) | VI::CondBr(a) => push(f, Reg::vreg(*a), OperandKind::Use),
            VI::Call => clob = f.add_clobber_set(clob_set),
            VI::CallP(a, r) => {
                push(f, Reg::preg(*r), OperandKind::Def);
                push(f, Reg::preg(*a), OperandKind::Use);
                clob = f.add_clobber_set(clob_set);
            }
            VI::ToPreg(p, v) => {
                push(f, Reg::preg(*p), OperandKind::Def);
                push(f, Reg::vreg(*v), OperandKind::Use);
                flags = INST_IS_MOVE;
            }
            VI::FromPreg(v, p) => {
                push(f, Reg::vreg(*v), OperandKind::Def);
                push(f, Reg::preg(*p), OperandKind::Use);
                flags = INST_IS_MOVE;
            }
            VI::Jump | VI::Ret => {}
        }
        f.add_inst(s, flags, clob);
        insts.push(t);
    };
    let mut globals: Vec<VReg> = Vec::new();
    for b in 0..nmain {
        f.begin_block();
        for &p in &params[b] {
            f.add_param(p);
        }
        let mut avail: Vec<VReg> = globals.clone();
        avail.extend_from_slice(&params[b][params[b].len().min(1)..]);
        let new_val = |f: &mut RaFunc, insts: &mut Vec<VI>, rng: &mut Rng, c: RegClass| {
            let v = f.new_vreg(c);
            emit(f, insts, VI::Const(v, rng.next()));
            v
        };
        if b == 0 {
            for _ in 0..rng.below(8) {
                let c = if rng.below(2) == 0 { RegClass::Float } else { RegClass::Vector };
                let v = new_val(&mut f, &mut insts, &mut rng, c);
                globals.push(v);
                avail.push(v);
            }
        }
        let fuel = if b == 0 {
            let v = f.new_vreg(RegClass::Int);
            emit(&mut f, &mut insts, VI::Const(v, 3 + rng.below(25)));
            v
        } else {
            params[b][0]
        };
        for c in [RegClass::Float, RegClass::Vector] {
            if !avail.iter().any(|v| f.vreg_class[v.index()] == c) {
                let v = new_val(&mut f, &mut insts, &mut rng, c);
                avail.push(v);
            }
        }
        let pick = |rng: &mut Rng, f: &RaFunc, avail: &Vec<VReg>, c: Option<RegClass>| loop {
            let v = avail[rng.below(avail.len() as u64) as usize];
            if c.is_none_or(|c| f.vreg_class[v.index()] == c) {
                return v;
            }
        };
        for _ in 0..rng.below(16) {
            match rng.below(10) {
                0 => {
                    let c = if rng.below(2) == 0 { RegClass::Float } else { RegClass::Vector };
                    let v = new_val(&mut f, &mut insts, &mut rng, c);
                    avail.push(v);
                }
                1 => emit(&mut f, &mut insts, VI::Call),
                2 => {
                    let a = pick(&mut rng, &f, &avail, None);
                    emit(&mut f, &mut insts, VI::Out(a));
                }
                3 => {
                    let a = pick(&mut rng, &f, &avail, None);
                    let d = f.new_vreg(f.vreg_class[a.index()]);
                    emit(&mut f, &mut insts, VI::Mov(d, a));
                    avail.push(d);
                }
                4 => {
                    // f(v) for a vector or float v: argument and result in a_reg.
                    let a = pick(&mut rng, &f, &avail, None);
                    let c = f.vreg_class[a.index()];
                    emit(&mut f, &mut insts, VI::ToPreg(a_reg, a));
                    emit(&mut f, &mut insts, VI::CallP(a_reg, a_reg));
                    let d = f.new_vreg(c);
                    emit(&mut f, &mut insts, VI::FromPreg(d, a_reg));
                    avail.push(d);
                }
                _ => {
                    let a = pick(&mut rng, &f, &avail, None);
                    let c = f.vreg_class[a.index()];
                    let b2 = pick(&mut rng, &f, &avail, Some(c));
                    let d = f.new_vreg(c);
                    emit(&mut f, &mut insts, VI::Op(d, a, b2, rng.next() as u8));
                    avail.push(d);
                }
            }
        }
        let one = f.new_vreg(RegClass::Int);
        emit(&mut f, &mut insts, VI::Const(one, u64::MAX));
        let t = f.new_vreg(RegClass::Int);
        emit(&mut f, &mut insts, VI::Op(t, fuel, one, 0));
        emit(&mut f, &mut insts, VI::CondBr(t));
        let target = rng.below(nmain as u64 - 1) as usize + 1;
        f.add_succ((3 * b + 1) as u32);
        f.add_succ((3 * b + 2) as u32);
        for dest in [3 * target as u32, exit] {
            f.begin_block();
            let mut args = vec![t];
            // Often pass a permutation of the block's own parameters
            // (parallel-move cycles), otherwise random values.
            let own = &params[b];
            for (i, &c) in pclass.iter().enumerate() {
                let a = if b > 0 && rng.below(3) != 0 {
                    let j = (i + 1 + rng.below(k as u64) as usize) % k;
                    if pclass[j] == c { own[1 + j] } else { own[1 + i] }
                } else {
                    pick(&mut rng, &f, &avail, Some(c))
                };
                args.push(a);
            }
            emit(&mut f, &mut insts, VI::Jump);
            f.add_succ(dest);
            for a in args {
                f.add_arg(a);
            }
        }
    }
    f.begin_block();
    for &p in &params[nmain] {
        f.add_param(p);
    }
    for &p in &params[nmain].clone()[1..] {
        emit(&mut f, &mut insts, VI::Out(p));
    }
    emit(&mut f, &mut insts, VI::Ret);
    VProg { f, insts }
}

fn vconst(c: RegClass, x: u64) -> (u64, u64) {
    (x, if c == RegClass::Vector { x.rotate_left(17) ^ 0x0123_4567_89ab_cdef } else { 0 })
}

fn vcall(x: (u64, u64)) -> (u64, u64) {
    (x.0.wrapping_mul(3) ^ 7, x.1.rotate_left(9) ^ 0x55)
}

fn run_vec_ref(p: &VProg) -> Vec<u64> {
    let f = &p.f;
    let cls = |v: VReg| f.vreg_class[v.index()];
    let mut vals = vec![(0u64, 0u64); f.vreg_class.len()];
    let mut out = Vec::new();
    let mut b = 0usize;
    let mut abi = (0u64, 0u64);
    for _step in 0..100_000 {
        let bl = f.blocks[b];
        let mut next = None;
        for i in bl.inst_start..bl.inst_end {
            match p.insts[i as usize] {
                VI::Const(d, c) => vals[d.index()] = vconst(cls(d), c),
                VI::Op(d, a, x, k) => {
                    let (va, vx) = (vals[a.index()], vals[x.index()]);
                    let hi = if cls(d) == RegClass::Vector { op(va.1, vx.1, k) } else { 0 };
                    vals[d.index()] = (op(va.0, vx.0, k), hi);
                }
                VI::Mov(d, a) => vals[d.index()] = vals[a.index()],
                VI::Out(a) => {
                    out.push(vals[a.index()].0);
                    if cls(a) == RegClass::Vector {
                        out.push(vals[a.index()].1);
                    }
                }
                VI::Call => {}
                VI::ToPreg(_, v) => abi = vals[v.index()],
                VI::CallP(..) => abi = vcall(abi),
                VI::FromPreg(v, _) => {
                    vals[v.index()] = if cls(v) == RegClass::Vector { abi } else { (abi.0, 0) };
                }
                VI::CondBr(a) => {
                    let s = f.block_succs(b);
                    next = Some(if vals[a.index()].0 != 0 { s[0] } else { s[1] } as usize);
                }
                VI::Jump => next = Some(f.block_succs(b)[0] as usize),
                VI::Ret => return out,
            }
        }
        let nb = next.unwrap();
        let args: Vec<(u64, u64)> = f.block_args(b).iter().map(|a| vals[a.index()]).collect();
        for (p, v) in f.block_params(nb).iter().zip(args) {
            vals[p.index()] = v;
        }
        b = nb;
    }
    panic!("reference run did not terminate");
}

fn run_vec_alloc(p: &VProg, o: &RaOutput, nf: usize, seed: u64) -> Vec<u64> {
    let f = &p.f;
    let (_, clob, partial) = venv(nf);
    let cls = |v: VReg| f.vreg_class[v.index()];
    let mut rng = Rng(seed | 1);
    let mut regs = [(0xdead_beef_u64, 0xfeed_u64); 128];
    let mut stack = vec![0xbad_u64; o.num_spill_slots as usize];
    let mut scratch = 0u64;
    let mut out = Vec::new();
    let mut b = 0usize;
    let consts: std::collections::HashMap<u32, u64> =
        p.insts.iter().filter_map(|t| if let VI::Const(d, c) = t { Some((d.0, *c)) } else { None }).collect();
    for _step in 0..100_000 {
        let bl = f.blocks[b];
        let mut next = None;
        for i in bl.inst_start..bl.inst_end {
            let mut ei = o.edits.partition_point(|e| e.gap < i);
            while ei < o.edits.len() && o.edits[ei].gap == i {
                let e = o.edits[ei];
                let wide = e.class == RegClass::Vector;
                let slot = |s: u32| {
                    assert!(!wide || s % 2 == 0, "vector spill slot {s} not 16-byte aligned");
                    assert!((s + wide as u32) < o.num_spill_slots, "slot {s} out of the spill area");
                    s as usize
                };
                let v = match e.from {
                    Loc::Reg(r) => regs[r.index()],
                    Loc::Stack(s) => (stack[slot(s)], if wide { stack[slot(s) + 1] } else { 0 }),
                    Loc::Scratch => {
                        assert!(!wide, "128-bit value moved through the 64-bit scratch");
                        (scratch, 0)
                    }
                    Loc::Remat(v) => (consts[&v], 0),
                    Loc::RematBase(_, _) => panic!("unexpected RematBase in vector test"),
                };
                match e.to {
                    Loc::Reg(r) => regs[r.index()] = if wide { v } else { (v.0, rng.next()) },
                    Loc::Stack(s) => {
                        stack[slot(s)] = v.0;
                        if wide {
                            stack[slot(s) + 1] = v.1;
                        }
                    }
                    Loc::Scratch => {
                        assert!(!wide, "128-bit value moved through the 64-bit scratch");
                        scratch = v.0
                    }
                    Loc::Remat(_) | Loc::RematBase(_, _) => panic!("move into a remat location"),
                }
                ei += 1;
            }
            let ri = f.insts[i as usize];
            let al = |k: usize| o.allocs[ri.op_start as usize + k].index();
            let clobber = |regs: &mut [(u64, u64); 128], rng: &mut Rng| {
                for r in clob.iter() {
                    regs[r.index()] = (rng.next(), rng.next());
                }
                for r in partial.iter() {
                    regs[r.index()].1 = rng.next();
                }
            };
            match p.insts[i as usize] {
                VI::Const(d, c) => {
                    let v = vconst(cls(d), c);
                    regs[al(0)] = if cls(d) == RegClass::Vector { v } else { (v.0, rng.next()) };
                }
                VI::Op(d, _, _, k) => {
                    let (va, vx) = (regs[al(1)], regs[al(2)]);
                    let hi = if cls(d) == RegClass::Vector { op(va.1, vx.1, k) } else { rng.next() };
                    regs[al(0)] = (op(va.0, vx.0, k), hi);
                }
                VI::Mov(d, _) | VI::FromPreg(d, _) => {
                    let v = regs[al(1)];
                    regs[al(0)] = if cls(d) == RegClass::Vector { v } else { (v.0, rng.next()) };
                }
                VI::ToPreg(_, a) => {
                    let v = regs[al(1)];
                    regs[al(0)] = if cls(a) == RegClass::Vector { v } else { (v.0, rng.next()) };
                }
                VI::Out(a) => {
                    out.push(regs[al(0)].0);
                    if cls(a) == RegClass::Vector {
                        out.push(regs[al(0)].1);
                    }
                }
                VI::Call => clobber(&mut regs, &mut rng),
                VI::CallP(..) => {
                    let v = vcall(regs[al(1)]);
                    clobber(&mut regs, &mut rng);
                    regs[al(0)] = v;
                }
                VI::CondBr(_) => {
                    let s = f.block_succs(b);
                    next = Some(if regs[al(0)].0 != 0 { s[0] } else { s[1] } as usize);
                }
                VI::Jump => next = Some(f.block_succs(b)[0] as usize),
                VI::Ret => return out,
            }
        }
        b = next.unwrap();
    }
    panic!("allocated run did not terminate");
}

#[test]
fn random_vector_programs() {
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    let mut vector_cycle_slots = 0;
    for seed in 1..seeds(4000) {
        let nf = 3 + (seed % 6) as usize;
        let p = gen_vec_prog(seed, nf);
        let (e, _, _) = venv(nf);
        ra.set_loop_spill_costs(seed % 2 == 0);
        if let Err(err) = ra.run(&p.f, &e, &mut o) {
            let listing: Vec<String> = p.insts.iter().enumerate().map(|(i, t)| format!("{i}: {t:?}")).collect();
            panic!("seed {seed}: {err}\n{}\n{}", listing.join("\n"), ra.dump());
        }
        if ra.vector_scratch_slot != NONE {
            vector_cycle_slots += 1;
        }
        let want = run_vec_ref(&p);
        let got = run_vec_alloc(&p, &o, nf, seed);
        assert_eq!(
            want,
            got,
            "seed {seed} nf {nf}\nprog {:?}\nclasses {:?}\nallocs {:?}\nedits {:?}",
            p.insts,
            p.f.vreg_class,
            o.allocs,
            o.edits
        );
    }
    // The generator must actually exercise 128-bit cycle breaking.
    assert!(vector_cycle_slots > 10, "only {vector_cycle_slots} programs broke a 128-bit cycle");
}

/// Registers only some vregs may take ([`RaFunc::upper`]), like x86
/// `xmm16..xmm31`: the programs compute the same values, no piece of a
/// vreg missing from [`RaFunc::upper_ok`] is ever in one, and the vregs in
/// it do get them.
#[test]
fn random_vector_programs_with_upper_registers() {
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    let mut placed = 0;
    for seed in 1..seeds(2000) {
        let nf = 3 + (seed % 5) as usize;
        let mut p = gen_vec_prog(seed, nf);
        let (mut e, _, _) = venv(nf);
        let upper: Vec<PReg> = (0..1 + (seed % 3) as u8).map(|i| PReg(FB + nf as u8 + i)).collect();
        e.allocatable[1].extend(&upper);
        p.f.upper = upper.iter().fold(PRegSet::EMPTY, |s, &r| s.with(r));
        let mut rng = Rng(seed | 1);
        p.f.upper_ok = (0..p.f.vreg_class.len()).map(|_| rng.below(2) == 0).collect();
        p.f.upper_first = p.f.upper_ok.iter().map(|&ok| ok && rng.below(2) == 0).collect();
        if let Err(err) = ra.run(&p.f, &e, &mut o) {
            panic!("seed {seed}: {err}\n{:?}\n{}", p.insts, ra.dump());
        }
        for it in &ra.intervals {
            if it.reg != NO_REG && p.f.upper.contains(PReg(it.reg)) {
                assert!(p.f.upper_ok[it.vreg as usize], "seed {seed}: v{} in upper p{}\n{}", it.vreg, it.reg, ra.dump());
                placed += 1;
            }
        }
        for (op, &r) in p.f.operands.iter().zip(&o.allocs) {
            if let Some(v) = op.reg.as_vreg() {
                assert!(!p.f.upper.contains(r) || p.f.upper_ok[v.index()], "seed {seed}: operand of v{} in {r:?}", v.0);
            }
        }
        let want = run_vec_ref(&p);
        let got = run_vec_alloc(&p, &o, nf, seed);
        assert_eq!(want, got, "seed {seed} nf {nf}\nprog {:?}\nallocs {:?}\nedits {:?}", p.insts, o.allocs, o.edits);
    }
    assert!(placed > 1000, "only {placed} pieces took an upper register");
}

/// Where more vector values are live at once than the bank has lower
/// registers, those in [`RaFunc::upper_first`] take the upper registers and
/// leave the lower ones to the others; where all fit in the lower
/// registers, they stay there.
#[test]
fn upper_first_vregs_leave_the_lower_registers_to_the_others() {
    use OperandKind::{Def, Use};
    let lower: Vec<PReg> = (0..4).map(|i| PReg(FB + i)).collect();
    let upper: Vec<PReg> = (4..8).map(|i| PReg(FB + i)).collect();
    let env = RegEnv {
        allocatable: [vec![], lower.iter().chain(&upper).copied().collect()],
        callee_saved: PRegSet::EMPTY,
        partially_saved: PRegSet::EMPTY,
        vector_units: 2,
    };
    // `n` values defined in turn and all used at the end; the last `low`
    // of them would cost more in an upper register.
    let run = |n: usize, low: usize| {
        let mut f = RaFunc::default();
        let v: Vec<VReg> = (0..n).map(|_| f.new_vreg(RegClass::Vector)).collect();
        f.upper = upper.iter().fold(PRegSet::EMPTY, |s, &r| s.with(r));
        f.upper_ok = vec![true; n];
        f.upper_first = (0..n).map(|i| i < n - low).collect();
        f.begin_block();
        for &x in &v {
            copy_test_inst(&mut f, &[(x.into(), Def)], 0, NO_CLOBBER);
        }
        for &x in &v {
            copy_test_inst(&mut f, &[(x.into(), Use)], 0, NO_CLOBBER);
        }
        copy_test_inst(&mut f, &[], 0, NO_CLOBBER);
        let mut out = RaOutput::default();
        RegAllocator::new().run(&f, &env, &mut out).unwrap();
        assert_eq!(out.num_spill_slots, 0);
        out.allocs[..n].to_vec()
    };
    let r = run(6, 2);
    assert!(r[..4].iter().all(|p| upper.contains(p)), "{r:?}");
    assert!(r[4..].iter().all(|p| lower.contains(p)), "{r:?}");
    let r = run(3, 1);
    assert!(r.iter().all(|p| lower.contains(p)), "{r:?}");
}

/// The `N` words of a `vconst` in a vector of `N` 64-bit words (an integer
/// constant has only the low one).
fn vconst_n<const N: usize>(c: RegClass, x: u64) -> [u64; N] {
    let mut v = [0u64; N];
    v[0] = x;
    if c == RegClass::Vector {
        const MIX: [u64; 7] = [
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210,
            0xa5a5_5a5a_f0f0_0f0f,
            0x0f1e_2d3c_4b5a_6978,
            0x8796_a5b4_c3d2_e1f0,
            0x1357_9bdf_0246_8ace,
            0xeca8_6420_fdb9_7531,
        ];
        for k in 1..N {
            v[k] = x.rotate_left(16 * k as u32 + 1) ^ MIX[k - 1];
        }
    }
    v
}

fn vcall_n<const N: usize>(x: [u64; N]) -> [u64; N] {
    std::array::from_fn(|k| if k % 2 == 0 { x[k].wrapping_mul(3 + 2 * k as u64) ^ (7 + k as u64) } else { x[k].rotate_left(9 + 4 * k as u32) ^ 0x55 })
}

/// A vector of `N` words holding `x` in its low word, the rest from `fill`.
fn low_n<const N: usize>(x: u64, mut fill: impl FnMut() -> u64) -> [u64; N] {
    std::array::from_fn(|k| if k == 0 { x } else { fill() })
}

fn run_wide_ref<const N: usize>(p: &VProg) -> Vec<u64> {
    let f = &p.f;
    let cls = |v: VReg| f.vreg_class[v.index()];
    let mut vals = vec![[0u64; N]; f.vreg_class.len()];
    let mut out = Vec::new();
    let mut b = 0usize;
    let mut abi = [0u64; N];
    for _step in 0..100_000 {
        let bl = f.blocks[b];
        let mut next = None;
        for i in bl.inst_start..bl.inst_end {
            match p.insts[i as usize] {
                VI::Const(d, c) => vals[d.index()] = vconst_n(cls(d), c),
                VI::Op(d, a, x, k) => {
                    let (va, vx) = (vals[a.index()], vals[x.index()]);
                    vals[d.index()] =
                        if cls(d) == RegClass::Vector { std::array::from_fn(|w| op(va[w], vx[w], k)) } else { low_n(op(va[0], vx[0], k), || 0) };
                }
                VI::Mov(d, a) => vals[d.index()] = vals[a.index()],
                VI::Out(a) => {
                    out.push(vals[a.index()][0]);
                    if cls(a) == RegClass::Vector {
                        out.extend_from_slice(&vals[a.index()][1..]);
                    }
                }
                VI::Call => {}
                VI::ToPreg(_, v) => abi = vals[v.index()],
                VI::CallP(..) => abi = vcall_n(abi),
                VI::FromPreg(v, _) => {
                    vals[v.index()] = if cls(v) == RegClass::Vector { abi } else { low_n(abi[0], || 0) };
                }
                VI::CondBr(a) => {
                    let s = f.block_succs(b);
                    next = Some(if vals[a.index()][0] != 0 { s[0] } else { s[1] } as usize);
                }
                VI::Jump => next = Some(f.block_succs(b)[0] as usize),
                VI::Ret => return out,
            }
        }
        let nb = next.unwrap();
        let args: Vec<[u64; N]> = f.block_args(b).iter().map(|a| vals[a.index()]).collect();
        for (p, v) in f.block_params(nb).iter().zip(args) {
            vals[p.index()] = v;
        }
        b = nb;
    }
    panic!("reference run did not terminate");
}

fn run_wide_alloc<const N: usize>(p: &VProg, o: &RaOutput, nf: usize, seed: u64) -> Vec<u64> {
    let f = &p.f;
    let (_, clob, partial) = venv(nf);
    let cls = |v: VReg| f.vreg_class[v.index()];
    let mut rng = Rng(seed | 1);
    let mut regs = [low_n::<N>(0xdead_beef_u64, || 0xfeed_u64); 128];
    let mut stack = vec![0xbad_u64; o.num_spill_slots as usize];
    let mut scratch = 0u64;
    let mut out = Vec::new();
    let mut b = 0usize;
    let consts: std::collections::HashMap<u32, u64> =
        p.insts.iter().filter_map(|t| if let VI::Const(d, c) = t { Some((d.0, *c)) } else { None }).collect();
    for _step in 0..100_000 {
        let bl = f.blocks[b];
        let mut next = None;
        for i in bl.inst_start..bl.inst_end {
            let mut ei = o.edits.partition_point(|e| e.gap < i);
            while ei < o.edits.len() && o.edits[ei].gap == i {
                let e = o.edits[ei];
                let wide = e.class == RegClass::Vector;
                let slot = |s: u32| {
                    assert!(!wide || s.is_multiple_of(2), "{}-bit spill slot {s} not 16-byte aligned", 64 * N);
                    let end = s + if wide { N as u32 } else { 1 };
                    assert!(end <= o.num_spill_slots, "slot {s}..{end} out of spill area {}", o.num_spill_slots);
                    s as usize
                };
                let v: [u64; N] = match e.from {
                    Loc::Reg(r) => regs[r.index()],
                    Loc::Stack(s) => {
                        let s = slot(s);
                        if wide { std::array::from_fn(|k| stack[s + k]) } else { low_n(stack[s], || 0) }
                    }
                    Loc::Scratch => {
                        assert!(!wide, "{}-bit value moved through the 64-bit scratch", 64 * N);
                        low_n(scratch, || 0)
                    }
                    Loc::Remat(v) => low_n(consts[&v], || 0),
                    Loc::RematBase(_, _) => panic!("unexpected RematBase in vector test"),
                };
                match e.to {
                    Loc::Reg(r) => {
                        regs[r.index()] = if wide { v } else { low_n(v[0], || rng.next()) };
                    }
                    Loc::Stack(s) => {
                        let s = slot(s);
                        let n = if wide { N } else { 1 };
                        stack[s..s + n].copy_from_slice(&v[..n]);
                    }
                    Loc::Scratch => {
                        assert!(!wide, "{}-bit value moved through the 64-bit scratch", 64 * N);
                        scratch = v[0];
                    }
                    Loc::Remat(_) | Loc::RematBase(_, _) => panic!("move into a remat location"),
                }
                ei += 1;
            }
            let ri = f.insts[i as usize];
            let al = |k: usize| o.allocs[ri.op_start as usize + k].index();
            let clobber = |regs: &mut [[u64; N]; 128], rng: &mut Rng| {
                for r in clob.iter() {
                    regs[r.index()] = std::array::from_fn(|_| rng.next());
                }
                // Win64 preserves the low 128 bits of xmm6..15 and clobbers the rest.
                for r in partial.iter() {
                    for w in &mut regs[r.index()][2..] {
                        *w = rng.next();
                    }
                }
            };
            match p.insts[i as usize] {
                VI::Const(d, c) => {
                    let v = vconst_n::<N>(cls(d), c);
                    regs[al(0)] = if cls(d) == RegClass::Vector { v } else { low_n(v[0], || rng.next()) };
                }
                VI::Op(d, _, _, k) => {
                    let (va, vx) = (regs[al(1)], regs[al(2)]);
                    regs[al(0)] = if cls(d) == RegClass::Vector {
                        std::array::from_fn(|w| op(va[w], vx[w], k))
                    } else {
                        low_n(op(va[0], vx[0], k), || rng.next())
                    };
                }
                VI::Mov(d, _) | VI::FromPreg(d, _) => {
                    let v = regs[al(1)];
                    regs[al(0)] = if cls(d) == RegClass::Vector { v } else { low_n(v[0], || rng.next()) };
                }
                VI::ToPreg(_, a) => {
                    let v = regs[al(1)];
                    regs[al(0)] = if cls(a) == RegClass::Vector { v } else { low_n(v[0], || rng.next()) };
                }
                VI::Out(a) => {
                    out.push(regs[al(0)][0]);
                    if cls(a) == RegClass::Vector {
                        out.extend_from_slice(&regs[al(0)][1..]);
                    }
                }
                VI::Call => clobber(&mut regs, &mut rng),
                VI::CallP(..) => {
                    let v = vcall_n(regs[al(1)]);
                    clobber(&mut regs, &mut rng);
                    regs[al(0)] = v;
                }
                VI::CondBr(_) => {
                    let s = f.block_succs(b);
                    next = Some(if regs[al(0)][0] != 0 { s[0] } else { s[1] } as usize);
                }
                VI::Jump => next = Some(f.block_succs(b)[0] as usize),
                VI::Ret => return out,
            }
        }
        b = next.unwrap();
    }
    panic!("allocated run did not terminate");
}

/// Random programs over vectors of `N` 64-bit words (`vector_units = N`)
/// allocate to code that computes what the program does.
fn random_wide_vector_programs<const N: usize>() {
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    let mut vector_cycle_slots = 0;
    for seed in 1..seeds(2000) {
        let nf = 3 + (seed % 6) as usize;
        let p = gen_vec_prog(seed, nf);
        let (mut e, _, _) = venv(nf);
        e.vector_units = N as u32;
        if let Err(err) = ra.run(&p.f, &e, &mut o) {
            let listing: Vec<String> = p.insts.iter().enumerate().map(|(i, t)| format!("{i}: {t:?}")).collect();
            panic!("seed {seed}: {err}\n{}\n{}", listing.join("\n"), ra.dump());
        }
        if ra.vector_scratch_slot != NONE {
            vector_cycle_slots += 1;
        }
        let want = run_wide_ref::<N>(&p);
        let got = run_wide_alloc::<N>(&p, &o, nf, seed);
        assert_eq!(
            want,
            got,
            "seed {seed} nf {nf}\nprog {:?}\nclasses {:?}\nallocs {:?}\nedits {:?}",
            p.insts,
            p.f.vreg_class,
            o.allocs,
            o.edits
        );
    }
    assert!(vector_cycle_slots > 10, "only {vector_cycle_slots} programs broke a {}-bit cycle", 64 * N);
}

#[test]
fn random_vector_256_programs() {
    random_wide_vector_programs::<4>();
}

/// The same with `zmm` registers: 8-unit spill slots and 512-bit cycles.
#[test]
fn random_vector_512_programs() {
    random_wide_vector_programs::<8>();
}

#[test]
fn loop_counter_that_crosses_a_call_stays_in_one_register() {
    // The counter i is passed around the loop as j = i op n, which lives
    // across a call (a callee-saved register). i itself crosses no call and
    // starts out where its initial constant is; but every turn moves j into
    // it unless i takes j's register: the move then happens once, on the
    // edge entering the loop.
    //
    // B0: n = 9; i0 = 0; jump B1(i0)
    // B1(i): c = i op n; brif c, B2, B3
    // B2: j = i op n; call; jump B1(j)
    // B3: out n; ret
    let mut f = RaFunc::default();
    let v: Vec<VReg> = (0..5).map(|_| f.new_vreg(RegClass::Int)).collect();
    let (n, i0, i, c, j) = (v[0], v[1], v[2], v[3], v[4]);
    let mut insts: Vec<TI> = Vec::new();
    let caller: PRegSet = PRegSet::EMPTY.with(PReg(0)).with(PReg(1)).with(PReg(2));
    let mut emit = |f: &mut RaFunc, t: TI| {
        let s = f.operands.len() as u32;
        let mut clob = NO_CLOBBER;
        match &t {
            TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
            TI::Op(d, a, b, _) => {
                f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                f.operands.push(Operand::new(Reg::vreg(*b), OperandKind::Use));
            }
            TI::Out(a) | TI::CondBr(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
            TI::Call => clob = f.add_clobber_set(caller),
            _ => {}
        }
        f.add_inst(s, 0, clob);
        insts.push(t);
    };
    f.begin_block();
    for t in [TI::Const(n, 9), TI::Const(i0, 0), TI::Jump] {
        emit(&mut f, t);
    }
    f.add_succ(1);
    f.add_arg(i0);
    f.begin_block();
    f.add_param(i);
    for t in [TI::Op(c, i, n, 2), TI::CondBr(c)] {
        emit(&mut f, t);
    }
    f.add_succ(2);
    f.add_succ(3);
    f.begin_block();
    for t in [TI::Op(j, i, n, 0), TI::Call, TI::Jump] {
        emit(&mut f, t);
    }
    f.add_succ(1);
    f.add_arg(j);
    f.begin_block();
    for t in [TI::Out(n), TI::Ret] {
        emit(&mut f, t);
    }
    let prog = Prog { f, insts };
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    let e = env(5);
    ra.run(&prog.f, &e, &mut o).unwrap();
    let want = run_ref(&prog);
    assert_eq!(run_alloc(&prog, &o, &e, 1), want);
    let in_loop = o.edits.iter().filter(|m| m.gap >= 3 && matches!((m.from, m.to), (Loc::Reg(_), Loc::Reg(_)))).count();
    assert_eq!(in_loop, 0, "{:?}\n{}", o.edits, ra.dump());
}

#[test]
fn reload_of_a_value_still_in_its_register_is_a_register_move() {
    // B0: v0 = .. (p3); [store p3 -> s0]; v1 = .. (p0); brif B1, B2
    // B1: [reload s0 -> p1]; jump B3     B0 is its only predecessor, right before it
    // B2: v2 = .. (p3); [reload s0 -> p2]; jump B3
    // B3: [reload s0 -> p3]; [reload s0 -> p3]; ret     two predecessors
    fn inst(f: &mut RaFunc, allocs: &mut Vec<PReg>, def: Option<(VReg, u8)>) {
        let s = f.operands.len() as u32;
        if let Some((v, p)) = def {
            f.operands.push(Operand::new(Reg::vreg(v), OperandKind::Def));
            allocs.push(PReg(p));
        }
        f.add_inst(s, 0, NO_CLOBBER);
    }
    let mut f = RaFunc::default();
    let v: Vec<VReg> = (0..3).map(|_| f.new_vreg(RegClass::Int)).collect();
    let mut allocs = Vec::new();
    f.begin_block();
    inst(&mut f, &mut allocs, Some((v[0], 3)));
    inst(&mut f, &mut allocs, Some((v[1], 0)));
    inst(&mut f, &mut allocs, None);
    f.add_succ(1);
    f.add_succ(2);
    f.begin_block();
    inst(&mut f, &mut allocs, None);
    f.add_succ(3);
    f.begin_block();
    inst(&mut f, &mut allocs, Some((v[2], 3)));
    inst(&mut f, &mut allocs, None);
    f.add_succ(3);
    f.begin_block();
    inst(&mut f, &mut allocs, None);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (p1, p2, p3) = (Loc::Reg(PReg(1)), Loc::Reg(PReg(2)), Loc::Reg(PReg(3)));
    let edits = vec![mv(1, p3, Loc::Stack(0)), mv(3, Loc::Stack(0), p1), mv(5, Loc::Stack(0), p2), mv(6, Loc::Stack(0), p3), mv(6, Loc::Stack(0), p3)];
    let mut o = RaOutput { allocs, edits, ..Default::default() };
    forward_reloads(&f, &env(5), &mut o);
    // In B1 the register still holds the value; in B2 it was defined again.
    // B3 comes from B1 with the value in p3: only B2 needs the reload, and
    // takes it, as a move from the register it has just reloaded.
    assert_eq!(o.edits, vec![mv(1, p3, Loc::Stack(0)), mv(3, p3, p1), mv(5, Loc::Stack(0), p2), mv(5, p2, p3)]);
}

/// An instruction of [`edit_func`] that touches no register.
const N: (Option<u8>, &[u8]) = (None, &[]);

type EditTestBlock<'a> = (&'a [(Option<u8>, &'a [u8])], &'a [u32]);

/// A function for the tests of the passes over the allocator's moves:
/// `blocks[b]` lists the instructions of block `b` as (register defined,
/// registers clobbered) and its successors. Returns the function and the
/// operand allocations.
fn edit_func(blocks: &[EditTestBlock<'_>]) -> (RaFunc, Vec<PReg>) {
    let mut f = RaFunc::default();
    let mut allocs = Vec::new();
    for (insts, succs) in blocks {
        f.begin_block();
        for (def, clobbers) in insts.iter() {
            let s = f.operands.len() as u32;
            if let Some(p) = def {
                let v = f.new_vreg(RegClass::Int);
                f.operands.push(Operand::new(Reg::vreg(v), OperandKind::Def));
                allocs.push(PReg(*p));
            }
            let c = if clobbers.is_empty() {
                NO_CLOBBER
            } else {
                let mut set = PRegSet::EMPTY;
                clobbers.iter().for_each(|&r| set.insert(PReg(r)));
                f.add_clobber_set(set)
            };
            f.add_inst(s, 0, c);
        }
        succs.iter().for_each(|&s| f.add_succ(s));
    }
    (f, allocs)
}

#[test]
fn forwarding_a_register_copy_keeps_the_rematerialized_definition() {
    let (f, allocs) = edit_func(&[(&[(Some(3), &[]), N, N], &[])]);
    let p1 = Loc::Reg(PReg(1));
    let p3 = Loc::Reg(PReg(3));
    let reload = Edit { gap: 1, from: Loc::Remat(0), to: p1, class: RegClass::Int };
    let copy = Edit { gap: 2, from: p1, to: p3, class: RegClass::Int };
    let mut out = RaOutput { allocs, edits: vec![reload, copy], dead_remat_defs: vec![(0, 0)], ..Default::default() };
    forward_reloads(&f, &env(5), &mut out);
    // The copy is redundant only while p3 still gets its original definition.
    assert_eq!(out.edits, vec![reload]);
    assert!(out.dead_remat_defs.is_empty(), "{:?}", out.dead_remat_defs);
}

#[test]
fn reload_at_a_loop_start_moves_to_the_way_in() {
    // B0: v0 = .. (p3); [store p3 -> s0]; v1 = .. (p3); jump B1
    // B1: [reload s0 -> p3]; ..; brif B2, B3       the loop
    // B2: jump B1                                  an empty edge block: p3 still has it
    // B3: ret
    let j: &[(Option<u8>, &[u8])] = &[(None, &[])];
    let (f, allocs) = edit_func(&[(&[(Some(3), &[]), (Some(3), &[]), (None, &[])], &[1]), (&[(None, &[]), (None, &[])], &[2, 3]), (j, &[1]), (j, &[])]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let p3 = Loc::Reg(PReg(3));
    let edits = vec![mv(1, p3, Loc::Stack(0)), mv(3, Loc::Stack(0), p3)];
    let mut o = RaOutput { allocs: allocs.clone(), edits, ..Default::default() };
    forward_reloads(&f, &env(5), &mut o);
    // One reload before the loop (B0's jump is instruction 2), none per turn.
    assert_eq!(o.edits, vec![mv(1, p3, Loc::Stack(0)), mv(2, Loc::Stack(0), p3)]);

    // B1: ..; brif B2, B4    B4: v2 = .. (p3); brif B5, B3    B5: jump B1
    // The long way around loses the register and comes back through an
    // empty edge block: a reload there would cost a branch on that way, so
    // the loop start keeps it.
    let (f, allocs) = edit_func(&[
        (&[(Some(3), &[]), (Some(3), &[]), (None, &[])], &[1]),
        (&[(None, &[]), (None, &[])], &[2, 4]),
        (j, &[1]),
        (j, &[]),
        (&[(Some(3), &[]), (None, &[])], &[5, 3]),
        (j, &[1]),
    ]);
    let edits = vec![mv(1, p3, Loc::Stack(0)), mv(3, Loc::Stack(0), p3)];
    let mut o = RaOutput { allocs, edits: edits.clone(), ..Default::default() };
    forward_reloads(&f, &env(5), &mut o);
    assert_eq!(o.edits, edits);
}

#[test]
fn spill_store_moves_to_the_way_that_reloads() {
    // B0: v0 = .. (p3); [store p3 -> s0]; brif B1, B2
    // B1: call (clobbers p3); [reload s0 -> p3]; jump B3
    // B2: jump B3                                     never reads the slot
    // B3: ret
    let j: &[(Option<u8>, &[u8])] = &[(None, &[])];
    let blocks: &[EditTestBlock<'_>] = &[(&[(Some(3), &[]), (None, &[])], &[1, 2]), (&[(None, &[3]), (None, &[])], &[3]), (j, &[3]), (j, &[])];
    let (f, allocs) = edit_func(blocks);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let p3 = Loc::Reg(PReg(3));
    let edits = vec![mv(1, p3, Loc::Stack(0)), mv(3, Loc::Stack(0), p3)];
    let mut o = RaOutput { allocs: allocs.clone(), edits, num_spill_slots: 1, ..Default::default() };
    sink_spill_stores(&f, &env(5), &mut o);
    // The store is at the start of B1 (instruction 2), before the call.
    assert_eq!(o.edits, vec![mv(2, p3, Loc::Stack(0)), mv(3, Loc::Stack(0), p3)]);

    // A store nothing reloads is dropped; one that is read on every way
    // out, or whose register the rest of the block writes, stays.
    let mut o = RaOutput { allocs: allocs.clone(), edits: vec![mv(1, p3, Loc::Stack(0))], num_spill_slots: 1, ..Default::default() };
    sink_spill_stores(&f, &env(5), &mut o);
    assert_eq!(o.edits, vec![]);
    let both = vec![mv(1, p3, Loc::Stack(0)), mv(3, Loc::Stack(0), p3), mv(4, Loc::Stack(0), p3)];
    let mut o = RaOutput { allocs, edits: both.clone(), num_spill_slots: 1, ..Default::default() };
    sink_spill_stores(&f, &env(5), &mut o);
    assert_eq!(o.edits, both);
    // B0: v0 = .. (p3); [store p3 -> s0]; v1 = .. (p3); brif B1, B2
    let blocks: &[EditTestBlock<'_>] = &[(&[(Some(3), &[]), (Some(3), &[]), (None, &[])], &[1, 2]), (&[(None, &[3]), (None, &[])], &[3]), (j, &[3]), (j, &[])];
    let (f, allocs) = edit_func(blocks);
    let edits = vec![mv(1, p3, Loc::Stack(0)), mv(4, Loc::Stack(0), p3)];
    let mut o = RaOutput { allocs, edits: edits.clone(), num_spill_slots: 1, ..Default::default() };
    sink_spill_stores(&f, &env(5), &mut o);
    assert_eq!(o.edits, edits);
}

#[test]
fn moves_after_a_call_that_ends_a_block_are_not_made_on_its_unwind_edge() {
    // B0: v0 = .. (p3); [store p3 -> s0]; v1 = .. (p4); call (clobbers p0-p2); [store p4 -> s0]; invoke B1, B2
    // B1: [reload s0 -> p1]; ..; jump B3        the call returned: v1
    // B2: [reload s0 -> p1]; ..; jump B3        the call unwound: still v0
    // B3: ret
    // (The backends put nothing between an invoking call and the end of
    // its block; if something is there, it only runs when the call returns.)
    let j: &[(Option<u8>, &[u8])] = &[(None, &[]), (None, &[])];
    let blocks: &[EditTestBlock<'_>] =
        &[(&[(Some(3), &[]), (Some(4), &[]), (None, &[0, 1, 2]), (None, &[])], &[1, 2]), (j, &[3]), (j, &[3]), (&[(None, &[])], &[])];
    let (mut f, allocs) = edit_func(blocks);
    f.insts[3].flags = INST_UNWINDS;
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (p1, p3, p4) = (Loc::Reg(PReg(1)), Loc::Reg(PReg(3)), Loc::Reg(PReg(4)));
    let edits = vec![mv(1, p3, Loc::Stack(0)), mv(3, p4, Loc::Stack(0)), mv(4, Loc::Stack(0), p1), mv(6, Loc::Stack(0), p1)];
    // The first store is not dead (B2 reads it), the second does not move
    // to B2, and neither successor takes the slot for a mirror of p4: B2
    // would read v1 where v0 is due.
    let mut o = RaOutput { allocs: allocs.clone(), edits: edits.clone(), num_spill_slots: 1, ..Default::default() };
    sink_spill_stores(&f, &env(5), &mut o);
    assert_eq!(o.edits, edits);
    let mut o = RaOutput { allocs: allocs.clone(), edits: edits.clone(), num_spill_slots: 1, ..Default::default() };
    forward_reloads(&f, &env(5), &mut o);
    assert_eq!(o.edits, edits);
    // The same block ending in a plain branch (`call; reload; cbz`): both
    // ways out have v1 in the slot and in p4.
    f.insts[3].flags = 0;
    let mut o = RaOutput { allocs, edits: edits.clone(), num_spill_slots: 1, ..Default::default() };
    forward_reloads(&f, &env(5), &mut o);
    assert_eq!(o.edits, vec![edits[0], edits[1], mv(4, p4, p1), mv(6, p4, p1)]);
}

#[test]
fn unsettled_forward_reloads_do_not_cross_unwind_edge() {
    // Same invoking block B0 -> (B1, B2) where B1 is B0's single-pred
    // layout successor, plus a 9-block reverse chain so
    // `mirrors_at_block_starts` hits its round limit and returns None.
    let j: &[(Option<u8>, &[u8])] = &[(None, &[]), (None, &[])];
    let mut blocks: Vec<EditTestBlock<'_>> = vec![
        (&[(Some(3), &[]), (Some(4), &[]), (None, &[0, 1, 2]), (None, &[])], &[1, 2]),
        (j, &[3]),
        (j, &[3]),
        (&[(Some(4), &[]), (None, &[])], &[12]),
    ];
    for s in [&[][..], &[4], &[5], &[6], &[7], &[8], &[9], &[10], &[11]] {
        blocks.push((&[(None, &[])], s));
    }
    let (mut f, allocs) = edit_func(&blocks);
    f.insts[3].flags = INST_UNWINDS;
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (p1, p3, p4) = (Loc::Reg(PReg(1)), Loc::Reg(PReg(3)), Loc::Reg(PReg(4)));
    let edits = vec![
        mv(1, p3, Loc::Stack(0)),
        mv(3, p4, Loc::Stack(0)),
        mv(4, Loc::Stack(0), p1),
        mv(6, Loc::Stack(0), p1),
        mv(9, p4, Loc::Stack(1)),
    ];
    let mut o = RaOutput { allocs, edits: edits.clone(), num_spill_slots: 2, ..Default::default() };
    forward_reloads(&f, &env(5), &mut o);
    assert_eq!(o.edits, edits);
}

/// `color_spill_slots` on `edits` (of a function with `slots` slots).
fn colored(f: &RaFunc, allocs: &[PReg], edits: Vec<Edit>, slots: u32) -> RaOutput {
    let mut o = RaOutput { allocs: allocs.to_vec(), edits, num_spill_slots: slots, ..Default::default() };
    color_spill_slots(f, &env(4), &[], &mut o);
    o
}

#[test]
fn spill_slots_share_places_unless_both_are_needed() {
    // One block of eight instructions; every gap can hold moves.
    let (f, allocs) = edit_func(&[(&[N; 8], &[])]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (r, s) = (|n| Loc::Reg(PReg(n)), Loc::Stack);
    // Only unused slots: the area goes away.
    let o = colored(&f, &allocs, vec![mv(0, r(0), r(1))], 5);
    assert_eq!((o.num_spill_slots, o.edits), (0, vec![mv(0, r(0), r(1))]));
    // Slot 3, then slot 7, then 3 again: one place.
    let seq = |a, b| vec![mv(0, r(0), s(a)), mv(1, s(a), r(1)), mv(2, r(1), s(b)), mv(3, s(b), r(2)), mv(4, r(2), s(a)), mv(5, s(a), r(0))];
    let o = colored(&f, &allocs, seq(3, 7), 8);
    assert_eq!((o.num_spill_slots, o.edits), (1, seq(0, 0)));
    // Slot 3 is read again after slot 7 is written: two places.
    let mut both = seq(3, 7);
    both[4].to = s(5);
    let o = colored(&f, &allocs, both, 8);
    assert_eq!(o.num_spill_slots, 2);
    assert_ne!(o.edits[2].to, o.edits[4].from);
    // A read before a write in one gap frees the place; the order is kept.
    let o = colored(&f, &allocs, vec![mv(0, r(0), s(1)), mv(1, s(1), r(2)), mv(1, r(3), s(4)), mv(2, s(4), r(0))], 6);
    assert_eq!((o.num_spill_slots, o.edits[1], o.edits[2]), (1, mv(1, s(0), r(2)), mv(1, r(3), s(0))));
    // A store nothing reads still must not write into a slot in use.
    let o = colored(&f, &allocs, vec![mv(0, r(0), s(0)), mv(1, r(1), s(1)), mv(2, s(0), r(0))], 2);
    assert_eq!(o.num_spill_slots, 2);
    // A move from slot to slot disappears when they get one place, and
    // stays when the first is written while the second is in use.
    let o = colored(&f, &allocs, vec![mv(0, r(0), s(1)), mv(1, s(1), s(3)), mv(2, s(3), r(0)), mv(3, s(1), r(0))], 4);
    assert_eq!((o.num_spill_slots, o.edits.len()), (1, 3));
    let o = colored(&f, &allocs, vec![mv(0, r(0), s(1)), mv(1, s(1), s(3)), mv(2, r(1), s(1)), mv(3, s(3), r(0)), mv(4, s(1), r(0))], 4);
    assert_eq!((o.num_spill_slots, o.edits.len()), (2, 5));
}

#[test]
fn spill_slot_places_keep_pairs_and_vector_alignment() {
    let (f, allocs) = edit_func(&[(&[N; 6], &[])]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let wide = |gap, from, to| Edit { gap, from, to, class: RegClass::Vector };
    let (r, s) = (|n| Loc::Reg(PReg(n)), Loc::Stack);
    // Slots 2 and 9 are stored and reloaded together: neighbours, and the
    // moves in the order of their places.
    let o = colored(
        &f,
        &allocs,
        vec![mv(0, r(5), s(6)), mv(1, r(0), s(9)), mv(1, r(1), s(2)), mv(3, s(2), r(1)), mv(3, s(9), r(0)), mv(4, s(6), r(5))],
        10,
    );
    assert_eq!(o.num_spill_slots, 3);
    let slots: Vec<u32> = o.edits.iter().map(|e| if let (Loc::Stack(x), _) | (_, Loc::Stack(x)) = (e.from, e.to) { x } else { unreachable!() }).collect();
    assert_eq!(slots[1] + 1, slots[2]);
    assert_eq!(slots[3] + 1, slots[4]);
    // 16-byte slots start at even places, and two of them share one.
    let v = |n| Loc::Reg(PReg(FB + n));
    let o = colored(
        &f,
        &allocs,
        vec![wide(0, v(0), s(2)), mv(0, r(0), s(7)), wide(1, s(2), v(0)), wide(2, v(1), s(4)), wide(3, s(4), v(1)), mv(4, s(7), r(0))],
        8,
    );
    assert_eq!(o.num_spill_slots, 4);
    assert_eq!(o.edits[0].to, s(2));
    assert_eq!(o.edits[3].to, s(2));
    assert_eq!(o.edits[1].to, s(0));
}

#[test]
fn spill_slots_live_around_a_loop_or_on_an_unwind_edge_keep_their_place() {
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (r, s) = (|n| Loc::Reg(PReg(n)), Loc::Stack);
    // B0: [store s0]; jump B1
    // B1: [reload s0]; [store s1]; [reload s1]; brif B2, B3
    // B2: jump B1          B3: ret
    let j: &[(Option<u8>, &[u8])] = &[(None, &[])];
    let (f, allocs) = edit_func(&[(j, &[1]), (&[N; 4], &[2, 3]), (j, &[1]), (j, &[])]);
    let edits = vec![mv(0, r(0), s(0)), mv(1, s(0), r(0)), mv(2, r(1), s(1)), mv(3, s(1), r(1))];
    assert_eq!(colored(&f, &allocs, edits.clone(), 2).num_spill_slots, 2);
    // Without the way back, the reload of s0 is the last.
    let (f, allocs) = edit_func(&[(j, &[1]), (&[N; 4], &[2, 3]), (j, &[3]), (j, &[])]);
    assert_eq!(colored(&f, &allocs, edits, 2).num_spill_slots, 1);

    // B0: [store s0]; [store s1]; [reload s1]; call; [store s0]; invoke B1, B2
    // B1: ret                  B2: [reload s0]; ret
    // The store after the call is not made when it unwinds: s0 is needed
    // from the first one on.
    let (mut f, allocs) = edit_func(&[(&[(None, &[]), (None, &[]), (None, &[0]), (None, &[])], &[1, 2]), (j, &[]), (j, &[])]);
    let edits = vec![mv(0, r(3), s(0)), mv(1, r(1), s(1)), mv(2, s(1), r(1)), mv(3, r(4), s(0)), mv(5, s(0), r(1))];
    assert_eq!(colored(&f, &allocs, edits.clone(), 2).num_spill_slots, 1);
    f.insts[3].flags = INST_UNWINDS;
    assert_eq!(colored(&f, &allocs, edits, 2).num_spill_slots, 2);
}

#[test]
fn slots_of_calls_in_a_row_share_the_frame() {
    // Each call finds two values live, and no two calls the same ones:
    // two places do for all six.
    let mut f = RaFunc::default();
    let e = RegEnv {
        allocatable: [(0..4).map(PReg).collect(), vec![]],
        callee_saved: PRegSet::EMPTY,
        partially_saved: PRegSet::EMPTY,
        vector_units: 2,
    };
    let c = f.add_clobber_set((0..4).fold(PRegSet::EMPTY, |s, r| s.with(PReg(r))));
    f.begin_block();
    for _ in 0..3 {
        let (a, b) = (f.new_vreg(RegClass::Int).into(), f.new_vreg(RegClass::Int).into());
        copy_test_inst(&mut f, &[(a, OperandKind::Def), (b, OperandKind::Def)], 0, NO_CLOBBER);
        copy_test_inst(&mut f, &[], 0, c);
        copy_test_inst(&mut f, &[(a, OperandKind::Use), (b, OperandKind::Use)], 0, NO_CLOBBER);
    }
    let mut o = RaOutput::default();
    RegAllocator::new().run(&f, &e, &mut o).unwrap();
    assert_eq!(o.num_spill_slots, 2, "{:?}", o.edits);
}

/// The loop each block is in, as (first, last) of the innermost one.
fn loops_of(succs: &[&[u32]]) -> Vec<Option<(u32, u32)>> {
    let mut f = RaFunc::default();
    let mut ra = RegAllocator::new();
    for s in succs {
        f.begin_block();
        f.add_inst(0, 0, NO_CLOBBER);
        s.iter().for_each(|&x| f.add_succ(x));
    }
    ra.pred_start.push(0);
    for b in 0..succs.len() as u32 {
        ra.preds.extend((0..succs.len() as u32).filter(|&p| succs[p as usize].contains(&b)));
        ra.pred_start.push(ra.preds.len() as u32);
    }
    let env = RegEnv { allocatable: [vec![], vec![]], callee_saved: PRegSet::EMPTY, partially_saved: PRegSet::EMPTY, vector_units: 2 };
    ra.find_loops(&f, &env);
    (0..succs.len()).map(|b| Some(ra.loop_inner[b]).filter(|&h| h != NONE).map(|h| (h, ra.loop_end[h as usize]))).collect()
}

#[test]
fn rarely_run_blocks_at_the_end_do_not_make_loops() {
    // B4, at the end, jumps back to the code it left.
    assert_eq!(loops_of(&[&[1, 4], &[2], &[3], &[], &[2]]), [None; 5]);
    // The same in a loop (B1 to B3): the loop ends at its own jump back.
    let l = Some((1, 3));
    assert_eq!(loops_of(&[&[1], &[2, 5], &[3], &[1, 4], &[], &[2]]), [None, l, l, l, None, None]);
    // One goes around again: the loop still ends at the last jump back of
    // the blocks before the rarely run ones.
    let got = loops_of(&[&[1], &[2, 5], &[3], &[1, 4], &[], &[6, 7], &[2], &[1]]);
    assert_eq!(got, [None, l, l, l, None, None, None, None]);
    // Into a loop, from before it.
    let l = Some((2, 3));
    assert_eq!(loops_of(&[&[1, 5], &[2], &[3, 4], &[2], &[], &[2]]), [None, None, l, l, None, None]);
    // A loop among the rarely run blocks is one.
    let l = Some((3, 5));
    assert_eq!(loops_of(&[&[1, 3], &[2], &[], &[4], &[5, 6], &[3], &[1]]), [None, None, None, l, l, l, None]);
    // The only way around a loop, whatever is done out of line elsewhere.
    let l = Some((2, 5));
    assert_eq!(loops_of(&[&[1, 6], &[2], &[3, 4], &[5], &[5], &[2, 7], &[1], &[]]), [None, None, l, l, l, l, None, None]);
}

#[test]
fn loops_laid_out_below_their_body_are_loops() {
    // B0 jumps to the test B3, which goes back to the body.
    let l = Some((1, 3));
    assert_eq!(loops_of(&[&[3], &[2], &[3], &[1, 4], &[]]), [None, l, l, l, None]);
    // With a rarely run block that goes back into the body.
    assert_eq!(loops_of(&[&[3], &[2, 5], &[3], &[1, 4], &[], &[2]]), [None, l, l, l, None, None]);
    // Through an edge block after the test.
    let l = Some((1, 4));
    assert_eq!(loops_of(&[&[3], &[2], &[3], &[4, 5], &[1], &[]]), [None, l, l, l, l, None]);
}

/// `forward_reloads` on `edits`.
fn forwarded(f: &RaFunc, e: &RegEnv, allocs: &[PReg], edits: Vec<Edit>) -> Vec<Edit> {
    let mut o = RaOutput { allocs: allocs.to_vec(), edits, ..Default::default() };
    forward_reloads(f, e, &mut o);
    o.edits
}

#[test]
fn values_already_in_the_register_are_not_moved_there() {
    let (f, allocs) = edit_func(&[(&[N; 6], &[])]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (r, s) = (|n| Loc::Reg(PReg(n)), Loc::Stack);
    let e = env(6);
    // Two registers mirror slot 0: a reload into the second is nothing
    // (and not a move from the first), nor is a move between them.
    let first = [mv(0, r(1), s(0)), mv(1, r(1), r(2))];
    let mut edits = first.to_vec();
    edits.extend([mv(2, s(0), r(2)), mv(3, r(2), r(1))]);
    assert_eq!(forwarded(&f, &e, &allocs, edits), first);
    // A register that mirrors two slots hands on both.
    let first = [mv(0, r(1), s(0)), mv(1, r(1), s(1)), mv(2, r(1), r(2))];
    let mut edits = first.to_vec();
    edits.extend([mv(3, s(0), r(2)), mv(4, s(1), r(2))]);
    assert_eq!(forwarded(&f, &e, &allocs, edits), first);
}

#[test]
fn constants_still_in_their_register_are_not_loaded_again() {
    // B0: v0 = const (p3); brif B1, B2     B1: ..; jump B3
    // B2: v1 = .. (p3); jump B3            B3: ..; call (clobbers p3); ..
    let (mut f, allocs) = edit_func(&[(&[(Some(3), &[]), N], &[1, 2]), (&[N, N], &[3]), (&[(Some(3), &[]), N], &[3]), (&[N, (None, &[3]), N], &[])]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (r3, c) = (Loc::Reg(PReg(3)), Loc::Remat(0));
    f.remat = vec![true, false];
    let e = env(5);
    // In B0 and B1 the definition is still there; B2 wrote the register,
    // so B3 cannot know; the second load of B3 finds it, the one after the
    // call does not.
    let edits = vec![mv(1, c, r3), mv(3, c, r3), mv(6, c, r3), mv(7, c, r3), mv(8, c, r3)];
    assert_eq!(forwarded(&f, &e, &allocs, edits), [mv(6, c, r3), mv(8, c, r3)]);
    // Another register, or another width, is another matter.
    let other = vec![mv(1, c, Loc::Reg(PReg(4))), Edit { gap: 3, from: c, to: r3, class: RegClass::Float }];
    assert_eq!(forwarded(&f, &e, &allocs, other.clone()), other);
}

#[test]
fn calls_keep_scalars_in_partially_saved_registers() {
    // [store p64 -> s0]; call; [reload s0 -> p64]
    let (f, allocs) = edit_func(&[(&[N, (None, &[0]), N], &[])]);
    let mut e = env(5);
    e.partially_saved.insert(PReg(FB));
    let v = Loc::Reg(PReg(FB));
    for (class, gone) in [(RegClass::Float, true), (RegClass::Vector, false)] {
        let edits = vec![Edit { gap: 0, from: v, to: Loc::Stack(0), class }, Edit { gap: 2, from: Loc::Stack(0), to: v, class }];
        assert_eq!(forwarded(&f, &e, &allocs, edits).len(), if gone { 1 } else { 2 });
    }
    // The store of such a value moves past the call to the way that reads
    // it; that of a vector stays.
    let (f, allocs) = edit_func(&[(&[N, (None, &[0]), N], &[1, 2]), (&[N, N], &[3]), (&[N], &[3]), (&[N], &[])]);
    for (class, gap) in [(RegClass::Float, 3), (RegClass::Vector, 1)] {
        let edits = vec![Edit { gap: 1, from: v, to: Loc::Stack(0), class }, Edit { gap: 4, from: Loc::Stack(0), to: v, class }];
        let mut o = RaOutput { allocs: allocs.clone(), edits, num_spill_slots: 2, ..Default::default() };
        sink_spill_stores(&f, &e, &mut o);
        assert_eq!(o.edits[0].gap, gap, "{class:?}");
    }
}

/// A block of a hand-written test program: parameters, instructions (with
/// their instruction flags), successors and arguments.
struct TBlock {
    params: Vec<VReg>,
    insts: Vec<(TI, u8)>,
    succs: Vec<u32>,
    args: Vec<VReg>,
}

fn blk(params: &[VReg], insts: Vec<(TI, u8)>, succs: &[u32], args: &[VReg]) -> TBlock {
    TBlock { params: params.to_vec(), insts, succs: succs.to_vec(), args: args.to_vec() }
}

/// Vregs `0..n` of a program built by [`build`].
fn vregs(n: u32) -> Vec<VReg> {
    (0..n).map(VReg).collect()
}

/// A program over `nv` integer vregs, for [`env`]`(nregs)`.
fn build(nv: usize, nregs: usize, blocks: Vec<TBlock>) -> Prog {
    let mut f = RaFunc::default();
    for _ in 0..nv {
        f.new_vreg(RegClass::Int);
    }
    let mut insts = Vec::new();
    let caller = (0..nregs as u8 - 2).fold(PRegSet::EMPTY, |s, r| s.with(PReg(r)));
    for b in blocks {
        f.begin_block();
        for p in b.params {
            f.add_param(p);
        }
        for (t, flags) in b.insts {
            let s = f.operands.len() as u32;
            let mut clob = NO_CLOBBER;
            match &t {
                TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
                TI::AddImm(d, a, _) => {
                    f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                    f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                }
                TI::Op(d, a, x, _) => {
                    f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                    f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                    f.operands.push(Operand::new(Reg::vreg(*x), OperandKind::Use));
                }
                TI::Mov(d, a) => {
                    f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                    f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                }
                TI::Out(a) | TI::CondBr(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
                TI::Call => clob = f.add_clobber_set(caller),
                TI::CallR(a) => {
                    f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                    clob = f.add_clobber_set(caller);
                }
                TI::Jump | TI::Ret => {}
                other => panic!("not supported here: {other:?}"),
            }
            f.add_inst(s, flags, clob);
            insts.push(t);
        }
        for s in b.succs {
            f.add_succ(s);
        }
        for a in b.args {
            f.add_arg(a);
        }
    }
    Prog { f, insts }
}

/// Runs the allocator on `p` and checks the result against the reference
/// interpreter.
fn alloc_checked(p: &Prog, e: &RegEnv) -> RaOutput {
    let mut ra = RegAllocator::new();
    let mut o = RaOutput::default();
    ra.run(&p.f, e, &mut o).unwrap();
    assert_eq!(run_alloc(p, &o, e, 7), run_ref(p), "edits {:?}\n{}", o.edits, ra.dump());
    o
}

/// The moves before the terminator of block `b`, and whether one goes
/// through the scratch location.
fn moves_before_jump(p: &Prog, o: &RaOutput, b: usize) -> (usize, bool) {
    let gap = p.f.blocks[b].inst_end - 1;
    let at: Vec<&Edit> = o.edits.iter().filter(|e| e.gap == gap).collect();
    (at.len(), at.iter().any(|e| e.from == Loc::Scratch || e.to == Loc::Scratch))
}

/// `x, y = y, x op y` around a loop of `n` turns, `x` printed at the end.
///
/// B0: x = 0; y = 1; n; m1 = -1; jump B1(x, y, n)
/// B1(px, py, i): brif i, B2, B3
/// B2: t = px op py; i2 = i + m1; jump B1(py, t, i2)
/// B3: out px; ret
fn swap_loop(op: u8, flags: u8, n: u64, nregs: usize) -> Prog {
    let v = vregs(9);
    let (x, y, k, m1, px, py, i, t, i2) = (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
    build(9, nregs, vec![
        blk(&[], vec![(TI::Const(x, 0), 0), (TI::Const(y, 1), 0), (TI::Const(k, n), 0), (TI::Const(m1, u64::MAX), 0), (TI::Jump, 0)], &[1], &[x, y, k]),
        blk(&[px, py, i], vec![(TI::CondBr(i), 0)], &[2, 3], &[]),
        blk(&[], vec![(TI::Op(t, px, py, op), flags), (TI::Op(i2, i, m1, 0), 0), (TI::Jump, 0)], &[1], &[py, t, i2]),
        blk(&[], vec![(TI::Out(px), 0), (TI::Ret, 0)], &[], &[]),
    ])
}

#[test]
fn loop_swap_closes_no_move_cycle() {
    // The new value must not take `px`'s register (free from its last
    // read to the back edge), or the back edge swaps two registers through
    // the scratch: three moves instead of two.
    let fib = swap_loop(0, 0, 9, 8);
    assert_eq!(run_ref(&fib), vec![34]);
    for op in 0..4 {
        for flags in [0, INST_REUSE_HINT, INST_REUSE_HINT | INST_REUSE_COMMUTES] {
            for nregs in 5..9 {
                let p = swap_loop(op, flags, 9, nregs);
                let o = alloc_checked(&p, &env(nregs));
                let (moves, scratch) = moves_before_jump(&p, &o, 2);
                // A two-address op whose result shares no register with an
                // input it may reuse costs a copy first: taking `px`'s
                // register for it then saves as much as the cycle costs.
                let op_regs = &o.allocs[p.f.insts[p.f.blocks[2].inst_start as usize].op_start as usize..][..3];
                let copy = flags & INST_REUSE_HINT != 0
                    && op_regs[0] != op_regs[1]
                    && !(flags & INST_REUSE_COMMUTES != 0 && op_regs[0] == op_regs[2]);
                let cost = moves + usize::from(copy);
                let best = if flags == 0 { 2 } else { 3 };
                assert!(cost <= best && (!scratch || flags != 0), "op {op} flags {flags} nregs {nregs}: {:?}", o.edits);
            }
        }
    }
}

#[test]
fn commuting_result_takes_the_register_of_its_dying_input() {
    // c = 1; x = 5; y = 7; out c; z = x op y; out z; out x
    // `x` lives on, `y` dies at the op: a commuting two-address op writes
    // `z` over `y` (`op y, x`) instead of copying `x` first. Register 0,
    // free since `out c`, comes first in the allocation order.
    let v = vregs(4);
    let (c, x, y, z) = (v[0], v[1], v[2], v[3]);
    let prog = |flags| {
        build(4, 6, vec![blk(
            &[],
            vec![
                (TI::Const(c, 1), 0),
                (TI::Const(x, 5), 0),
                (TI::Const(y, 7), 0),
                (TI::Out(c), 0),
                (TI::Op(z, x, y, 0), flags),
                (TI::Out(z), 0),
                (TI::Out(x), 0),
                (TI::Ret, 0),
            ],
            &[],
            &[],
        )])
    };
    let reg = |p: &Prog, o: &RaOutput, i: usize, k: usize| o.allocs[p.f.insts[i].op_start as usize + k];
    let p = prog(INST_REUSE_HINT | INST_REUSE_COMMUTES);
    let o = alloc_checked(&p, &env(6));
    assert!(o.edits.is_empty(), "{:?}", o.edits);
    assert_eq!(reg(&p, &o, 4, 0), reg(&p, &o, 4, 2), "allocs {:?}", o.allocs);
    // Without the commuting flag, `y`'s register is not preferred.
    let p = prog(INST_REUSE_HINT);
    let o = alloc_checked(&p, &env(6));
    assert_ne!(reg(&p, &o, 4, 0), reg(&p, &o, 4, 1), "allocs {:?}", o.allocs);
}

#[test]
fn loop_parameters_follow_their_hottest_copies() {
    // A value carried around a loop with a call in it, copied to a new
    // vreg on the back edge: the copy, the parameter and the argument
    // share one register, so neither the back edge nor the copy moves
    // anything.
    //
    // B0: s = 3; n = 6; m1 = -1; jump B1(s, n)
    // B1(ps, i): call; brif i, B2, B3
    // B2: c = ps (move); s2 = c op i; i2 = i + m1; jump B1(s2, i2)
    // B3: out ps; ret
    let v = vregs(9);
    let (s, n, m1, ps, i, c, s2, i2) = (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    let p = |nregs| build(9, nregs, vec![
        blk(&[], vec![(TI::Const(s, 3), 0), (TI::Const(n, 6), 0), (TI::Const(m1, u64::MAX), 0), (TI::Jump, 0)], &[1], &[s, n]),
        blk(&[ps, i], vec![(TI::Call, 0), (TI::CondBr(i), 0)], &[2, 3], &[]),
        blk(&[], vec![(TI::Mov(c, ps), INST_IS_MOVE), (TI::Op(s2, c, i, 1), INST_REUSE_HINT), (TI::Op(i2, i, m1, 0), 0), (TI::Jump, 0)], &[1], &[s2, i2]),
        blk(&[], vec![(TI::Out(ps), 0), (TI::Ret, 0)], &[], &[]),
    ]);
    for nregs in 7..9 {
        let p = p(nregs);
        let o = alloc_checked(&p, &env(nregs));
        let (moves, _) = moves_before_jump(&p, &o, 2);
        assert_eq!(moves, 0, "nregs {nregs}: {:?}", o.edits);
    }
}

#[test]
fn reloads_moved_to_several_predecessors_stay_in_gap_order() {
    // B0: v (p3); v (p4); [store p3 -> s0, p4 -> s2]; brif B1, B5
    // B1: v (p3); v (p4); jump B3      no moves of its own: needs both reloads
    // B2: v (p3); v (p4); jump B3      likewise
    // B3: [reload s0 -> p3, s2 -> p4]; ..; ret
    // B4: jump B3                      p3 and p4 still mirror the slots
    // B5: brif B2, B4
    // B1 and B2 both get their reloads at the same index of `edits`: they
    // must come out by gap, B1's before B2's.
    let j: &[(Option<u8>, &[u8])] = &[(None, &[])];
    let two: &[(Option<u8>, &[u8])] = &[(Some(3), &[]), (Some(4), &[]), (None, &[])];
    let (f, allocs) = edit_func(&[(two, &[1, 5]), (two, &[3]), (two, &[3]), (&[(None, &[]), (None, &[])], &[]), (j, &[3]), (j, &[2, 4])]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (p3, p4, s0, s2) = (Loc::Reg(PReg(3)), Loc::Reg(PReg(4)), Loc::Stack(0), Loc::Stack(2));
    let edits = vec![mv(2, p3, s0), mv(2, p4, s2), mv(9, s0, p3), mv(9, s2, p4)];
    let mut o = RaOutput { allocs, edits, num_spill_slots: 3, ..Default::default() };
    forward_reloads(&f, &env(6), &mut o);
    let reloads = [mv(5, s0, p3), mv(5, s2, p4), mv(8, s0, p3), mv(8, s2, p4)];
    assert_eq!(o.edits[2..], reloads);
    assert!(o.edits.is_sorted_by_key(|e| e.gap));
    // The passes after it find each block's moves by gap.
    sink_spill_stores(&f, &env(6), &mut o);
    assert_eq!(o.edits[2..], reloads);
}

#[test]
fn reloads_after_a_loop_test_move_to_the_way_back_from_a_call() {
    // B0: v (p3); v (p4); [store p3 -> s0, p4 -> s1]; jump B1
    // B1: ..; brif B2, B5          h: the loop test, touches neither
    // B2: [reload s0 -> p3, s1 -> p4]; ..; brif B3, B4     c: only B1 enters
    // B3: call (clobbers p3, p4); jump B1    the rare way around
    // B4: ..; jump B1                         p3 and p4 still mirror the slots
    // B5: ret                                 colder, reads neither
    // The reloads of every turn go to the end of B3 (its jump is
    // instruction 8): wave27_regalloc_chain_hoist.lean, `hoist_refines`.
    let j: &[(Option<u8>, &[u8])] = &[(None, &[])];
    let nn: &[(Option<u8>, &[u8])] = &[(None, &[]), (None, &[])];
    let blocks = |h: &'static [(Option<u8>, &'static [u8])]| -> Vec<EditTestBlock<'static>> {
        vec![
            (&[(Some(3), &[]), (Some(4), &[]), (None, &[])], &[1]),
            (h, &[2, 5]),
            (&[(None, &[]), (None, &[])], &[3, 4]),
            (&[(None, &[3, 4]), (None, &[])], &[1]),
            (&[(None, &[]), (None, &[])], &[1]),
            (&[(None, &[])], &[]),
        ]
    };
    let (f, allocs) = edit_func(&blocks(nn));
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (p3, p4, s0, s1, s2) = (Loc::Reg(PReg(3)), Loc::Reg(PReg(4)), Loc::Stack(0), Loc::Stack(1), Loc::Stack(2));
    let edits = vec![mv(2, p3, s0), mv(2, p4, s1), mv(5, s0, p3), mv(5, s1, p4)];
    let weights: &[u32] = &[1, 4, 4, 4, 4, 1];
    let run = |f: &RaFunc, allocs: &[PReg], edits: Vec<Edit>, w: Option<&[u32]>, pairs: bool| {
        let mut o = RaOutput { allocs: allocs.to_vec(), edits, num_spill_slots: 3, ..Default::default() };
        forward_reloads_weighted(f, &env(5), w, pairs, &mut o);
        assert!(o.edits.is_sorted_by_key(|e| e.gap));
        o.edits
    };
    assert_eq!(run(&f, &allocs, edits.clone(), Some(weights), false), [mv(2, p3, s0), mv(2, p4, s1), mv(8, s0, p3), mv(8, s1, p4)]);
    // Without weights there is no chain step; where loads pair, half of an
    // `ldp` is no gain.
    assert_eq!(run(&f, &allocs, edits.clone(), None, false), edits);
    assert_eq!(run(&f, &allocs, edits.clone(), Some(weights), true), edits);
    // B5 reads p3 (stores it): p3 is live at the start of B1, and its reload
    // stays in B2 (the guard of `insert_refines`).
    let mut live = edits.clone();
    live.push(mv(11, p3, s2));
    assert_eq!(run(&f, &allocs, live, Some(weights), false), [mv(2, p3, s0), mv(2, p4, s1), mv(5, s0, p3), mv(8, s1, p4), mv(11, p3, s2)]);
    // B1 writes p3: a reload before it gains nothing.
    let (f3, allocs3) = edit_func(&blocks(&[(Some(3), &[]), (None, &[])]));
    assert_eq!(run(&f3, &allocs3, edits.clone(), Some(weights), false), [mv(2, p3, s0), mv(2, p4, s1), mv(5, s0, p3), mv(8, s1, p4)]);
    // B2 is the way back itself and calls after its reload: it would take
    // the reload itself, which gains nothing.
    // B0: v (p3); [store p3 -> s0]; jump B1    B1: ..; brif B2, B3
    // B2: [reload s0 -> p3]; call; jump B1    B3: ret
    let (f4, allocs4) = edit_func(&[(&[(Some(3), &[]), (None, &[])], &[1]), (nn, &[2, 3]), (&[(None, &[3]), (None, &[])], &[1]), (j, &[])]);
    let edits4 = vec![mv(1, p3, s0), mv(4, s0, p3)];
    assert_eq!(run(&f4, &allocs4, edits4.clone(), Some(&[1, 4, 4, 1]), false), edits4);
}

/// An instruction of [`use_func`]: the register it defines, the registers
/// it reads and the registers it clobbers.
type UseInst<'a> = (Option<u8>, &'a [u8], &'a [u8]);
type UseBlock<'a> = (&'a [UseInst<'a>], &'a [u32]);

/// A function whose instructions read and define integer registers;
/// instruction `k` is the `k`-th of all blocks in order.
fn use_func(blocks: &[UseBlock<'_>]) -> (RaFunc, Vec<PReg>) {
    let mut f = RaFunc::default();
    let mut allocs = Vec::new();
    for (insts, succs) in blocks {
        f.begin_block();
        for &(def, uses, clobbers) in insts.iter() {
            let s = f.operands.len() as u32;
            for &u in uses {
                let v = f.new_vreg(RegClass::Int);
                f.operands.push(Operand::new(Reg::vreg(v), OperandKind::Use));
                allocs.push(PReg(u));
            }
            if let Some(p) = def {
                let v = f.new_vreg(RegClass::Int);
                f.operands.push(Operand::new(Reg::vreg(v), OperandKind::Def));
                allocs.push(PReg(p));
            }
            let c = if clobbers.is_empty() {
                NO_CLOBBER
            } else {
                let mut set = PRegSet::EMPTY;
                clobbers.iter().for_each(|&r| set.insert(PReg(r)));
                f.add_clobber_set(set)
            };
            f.add_inst(s, 0, c);
        }
        succs.iter().for_each(|&s| f.add_succ(s));
    }
    (f, allocs)
}

/// What the instructions of `f` read along the blocks of `path`, with the
/// moves `edits`: each register and slot starts with a value of its own,
/// and each definition or clobber writes a new one.
fn observe(f: &RaFunc, allocs: &[PReg], edits: &[Edit], path: &[usize]) -> Vec<u64> {
    let mut regs: Vec<u64> = (0..128).map(|r| 1000 + r).collect();
    let mut slots: Vec<u64> = (0..64).map(|s| 5000 + s).collect();
    let mut fresh = 100_000u64;
    let mut seen = Vec::new();
    let apply = |e: &Edit, regs: &mut Vec<u64>, slots: &mut Vec<u64>| {
        let v = match e.from {
            Loc::Reg(r) => regs[r.0 as usize],
            Loc::Stack(s) => slots[s as usize],
            other => panic!("{other:?}"),
        };
        match e.to {
            Loc::Reg(r) => regs[r.0 as usize] = v,
            Loc::Stack(s) => slots[s as usize] = v,
            other => panic!("{other:?}"),
        }
    };
    let last = f.blocks.len() - 1;
    for (n, &b) in path.iter().enumerate() {
        if n > 0 {
            assert!(f.block_succs(path[n - 1]).contains(&(b as u32)), "no edge {} -> {b}", path[n - 1]);
        }
        let blk = f.blocks[b];
        let mut ei = edits.partition_point(|e| e.gap < blk.inst_start);
        for i in blk.inst_start..blk.inst_end {
            while ei < edits.len() && edits[ei].gap == i {
                apply(&edits[ei], &mut regs, &mut slots);
                ei += 1;
            }
            let inst = &f.insts[i as usize];
            let ops = inst.op_start as usize..inst.op_start as usize + inst.op_len as usize;
            for k in ops.clone() {
                if f.operands[k].kind == OperandKind::Use {
                    seen.push(regs[allocs[k].0 as usize]);
                }
            }
            if inst.clobber != NO_CLOBBER {
                for r in 0..128u8 {
                    if f.clobbers[inst.clobber as usize].contains(PReg(r)) {
                        fresh += 1;
                        regs[r as usize] = fresh;
                    }
                }
            }
            for k in ops {
                if f.operands[k].kind != OperandKind::Use {
                    fresh += 1;
                    regs[allocs[k].0 as usize] = fresh;
                }
            }
        }
        if b == last {
            while ei < edits.len() {
                apply(&edits[ei], &mut regs, &mut slots);
                ei += 1;
            }
        }
    }
    seen
}

/// The predecessors of every block, as [`forward_reloads_weighted`] finds them.
fn predecessor_lists(f: &RaFunc) -> (Vec<u32>, Vec<u32>) {
    let nb = f.blocks.len();
    let mut offsets: Vec<u32> = vec![0; nb + 1];
    for &s in &f.succs {
        offsets[s as usize + 1] += 1;
    }
    for b in 0..nb {
        offsets[b + 1] += offsets[b];
    }
    let mut blocks: Vec<u32> = vec![0; f.succs.len()];
    let mut fill = offsets.clone();
    for b in 0..nb {
        for &s in f.block_succs(b) {
            blocks[fill[s as usize] as usize] = b as u32;
            fill[s as usize] += 1;
        }
    }
    (blocks, offsets)
}

/// `forward_reloads` with block weights and no load pairing; the result
/// reads what the moves `edits` read on every way in `paths`.
fn forwarded_same(f: &RaFunc, allocs: &[PReg], edits: &[Edit], weights: &[u32], paths: &[&[usize]]) -> Vec<Edit> {
    let mut o = RaOutput { allocs: allocs.to_vec(), edits: edits.to_vec(), num_spill_slots: 4, ..Default::default() };
    forward_reloads_weighted(f, &env(6), Some(weights), false, &mut o);
    assert!(o.edits.is_sorted_by_key(|e| e.gap));
    for path in paths {
        assert_eq!(observe(f, allocs, &o.edits, path), observe(f, allocs, edits, path), "path {path:?}: {:?}", o.edits);
    }
    o.edits
}

#[test]
fn a_redundant_reload_keeps_the_other_slots_its_register_mirrors() {
    // B0: v (p3); [store p3 -> s0, p3 -> s1]; brif B1, B2
    // B1: [reload sX -> p3]; use p3; jump B3
    // B2: v (p3); jump B3              p3 mirrors neither slot
    // B3: brif B4, B5                  h
    // B4: [reload s1 -> p3]; use p3; ret     c
    // B5: ret
    // With X = 0 the reload in B1 is redundant: B1 ends with p3 still
    // mirroring s1 (wave27_regalloc_chain_hoist.lean, `vec_redundant_reload`:
    // `transR` keeps it, the old `trans0` did not), so only B2 takes the
    // reload of B4, which the forward pass then drops (`hoist_refines`).
    let n: UseInst = (None, &[], &[]);
    let u3: UseInst = (None, &[3], &[]);
    let d3: UseInst = (Some(3), &[], &[]);
    let (f, allocs) = use_func(&[(&[d3, n], &[1, 2]), (&[u3, n], &[3]), (&[d3, n], &[3]), (&[n], &[4, 5]), (&[u3, n], &[]), (&[n], &[])]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (p3, s0, s1, s2) = (Loc::Reg(PReg(3)), Loc::Stack(0), Loc::Stack(1), Loc::Stack(2));
    let weights: &[u32] = &[1, 1, 1, 4, 4, 1];
    let paths: &[&[usize]] = &[&[0, 1, 3, 4], &[0, 2, 3, 4], &[0, 1, 3, 5], &[0, 2, 3, 5]];
    let edits = vec![mv(1, p3, s0), mv(1, p3, s1), mv(2, s0, p3), mv(7, s1, p3)];
    // What the mirror analysis has B1 end with.
    let (pb, po) = predecessor_lists(&f);
    let preds = BlockPredecessors { blocks: &pb, offsets: &po };
    let ranges = block_edits(&f, &edits);
    let mut outs = Vec::new();
    mirrors_at_block_starts(&f, &env(6), &allocs, &[], &[], &edits, &ranges, preds, &mut outs).unwrap();
    let b1 = outs[1].as_ref().unwrap();
    assert!(b1.contains(&(PReg(3), 0, RegClass::Int)) && b1.contains(&(PReg(3), 1, RegClass::Int)), "{:?}", b1.list);
    assert_eq!(forwarded_same(&f, &allocs, &edits, weights, paths), [mv(1, p3, s0), mv(1, p3, s1), mv(5, s1, p3)]);
    // With X = 2 it is not: p3 then mirrors s2 only, no predecessor of B3
    // has the fact and nothing moves.
    let edits = vec![mv(1, p3, s0), mv(1, p3, s1), mv(2, s2, p3), mv(7, s1, p3)];
    assert_eq!(forwarded_same(&f, &allocs, &edits, weights, paths), edits);
}

#[test]
fn the_forward_walk_refuses_facts_a_predecessor_does_not_end_with() {
    // As above (X = 0), with B4 said to start with p3 mirroring s1: B3, its
    // only predecessor, does not end so (B2 wrote p3). The walk checks what
    // each block starts with (`forward_refines`, `FwdCert.meet`) and refuses.
    let n: UseInst = (None, &[], &[]);
    let u3: UseInst = (None, &[3], &[]);
    let d3: UseInst = (Some(3), &[], &[]);
    let (f, allocs) = use_func(&[(&[d3, n], &[1, 2]), (&[u3, n], &[3]), (&[d3, n], &[3]), (&[n], &[4, 5]), (&[u3, n], &[]), (&[n], &[])]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (p3, s0, s1) = (Loc::Reg(PReg(3)), Loc::Stack(0), Loc::Stack(1));
    let edits = vec![mv(1, p3, s0), mv(1, p3, s1), mv(2, s0, p3), mv(7, s1, p3)];
    let (pb, po) = predecessor_lists(&f);
    let preds = BlockPredecessors { blocks: &pb, offsets: &po };
    let ranges = block_edits(&f, &edits);
    let mut ins = vec![Holds::new(); f.blocks.len()];
    add_hold(&mut ins[4], (PReg(3), 1, RegClass::Int));
    let got = forward_walk(&f, &env(6), preds, Some(&ins[..]), &ranges, &edits, &allocs, &[], &[], &mut []);
    if let Some(kept) = &got {
        for path in [&[0, 2, 3, 4][..], &[0, 1, 3, 4]] {
            assert_eq!(observe(&f, &allocs, kept, path), observe(&f, &allocs, &edits, path), "path {path:?}: {kept:?}");
        }
    }
    assert!(got.is_none(), "{got:?}");
    // Nor may the entry block start with anything (`FwdCert.entry`).
    // B0: [reload s1 -> p3]; use p3; ret
    let (f0, allocs0) = use_func(&[(&[u3, n], &[])]);
    let edits0 = [mv(0, s1, p3)];
    let mut ins0 = [Holds::new()];
    add_hold(&mut ins0[0], (PReg(3), 1, RegClass::Int));
    let (pb0, po0) = predecessor_lists(&f0);
    let preds0 = BlockPredecessors { blocks: &pb0, offsets: &po0 };
    let got = forward_walk(&f0, &env(6), preds0, Some(&ins0[..]), &[(0, 1)], &edits0, &allocs0, &[], &[], &mut []);
    if let Some(kept) = &got {
        assert_eq!(observe(&f0, &allocs0, kept, &[0]), observe(&f0, &allocs0, &edits0, &[0]), "{kept:?}");
    }
    assert!(got.is_none(), "{got:?}");
    // The analysis's own facts pass.
    let mut outs = Vec::new();
    let ins = mirrors_at_block_starts(&f, &env(6), &allocs, &[], &[], &edits, &ranges, preds, &mut outs).unwrap();
    assert_eq!(forward_walk(&f, &env(6), preds, Some(&ins[..]), &ranges, &edits, &allocs, &[], &[], &mut []).unwrap(), [mv(1, p3, s0), mv(1, p3, s1), mv(7, s1, p3)]);
}

#[test]
fn two_ways_on_that_reload_one_register_from_different_slots_hoist_neither() {
    // B0: v (p3); [store p3 -> s0]; brif B1, B2
    // B1: ..; jump B3                       p3 mirrors s0
    // B2: v (p3); [store p3 -> s1]; jump B3 p3 mirrors s1
    // B3: brif B4, B5                       h
    // B4: [reload s0 -> p3]; use p3; ret    B2 would take this one
    // B5: [reload s1 -> p3]; use p3; ret    and B1 this one
    // Taken together each undoes the other (B1 would end with s1 in p3, B2
    // with s0) and neither reload of B3's successors would go: one reload
    // into a register per block, or none. The two would still be sound
    // (`insert_refines`: p3 is dead at the start of B3).
    let n: UseInst = (None, &[], &[]);
    let u3: UseInst = (None, &[3], &[]);
    let d3: UseInst = (Some(3), &[], &[]);
    let (f, allocs) = use_func(&[(&[d3, n], &[1, 2]), (&[n, n], &[3]), (&[d3, n], &[3]), (&[n], &[4, 5]), (&[u3, n], &[]), (&[u3, n], &[])]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (p3, s0, s1) = (Loc::Reg(PReg(3)), Loc::Stack(0), Loc::Stack(1));
    let weights: &[u32] = &[1, 1, 1, 4, 4, 4];
    let paths: &[&[usize]] = &[&[0, 1, 3, 4], &[0, 2, 3, 4], &[0, 1, 3, 5], &[0, 2, 3, 5]];
    let edits = vec![mv(1, p3, s0), mv(5, p3, s1), mv(7, s0, p3), mv(9, s1, p3)];
    assert_eq!(forwarded_same(&f, &allocs, &edits, weights, paths), edits);
    // B5 reads p3 as it comes: p3 is live at the start of B3, and B4's
    // reload stays (`insert_refines`' guard; `insert_dead_needed`).
    let edits = vec![mv(1, p3, s0), mv(5, p3, s1), mv(7, s0, p3)];
    assert_eq!(forwarded_same(&f, &allocs, &edits, weights, paths), edits);
}

#[test]
fn reloads_of_many_ways_on_go_to_each_predecessor_once() {
    // B0: v (p3); [store p3 -> s0]; switch B1, B2, B3
    // B1: ..; jump B4          has it
    // B2, B3: v (p3); jump B4  take it
    // B4: switch B5, B6, B7, B8
    // B5, B6, B7: [reload s0 -> p3]; use p3; ret
    // B8: ret
    // The three reloads are one reload for the predecessors of B4: two
    // moves added, not six.
    let n: UseInst = (None, &[], &[]);
    let u3: UseInst = (None, &[3], &[]);
    let d3: UseInst = (Some(3), &[], &[]);
    let (f, allocs) = use_func(&[
        (&[d3, n], &[1, 2, 3]),
        (&[n, n], &[4]),
        (&[d3, n], &[4]),
        (&[d3, n], &[4]),
        (&[n], &[5, 6, 7, 8]),
        (&[u3, n], &[]),
        (&[u3, n], &[]),
        (&[u3, n], &[]),
        (&[n], &[]),
    ]);
    let mv = |gap, from, to| Edit { gap, from, to, class: RegClass::Int };
    let (p3, s0) = (Loc::Reg(PReg(3)), Loc::Stack(0));
    let weights: &[u32] = &[1, 1, 1, 1, 4, 4, 4, 4, 1];
    let edits = vec![mv(1, p3, s0), mv(9, s0, p3), mv(11, s0, p3), mv(13, s0, p3)];
    let (pb, po) = predecessor_lists(&f);
    let preds = BlockPredecessors { blocks: &pb, offsets: &po };
    let ranges = block_edits(&f, &edits);
    let mut outs = Vec::new();
    let ins = mirrors_at_block_starts(&f, &env(6), &allocs, &[], &[], &edits, &ranges, preds, &mut outs).unwrap();
    let mut hoisted = edits.clone();
    assert!(hoist_partial_reloads(&f, &env(6), &allocs, &mut hoisted, &ranges, preds, &outs, &ins, Some(weights), false));
    assert_eq!(hoisted, [mv(1, p3, s0), mv(5, s0, p3), mv(7, s0, p3), mv(9, s0, p3), mv(11, s0, p3), mv(13, s0, p3)]);
    let mut paths: Vec<Vec<usize>> = Vec::new();
    for p in 1..4 {
        for c in 5..9 {
            paths.push(vec![0, p, 4, c]);
        }
    }
    let paths: Vec<&[usize]> = paths.iter().map(|p| &p[..]).collect();
    assert_eq!(forwarded_same(&f, &allocs, &edits, weights, &paths), [mv(1, p3, s0), mv(5, s0, p3), mv(7, s0, p3)]);
}

#[test]
fn mirror_facts_follow_the_lean_transfer() {
    // What `forward_edit` leaves after each sequence of moves is what
    // wave27_regalloc_chain_hoist.lean's `transR` gives (its `vec_*`
    // theorems); a move it drops keeps every fact.
    let e = env(6);
    let mv = |from, to| Edit { gap: 0, from, to, class: RegClass::Int };
    let (r, s) = (|n| Loc::Reg(PReg(n)), Loc::Stack);
    let facts = |moves: &[Edit]| {
        let mut h = Holds::new();
        for &m in moves {
            forward_edit(&mut h, m, &e, &mut []);
        }
        let mut v: Vec<(u8, u32)> = h.iter().map(|h| (h.0.0, h.1)).collect();
        v.sort_unstable();
        v
    };
    // vec_redundant_reload, vec_reload
    assert_eq!(facts(&[mv(r(3), s(0)), mv(r(3), s(1)), mv(s(0), r(3))]), [(3, 0), (3, 1)]);
    assert_eq!(facts(&[mv(r(3), s(0)), mv(r(3), s(1)), mv(s(2), r(3))]), [(3, 2)]);
    // vec_redundant_store, vec_store
    assert_eq!(facts(&[mv(r(1), s(0)), mv(r(1), r(2)), mv(r(2), s(0))]), [(1, 0), (2, 0)]);
    assert_eq!(facts(&[mv(r(1), s(0)), mv(r(2), s(0))]), [(2, 0)]);
    // vec_redundant_move, vec_move
    assert_eq!(facts(&[mv(r(1), s(0)), mv(r(1), r(2)), mv(r(2), s(1)), mv(r(1), r(2))]), [(1, 0), (2, 0), (2, 1)]);
    assert_eq!(facts(&[mv(r(1), s(0)), mv(r(2), s(1)), mv(r(1), r(2))]), [(1, 0), (2, 0)]);
}

#[test]
fn remat_base_avoids_spill_slot_when_base_stays_live() {
    // 4 registers (p0, p1 caller-saved; p2, p3 callee-saved).
    // base (v0) and other (v1) take both callee-saved registers across Call;
    // derived = base + 24 (v2) is spilled across Call and MUST rematerialize
    // from base's callee-saved register with zero spill slots allocated!
    let v = vregs(4);
    let (base, other, derived, res) = (v[0], v[1], v[2], v[3]);
    let mut p = build(
        4,
        4,
        vec![blk(
            &[],
            vec![
                (TI::Const(base, 1000), 0),
                (TI::Const(other, 7), 0),
                (TI::AddImm(derived, base, 24), 0),
                (TI::Call, 0),
                (TI::Out(other), 0),
                (TI::Op(res, derived, base, 0), 0),
                (TI::Out(res), 0),
                (TI::Ret, 0),
            ],
            &[],
            &[],
        )],
    );
    p.f.remat_base = vec![VReg(NONE); 4];
    p.f.remat_base[derived.index()] = base;
    let o = alloc_checked(&p, &env(4));
    assert_eq!(o.num_spill_slots, 0, "derived should remat without allocating a spill slot: {:?}", o.edits);
    assert!(
        o.edits.iter().any(|e| matches!(e.from, Loc::RematBase(v, Some(_)) if v == derived.0)),
        "expected RematBase edit for derived: {:?}",
        o.edits
    );
    assert!(
        o.dead_remat_defs.iter().any(|&(v, _)| v == derived.0),
        "expected dead_remat_defs to include rematerialized AddImm `derived`: {:?}",
        o.dead_remat_defs
    );
    assert!(
        !o.dead_remat_defs.iter().any(|&(v, _)| v == base.0),
        "base is still live for RematBase and must not be marked dead: {:?}",
        o.dead_remat_defs
    );
}

#[test]
fn remat_base_falls_back_when_base_is_spilled_or_dead() {
    // 4 registers (p0, p1 caller-saved; p2, p3 callee-saved).
    // base (v0) is DEAD after defining derived = base + 24 (v1), while k1, k2
    // take both callee-saved regs across Call. Because base is NOT live at
    // derived's reload after Call, derived MUST NOT rematerialize from a
    // clobbered/reassigned register; it must spill and reload safely.
    let v = vregs(5);
    let (base, derived, k1, k2, res) = (v[0], v[1], v[2], v[3], v[4]);
    let mut p = build(
        5,
        4,
        vec![blk(
            &[],
            vec![
                (TI::Const(base, 500), 0),
                (TI::AddImm(derived, base, 24), 0),
                (TI::Const(k1, 11), 0),
                (TI::Const(k2, 22), 0),
                (TI::Call, 0),
                (TI::Out(k1), 0),
                (TI::Out(k2), 0),
                (TI::Op(res, derived, k1, 0), 0),
                (TI::Out(res), 0),
                (TI::Ret, 0),
            ],
            &[],
            &[],
        )],
    );
    p.f.remat_base = vec![VReg(NONE); 5];
    p.f.remat_base[derived.index()] = base;
    let o = alloc_checked(&p, &env(4));
    assert!(
        !o.edits.iter().any(|e| matches!(e.from, Loc::RematBase(v, _) if v == derived.0)),
        "derived must not RematBase when base is dead across call: {:?}",
        o.edits
    );
}

#[test]
fn random_programs_with_remat_base() {
    // Differential fuzz test with 1-input RematBase enabled across loops, calls,
    // block params, and shuffled block layouts under tight register pressure.
    let mut remat_base_hits = 0usize;
    for seed in 100..250 {
        let nregs = 4 + (seed as usize % 3);
        let p = gen_prog(seed * 2, nregs); // even seeds enable remat_base
        let e = env(nregs);
        let o = alloc_checked(&p, &e);
        if o.edits.iter().any(|ed| matches!(ed.from, Loc::RematBase(_, _))) {
            remat_base_hits += 1;
        }
        let sp = shuffle(&p, seed);
        alloc_checked(&sp, &e);
    }
    assert!(remat_base_hits > 0, "fuzz test should actually exercise RematBase");
}

#[test]
fn non_commuting_reuse_avoids_rm_in_hints_and_recolor() {
    // `x` stays live across `z = x op y` (non-commuting `INST_REUSE_HINT`),
    // while `y` dies at the op. `y` was moved from `r_hint` (which stays
    // allocated in `y`'s register), and `z` is moved into `w` which is
    // copied back to `r_hint`'s register: both `affinity_hints` and `recolor`
    // would naively place `z` in `y`'s register (`rd == rm`), turning a
    // 1-copy op into a 2-copy scratch bounce. With `reuse_avoid` enforced,
    // `z` picks another free register instead.
    let v = vregs(6);
    let (seed, x, y, z, w, k) = (v[0], v[1], v[2], v[3], v[4], v[5]);
    let prog = |nregs| {
        build(
            6,
            nregs,
            vec![blk(
                &[],
                vec![
                    (TI::Const(seed, 7), 0),
                    (TI::Mov(y, seed), INST_IS_MOVE),
                    (TI::Const(x, 11), 0),
                    (TI::Op(z, x, y, 1), INST_REUSE_HINT),
                    (TI::Mov(w, z), INST_IS_MOVE),
                    // `w` has a reuse affinity to `seed`'s register via `k`.
                    (TI::Op(k, w, x, 0), INST_REUSE_HINT),
                    (TI::Out(k), 0),
                    (TI::Out(x), 0),
                    (TI::Ret, 0),
                ],
                &[],
                &[],
            )],
        )
    };
    let reg = |p: &Prog, o: &RaOutput, i: usize, k: usize| o.allocs[p.f.insts[i].op_start as usize + k];
    // With plenty of registers, `z` must not take `y`'s register (`rd != rm`).
    let p = prog(6);
    let o = alloc_checked(&p, &env(6));
    assert_ne!(reg(&p, &o, 3, 0), reg(&p, &o, 3, 2), "rd == rm scratch bounce: {:?}", o.allocs);

    // Loop back-edge case: `y` dies at `z = x op y`, and `z` is passed on the
    // back edge into the same block parameter that fed `y` (giving `z` a direct
    // loop-weighted affinity edge to `y`'s register!). Taking `y`'s register
    // saves 1 back-edge move only by adding 1 scratch bounce at `op`, so
    // neither `try_alloc_free` nor `recolor` should put `z` in `y`'s register
    // when another free register exists.
    let lv = vregs(8);
    let (init_x, init_y, px, py, cnt, z2, cnt2, cnt3) = (lv[0], lv[1], lv[2], lv[3], lv[4], lv[5], lv[6], lv[7]);
    let lp = |nregs| {
        build(
            8,
            nregs,
            vec![
                blk(
                    &[],
                    vec![(TI::Const(init_x, 5), 0), (TI::Const(init_y, 9), 0), (TI::Const(cnt, 4), 0), (TI::Jump, 0)],
                    &[1],
                    &[init_x, init_y, cnt],
                ),
                blk(&[px, py, cnt2], vec![(TI::CondBr(cnt2), 0)], &[2, 3], &[]),
                blk(
                    &[],
                    vec![
                        (TI::Op(z2, px, py, 3), INST_REUSE_HINT),
                        (TI::AddImm(cnt3, cnt2, u64::MAX), 0),
                        (TI::Jump, 0),
                    ],
                    &[1],
                    &[px, z2, cnt3],
                ),
                blk(&[], vec![(TI::Out(px), 0), (TI::Out(py), 0), (TI::Ret, 0)], &[], &[]),
            ],
        )
    };
    let p_loop = lp(6);
    let o_loop = alloc_checked(&p_loop, &env(6));
    let op_idx = p_loop.f.blocks[2].inst_start as usize;
    assert_ne!(
        reg(&p_loop, &o_loop, op_idx, 0),
        reg(&p_loop, &o_loop, op_idx, 2),
        "loop recolor/hints introduced rd == rm scratch bounce: {:?}",
        o_loop.allocs
    );

    // Fallback: when `y`'s register is the ONLY free register (2 registers total
    // for live `x` + dying `y`), allocation still succeeds without spilling.
    let sv = vregs(3);
    let (sx, sy, sz) = (sv[0], sv[1], sv[2]);
    let tight = build(
        3,
        2,
        vec![blk(
            &[],
            vec![
                (TI::Const(sx, 10), 0),
                (TI::Const(sy, 3), 0),
                (TI::Op(sz, sx, sy, 1), INST_REUSE_HINT),
                (TI::Out(sz), 0),
                (TI::Out(sx), 0),
                (TI::Ret, 0),
            ],
            &[],
            &[],
        )],
    );
    let o_tight = alloc_checked(&tight, &env(2));
    assert_eq!(o_tight.num_spill_slots, 0, "tight fallback should reuse rm instead of spilling: {:?}", o_tight.edits);
}

/// Appends `t` to `f` (and `insts`); `TI::Call` clobbers `caller`.
fn push_ti(f: &mut RaFunc, insts: &mut Vec<TI>, t: TI, caller: PRegSet) {
    let s = f.operands.len() as u32;
    let mut clob = NO_CLOBBER;
    match &t {
        TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
        TI::AddImm(d, a, _) => {
            f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
            f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
        }
        TI::Op(d, a, b, _) => {
            f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
            f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
            f.operands.push(Operand::new(Reg::vreg(*b), OperandKind::Use));
        }
        TI::Out(a) | TI::CondBr(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
        TI::Call => clob = f.add_clobber_set(caller),
        TI::CallR(a) => {
            f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
            clob = f.add_clobber_set(caller);
        }
        TI::Jump | TI::Ret => {}
        _ => unreachable!("{t:?}"),
    }
    f.add_inst(s, 0, clob);
    insts.push(t);
}

#[test]
fn cheap_remat_value_keeps_no_callee_saved_register_across_a_call() {
    // B0: k = 7; out k; call; out k; ret
    //
    // With `cheap_remat`, `k` has a register up to the call and is
    // recreated after it: no callee-saved register is saved for it.
    for cheap in [false, true] {
        let mut f = RaFunc::default();
        let k = f.new_vreg(RegClass::Int);
        let mut insts = Vec::new();
        let caller = PRegSet::EMPTY.with(PReg(0)).with(PReg(1));
        f.begin_block();
        for t in [TI::Const(k, 7), TI::Out(k), TI::Call, TI::Out(k), TI::Ret] {
            push_ti(&mut f, &mut insts, t, caller);
        }
        f.remat = vec![true];
        f.cheap_remat = cheap;
        let prog = Prog { f, insts };
        let (mut ra, mut o, e) = (RegAllocator::new(), RaOutput::default(), env(4));
        ra.run(&prog.f, &e, &mut o).unwrap();
        assert_eq!(run_alloc(&prog, &o, &e, 1), run_ref(&prog));
        let saved = o.used.intersect(e.callee_saved);
        assert_eq!(saved.is_empty(), cheap, "cheap {cheap}: used {:?}\n{:?}\n{}", o.used, o.edits, ra.dump());
    }
}

#[test]
fn cheap_remat_value_read_by_a_call_keeps_a_register_through_it() {
    // A call that reads `k` in a register (an indirect call's target) and
    // that `k` lives past leaves no gap between the read and the clobbers:
    // `k` keeps a callee-saved register through it, also with
    // `cheap_remat`, and gives it up at a call that does not read it.
    let k = VReg(0);
    let x = VReg(1);
    let shapes: [&[TI]; 5] = [
        // Read by both calls, and by nothing after.
        &[TI::Const(k, 7), TI::CallR(k), TI::CallR(k), TI::Ret],
        // Read by both calls and used after them.
        &[TI::Const(k, 7), TI::CallR(k), TI::CallR(k), TI::Out(k), TI::Ret],
        // Read by the first call, live across the second.
        &[TI::Const(k, 7), TI::CallR(k), TI::Call, TI::CallR(k), TI::Out(k), TI::Ret],
        // Crossing a call first, then read by calls.
        &[TI::Const(k, 7), TI::Call, TI::CallR(k), TI::Call, TI::CallR(k), TI::Ret],
        // Competing for the callee-saved registers with a value that
        // crosses the calls.
        &[TI::Const(x, 9), TI::AddImm(VReg(2), x, 1), TI::Const(k, 7), TI::CallR(k), TI::CallR(k), TI::Out(VReg(2)), TI::Out(k), TI::Ret],
    ];
    for nregs in [3, 4, 6] {
        let caller = (0..nregs as u8 - 2).fold(PRegSet::EMPTY, |s, r| s.with(PReg(r)));
        for (si, shape) in shapes.iter().enumerate() {
            for cheap in [false, true] {
                let mut f = RaFunc::default();
                for _ in 0..3 {
                    f.new_vreg(RegClass::Int);
                }
                let mut insts = Vec::new();
                f.begin_block();
                for t in shape.iter() {
                    push_ti(&mut f, &mut insts, t.clone(), caller);
                }
                f.remat = vec![true, false, false];
                f.cheap_remat = cheap;
                let prog = Prog { f, insts };
                let (mut ra, mut o, e) = (RegAllocator::new(), RaOutput::default(), env(nregs));
                if let Err(err) = ra.run(&prog.f, &e, &mut o) {
                    panic!("shape {si} nregs {nregs} cheap {cheap}: {err}\n{}", ra.dump());
                }
                assert_eq!(run_alloc(&prog, &o, &e, 1), run_ref(&prog), "shape {si} nregs {nregs} cheap {cheap}\n{:?}\n{}", o.edits, ra.dump());
                if cheap && si == 2 {
                    // No register at the clobbers of the call that does not
                    // read it (instruction 2): it is recreated after it.
                    let held = ra.intervals.iter().any(|it| it.vreg == 0 && it.reg != NO_REG && it.covers(5));
                    assert!(!held, "nregs {nregs}: {:?}\n{}", o.edits, ra.dump());
                }
            }
        }
    }
}

// =========================================================================
// Wave 32 Pillar B-regalloc tests:
//   - T4.1 `capped_iteration_safe` & N4.1 `cex_unconverged_drops_live_store`
//   - T4.2 `converged_unique` (bitset vs BFS `build_intervals` parity)
//   - T4.3 `batch_put_identical` / `batch_take_identical`
//   - Large-function compile-time smoke test (2000 blocks / 4000 vregs)
// =========================================================================

fn assert_build_intervals_parity(f: &RaFunc, e: &RegEnv, label: &str) {
    let mut ra_bfs = RegAllocator::new();
    let mut ra_bit = RegAllocator::new();
    let prep_bfs = ra_bfs.prepare(f, e);
    let prep_bit = ra_bit.prepare(f, e);
    assert_eq!(prep_bfs, prep_bit, "{label}: prepare mismatch");
    if prep_bfs.is_err() {
        return;
    }
    let res_bfs = ra_bfs.build_intervals_with_threshold(f, e, usize::MAX);
    let res_bit = ra_bit.build_intervals_with_threshold(f, e, 0);
    assert_eq!(res_bfs, res_bit, "{label}: build_intervals Result mismatch");
    if res_bfs.is_err() {
        return;
    }
    assert_eq!(ra_bfs.livein_start, ra_bit.livein_start, "{label}: livein_start mismatch");
    assert_eq!(ra_bfs.livein, ra_bit.livein, "{label}: livein CSR mismatch");
    assert_eq!(ra_bfs.vreg_interval, ra_bit.vreg_interval, "{label}: vreg_interval mismatch");
    assert_eq!(ra_bfs.bank_count, ra_bit.bank_count, "{label}: bank_count mismatch");
    assert_eq!(ra_bfs.has_vectors, ra_bit.has_vectors, "{label}: has_vectors mismatch");
    assert_eq!(ra_bfs.intervals.len(), ra_bit.intervals.len(), "{label}: intervals len mismatch");
    for (i, (a, b)) in ra_bfs.intervals.iter().zip(ra_bit.intervals.iter()).enumerate() {
        assert_eq!(a.vreg, b.vreg, "{label}: interval {i} vreg");
        assert_eq!(a.class, b.class, "{label}: interval {i} class");
        assert_eq!(a.ranges, b.ranges, "{label}: interval {i} (vreg %{}) ranges", a.vreg);
        assert_eq!(a.use_range, b.use_range, "{label}: interval {i} use_range");
    }
}

#[test]
fn build_intervals_bitset_matches_bfs_on_random_and_structured_cfgs() {
    let e = env(6);
    // 1. Randomized multi-block programs with loops, split critical edges,
    //    block params/args, calls, and globals.
    for seed in 1..=40u64 {
        let prog = gen_prog(seed, 6);
        assert_build_intervals_parity(&prog.f, &e, &format!("gen_prog seed={seed}"));
    }

    // 2. Structured CFG: nested loops + diamond + self-loop + dead block param
    //    + unused vreg + Vector/Float/Int classes.
    let mut f = RaFunc::default();
    let v_int = f.new_vreg(RegClass::Int);
    let v_flt = f.new_vreg(RegClass::Float);
    let v_vec = f.new_vreg(RegClass::Vector);
    let _v_unused = f.new_vreg(RegClass::Int);
    let v_dead_param = f.new_vreg(RegClass::Int);
    let v_loop_param = f.new_vreg(RegClass::Int);
    let v_local = f.new_vreg(RegClass::Int);
    let v_self = f.new_vreg(RegClass::Int);

    // B0 (entry): define v_int, v_flt, v_vec, v_local; jump to B1(v_int, v_int)
    f.begin_block();
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_int), OperandKind::Def));
    f.add_inst(s, 0, NO_CLOBBER);
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_flt), OperandKind::Def));
    f.add_inst(s, 0, NO_CLOBBER);
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_vec), OperandKind::Def));
    f.add_inst(s, 0, NO_CLOBBER);
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_local), OperandKind::Def));
    f.add_inst(s, 0, NO_CLOBBER);
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_local), OperandKind::Use));
    f.add_inst(s, 0, NO_CLOBBER);
    f.add_succ(1);
    f.add_arg(v_int);
    f.add_arg(v_int);

    // B1 (loop header): params (v_dead_param, v_loop_param), branches to B2, B3
    f.begin_block();
    f.add_param(v_dead_param);
    f.add_param(v_loop_param);
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_loop_param), OperandKind::Use));
    f.add_inst(s, 0, NO_CLOBBER);
    f.add_succ(2);
    f.add_succ(3);

    // B2 (loop body edge -> back to B1): uses v_flt, v_vec; passes v_int back
    f.begin_block();
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_flt), OperandKind::Use));
    f.operands.push(Operand::new(Reg::vreg(v_vec), OperandKind::Use));
    f.add_inst(s, 0, NO_CLOBBER);
    f.add_succ(1);
    f.add_arg(v_int);
    f.add_arg(v_loop_param);

    // B3 (exit edge -> B4): self-loop test block
    f.begin_block();
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_self), OperandKind::Def));
    f.add_inst(s, 0, NO_CLOBBER);
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_self), OperandKind::Use));
    f.add_inst(s, 0, NO_CLOBBER);
    f.add_succ(3);
    f.add_succ(4);

    // B4 (exit): uses v_int, v_self
    f.begin_block();
    let s = f.operands.len() as u32;
    f.operands.push(Operand::new(Reg::vreg(v_int), OperandKind::Use));
    f.operands.push(Operand::new(Reg::vreg(v_self), OperandKind::Use));
    f.add_inst(s, 0, NO_CLOBBER);

    assert_build_intervals_parity(&f, &e, "structured nested+selfloop");

    // 3. Multi-chunk parity (> 4096 non-local vregs across a loop).
    let mut mc = RaFunc::default();
    let n_vregs = 4300usize;
    let vs: Vec<VReg> = (0..n_vregs).map(|_| mc.new_vreg(RegClass::Int)).collect();
    // B0 defines all vregs -> B1 -> B2 (back to B1, exit B3)
    mc.begin_block();
    for &v in &vs {
        let s = mc.operands.len() as u32;
        mc.operands.push(Operand::new(Reg::vreg(v), OperandKind::Def));
        mc.add_inst(s, 0, NO_CLOBBER);
    }
    mc.add_succ(1);
    // B1 (header)
    mc.begin_block();
    let s = mc.operands.len() as u32;
    mc.operands.push(Operand::new(Reg::vreg(vs[0]), OperandKind::Use));
    mc.add_inst(s, 0, NO_CLOBBER);
    mc.add_succ(2);
    mc.add_succ(3);
    // B2 (latch) uses even vregs
    mc.begin_block();
    for &v in vs.iter().step_by(2) {
        let s = mc.operands.len() as u32;
        mc.operands.push(Operand::new(Reg::vreg(v), OperandKind::Use));
        mc.add_inst(s, 0, NO_CLOBBER);
    }
    mc.add_succ(1);
    // B3 (exit) uses odd vregs
    mc.begin_block();
    for &v in vs.iter().skip(1).step_by(2) {
        let s = mc.operands.len() as u32;
        mc.operands.push(Operand::new(Reg::vreg(v), OperandKind::Use));
        mc.add_inst(s, 0, NO_CLOBBER);
    }
    assert_build_intervals_parity(&mc, &e, "multi-chunk 4300 vregs");
}

#[test]
fn build_intervals_bitset_preserves_error_checks_in_vreg_order() {
    let e = env(4);

    // Case A: v0 live into entry block AND v1 used but never defined -> v0 error wins.
    {
        let mut f = RaFunc::default();
        let v0 = f.new_vreg(RegClass::Int);
        let v1 = f.new_vreg(RegClass::Int);
        f.begin_block(); // B0: uses v0 (not dominated) and v1 (undefined)
        let s = f.operands.len() as u32;
        f.operands.push(Operand::new(Reg::vreg(v0), OperandKind::Use));
        f.operands.push(Operand::new(Reg::vreg(v1), OperandKind::Use));
        f.add_inst(s, 0, NO_CLOBBER);
        f.add_succ(1);
        f.begin_block(); // B1: defines v0
        let s = f.operands.len() as u32;
        f.operands.push(Operand::new(Reg::vreg(v0), OperandKind::Def));
        f.add_inst(s, 0, NO_CLOBBER);
        assert_build_intervals_parity(&f, &e, "err: v0 live-into-entry before v1 undef");
        let mut ra = RegAllocator::new();
        ra.prepare(&f, &e).unwrap();
        let err = ra.build_intervals_with_threshold(&f, &e, 0).unwrap_err();
        assert!(err.contains("vreg %0") && err.contains("entry block"), "got {err}");
    }

    // Case B: v0 undefined AND v1 live into entry -> v0 error wins.
    {
        let mut f = RaFunc::default();
        let v0 = f.new_vreg(RegClass::Int);
        let v1 = f.new_vreg(RegClass::Int);
        f.begin_block(); // B0
        let s = f.operands.len() as u32;
        f.operands.push(Operand::new(Reg::vreg(v0), OperandKind::Use));
        f.operands.push(Operand::new(Reg::vreg(v1), OperandKind::Use));
        f.add_inst(s, 0, NO_CLOBBER);
        f.add_succ(1);
        f.begin_block(); // B1
        let s = f.operands.len() as u32;
        f.operands.push(Operand::new(Reg::vreg(v1), OperandKind::Def));
        f.add_inst(s, 0, NO_CLOBBER);
        assert_build_intervals_parity(&f, &e, "err: v0 undef before v1 live-into-entry");
        let mut ra = RegAllocator::new();
        ra.prepare(&f, &e).unwrap();
        let err = ra.build_intervals_with_threshold(&f, &e, 0).unwrap_err();
        assert!(err.contains("vreg %0") && err.contains("never defined"), "got {err}");
    }

    // Case C: v0 has BOTH use-before-def in its own def block AND live-into-entry ->
    // use-before-def wins (same order as BFS).
    {
        let mut f = RaFunc::default();
        let v0 = f.new_vreg(RegClass::Int);
        f.begin_block(); // B0: uses v0
        let s = f.operands.len() as u32;
        f.operands.push(Operand::new(Reg::vreg(v0), OperandKind::Use));
        f.add_inst(s, 0, NO_CLOBBER);
        f.add_succ(1);
        f.begin_block(); // B1: uses v0 before defining v0
        let s = f.operands.len() as u32;
        f.operands.push(Operand::new(Reg::vreg(v0), OperandKind::Use));
        f.add_inst(s, 0, NO_CLOBBER);
        let s = f.operands.len() as u32;
        f.operands.push(Operand::new(Reg::vreg(v0), OperandKind::Def));
        f.add_inst(s, 0, NO_CLOBBER);
        assert_build_intervals_parity(&f, &e, "err: v0 use-before-def vs live-into-entry");
        let mut ra = RegAllocator::new();
        ra.prepare(&f, &e).unwrap();
        let err = ra.build_intervals_with_threshold(&f, &e, 0).unwrap_err();
        assert!(err.contains("vreg %0") && err.contains("before its definition"), "got {err}");
    }
}

#[test]
fn occ_batch_put_and_take_match_sequential_including_equal_from_ties() {
    fn put_seq(occ: &mut Vec<(Range, u32)>, ranges: &[Range], id: u32) {
        for rg in ranges {
            let k = occ.partition_point(|x| x.0.from < rg.from);
            occ.insert(k, (*rg, id));
        }
    }
    fn take_seq(occ: &mut Vec<(Range, u32)>, ranges: &[Range], id: u32) {
        for rg in ranges {
            let k = occ.partition_point(|x| x.0.from < rg.from);
            assert_eq!(occ[k], (*rg, id));
            occ.remove(k);
        }
    }

    let mut scratch = Vec::new();

    // 1. Equal-`from` tie breaking: new entries must land BEFORE existing entries
    //    for both fast path (<= 2) and linear merge (> 2).
    for n in [0usize, 1, 2, 3, 4, 7, 16] {
        let base: Vec<(Range, u32)> = (0..8)
            .map(|i| (Range { from: i * 10 + 10, to: i * 10 + 15 }, 100))
            .collect();
        let ranges: Vec<Range> = (0..n)
            .map(|i| {
                // Mix exact ties (10, 30, 50, ...) with interleaved starts (5, 25, ...).
                let from = if i % 2 == 0 { (i as u32) * 10 + 10 } else { (i as u32) * 10 + 5 };
                Range { from, to: from + 2 }
            })
            .collect();
        // Ensure `ranges` is strictly sorted by `from`.
        let mut ranges = ranges;
        ranges.sort_by_key(|r| r.from);
        ranges.dedup_by_key(|r| r.from);

        let mut occ_batch = base.clone();
        let mut occ_ref = base.clone();
        put(&mut occ_batch, &ranges, 200, &mut scratch);
        put_seq(&mut occ_ref, &ranges, 200);
        assert_eq!(occ_batch, occ_ref, "put tie parity failed for n={n}");
        assert!(occ_batch.windows(2).all(|w| w[0].0.from <= w[1].0.from));

        // Taking id=200 back out restores `base` identically.
        take(&mut occ_batch, &ranges, 200);
        take_seq(&mut occ_ref, &ranges, 200);
        assert_eq!(occ_batch, base, "take parity failed for n={n}");
        assert_eq!(occ_batch, occ_ref);
    }

    // 2. Randomized disjoint pieces of varying lengths (1..=12 ranges) interleaved
    //    with puts and takes, reusing `scratch`.
    let mut rng = Rng(0x5eed_cafe_1234_5678);
    let mut pieces: Vec<(u32, Vec<Range>)> = Vec::new();
    let mut pos = 2u32;
    for id in 0..40u32 {
        let len = 1 + rng.below(12) as usize;
        let mut rs = Vec::with_capacity(len);
        for _ in 0..len {
            let gap = 1 + rng.below(4) as u32;
            let width = 1 + rng.below(5) as u32;
            rs.push(Range { from: pos, to: pos + width });
            pos += width + gap;
        }
        pieces.push((id, rs));
    }
    let mut active = vec![false; pieces.len()];
    let mut occ_batch = Vec::new();
    let mut occ_ref = Vec::new();
    for _step in 0..250 {
        let idx = rng.below(pieces.len() as u64) as usize;
        let (id, ref rs) = pieces[idx];
        if active[idx] {
            take(&mut occ_batch, rs, id);
            take_seq(&mut occ_ref, rs, id);
            active[idx] = false;
        } else {
            put(&mut occ_batch, rs, id, &mut scratch);
            put_seq(&mut occ_ref, rs, id);
            active[idx] = true;
        }
        assert_eq!(occ_batch, occ_ref);
        assert!(occ_batch.windows(2).all(|w| w[0].0.from < w[1].0.from));
    }
}

#[test]
fn sink_spill_stores_worklist_converges_and_visit_cap_never_drops_live_store() {
    // Exact N4.1 (`cex_unconverged_drops_live_store`) CFG:
    //   0 -> 3 -> 2 -> 1
    // B0 stores live slot s0 (reloaded in B1) and dead slot s1 (never reloaded).
    // With reverse-layout initial seeding (popping 3, 2, 1, 0), convergence takes
    // 5 visits (3 -> 2 -> 3 -> 1 -> 0). Any cap < 5 MUST abort before editing so
    // the live store to s0 is NEVER dropped (T4.1 `capped_iteration_safe`).
    let e = env(4);
    let mut f = RaFunc::default();
    let _v0 = f.new_vreg(RegClass::Int);
    let nop = |f: &mut RaFunc| {
        let s = f.operands.len() as u32;
        f.add_inst(s, 0, NO_CLOBBER);
    };
    // B0: insts 0..2 -> succ B3
    f.begin_block();
    nop(&mut f);
    nop(&mut f);
    f.add_succ(3);
    // B1: insts 2..4 (exit, reloads s0)
    f.begin_block();
    nop(&mut f);
    nop(&mut f);
    // B2: insts 4..6 -> succ B1
    f.begin_block();
    nop(&mut f);
    nop(&mut f);
    f.add_succ(1);
    // B3: insts 6..8 -> succ B2
    f.begin_block();
    nop(&mut f);
    nop(&mut f);
    f.add_succ(2);

    let orig_edits = vec![
        Edit { gap: 1, from: Loc::Reg(PReg(0)), to: Loc::Stack(0), class: RegClass::Int },
        Edit { gap: 1, from: Loc::Reg(PReg(1)), to: Loc::Stack(1), class: RegClass::Int },
        Edit { gap: 3, from: Loc::Stack(0), to: Loc::Reg(PReg(0)), class: RegClass::Int },
    ];

    // 1. Capped before convergence (limits 0..=4): must preserve original edits
    //    and never drop the live store to s0.
    for limit in 0..=4usize {
        let mut out = RaOutput {
            edits: orig_edits.clone(),
            num_spill_slots: 2,
            ..Default::default()
        };
        sink_spill_stores_with_limit(&f, &e, &[1, 1, 1, 1], true, limit, &mut out);
        assert_eq!(
            out.edits, orig_edits,
            "visit cap {limit} hit before convergence must preserve un-sunk edits safely"
        );
    }

    // 2. Converged (default limit = 32 * 4 = 128, and exact minimum 5):
    //    dead store to s1 is dropped; live store to s0 is preserved (kept or sunk).
    for limit in [5usize, 32 * 4] {
        let mut out = RaOutput {
            edits: orig_edits.clone(),
            num_spill_slots: 2,
            ..Default::default()
        };
        sink_spill_stores_with_limit(&f, &e, &[1, 1, 1, 1], true, limit, &mut out);
        assert!(
            out.edits.iter().any(|ed| ed.to == Loc::Stack(0)),
            "converged worklist (limit={limit}) must keep live store to s0: {:?}",
            out.edits
        );
        assert!(
            !out.edits.iter().any(|ed| ed.to == Loc::Stack(1)),
            "converged worklist (limit={limit}) should drop dead store to s1: {:?}",
            out.edits
        );
    }
}

#[test]
fn large_function_2000_blocks_4000_vregs_completes_fast() {
    // 2000 blocks, 4000 vregs, with ~2500 non-local vregs live across blocks
    // so `non_local * nb = 5_000_000 > DENSE_LIVENESS_THRESHOLD (4_194_304)`,
    // exercising the production word-parallel bitset path end-to-end.
    let e = env(8);
    let nb = 2000usize;
    let n_global = 2500usize;
    let n_local = 1500usize;
    let mut f = RaFunc::default();
    let globals: Vec<VReg> = (0..n_global).map(|_| f.new_vreg(RegClass::Int)).collect();
    let locals: Vec<VReg> = (0..n_local).map(|_| f.new_vreg(RegClass::Int)).collect();

    // B0: define all `globals`
    f.begin_block();
    for &v in &globals {
        let s = f.operands.len() as u32;
        f.operands.push(Operand::new(Reg::vreg(v), OperandKind::Def));
        f.add_inst(s, 0, NO_CLOBBER);
    }
    f.add_succ(1);

    // B1..B(nb-2): chain with periodic local defs/uses and non-critical loop
    // back-edges (`B(k) -> {B(k+1), B(k+2)}` with latch `B(k+1) -> B(k-1)`).
    for b in 1..nb - 1 {
        f.begin_block();
        if b - 1 < n_local {
            let lv = locals[b - 1];
            let s = f.operands.len() as u32;
            f.operands.push(Operand::new(Reg::vreg(lv), OperandKind::Def));
            f.add_inst(s, 0, NO_CLOBBER);
            let s = f.operands.len() as u32;
            f.operands.push(Operand::new(Reg::vreg(lv), OperandKind::Use));
            f.add_inst(s, 0, NO_CLOBBER);
        } else {
            let gv = globals[b % n_global];
            let s = f.operands.len() as u32;
            f.operands.push(Operand::new(Reg::vreg(gv), OperandKind::Use));
            f.add_inst(s, 0, NO_CLOBBER);
        }
        if b >= 200 && b + 2 < nb && b % 200 == 0 {
            // Branch to latch (b + 1) or fallthrough (b + 2).
            f.add_succ((b + 1) as u32);
            f.add_succ((b + 2) as u32);
        } else if b >= 201 && b + 1 < nb && b % 200 == 1 {
            // Latch block (single pred b-1, single succ header b-2): no critical edge.
            f.add_succ((b - 2) as u32);
        } else {
            f.add_succ((b + 1) as u32);
        }
    }

    // Final block B(nb-1): use all `globals` so every one is live across all 2000 blocks.
    f.begin_block();
    for &v in &globals {
        let s = f.operands.len() as u32;
        f.operands.push(Operand::new(Reg::vreg(v), OperandKind::Use));
        f.add_inst(s, 0, NO_CLOBBER);
    }

    let t0 = std::time::Instant::now();
    let mut ra = RegAllocator::new();
    let mut out = RaOutput::default();
    ra.run(&f, &e, &mut out).expect("2000-block/4000-vreg allocation must succeed");
    let elapsed = t0.elapsed();
    assert!(ra.intervals.iter().filter(|it| it.vreg < n_global as u32).count() >= n_global);
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "2000-block/4000-vreg regalloc took too long: {elapsed:?}"
    );
}

/// The loop of [`loop_values_a_call_evicts_are_reloaded_after_it`].
fn rare_call_loop() -> (Prog, u32, u32) {
    // a, b, d and i live around the loop; the call in B2 takes the three
    // caller-saved registers, so two of them lose theirs there.
    //
    // B0: a = 5; b = 6; d = 7; n = 4; m1 = -1; jump B1(n)
    // B1(i): t = a op i; u = b op t; w = d op u; out w; c = i op a; brif c, B2, B3
    // B2: call; jump B4         B3: jump B4
    // B4: i2 = i + m1; brif i2, B5, B6
    // B5: jump B1(i2)
    // B6: out a; out b; out d; ret
    let mut f = RaFunc::default();
    let v: Vec<VReg> = (0..12).map(|_| f.new_vreg(RegClass::Int)).collect();
    let (a, b, d, n, m1, i, t, u, w, c, i2) = (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10]);
    let mut insts: Vec<TI> = Vec::new();
    let caller: PRegSet = PRegSet::EMPTY.with(PReg(0)).with(PReg(1)).with(PReg(2));
    let mut emit = |f: &mut RaFunc, t: TI| {
        let s = f.operands.len() as u32;
        let mut clob = NO_CLOBBER;
        match &t {
            TI::Const(d, _) => f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def)),
            TI::Op(d, a, b, _) => {
                f.operands.push(Operand::new(Reg::vreg(*d), OperandKind::Def));
                f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use));
                f.operands.push(Operand::new(Reg::vreg(*b), OperandKind::Use));
            }
            TI::Out(a) | TI::CondBr(a) => f.operands.push(Operand::new(Reg::vreg(*a), OperandKind::Use)),
            TI::Call => clob = f.add_clobber_set(caller),
            _ => {}
        }
        f.add_inst(s, 0, clob);
        insts.push(t);
    };
    f.begin_block();
    for t in [TI::Const(a, 5), TI::Const(b, 6), TI::Const(d, 7), TI::Const(n, 4), TI::Const(m1, u64::MAX), TI::Jump] {
        emit(&mut f, t);
    }
    f.add_succ(1);
    f.add_arg(n);
    f.begin_block();
    f.add_param(i);
    for t in [TI::Op(t, a, i, 0), TI::Op(u, b, t, 1), TI::Op(w, d, u, 2), TI::Out(w), TI::Op(c, i, a, 2), TI::CondBr(c)] {
        emit(&mut f, t);
    }
    f.add_succ(2);
    f.add_succ(3);
    f.begin_block();
    for t in [TI::Call, TI::Jump] {
        emit(&mut f, t);
    }
    f.add_succ(4);
    f.begin_block();
    emit(&mut f, TI::Jump);
    f.add_succ(4);
    f.begin_block();
    for t in [TI::Op(i2, i, m1, 0), TI::CondBr(i2)] {
        emit(&mut f, t);
    }
    f.add_succ(5);
    f.add_succ(6);
    f.begin_block();
    emit(&mut f, TI::Jump);
    f.add_succ(1);
    f.add_arg(i2);
    f.begin_block();
    for t in [TI::Out(a), TI::Out(b), TI::Out(d), TI::Ret] {
        emit(&mut f, t);
    }
    let (call_end, latch) = (f.blocks[2].inst_end, f.blocks[5].inst_start);
    assert_eq!(f.blocks[5].inst_end, latch + 1);
    (Prog { f, insts }, call_end, latch)
}

#[test]
fn loop_values_a_call_evicts_are_reloaded_after_it() {
    // With `reload_after_call`, the value the call in B2 evicts (`d`) is
    // reloaded right after it, on the way back from the call, not in the
    // latch B5, which every turn takes. Without the rule the latch reloads
    // it. (`b` loses its register at the top of the loop, which has nothing
    // to do with the call: the latch reloads it either way.)
    let (prog, call_end, latch) = rare_call_loop();
    let e = env(5);
    let want = run_ref(&prog);
    let reloads = |off: bool| {
        RAC_OFF.with(|c| c.set(off));
        let mut ra = RegAllocator::new();
        let mut o = RaOutput::default();
        ra.run(&prog.f, &e, &mut o).unwrap();
        RAC_OFF.with(|c| c.set(false));
        for seed in 1..8 {
            assert_eq!(run_alloc(&prog, &o, &e, seed), want, "off={off}\n{:?}\n{}", o.edits, ra.dump());
        }
        let is_reload = |m: &&Edit| matches!((m.from, m.to), (Loc::Stack(_), Loc::Reg(_)));
        let at_latch = o.edits.iter().filter(is_reload).filter(|m| m.gap == latch).count();
        let in_call_block = o.edits.iter().filter(is_reload).filter(|m| m.gap < call_end && m.gap > call_end - 2).count();
        (at_latch, in_call_block, format!("{:?}\n{}", o.edits, ra.dump()))
    };
    let (on, on_call, dump_on) = reloads(false);
    let (off, off_call, dump_off) = reloads(true);
    assert!(on_call > off_call, "the call's block reloads:\n{dump_on}\ncontrol:\n{dump_off}");
    assert!(on < off, "fewer reloads in the latch ({on} vs {off}):\n{dump_on}\ncontrol:\n{dump_off}");
}

/// Negative control for the `blocked` guard of `reload_after_call` (Lean:
/// `reg_written_breaks`, `clobbered_breaks`): without it, a register another
/// piece or a later call takes is handed out, and the random programs of
/// [`random_programs`] miscompute or are rejected.
#[test]
fn reload_after_call_without_its_guard_miscompiles() {
    RAC_IGNORE_BLOCKED.with(|c| c.set(true));
    let mut broken = None;
    for seed in 1..seeds(3000) {
        let nregs = 4 + (seed % 5) as usize;
        let p = gen_prog(seed, nregs);
        let e = env(nregs);
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ra = RegAllocator::new();
            let mut o = RaOutput::default();
            ra.run(&p.f, &e, &mut o).is_ok() && run_alloc(&p, &o, &e, seed) == run_ref(&p)
        }));
        if !matches!(ok, Ok(true)) {
            broken = Some(seed);
            break;
        }
    }
    RAC_IGNORE_BLOCKED.with(|c| c.set(false));
    assert!(broken.is_some(), "the guard must be load-bearing");
}
