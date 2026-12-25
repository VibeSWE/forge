//! MSVC C++ EH: a function with unwind edges, compiled as its parent and
//! funclets ([`forge_codegen::wineh::outline`]) and laid out as one
//! function for `__CxxFrameHandler3`:
//!
//! ```text
//! parent            the function's own record and FuncInfo
//! catch funclet ... a range each, with the FuncInfo (handler entries)
//! cleanup code      a range without handler
//! entries           catch-all entries of `catch (rust_panic&)` funclets,
//!                   one entry per cleanup pad: a range each
//! ```
//!
//! Each piece is compiled on its own ([`crate::X64Isa`]); the parent's frame
//! is laid out first, and the funclets address its slots from the
//! establisher frame. Calls take their state from the pad their `invoke`
//! unwinds to; the IP-to-state map follows the return addresses (a call's
//! state starts one byte into it and ends one byte past it, so that its
//! return address maps to it).

use forge_codegen::wineh::{FuncletKind, Outlined};
use forge_codegen::{
    CodegenError, CompiledFunction, Constant, CxxFuncInfo, CxxHandler, CxxTryBlock, CxxUnwindEntry, Reloc, RelocKind, RelocTarget, UnwindInfo,
    Win64Range,
};
use forge_ir::{DataId, FuncId};

use crate::emit::{EhOut, NO_BLOCK};

/// The record of an entry: no prologue, no unwind codes.
const ENTRY_RECORD: [u8; 4] = [1, 0, 0, 0];

/// `HT_IsReference`: `catch (rust_panic&)` receives the exception object's
/// address.
const HT_REFERENCE: u32 = 0x8;
/// `HT_IsStdDotDot`: `catch (...)`.
const HT_ELLIPSIS: u32 = 0x40;

fn err<T>(m: impl Into<String>) -> Result<T, CodegenError> {
    Err(CodegenError::Invalid(m.into()))
}

/// Lays out the compiled pieces of `o` (in its order) as one function.
/// `func` is the function's id (the target of the landing addresses), and
/// `typeinfo` the `TypeDescriptor` that `catch (rust_panic&)` names.
pub(crate) fn assemble(
    o: &Outlined,
    pieces: Vec<(CompiledFunction, EhOut)>,
    func: FuncId,
    typeinfo: Option<DataId>,
) -> Result<CompiledFunction, CodegenError> {
    let mut code: Vec<u8> = Vec::new();
    let mut relocs: Vec<Reloc> = Vec::new();
    let mut constants: Vec<Constant> = Vec::new();
    let mut lines = Vec::new();
    let mut num_insts = 0;
    let mut base = Vec::with_capacity(pieces.len());
    let mut reloc_range = Vec::with_capacity(pieces.len());
    let mut ranges = Vec::new();
    let mut record = Vec::new();
    let mut align = 16u32;
    for (k, (cf, _)) in pieces.iter().enumerate() {
        let piece_align = cf.align.max(16);
        align = align.max(piece_align);
        if k > 0 {
            code.resize(code.len().next_multiple_of(piece_align as usize), 0xCC);
        }
        let b = code.len() as u32;
        base.push(b);
        code.extend_from_slice(&cf.code);
        let r0 = relocs.len();
        relocs.extend(cf.relocs.iter().map(|r| Reloc { offset: r.offset + b, ..*r }));
        reloc_range.push(r0..relocs.len());
        constants.extend(cf.constants.iter().map(|c| Constant {
            refs: c.refs.iter().map(|at| at + b).collect(),
            imm8_refs: c.imm8_refs.iter().map(|at| at + b).collect(),
            ..c.clone()
        }));
        lines.extend(cf.lines.iter().map(|&(at, loc)| (at + b, loc)));
        num_insts += cf.num_insts;
        let UnwindInfo::WindowsX64 { record: r, .. } = &cf.unwind else { return err("a funclet piece without a Win64 frame") };
        if k == 0 {
            record = r.clone();
        } else {
            let handler = matches!(o.funclets[k].kind, FuncletKind::Catch { .. });
            ranges.push(Win64Range { start: b, end: code.len() as u32, record: r.clone(), handler });
        }
    }
    let parent_len = pieces[0].0.code.len() as u32;
    let parent = &pieces[0].1;

    // A catch funclet returns the address of its landing.
    for (k, fl) in o.funclets.iter().enumerate() {
        let Some((to, block)) = fl.returns_to else { continue };
        let at = pieces[to].1.block_off.get(block.index()).copied().unwrap_or(NO_BLOCK);
        if at == NO_BLOCK {
            return err(format!("the landing {block} has no code"));
        }
        let target = i64::from(base[to] + at);
        for r in &mut relocs[reloc_range[k].clone()] {
            if r.kind == RelocKind::X86PcRel32 && r.target == RelocTarget::Func(func) && r.addend == i64::from(crate::LANDING_MARK) {
                r.addend = target;
            }
        }
    }
    if relocs.iter().any(|r| r.target == RelocTarget::Func(func) && r.addend == i64::from(crate::LANDING_MARK)) {
        return err("a landing address outside a catch funclet");
    }

    // Entries: `mov qword [rdx + catch object], 0; jmp handler` for the
    // catch-all handler of `catch (rust_panic&)`, `mov ecx, selector; jmp
    // cleanups` for each cleanup pad.
    let rel32 = |code: &mut Vec<u8>, to: u32| {
        let next = code.len() as u32 + 4;
        code.extend_from_slice(&(to.wrapping_sub(next) as i32).to_le_bytes());
    };
    let obj = o.catch_obj.map(|s| parent.slot_off[s.index()]);
    let mut catch_all = vec![None; o.funclets.len()];
    let mut entries = Vec::new();
    for (k, fl) in o.funclets.iter().enumerate() {
        if let FuncletKind::Catch { rust: true, .. } = fl.kind {
            let Some(obj) = obj else { return err("a catch (rust_panic&) handler without its object slot") };
            code.resize(code.len().next_multiple_of(4), 0xCC);
            let at = code.len() as u32;
            code.extend_from_slice(&[0x48, 0xC7, 0x82]);
            code.extend_from_slice(&obj.to_le_bytes());
            code.extend_from_slice(&0u32.to_le_bytes());
            code.push(0xE9);
            rel32(&mut code, base[k]);
            ranges.push(Win64Range { start: at, end: code.len() as u32, record: ENTRY_RECORD.to_vec(), handler: true });
            catch_all[k] = Some(at);
            entries.push(at);
        }
    }
    let cleanups = o.states.iter().filter_map(|s| s.cleanup).max().map_or(0, |m| m + 1);
    let mut action = Vec::with_capacity(cleanups as usize);
    if cleanups > 0 {
        let Some(c) = o.funclets.iter().position(|fl| fl.kind == FuncletKind::Cleanup) else {
            return err("cleanup states without cleanup code");
        };
        for sel in 0..cleanups {
            code.resize(code.len().next_multiple_of(4), 0xCC);
            let at = code.len() as u32;
            code.push(0xB9);
            code.extend_from_slice(&sel.to_le_bytes());
            code.push(0xE9);
            rel32(&mut code, base[c]);
            ranges.push(Win64Range { start: at, end: code.len() as u32, record: ENTRY_RECORD.to_vec(), handler: false });
            action.push(at);
            entries.push(at);
        }
    }

    // The state of the code: each piece's base state, and the state of the
    // pad of each invoking call around its return address.
    let mut ip: Vec<(u32, i32)> = Vec::new();
    for (k, (cf, eh)) in pieces.iter().enumerate() {
        let fl = &o.funclets[k];
        ip.push((base[k], fl.base_state));
        for &(start, len, pad) in &eh.call_sites {
            let Some(&(_, s)) = fl.pad_states.iter().find(|p| p.0.index() as u32 == pad) else {
                return err(format!("a call unwinds to block{pad}, which has no state"));
            };
            let at = base[k] + start;
            ip.push((at + 1, s));
            if at + len + 1 < base[k] + cf.code.len() as u32 {
                ip.push((at + len + 1, fl.base_state));
            }
        }
    }
    for &at in &entries {
        ip.push((at, -1));
    }
    let mut ip_to_state: Vec<(u32, i32)> = Vec::with_capacity(ip.len());
    for (at, s) in ip {
        if let Some(last) = ip_to_state.last_mut()
            && last.0 == at
        {
            last.1 = s;
        } else {
            ip_to_state.push((at, s));
        }
    }
    ip_to_state.dedup_by(|b, a| a.1 == b.1);

    let try_blocks = o
        .tries
        .iter()
        .map(|t| {
            let k = t.funclet;
            let frame = pieces[k].1.frame_size + 16;
            let body = base[k];
            let handlers = if t.rust {
                vec![
                    CxxHandler { adjectives: HT_REFERENCE, type_descriptor: typeinfo, catch_obj: obj.unwrap_or(0) as i32, handler: body, frame },
                    CxxHandler { adjectives: HT_ELLIPSIS, type_descriptor: None, catch_obj: 0, handler: catch_all[k].unwrap_or(body), frame },
                ]
            } else {
                vec![CxxHandler { adjectives: HT_ELLIPSIS, type_descriptor: None, catch_obj: 0, handler: body, frame }]
            };
            CxxTryBlock { try_low: t.try_low, try_high: t.try_high, catch_high: t.catch_high, handlers }
        })
        .collect();
    let unwind_map = o.states.iter().map(|s| CxxUnwindEntry { to_state: s.to_state, action: s.cleanup.map(|sel| action[sel as usize]) }).collect();
    let cxx = CxxFuncInfo { unwind_map, try_blocks, ip_to_state, unwind_help: parent.unwind_help as i32 };
    let debug_frame_base = pieces[0].0.debug_frame_base;
    let debug_slots = pieces[0].0.debug_slots.clone();
    // The pieces and entry stubs above use `u32` offsets and wrapping `i32`
    // displacements; both are exact only below 2 GiB of combined code.
    if code.len() > i32::MAX as usize {
        return err("function too large: code exceeds 2 GiB");
    }
    Ok(CompiledFunction {
        code,
        relocs,
        align,
        unwind: UnwindInfo::WindowsX64 { record, code_len: parent_len, ranges, cxx: Some(Box::new(cxx)) },
        num_insts,
        lsda: Vec::new(),
        lines,
        cold: false,
        debug_frame_base,
        debug_slots,
        jump_tables: Vec::new(),
        constants,
    })
}
