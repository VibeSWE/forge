//! Lossless storage for whole-program IR bodies (both legacy text and
//! binary `forge-lto 3`). The header and symbol names stay readable without
//! inflating the body (including on cache hits).

use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use bincode::Options;

use crate::{BitSet, BlockCall, DataId, FuncId, Function, InstData, Module, ModuleDecls, Symbol};

const TAG: &[u8] = b"\xffLZ4";
// LZ4 blocks have an external size. Bound each allocation made from disk
// data. Larger modules can always use the original text representation.
const MAX_BODY: usize = 64 << 20;
const MIN_BODY: usize = 16 << 10;
const CHUNKED: &[u8] = b"\xffLZB";
const RAW: &[u8] = b"\xffRAW";
const CHUNK: usize = 1 << 20;
const MAX_CHUNKED: usize = 256 << 20;

fn write_chunks(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    out.write_all(CHUNKED)?;
    out.write_all(&(bytes.len() as u32).to_le_bytes())?;
    let mut buffer = vec![0; lz4_flex::block::get_maximum_output_size(CHUNK)];
    for chunk in bytes.chunks(CHUNK) {
        let len = lz4_flex::block::compress_into(chunk, &mut buffer).map_err(io::Error::other)?;
        let payload = if len < chunk.len() { &buffer[..len] } else { chunk };
        out.write_all(&(payload.len() as u32).to_le_bytes())?;
        out.write_all(payload)?;
    }
    Ok(())
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid Forge IR sidecar")
}

fn read_size(input: &mut &[u8]) -> io::Result<usize> {
    let (size, rest) = input.split_first_chunk::<4>().ok_or_else(invalid)?;
    *input = rest;
    Ok(u32::from_le_bytes(*size) as usize)
}

fn read_chunks(header: &[u8], mut input: &[u8]) -> io::Result<Vec<u8>> {
    let size = read_size(&mut input)?;
    if size > MAX_CHUNKED || size > input.len().saturating_mul(255) {
        return Err(invalid());
    }
    let mut text = Vec::with_capacity(header.len().checked_add(size).ok_or_else(invalid)?);
    text.extend_from_slice(header);
    let mut remaining = size;
    while remaining > 0 {
        let chunk = remaining.min(CHUNK);
        let packed = read_size(&mut input)?;
        let (block, rest) = input.split_at_checked(packed).ok_or_else(invalid)?;
        input = rest;
        if packed == chunk {
            text.extend_from_slice(block);
        } else {
            if packed > chunk || chunk > packed.saturating_mul(255) {
                return Err(invalid());
            }
            let start = text.len();
            text.resize(start + chunk, 0);
            if lz4_flex::block::decompress_into(block, &mut text[start..]).map_err(|_| invalid())? != chunk {
                return Err(invalid());
            }
        }
        remaining -= chunk;
    }
    if !input.is_empty() {
        return Err(invalid());
    }
    Ok(text)
}

pub fn write_body(out: &mut impl Write, text: &str) -> io::Result<()> {
    write_raw_body(out, text.as_bytes(), false)
}

/// Write a binary payload, always prefixed with a `0xff` marker (`\xffLZ4`,
/// `\xffLZB`, or `\xffRAW`) so `decode` locates the exact boundary after the
/// UTF-8 header and name lines even if the payload contains `0xff` bytes.
pub fn write_binary_body(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    write_raw_body(out, bytes, true)
}

/// Like [`write_binary_body`], compressing directly into `out` to avoid an
/// intermediate compressed buffer copy on the common LZ4 path.
pub fn append_binary_body(out: &mut Vec<u8>, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_BODY && bytes.len() <= MAX_CHUNKED {
        return write_chunks(out, bytes);
    }
    if (MIN_BODY..=MAX_BODY).contains(&bytes.len()) {
        let base = out.len();
        let max_out = lz4_flex::block::get_maximum_output_size(bytes.len());
        out.reserve(TAG.len() + 4 + max_out);
        out.extend_from_slice(TAG);
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        let data_start = out.len();
        out.resize(data_start + max_out, 0);
        let compressed_len = lz4_flex::block::compress_into(bytes, &mut out[data_start..]).map_err(io::Error::other)?;
        if TAG.len() + 4 + compressed_len < bytes.len() {
            out.truncate(data_start + compressed_len);
            return Ok(());
        }
        out.truncate(base);
    }
    out.extend_from_slice(RAW);
    out.extend_from_slice(bytes);
    Ok(())
}

fn write_raw_body(out: &mut impl Write, bytes: &[u8], tag_raw: bool) -> io::Result<()> {
    if bytes.len() > MAX_BODY && bytes.len() <= MAX_CHUNKED {
        return write_chunks(out, bytes);
    }
    if (MIN_BODY..=MAX_BODY).contains(&bytes.len()) {
        let block = lz4_flex::block::compress_prepend_size(bytes);
        if block.len() + TAG.len() < bytes.len() {
            out.write_all(TAG)?;
            return out.write_all(&block);
        }
    }
    if tag_raw {
        out.write_all(RAW)?;
    }
    out.write_all(bytes)
}

/// Return the original header, names and IR for raw text, raw binary, and
/// either LZ4 encoding.
pub fn decode(data: Vec<u8>) -> io::Result<Vec<u8>> {
    decode_split(data).map(|(bytes, _)| bytes)
}

/// Like [`decode`], also returning the byte offset where the decoded body
/// begins (immediately after the header and symbol name lines).
pub fn decode_split(mut data: Vec<u8>) -> io::Result<(Vec<u8>, usize)> {
    let binary = data.starts_with(b"forge-lto 3 ")
        || data.starts_with(b"forge-lto 7 ")
        || data.starts_with(b"forge-lto 8 ")
        || data.starts_with(b"forge-lto 9 ");
    // 0xff cannot occur in the UTF-8 header or symbol names.
    let Some(i) = data.iter().position(|&b| b == 0xff) else {
        return if binary { Err(invalid()) } else { Ok((data, 0)) };
    };
    if i == 0 || data[i - 1] != b'\n' {
        return Err(invalid());
    }
    if binary {
        let prefix = std::str::from_utf8(&data[..i]).map_err(|_| invalid())?;
        let (header, names) = prefix.split_once('\n').ok_or_else(invalid)?;
        let mut counts = header.split_ascii_whitespace().skip(2);
        let mut count = || counts.next().and_then(|n| n.parse::<usize>().ok()).ok_or_else(invalid);
        let expected = count()?.checked_add(count()?).ok_or_else(invalid)?;
        if names.bytes().filter(|&b| b == b'\n').count() != expected {
            return Err(invalid());
        }
    }
    if data[i..].starts_with(RAW) {
        // Large sidecars are stored raw. Strip the marker in place to avoid
        // allocating a second copy of the entire index and body blob.
        data.drain(i..i + RAW.len());
        return Ok((data, i));
    }
    if let Some(blocks) = data[i..].strip_prefix(CHUNKED) {
        return Ok((read_chunks(&data[..i], blocks)?, i));
    }
    let block = data[i..].strip_prefix(TAG).ok_or_else(invalid)?;
    let (size, body) = lz4_flex::block::uncompressed_size(block).map_err(|_| invalid())?;
    if size > MAX_BODY || size > body.len().saturating_mul(255) {
        return Err(invalid());
    }
    let mut text = data[..i].to_vec();
    text.resize(i.checked_add(size).ok_or_else(invalid)?, 0);
    let written = lz4_flex::block::decompress_into(body, &mut text[i..]).map_err(|_| invalid())?;
    if written != size {
        return Err(invalid());
    }
    Ok((text, i))
}

/// Index entry for one defined function in a binary `forge-lto 3` module.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct BinFuncEntry {
    pub id: FuncId,
    pub func_refs: Vec<FuncId>,
    pub data_refs: Vec<DataId>,
    pub offset: u32,
    pub len: u32,
}

/// Header section of a binary `forge-lto 3` module: declarations plus
/// per-function symbol references and byte ranges into the body blob.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BinIndex {
    pub decls: ModuleDecls,
    pub funcs: Vec<BinFuncEntry>,
}

#[derive(serde::Serialize)]
struct BinIndexRef<'a> {
    decls: &'a ModuleDecls,
    funcs: &'a [BinFuncEntry],
}

fn collect_body_refs(f: &Function) -> (Vec<FuncId>, Vec<DataId>) {
    let mut func_refs = Vec::new();
    let mut data_refs = Vec::new();
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::Call { callee, .. } => func_refs.push(callee),
            InstData::SymbolAddr { sym: Symbol::Func(id), .. } => func_refs.push(id),
            InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => data_refs.push(id),
            _ => {}
        }
    }
    func_refs.sort_unstable();
    func_refs.dedup();
    data_refs.sort_unstable();
    data_refs.dedup();
    (func_refs, data_refs)
}

/// Encode `module` into the binary `forge-lto 3` payload (`[index_len][BinIndex][bodies]`).
pub fn encode_binary_module(module: &Module) -> io::Result<Vec<u8>> {
    if module.decls.ptr_32 || module.defined_funcs().any(|(_, f)| f.ptr_32) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 requires 64-bit pointers"));
    }
    if module.defined_funcs().any(|(_, f)| f.stack_protector != crate::StackProtector::None) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support stack_protector"));
    }
    if module.defined_funcs().any(|(_, f)| f.opt_size != crate::OptSize::None) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support opt_size"));
    }
    if module.defined_funcs().any(|(_, f)| !f.ro_slices.is_empty()) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support ro_slices"));
    }
    if module.defined_funcs().any(|(_, f)| !f.ro_slice_loads.is_empty()) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support ro_slice_loads"));
    }
    if module.decls.datas.iter().any(|d| d.used || d.compiler_used) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support used statics"));
    }
    if !module.decls.data_aliases.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support data aliases"));
    }
    if module.decls.datas.iter().any(|d| d.section.is_some()) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support link_section"));
    }
    if module.decls.funcs.iter().any(|f| f.target_features.is_some() || f.explicit_target_features) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support target_features"));
    }
    if module.decls.commute_float_nans {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support commute_float_nans"));
    }
    if module.decls.no_builtins {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support no_builtins"));
    }
    if module.decls.unordered_float_zeros {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support unordered_float_zeros"));
    }
    if module.decls.wasm_simd() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support wasm_simd"));
    }
    if !module.decls.wasm_features.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support wasm_features"));
    }
    if module.decls.funcs.iter().any(|f| f.wasm_import.is_some()) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support wasm imports"));
    }
    if module.decls.funcs.iter().any(|f| f.align != 0) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "forge-lto 3 does not support function alignment"));
    }
    let work: Vec<(FuncId, &Function)> = module.defined_funcs().collect();
    let n = work.len();
    type EncodedFunc = (Vec<FuncId>, Vec<DataId>, Vec<u8>);
    let encode_one = |f: &Function| -> io::Result<EncodedFunc> {
        let (frefs, drefs) = collect_body_refs(f);
        let bytes = bincode::DefaultOptions::new().serialize(f).map_err(io::Error::other)?;
        Ok((frefs, drefs, bytes))
    };
    let encoded: Vec<EncodedFunc> = if n >= 128 && crate::threads::limit() > 1 {
        let slots: Vec<std::sync::Mutex<Option<io::Result<EncodedFunc>>>> =
            (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        crate::threads::run(n / 32 + 1, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let res = encode_one(work[k].1);
                *slots[k].lock().unwrap() = Some(res);
            }
        });
        slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect::<io::Result<Vec<_>>>()?
    } else {
        work.iter().map(|(_, f)| encode_one(f)).collect::<io::Result<Vec<_>>>()?
    };

    let total_bodies: usize = encoded.iter().map(|(_, _, b)| b.len()).sum();
    if total_bodies > u32::MAX as usize {
        return Err(io::Error::other("binary LTO bodies exceed 4 GiB"));
    }
    let mut entries = Vec::with_capacity(n);
    let mut offset = 0u32;
    for ((id, _), (func_refs, data_refs, bytes)) in work.into_iter().zip(&encoded) {
        let len = bytes.len() as u32;
        entries.push(BinFuncEntry { id, func_refs: func_refs.clone(), data_refs: data_refs.clone(), offset, len });
        offset += len;
    }
    let index_bytes = bincode::DefaultOptions::new()
        .serialize(&BinIndexRef { decls: &module.decls, funcs: &entries })
        .map_err(io::Error::other)?;
    if index_bytes.len() > u32::MAX as usize {
        return Err(io::Error::other("binary LTO index exceeds 4 GiB"));
    }
    let mut out = Vec::with_capacity(4 + index_bytes.len() + total_bodies);
    out.extend_from_slice(&(index_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&index_bytes);
    for (_, _, bytes) in encoded {
        out.extend_from_slice(&bytes);
    }
    Ok(out)
}

fn decode_binary<T: serde::de::DeserializeOwned>(mut bytes: &[u8]) -> io::Result<T> {
    let len = bytes.len() as u64;
    // In bincode 1.3 the slice-based deserialize ignores the byte limit.
    let value = bincode::DefaultOptions::new()
        .with_limit(len.min(MAX_CHUNKED as u64))
        .deserialize_from(&mut bytes)
        .map_err(|_| invalid())?;
    if !bytes.is_empty() {
        return Err(invalid());
    }
    Ok(value)
}

fn body_range(entry: &BinFuncEntry) -> io::Result<std::ops::Range<usize>> {
    let start = entry.offset as usize;
    let end = start.checked_add(entry.len as usize).ok_or_else(invalid)?;
    Ok(start..end)
}

/// Bound the per-function body array a module decode allocates: one
/// `Option<Function>` per declared function. A 256 MiB index can declare tens
/// of millions of functions (a minimal `FuncDecl` is a few bytes), far more
/// than the decode budget holds.
fn check_body_slots(num_funcs: usize) -> io::Result<()> {
    if num_funcs > crate::wire::MAX_DECODE_BYTES / std::mem::size_of::<Option<Function>>() {
        return Err(invalid());
    }
    Ok(())
}

/// Branch arguments are read by the target block's parameter position
/// (`heapfwd`, `unroll`, the x86-64 ABI) and `compact` asserts on the
/// dangling value a missing argument leaves. The verifier checks this for
/// laid-out calls; a body decoded from disk must be checked before any pass
/// sees it. Only laid-out calls: a pass that removes a block parameter fixes
/// the incoming edges of the CFG, which is the layout, and a dead block may
/// keep stale arguments.
fn check_branch_arity(body: &Function) -> io::Result<()> {
    let check = |bc: &BlockCall| -> io::Result<()> {
        if body.list(bc.args).len() != body.blocks[bc.block.index()].params.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Forge sidecar branch argument count does not match the target block",
            ));
        }
        Ok(())
    };
    for &b in &body.layout {
        for &i in &body.blocks[b.index()].insts {
            match body.insts[i.index()] {
                InstData::Jump { dest } => check(&dest)?,
                InstData::Brif { then_dest, else_dest, .. } => {
                    check(&then_dest)?;
                    check(&else_dest)?;
                }
                InstData::Invoke { normal, unwind, .. } => {
                    check(&normal)?;
                    check(&unwind)?;
                }
                InstData::Switch { table, .. } => {
                    let switch = body.switches.get(table.index()).ok_or_else(invalid)?;
                    for (_, bc) in &switch.cases {
                        check(bc)?;
                    }
                    check(&switch.default)?;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Decode and validate the index before any bodies are deserialized.
pub fn decode_binary_index(payload: &[u8]) -> io::Result<(BinIndex, &[u8])> {
    let (len_bytes, rest) = payload.split_first_chunk::<4>().ok_or_else(invalid)?;
    let index_len = u32::from_le_bytes(*len_bytes) as usize;
    let (index_slice, bodies) = rest.split_at_checked(index_len).ok_or_else(invalid)?;
    let index: BinIndex = decode_binary(index_slice)?;
    let decls = &index.decls;
    let func_in_bounds = |id: FuncId| id.index() < decls.funcs.len();
    let data_in_bounds = |id: DataId| id.index() < decls.datas.len();
    if crate::verify::check_decls(decls).is_err()
        || decls.personality.is_some_and(|id| !func_in_bounds(id))
        || decls.debug.as_ref().is_some_and(|d| d.funcs.iter().any(|f| !func_in_bounds(f.func)))
        || decls.datas.iter().flat_map(|d| &d.relocs).any(|r| match r.target {
            Symbol::Func(id) => !func_in_bounds(id),
            Symbol::Data(id) => !data_in_bounds(id),
        })
    {
        return Err(invalid());
    }

    let mut seen = BitSet::new(decls.funcs.len());
    let mut end = 0;
    for entry in &index.funcs {
        let range = body_range(entry)?;
        // Both writers pack the bodies consecutively in index order.
        if range.start != end || range.is_empty() || range.end > bodies.len()
            || !func_in_bounds(entry.id) || !seen.insert(entry.id.index())
            || !entry.func_refs.iter().copied().all(func_in_bounds)
            || !entry.data_refs.iter().copied().all(data_in_bounds)
        {
            return Err(invalid());
        }
        end = range.end;
    }
    if end != bodies.len() {
        return Err(invalid());
    }
    Ok((index, bodies))
}

fn decode_binary_func(bodies: &[u8], entry: &BinFuncEntry, decls: &ModuleDecls) -> io::Result<Function> {
    let slice = bodies.get(body_range(entry)?).ok_or_else(invalid)?;
    let mut body: Function = decode_binary(slice)?;
    let decl = decls.funcs.get(entry.id.index()).ok_or_else(invalid)?;
    if body.name != decl.name || body.sig != decl.sig || body.layout.is_empty()
        || body.insts.len() != body.results.len()
        // bincode restores any index: every later reader trusts them.
        || crate::verify::check_indices(&body, Some(decls)).is_err()
    {
        return Err(invalid());
    }
    check_branch_arity(&body)?;
    let mut blocks = BitSet::new(body.blocks.len());
    let mut insts = BitSet::new(body.insts.len());
    for block in &body.layout {
        let data = body.blocks.get(block.index()).ok_or_else(invalid)?;
        if !blocks.insert(block.index()) {
            return Err(invalid());
        }
        for inst in &data.insts {
            if inst.index() >= body.insts.len() || !insts.insert(inst.index()) {
                return Err(invalid());
            }
        }
    }
    // A forged summary can otherwise hide references during dependency pruning.
    let (func_refs, data_refs) = collect_body_refs(&body);
    if func_refs != entry.func_refs || data_refs != entry.data_refs {
        return Err(invalid());
    }
    // A payload written before pool ownership may share lists or tables.
    // bincode bounds bytes read, not bytes allocated: the copies get what
    // is left of the wire reader's per-body budget after the payload.
    body.try_unshare_pool_entries(crate::wire::MAX_DECODE_BYTES.saturating_sub(slice.len()))
        .map_err(|_| invalid())?;
    Ok(body)
}

/// Build a pruned payload containing only entries where `keep[i]` is true.
/// Check the complete payload size before allocating or copying any body bytes.
pub fn encode_pruned_binary(
    decls: &ModuleDecls,
    funcs: &[BinFuncEntry],
    bodies: &[u8],
    keep: &[bool],
    max_bytes: usize,
) -> io::Result<Vec<u8>> {
    if funcs.len() != keep.len() {
        return Err(invalid());
    }
    let mut entries = Vec::new();
    let mut total_bodies = 0usize;
    for (entry, &live) in funcs.iter().zip(keep) {
        if live {
            let offset = u32::try_from(total_bodies).map_err(|_| invalid())?;
            total_bodies = total_bodies.checked_add(entry.len as usize).ok_or_else(invalid)?;
            if total_bodies > max_bytes || body_range(entry)?.end > bodies.len() {
                return Err(invalid());
            }
            entries.push(BinFuncEntry { offset, ..entry.clone() });
        }
    }
    let index = BinIndexRef { decls, funcs: &entries };
    let options = bincode::DefaultOptions::new();
    let index_len = u32::try_from(options.serialized_size(&index).map_err(io::Error::other)?).map_err(|_| invalid())?;
    let size = 4usize.checked_add(index_len as usize)
        .and_then(|n| n.checked_add(total_bodies))
        .filter(|&n| n <= max_bytes)
        .ok_or_else(invalid)?;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(&index_len.to_le_bytes());
    options.serialize_into(&mut out, &index).map_err(io::Error::other)?;
    for (entry, &live) in funcs.iter().zip(keep) {
        if live {
            out.extend_from_slice(&bodies[body_range(entry)?]);
        }
    }
    Ok(out)
}

/// Reconstruct a full [`Module`] from a `forge-lto 3` payload.
pub fn decode_binary_module(payload: &[u8]) -> io::Result<Module> {
    let (index, bodies) = decode_binary_index(payload)?;
    decode_indexed_module(index, bodies, None)
}

/// Reconstruct a module from its validated index, optionally skipping dead bodies.
pub fn decode_indexed_module(mut index: BinIndex, bodies: &[u8], keep: Option<&[bool]>) -> io::Result<Module> {
    if keep.is_some_and(|keep| keep.len() != index.funcs.len()) {
        return Err(invalid());
    }
    check_body_slots(index.decls.funcs.len())?;
    index.decls.rebuild_indices();
    let mut module_bodies: Vec<Option<Function>> = vec![None; index.decls.funcs.len()];
    for (i, entry) in index.funcs.iter().enumerate() {
        if keep.is_none_or(|keep| keep[i]) {
            let slot = module_bodies.get_mut(entry.id.index()).ok_or_else(invalid)?;
            *slot = Some(decode_binary_func(bodies, entry, &index.decls)?);
        }
    }
    Ok(Module { decls: index.decls, bodies: module_bodies })
}

// ---- compact fixed-width binary codec (`forge-lto 9`, reading v7 and v8 too) ----

fn write_wire_index(out: &mut Vec<u8>, decls: &ModuleDecls, entries: &[BinFuncEntry]) {
    write_wire_index_to(
        &mut crate::wire::Writer::new(out),
        decls,
        entries.len(),
        entries.iter().map(|entry| (entry, entry.offset)),
    );
}

fn write_wire_entries_to<'a, const COUNT: bool>(
    w: &mut crate::wire::Writer<'_, COUNT>,
    count: usize,
    entries: impl Iterator<Item = (&'a BinFuncEntry, u32)>,
) {
    w.len(count);
    let mut prev_id = 0u32;
    for (entry, offset) in entries {
        w.vars32(entry.id.0.wrapping_sub(prev_id) as i32);
        prev_id = entry.id.0.wrapping_add(1);
        w.varu32(offset);
        w.varu32(entry.len);
        w.len(entry.func_refs.len());
        let mut prev_f = 0u32;
        for fr in &entry.func_refs {
            w.vars32(fr.0.wrapping_sub(prev_f) as i32);
            prev_f = fr.0.wrapping_add(1);
        }
        w.len(entry.data_refs.len());
        let mut prev_d = 0u32;
        for dr in &entry.data_refs {
            w.vars32(dr.0.wrapping_sub(prev_d) as i32);
            prev_d = dr.0.wrapping_add(1);
        }
    }
}

fn write_wire_index_to<'a, const COUNT: bool>(
    w: &mut crate::wire::Writer<'_, COUNT>,
    decls: &ModuleDecls,
    count: usize,
    entries: impl Iterator<Item = (&'a BinFuncEntry, u32)>,
) {
    crate::wire::write_module_decls(w, decls);
    write_wire_entries_to(w, count, entries);
}

fn read_wire_index(bytes: &[u8], budget: usize) -> io::Result<BinIndex> {
    let mut r = crate::wire::Reader::with_budget(bytes, budget);
    let decls = crate::wire::read_module_decls(&mut r)?;
    let (n, mut funcs) = r.vec(5)?;
    let mut prev_id = 0u32;
    for _ in 0..n {
        let id_val = prev_id.wrapping_add(r.vars32()? as u32);
        prev_id = id_val.wrapping_add(1);
        let id = FuncId(id_val);
        let offset = r.varu32()?;
        let len = r.varu32()?;
        let (nf, mut func_refs) = r.vec(1)?;
        let mut prev_f = 0u32;
        for _ in 0..nf {
            let v = prev_f.wrapping_add(r.vars32()? as u32);
            prev_f = v.wrapping_add(1);
            func_refs.push(FuncId(v));
        }
        let (nd, mut data_refs) = r.vec(1)?;
        let mut prev_d = 0u32;
        for _ in 0..nd {
            let v = prev_d.wrapping_add(r.vars32()? as u32);
            prev_d = v.wrapping_add(1);
            data_refs.push(DataId(v));
        }
        funcs.push(BinFuncEntry { id, func_refs, data_refs, offset, len });
    }
    if !r.is_empty() {
        return Err(invalid());
    }
    Ok(BinIndex { decls, funcs })
}

fn validate_wire_index(index: &BinIndex, bodies_len: usize) -> io::Result<()> {
    let decls = &index.decls;
    let func_in_bounds = |id: FuncId| id.index() < decls.funcs.len();
    let data_in_bounds = |id: DataId| id.index() < decls.datas.len();
    if crate::verify::check_decls(decls).is_err()
        || decls.personality.is_some_and(|id| !func_in_bounds(id))
        || decls.debug.as_ref().is_some_and(|d| d.funcs.iter().any(|f| !func_in_bounds(f.func)))
        || decls.datas.iter().flat_map(|d| &d.relocs).any(|r| match r.target {
            Symbol::Func(id) => !func_in_bounds(id),
            Symbol::Data(id) => !data_in_bounds(id),
        })
    {
        return Err(invalid());
    }
    let mut seen = BitSet::new(decls.funcs.len());
    let mut end = 0;
    for entry in &index.funcs {
        let range = body_range(entry)?;
        if range.start != end
            || range.is_empty()
            || range.end > bodies_len
            || !func_in_bounds(entry.id)
            || !seen.insert(entry.id.index())
            || !entry.func_refs.iter().copied().all(func_in_bounds)
            || !entry.data_refs.iter().copied().all(data_in_bounds)
            || entry.func_refs.windows(2).any(|w| w[0] >= w[1])
            || entry.data_refs.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid());
        }
        end = range.end;
    }
    if end != bodies_len {
        return Err(invalid());
    }
    Ok(())
}

/// Encode `module` into the compact `forge-lto 9` payload (`[index_len][wire BinIndex][bodies]`).
pub fn encode_wire_module(module: &Module) -> io::Result<Vec<u8>> {
    let work: Vec<(FuncId, &Function)> = module.defined_funcs().collect();
    let n = work.len();
    const CHUNK_FUNCS: usize = 32;

    let encode_chunk = |chunk: &[(FuncId, &Function)]| -> io::Result<(Vec<BinFuncEntry>, Vec<u8>)> {
        let mut entries = Vec::with_capacity(chunk.len());
        let mut blob = Vec::with_capacity(chunk.len() * 192);
        for &(id, f) in chunk {
            let (func_refs, data_refs) = collect_body_refs(f);
            let start = blob.len();
            let mut w = crate::wire::Writer::new(&mut blob);
            crate::wire::write_function(&mut w, f, false);
            let len = blob.len() - start;
            let offset = u32::try_from(start).map_err(|_| io::Error::other("wire LTO bodies exceed 4 GiB"))?;
            let len = u32::try_from(len).map_err(|_| io::Error::other("wire LTO function exceeds 4 GiB"))?;
            entries.push(BinFuncEntry { id, func_refs, data_refs, offset, len });
        }
        Ok((entries, blob))
    };

    let (decls_bytes, entries, blobs, total_bodies) = if n >= 64 && crate::threads::limit() > 1 {
        let chunks: Vec<&[(FuncId, &Function)]> = work.chunks(CHUNK_FUNCS).collect();
        let num_chunks = chunks.len();
        type EncodedChunk = (Vec<BinFuncEntry>, Vec<u8>);
        let slots: Vec<std::sync::Mutex<Option<io::Result<EncodedChunk>>>> =
            (0..num_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        let decls_slot: std::sync::Mutex<Option<Vec<u8>>> = std::sync::Mutex::new(None);
        // Task 0 encodes `module.decls` concurrently with the function chunks.
        let total_tasks = num_chunks + 1;
        let next = AtomicUsize::new(0);
        crate::threads::run(total_tasks, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= total_tasks {
                    break;
                }
                if k == 0 {
                    let mut buf = Vec::with_capacity(module.decls.funcs.len() * 64 + module.decls.datas.len() * 64);
                    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut buf), &module.decls);
                    *decls_slot.lock().unwrap() = Some(buf);
                } else {
                    let idx = k - 1;
                    let res = encode_chunk(chunks[idx]);
                    *slots[idx].lock().unwrap() = Some(res);
                }
            }
        });
        let decls_bytes = decls_slot.into_inner().unwrap().unwrap();
        let mut entries = Vec::with_capacity(n);
        let mut blobs = Vec::with_capacity(num_chunks);
        let mut total_bodies = 0usize;
        for slot in slots {
            let (mut chunk_entries, blob) = slot.into_inner().unwrap().unwrap()?;
            let base = u32::try_from(total_bodies).map_err(|_| io::Error::other("wire LTO bodies exceed 4 GiB"))?;
            total_bodies = total_bodies.checked_add(blob.len()).ok_or_else(|| io::Error::other("wire LTO bodies exceed 4 GiB"))?;
            if total_bodies > u32::MAX as usize {
                return Err(io::Error::other("wire LTO bodies exceed 4 GiB"));
            }
            for e in &mut chunk_entries {
                e.offset += base;
            }
            entries.extend(chunk_entries);
            blobs.push(blob);
        }
        (Some(decls_bytes), entries, blobs, total_bodies)
    } else {
        let (entries, blob) = encode_chunk(&work)?;
        let total = blob.len();
        (None, entries, vec![blob], total)
    };

    let mut out = if let Some(decls_bytes) = decls_bytes {
        let mut out = Vec::with_capacity(4 + decls_bytes.len() + entries.len() * 16 + total_bodies);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&decls_bytes);
        write_wire_entries_to(
            &mut crate::wire::Writer::new(&mut out),
            entries.len(),
            entries.iter().map(|entry| (entry, entry.offset)),
        );
        out
    } else {
        let mut out = Vec::with_capacity(4 + module.decls.funcs.len() * 64 + total_bodies);
        out.extend_from_slice(&0u32.to_le_bytes());
        write_wire_index(&mut out, &module.decls, &entries);
        out
    };
    let index_len = out.len() - 4;
    if index_len > u32::MAX as usize {
        return Err(io::Error::other("wire LTO index exceeds 4 GiB"));
    }
    out[..4].copy_from_slice(&(index_len as u32).to_le_bytes());
    out.reserve(total_bodies);
    for blob in blobs {
        out.extend_from_slice(&blob);
    }
    Ok(out)
}

// A normal ABI parameter can take one byte on the wire and 16 in memory.
// Scale only with the checked index slice, never a claimed size or body bytes.
fn wire_index_budget(index_len: usize, base: usize) -> usize {
    let ceiling = usize::try_from(8_u64 << 30).unwrap_or(isize::MAX as usize);
    index_len.saturating_mul(16).max(base).min(ceiling)
}

/// Decode and validate a `forge-lto 9` (or 7, 8) index before any bodies are deserialized.
pub fn decode_wire_index(payload: &[u8]) -> io::Result<(BinIndex, &[u8])> {
    decode_wire_index_with_base(payload, crate::wire::MAX_DECODE_BYTES)
}

fn decode_wire_index_with_base(payload: &[u8], base: usize) -> io::Result<(BinIndex, &[u8])> {
    let (len_bytes, rest) = payload.split_first_chunk::<4>().ok_or_else(invalid)?;
    let index_len = u32::from_le_bytes(*len_bytes) as usize;
    let (index_slice, bodies) = rest.split_at_checked(index_len).ok_or_else(invalid)?;
    let index = read_wire_index(index_slice, wire_index_budget(index_slice.len(), base))?;
    validate_wire_index(&index, bodies.len())?;
    Ok((index, bodies))
}

#[derive(Default)]
struct WireDecodeScratch {
    blocks: BitSet,
    insts: BitSet,
    frefs: Vec<FuncId>,
    drefs: Vec<DataId>,
}

fn decode_wire_func(
    bodies: &[u8],
    entry: &BinFuncEntry,
    decls: &ModuleDecls,
    scratch: &mut WireDecodeScratch,
) -> io::Result<Function> {
    let slice = bodies.get(body_range(entry)?).ok_or_else(invalid)?;
    let decl = decls.funcs.get(entry.id.index()).ok_or_else(invalid)?;
    let mut r = crate::wire::Reader::new(slice);
    let (mut body, _) = crate::wire::read_function(&mut r, Some((decl.name.clone(), decl.sig.clone())))?;
    if body.ptr_32 != decls.ptr_32 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Forge sidecar function and module pointer widths differ"));
    }
    if !r.is_empty() || body.layout.is_empty() || body.insts.len() != body.results.len() {
        return Err(invalid());
    }
    crate::verify::check_indices(&body, Some(decls)).map_err(|_| invalid())?;
    check_branch_arity(&body)?;
    scratch.blocks.reset(body.blocks.len());
    scratch.insts.reset(body.insts.len());
    scratch.frefs.clear();
    scratch.drefs.clear();
    for block in &body.layout {
        let data = body.blocks.get(block.index()).ok_or_else(invalid)?;
        if !scratch.blocks.insert(block.index()) {
            return Err(invalid());
        }
        for inst in &data.insts {
            let idx = inst.index();
            if idx >= body.insts.len() || !scratch.insts.insert(idx) {
                return Err(invalid());
            }
            match body.insts[idx] {
                InstData::Call { callee, .. } => scratch.frefs.push(callee),
                InstData::SymbolAddr { sym: Symbol::Func(id), .. } => scratch.frefs.push(id),
                InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => {
                    scratch.drefs.push(id);
                }
                _ => {}
            }
        }
    }
    scratch.frefs.sort_unstable();
    scratch.frefs.dedup();
    scratch.drefs.sort_unstable();
    scratch.drefs.dedup();
    // A forged summary can otherwise hide references during dependency pruning.
    if scratch.frefs != entry.func_refs || scratch.drefs != entry.data_refs {
        return Err(invalid());
    }
    // A payload written before pool ownership may share lists or tables;
    // the copies draw on what is left of the reader's allocation budget.
    body.try_unshare_pool_entries(r.allocation_left()).map_err(|_| invalid())?;
    Ok(body)
}

/// Build a pruned `forge-lto 9` payload containing only entries where `keep[i]` is true.
pub fn encode_pruned_wire(
    decls: &ModuleDecls,
    funcs: &[BinFuncEntry],
    bodies: &[u8],
    keep: &[bool],
    max_bytes: usize,
) -> io::Result<Vec<u8>> {
    if funcs.len() != keep.len() {
        return Err(invalid());
    }
    let kept = funcs.iter().zip(keep).filter_map(|(entry, &live)| live.then_some(entry));
    let mut total_bodies = 0u32;
    let mut count = 0;
    for entry in kept.clone() {
        total_bodies = total_bodies.checked_add(entry.len).ok_or_else(invalid)?;
        if total_bodies as usize > max_bytes || body_range(entry)?.end > bodies.len() {
            return Err(invalid());
        }
        count += 1;
    }
    let entries = kept.clone().scan(0u32, |offset, entry| {
        let start = *offset;
        *offset += entry.len;
        Some((entry, start))
    });
    let mut unused = Vec::new();
    let mut counter = crate::wire::Writer::counting(&mut unused);
    write_wire_index_to(&mut counter, decls, count, entries.clone());
    let index_len = u32::try_from(counter.encoded_len()).map_err(|_| invalid())?;
    let total = 4usize.checked_add(index_len as usize)
        .and_then(|n| n.checked_add(total_bodies as usize))
        .filter(|&n| n <= max_bytes)
        .ok_or_else(invalid)?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&index_len.to_le_bytes());
    write_wire_index_to(&mut crate::wire::Writer::new(&mut out), decls, count, entries);
    for entry in kept {
        out.extend_from_slice(&bodies[body_range(entry)?]);
    }
    Ok(out)
}

/// Reconstruct a full [`Module`] from a `forge-lto 9` (or 7, 8) payload.
pub fn decode_wire_module(payload: &[u8]) -> io::Result<Module> {
    let (index, bodies) = decode_wire_index(payload)?;
    decode_wire_indexed_module(index, bodies, None, true)
}

/// Reconstruct a module from its validated `forge-lto 9` (or 7, 8) index, optionally
/// skipping dead bodies and optionally skipping symbol-name index rebuilds
/// (e.g. when the module is passed straight into [`crate::merge_modules`]).
pub fn decode_wire_indexed_module(
    mut index: BinIndex,
    bodies: &[u8],
    keep: Option<&[bool]>,
    rebuild_indices: bool,
) -> io::Result<Module> {
    if keep.is_some_and(|keep| keep.len() != index.funcs.len()) {
        return Err(invalid());
    }
    let num_funcs = index.decls.funcs.len();
    check_body_slots(num_funcs)?;
    if rebuild_indices {
        index.decls.rebuild_indices();
    }
    let mut module_bodies: Vec<Option<Function>> = vec![None; num_funcs];
    let live: Vec<usize> = match keep {
        Some(keep) => (0..index.funcs.len()).filter(|&i| keep[i]).collect(),
        None => (0..index.funcs.len()).collect(),
    };
    if live.len() >= 64 && crate::threads::limit() > 1 {
        const CHUNK_FUNCS: usize = 32;
        let chunks: Vec<&[usize]> = live.chunks(CHUNK_FUNCS).collect();
        let num_chunks = chunks.len();
        type DecodedChunk = Vec<(FuncId, Function)>;
        let slots: Vec<std::sync::Mutex<Option<io::Result<DecodedChunk>>>> =
            (0..num_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        let decls = &index.decls;
        let entries = &index.funcs;
        crate::threads::run(num_chunks, || {
            let mut scratch = WireDecodeScratch::default();
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= num_chunks {
                    break;
                }
                let chunk = chunks[k];
                let mut decoded = Vec::with_capacity(chunk.len());
                let mut err = None;
                for &i in chunk {
                    let entry = &entries[i];
                    match decode_wire_func(bodies, entry, decls, &mut scratch) {
                        Ok(body) => decoded.push((entry.id, body)),
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                *slots[k].lock().unwrap() = Some(match err {
                    Some(e) => Err(e),
                    None => Ok(decoded),
                });
            }
        });
        for slot in slots {
            for (id, body) in slot.into_inner().unwrap().unwrap()? {
                let slot = module_bodies.get_mut(id.index()).ok_or_else(invalid)?;
                *slot = Some(body);
            }
        }
    } else {
        let mut scratch = WireDecodeScratch::default();
        for i in live {
            let entry = &index.funcs[i];
            let slot = module_bodies.get_mut(entry.id.index()).ok_or_else(invalid)?;
            *slot = Some(decode_wire_func(bodies, entry, &index.decls, &mut scratch)?);
        }
    }
    Ok(Module { decls: index.decls, bodies: module_bodies })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ValueDef, ValueList};

    #[test]
    fn chunked_bodies_restore_every_byte_and_require_a_complete_stream() {
        let header = b"forge-lto 2 0 0 2\n";
        let mut encoded = header.to_vec();
        // A compressed full chunk and a literal final chunk.
        let mut body = vec![b'x'; CHUNK];
        body.extend_from_slice(b"1234567");
        write_chunks(&mut encoded, &body).unwrap();
        let restored = decode(encoded.clone()).unwrap();
        assert_eq!(&restored[..header.len()], header);
        assert_eq!(&restored[header.len()..], &body);
        for end in [header.len() + 3, header.len() + 7, encoded.len() - 1] {
            assert!(decode(encoded[..end].to_vec()).is_err());
        }
        encoded.push(0);
        assert!(decode(encoded).is_err());
        assert!(decode(b"head\n\xffLZB\xff\xff\xff\xff".to_vec()).is_err());
    }

    #[test]
    fn both_encodings_restore_identical_text() {
        for text in ["func @f".into(), "func @f\n".repeat(8192)] {
            let mut bytes = b"forge-lto 2 1 0 2\nname\n".to_vec();
            let mut expected = bytes.clone();
            expected.extend(text.as_bytes());
            write_body(&mut bytes, &text).unwrap();
            if text.len() >= MIN_BODY {
                assert!(bytes.len() < expected.len() / 2);
                assert!(decode(bytes[..bytes.len() / 2].to_vec()).is_err());
            }
            assert_eq!(decode(bytes).unwrap(), expected);
        }
        assert!(decode(b"header\n\xffLZ4\xff\xff\xff\xffx".to_vec()).is_err());
    }

    #[test]
    fn binary_o1_body_with_dead_data_references_links() {
        let mut module = crate::parse::parse_module(r#"
data @dead local rodata align 1 = "x"
func @live() -> i64 export {
block0:
  v0 = symbol_addr @dead
  v1 = iconst.i64 7
  return v1
}
"#).unwrap();
        let body = module.bodies[0].as_mut().unwrap();
        // DCE drops the address from the layout before global DCE drops its data.
        body.blocks[0].insts.remove(0);
        body.make_inst(InstData::TlsAddr { data: DataId::new(0) }, &[crate::Type::PTR]);
        let mut dead = BitSet::new(1);
        dead.insert(0);
        assert_eq!(crate::remove_datas(&mut module, &dead), 1);

        let payload = encode_binary_module(&module).unwrap();
        let dependency = decode_binary_module(&payload).unwrap();
        let caller = crate::parse::parse_module(r#"
decl @live() -> i64 import
func @main() -> i64 export {
block0:
  v0 = call @live()
  return v0
}
"#).unwrap();
        let linked = crate::merge_modules(vec![caller, dependency]);
        crate::verify::verify_module(&linked).unwrap();
        let live = linked.decls.func_by_name("live").unwrap();
        let body = linked.body(live).unwrap();
        assert_eq!(body.num_live_insts(), 2);
        assert!(!body.insts.iter().any(|i| matches!(i, InstData::SymbolAddr { .. } | InstData::TlsAddr { .. })));
        assert!(linked.decls.datas.is_empty());
    }

    #[test]
    fn binary_sidecar_rejects_bad_frames_indices_and_body_owners() {
        let module = crate::parse::parse_module(r#"
func @a() local {
block0:
  return
}
func @b() local {
block0:
  return
}
"#).unwrap();
        let payload = encode_binary_module(&module).unwrap();
        let (index, bodies) = decode_binary_index(&payload).unwrap();
        for header in [b"forge-lto 3 0 0 1\n".as_slice(), b"forge-lto 3 1 0 1\n"] {
            let mut unframed = header.to_vec();
            unframed.extend_from_slice(&payload);
            assert!(decode_split(unframed).is_err());
        }
        let mut displaced = b"forge-lto 3 0 0 1\nextra\n".to_vec();
        write_binary_body(&mut displaced, &payload).unwrap();
        assert!(decode_split(displaced).is_err());

        let corrupt = |edit: fn(&mut [BinFuncEntry])| {
            let mut funcs = index.funcs.clone();
            edit(&mut funcs);
            let mut bytes = vec![0; 4];
            bincode::DefaultOptions::new().serialize_into(&mut bytes, &BinIndexRef { decls: &index.decls, funcs: &funcs }).unwrap();
            let index_len = (bytes.len() - 4) as u32;
            bytes[..4].copy_from_slice(&index_len.to_le_bytes());
            bytes.extend_from_slice(bodies);
            bytes
        };
        assert!(decode_binary_index(&corrupt(|f| f[1].id = f[0].id)).is_err());
        assert!(decode_binary_index(&corrupt(|f| f[1].offset = f[0].offset)).is_err());
        assert!(decode_binary_index(&corrupt(|f| f[1].len = u32::MAX)).is_err());
        assert!(decode_binary_index(&corrupt(|f| f[0].data_refs.push(DataId::new(0)))).is_err());
        let swapped = corrupt(|f| {
            f[0].id = FuncId::new(1);
            f[1].id = FuncId::new(0);
        });
        assert!(decode_binary_index(&swapped).is_ok());
        assert!(decode_binary_module(&swapped).is_err());

        let mut bad_decls = module;
        let data = bad_decls.declare_data("bad", crate::Linkage::Export, crate::DataKind::Writable);
        bad_decls.decls.define_data(data, 8, vec![0; 8], vec![crate::DataReloc {
            offset: 0,
            target: Symbol::Func(FuncId::new(2)),
            addend: 0,
        }]);
        assert!(decode_binary_index(&encode_binary_module(&bad_decls).unwrap()).is_err());
    }

    #[test]
    fn decoded_body_arrays_are_bounded_by_the_decode_budget() {
        // One `Option<Function>` per declared function: a forge-lto 3 index
        // may declare far more functions than it has bodies, so the count is
        // bounded before the array is allocated (as the wire decoder does).
        let limit = crate::wire::MAX_DECODE_BYTES / std::mem::size_of::<Option<Function>>();
        assert!(check_body_slots(limit).is_ok());
        assert!(check_body_slots(limit + 1).is_err());
        let decl = crate::FuncDecl {
            name: String::new(),
            sig: crate::Signature::default(),
            linkage: crate::Linkage::Import,
            inline: crate::InlineHint::None,
            cold: false,
            noreturn: false,
            nounwind: false,
            drop_glue: false,
            nocapture: 0,
            wasm_import: None,
            target_features: None,
            explicit_target_features: false,
            align: 0,
        };
        let mut index = BinIndex { decls: ModuleDecls::default(), funcs: Vec::new() };
        index.decls.funcs = vec![decl; limit + 1];
        // Before the bound this allocated the whole body array and returned
        // a module of empty bodies.
        assert!(decode_indexed_module(index, &[], None).is_err());
    }

    #[test]
    fn binary_sidecar_roundtrips_and_prunes_without_parsing_dead_bodies() {
        let src = r#"
data @msg local rodata align 1 = "hi"
func @live(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @msg
  v2 = load.i8 v1
  v3 = uext.i64 v2
  v4 = iadd v0, v3
  return v4
}
func @dead() -> i64 local {
block0:
  v0 = iconst.i64 99
  return v0
}
"#;
        let m = crate::parse::parse_module(src).unwrap();
        let payload = encode_binary_module(&m).unwrap();
        let mut framed = b"forge-lto 3 0 0 2\n".to_vec();
        write_binary_body(&mut framed, &payload).unwrap();
        let (decoded, body_start) = decode_split(framed).unwrap();
        assert_eq!(&decoded[..body_start], b"forge-lto 3 0 0 2\n");
        let full = decode_binary_module(&decoded[body_start..]).unwrap();
        assert_eq!(full.to_string(), m.to_string());

        let (index, bodies) = decode_binary_index(&decoded[body_start..]).unwrap();
        assert_eq!(index.funcs.len(), 2);
        let pruned_payload = encode_pruned_binary(&index.decls, &index.funcs, bodies, &[true, false], usize::MAX).unwrap();
        assert!(encode_pruned_binary(&index.decls, &index.funcs, bodies, &[true, false], pruned_payload.len() - 1).is_err());
        let pruned = decode_binary_module(&pruned_payload).unwrap();
        assert!(pruned.body(pruned.decls.func_by_name("live").unwrap()).is_some());
        assert!(pruned.body(pruned.decls.func_by_name("dead").unwrap()).is_none());
    }

    #[test]
    fn wire_index_budget_grows_with_the_encoded_index() {
        let mut module = Module::new();
        let name = "imported_function";
        module.declare_func(name, crate::Signature::default(), crate::Linkage::Import);
        let payload = encode_wire_module(&module).unwrap();

        // A fixed budget fits the table, but not the name allocated next.
        let base = std::mem::size_of::<crate::FuncDecl>();
        let err = read_wire_index(&payload[4..], base).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains(&format!(
            "decode budget exceeded: {} bytes required, limit {base} bytes",
            base + name.len()
        )));

        let (index, bodies) = decode_wire_index_with_base(&payload, base).unwrap();
        assert_eq!(index.decls.funcs[0].name, name);
        assert!(bodies.is_empty());
    }

    #[test]
    fn wire_index_budget_is_bounded_even_if_scaling_overflows() {
        let base = crate::wire::MAX_DECODE_BYTES;
        assert_eq!(wire_index_budget(1, base), base);
        assert!(wire_index_budget(434_979_350, base) > base);
        assert_eq!(
            wire_index_budget(usize::MAX, base) as u64,
            (8_u64 << 30).min(isize::MAX as u64)
        );
    }

    #[test]
    fn wire_index_rejects_impossible_lengths_before_reserving() {
        // This count fits the allocation budget but lacks the minimum six
        // bytes per declaration. Reject it before returning a vector.
        let mut payload = 5_u32.to_le_bytes().to_vec();
        crate::wire::Writer::new(&mut payload).varu32(1_000_000);
        let mut reader = crate::wire::Reader::new(&payload[4..]);
        assert!(reader.vec::<crate::FuncDecl>(6).is_err());
        assert!(decode_wire_index(&payload).is_err());
        assert!(decode_wire_index(&u32::MAX.to_le_bytes()).is_err());
    }

    #[test]
    fn wire_sidecar_roundtrips_prunes_and_rejects_corruption() {
        let src = r#"
data @msg local rodata align 1 = "hi"
func @live(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @msg
  v2 = load.i8 v1
  v3 = uext.i64 v2
  v4 = iadd v0, v3
  return v4
}
func @dead() -> i64 local {
block0:
  v0 = iconst.i64 99
  return v0
}
"#;
        let m = crate::parse::parse_module(src).unwrap();
        let payload = encode_wire_module(&m).unwrap();
        let mut framed = b"forge-lto 7 0 0 2\n".to_vec();
        write_binary_body(&mut framed, &payload).unwrap();
        let (decoded, body_start) = decode_split(framed).unwrap();
        assert_eq!(&decoded[..body_start], b"forge-lto 7 0 0 2\n");
        let full = decode_wire_module(&decoded[body_start..]).unwrap();
        assert_eq!(full.to_string(), m.to_string());

        let (index, bodies) = decode_wire_index(&decoded[body_start..]).unwrap();
        assert_eq!(index.funcs.len(), 2);
        let pruned_payload = encode_pruned_wire(&index.decls, &index.funcs, bodies, &[true, false], usize::MAX).unwrap();
        assert!(encode_pruned_wire(&index.decls, &index.funcs, bodies, &[true, false], pruned_payload.len() - 1).is_err());
        let pruned = decode_wire_module(&pruned_payload).unwrap();
        assert!(pruned.body(pruned.decls.func_by_name("live").unwrap()).is_some());
        assert!(pruned.body(pruned.decls.func_by_name("dead").unwrap()).is_none());

        // Reject unsorted/duplicate refs and forged summaries.
        let corrupt = |edit: fn(&mut [BinFuncEntry])| {
            let mut funcs = index.funcs.clone();
            edit(&mut funcs);
            let mut bytes = vec![0; 4];
            write_wire_index(&mut bytes, &index.decls, &funcs);
            let index_len = (bytes.len() - 4) as u32;
            bytes[..4].copy_from_slice(&index_len.to_le_bytes());
            bytes.extend_from_slice(bodies);
            bytes
        };
        assert!(decode_wire_index(&corrupt(|f| f[1].id = f[0].id)).is_err());
        assert!(decode_wire_index(&corrupt(|f| f[0].data_refs.push(DataId::new(0)))).is_err());
        assert!(decode_wire_module(&corrupt(|f| f[0].data_refs.clear())).is_err());
        // Unframed forge-lto 7 is rejected.
        let mut unframed = b"forge-lto 7 0 0 2\n".to_vec();
        unframed.extend_from_slice(&payload);
        assert!(decode_split(unframed).is_err());
    }

    /// Debug info through the compact codec: the file table, the
    /// functions' entries and each instruction's location (file, line and
    /// column: more than 32 bits).
    #[test]
    fn wire_sidecar_roundtrips_source_locations() {
        let (a, b) = (crate::pack_loc(1, 7, 5), crate::pack_loc(70_000, 1 << 20, 4000));
        assert!(b > u64::from(u32::MAX));
        let src = "debug \"forge\" \"unit\" \"/src\"\ndfile \"lib.rs\"\ndfile \"other.rs\"\ndfunc @f \"m::f\" 1 6\n\n\
             func @f(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = iconst.i64 1\n  loc 1 7 5\n  v2 = iadd v0, v1\n  v3 = iadd v2, v1\n  loc 70000 1048576 4000\n  v4 = imul v3, v0\n  loc 0\n  return v4\n}\n";
        let m = crate::parse::parse_module(src).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert_eq!(f.locs, [0, a, a, b]);
        let full = decode_wire_module(&encode_wire_module(&m).unwrap()).unwrap();
        assert_eq!(full.to_string(), m.to_string());
        assert_eq!(full.body(full.decls.func_by_name("f").unwrap()).unwrap().locs, [0, a, a, b]);
        assert_eq!(full.decls.debug.as_ref().unwrap().files, ["lib.rs", "other.rs"]);
        // The same through `forge-lto 3`.
        let full = decode_binary_module(&encode_binary_module(&m).unwrap()).unwrap();
        assert_eq!(full.body(full.decls.func_by_name("f").unwrap()).unwrap().locs, [0, a, a, b]);
    }

    /// Bodies written before columns have 32-bit locations (file index in
    /// 14 bits, line in 18), absolute: they are the same files and lines
    /// today, in `forge-lto 4` and in `forge-lto 3`.
    #[test]
    fn sidecar_bodies_written_before_columns_keep_their_locations() {
        let m = crate::parse::parse_module(
            "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = iconst.i64 1\n  v2 = iadd v0, v1\n  v3 = imul v2, v0\n  return v3\n}\n",
        ).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let old: [u32; 4] = [0, 1 << 18 | 7, 1 << 18 | 7, 9000 << 18 | 200_000];
        let now = [0, crate::pack_loc(1, 7, 0), crate::pack_loc(1, 7, 0), crate::pack_loc(9000, 200_000, 0)];
        let mut body = m.body(id).unwrap().clone();
        body.locs = now.to_vec();
        let entry = |bytes: &[u8]| BinFuncEntry { id, offset: 0, len: bytes.len() as u32, func_refs: Vec::new(), data_refs: Vec::new() };

        // `forge-lto 4`: the locations end the body, as many `varu32`,
        // without the flag of the format with columns.
        let mut bytes = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut bytes), &body, false);
        assert_eq!(bytes[0] & crate::wire::LOCS_COLUMNS, crate::wire::LOCS_COLUMNS);
        let decode = |bytes: &[u8]| decode_wire_func(bytes, &entry(bytes), &m.decls, &mut WireDecodeScratch::default());
        assert_eq!(decode(&bytes).unwrap().locs, now);
        let mut tail = Vec::new();
        let mut w = crate::wire::Writer::new(&mut tail);
        w.len(now.len());
        let mut prev = 0;
        for &l in &now {
            w.varu64(l ^ prev);
            prev = l;
        }
        assert!(bytes.ends_with(&tail));
        let mut legacy = bytes[..bytes.len() - tail.len()].to_vec();
        legacy[0] &= !crate::wire::LOCS_COLUMNS;
        crate::wire::Writer::new(&mut legacy).u32_slice(&old);
        assert_eq!(decode(&legacy).unwrap().locs, now);
        // The flag says which: it is not one format read as the other.
        let mut flagged = legacy.clone();
        flagged[0] |= crate::wire::LOCS_COLUMNS;
        assert_ne!(decode(&flagged).map(|f| f.locs).unwrap_or_default(), now);
        // A body without locations is the bytes it was (no flag).
        let mut plain = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut plain), m.body(id).unwrap(), false);
        assert_eq!(plain[0] & 0xe0, 0);

        // `forge-lto 3`: the locations are the last field, a sequence of
        // 32-bit integers.
        let options = bincode::DefaultOptions::new();
        let mut legacy = options.serialize(m.body(id).unwrap()).unwrap();
        assert_eq!(legacy.pop(), Some(0), "no locations: an empty sequence");
        options.serialize_into(&mut legacy, &old.to_vec()).unwrap();
        assert_eq!(decode_binary_func(&legacy, &entry(&legacy), &m.decls).unwrap().locs, now);
        let bytes = options.serialize(&body).unwrap();
        assert_ne!(bytes, legacy);
        assert_eq!(decode_binary_func(&bytes, &entry(&bytes), &m.decls).unwrap().locs, now);
        // A reader of the old format rejects the format of today.
        #[derive(serde::Deserialize)]
        struct Old(#[allow(dead_code)] Vec<u32>);
        let tail = options.serialize(&locs_of_today(&now)).unwrap();
        assert!(bytes.ends_with(&tail));
        assert!(options.deserialize::<Old>(&tail).is_err());
    }

    /// What `Function::locs` is in the serde formats: a marker, then the
    /// locations.
    fn locs_of_today(locs: &[u64]) -> Vec<u64> {
        std::iter::once(u64::MAX).chain(locs.iter().copied()).collect()
    }

    #[test]
    fn wire_sidecar_rejects_bad_value_ranges_and_alias_chains() {
        let module = crate::parse::parse_module(r#"
func @f() -> i64 export {
block0:
  v0 = iconst.i64 1
  v1 = iconst.i64 2
  return v1
}
"#).unwrap();
        let id = module.decls.func_by_name("f").unwrap();
        let valid = module.body(id).unwrap();
        let decode = |body: &Function| {
            let mut bytes = Vec::new();
            crate::wire::write_function(&mut crate::wire::Writer::new(&mut bytes), body, false);
            let entry = BinFuncEntry {
                id,
                offset: 0,
                len: bytes.len() as u32,
                func_refs: Vec::new(),
                data_refs: Vec::new(),
            };
            decode_wire_func(&bytes, &entry, &module.decls, &mut WireDecodeScratch::default())
        };
        assert!(decode(valid).is_ok());

        let mut bad = valid.clone();
        for args in [ValueList { start: 0, len: 2 }, ValueList { start: u32::MAX, len: 1 }] {
            *bad.insts.last_mut().unwrap() = InstData::Return { args };
            assert!(decode(&bad).is_err());
        }

        let mut bad = valid.clone();
        bad.results[0].first = bad.values.len() as u32;
        assert!(decode(&bad).is_err());
        bad.results[0].first = u32::MAX;
        assert!(decode(&bad).is_err());

        let mut alias = valid.clone();
        alias.values[0].def = ValueDef::Alias(crate::Value(1));
        assert!(decode(&alias).is_ok());
        alias.values[1].def = ValueDef::Alias(crate::Value(0));
        assert!(decode(&alias).is_err());
        alias.values[1].def = ValueDef::Alias(crate::Value(2));
        assert!(decode(&alias).is_err());

        // The list itself can be in bounds while the value it names is not.
        let mut bad = valid.clone();
        bad.pool[0] = crate::Value(valid.values.len() as u32);
        assert!(decode(&bad).is_err());

        // Fixed instruction operands need the same check as pooled ones.
        let mut bad = valid.clone();
        bad.insts[1] = InstData::Unary {
            op: crate::UnaryOp::Bnot,
            ty: crate::Type::I64,
            arg: crate::Value(valid.values.len() as u32),
        };
        assert!(decode(&bad).is_err());

        // Range validation also covers switch tables not referenced by an instruction.
        let mut bad = valid.clone();
        bad.switches.push(crate::SwitchData {
            cases: Vec::new(),
            default: crate::BlockCall {
                block: valid.layout[0],
                args: ValueList { start: u32::MAX, len: 1 },
            },
        });
        assert!(decode(&bad).is_err());
    }

    #[test]
    fn wire_sidecar_parallel_roundtrip_and_dead_data_refs() {
        let mut m = Module::new();
        let d = m.declare_data("d0", crate::Linkage::Local, crate::DataKind::ReadOnly);
        m.decls.define_data(d, 1, b"abc".to_vec(), vec![]);
        let mut ssa = crate::builder::SsaState::default();
        for i in 0..200usize {
            let name = format!("f{i}");
            let mut sig = crate::Signature::default();
            sig.returns.push(crate::AbiParam::new(crate::Type::I64));
            let id = m.declare_func(&name, sig.clone(), crate::Linkage::Export);
            let mut f = Function::new(name, sig);
            let mut b = crate::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let v = b.iconst(crate::Type::I64, i as i64);
            b.ret(&[v]);
            b.seal_all_blocks();
            b.finalize();
            m.define_func(id, f);
        }
        let payload = encode_wire_module(&m).unwrap();
        let round = decode_wire_module(&payload).unwrap();
        assert_eq!(round.to_string(), m.to_string());
    }

    #[test]
    fn wire_sidecar_roundtrips_opt_size_and_rejects_reserved_bits() {
        let src = r#"
func @f_none(i64) -> i64 export {
  opt_cap 3
block0(v0: i64):
  return v0
}
func @f_size(i64) -> i64 export {
  opt_cap 2
  opt_size s
block0(v0: i64):
  return v0
}
func @f_minsize(i64) -> i64 export {
  opt_cap 2
  opt_size z
block0(v0: i64):
  return v0
}
"#;
        let m = crate::parse::parse_module(src).unwrap();
        let f_none = m.decls.func_by_name("f_none").unwrap();
        let f_size = m.decls.func_by_name("f_size").unwrap();
        let f_minsize = m.decls.func_by_name("f_minsize").unwrap();
        assert_eq!(m.body(f_none).unwrap().opt_size, crate::OptSize::None);
        assert_eq!(m.body(f_size).unwrap().opt_size, crate::OptSize::Size);
        assert_eq!(m.body(f_minsize).unwrap().opt_size, crate::OptSize::MinSize);

        // Text round-trip.
        let text = crate::print::module_to_string(&m);
        let parsed = crate::parse::parse_module(&text).unwrap();
        assert_eq!(parsed.body(parsed.decls.func_by_name("f_none").unwrap()).unwrap().opt_size, crate::OptSize::None);
        assert_eq!(parsed.body(parsed.decls.func_by_name("f_size").unwrap()).unwrap().opt_size, crate::OptSize::Size);
        assert_eq!(parsed.body(parsed.decls.func_by_name("f_minsize").unwrap()).unwrap().opt_size, crate::OptSize::MinSize);

        // Wire round-trip.
        let payload = encode_wire_module(&m).unwrap();
        let wire = decode_wire_module(&payload).unwrap();
        assert_eq!(wire.body(wire.decls.func_by_name("f_none").unwrap()).unwrap().opt_cap, 3);
        assert_eq!(wire.body(wire.decls.func_by_name("f_none").unwrap()).unwrap().opt_size, crate::OptSize::None);
        assert_eq!(wire.body(wire.decls.func_by_name("f_size").unwrap()).unwrap().opt_cap, 2);
        assert_eq!(wire.body(wire.decls.func_by_name("f_size").unwrap()).unwrap().opt_size, crate::OptSize::Size);
        assert_eq!(wire.body(wire.decls.func_by_name("f_minsize").unwrap()).unwrap().opt_cap, 2);
        assert_eq!(wire.body(wire.decls.func_by_name("f_minsize").unwrap()).unwrap().opt_size, crate::OptSize::MinSize);

        // Legacy forge-lto 3 rejects non-None opt_size.
        assert!(encode_binary_module(&m).is_err());

        // Wire byte[1] holds opt_cap (bits 0..2) | has_ro_slices (bit 2, requires has_tail)
        // | has_ro_slice_loads (bit 3, requires has_tail) | opt_size (bits 4..6);
        // reserved bits (0x40, 0x80), orphan has_ro_slices/has_ro_slice_loads (0x04/0x08 without tail), and opt_size=3 fail decode.
        let mut bytes = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut bytes), m.body(f_none).unwrap(), false);
        assert_eq!(bytes[1], 3);
        for bad_opt_byte in [0x04u8, 0x08, 0x30, 0x40, 0x80] {
            let mut bad = bytes.clone();
            bad[1] = bad_opt_byte;
            let entry = BinFuncEntry { id: f_none, offset: 0, len: bad.len() as u32, func_refs: Vec::new(), data_refs: Vec::new() };
            assert!(decode_wire_func(&bad, &entry, &m.decls, &mut WireDecodeScratch::default()).is_err(), "{bad_opt_byte:#x}");
        }
    }

    #[test]
    fn wire_sidecar_roundtrips_ro_slices() {
        let src = r#"
func @scan(i64, i64) -> i64 export {
  ro_slices 0 1 4
block0(v0: i64, v1: i64):
  return v1
}
"#;
        let m = crate::parse::parse_module(src).unwrap();
        let fid = m.decls.func_by_name("scan").unwrap();
        assert_eq!(m.body(fid).unwrap().ro_slices, vec![(0, 1, 4)]);
        let text = crate::print::module_to_string(&m);
        let parsed = crate::parse::parse_module(&text).unwrap();
        assert_eq!(parsed.body(parsed.decls.func_by_name("scan").unwrap()).unwrap().ro_slices, vec![(0, 1, 4)]);
        let payload = encode_wire_module(&m).unwrap();
        let wire = decode_wire_module(&payload).unwrap();
        assert_eq!(wire.body(wire.decls.func_by_name("scan").unwrap()).unwrap().ro_slices, vec![(0, 1, 4)]);
        assert!(encode_binary_module(&m).is_err());
    }

    #[test]
    fn wire_sidecar_roundtrips_ro_slice_loads() {
        let src = r#"
func @scan_load(i64) -> i64 export {
block0(v0: i64):
  v1 = load.i64 notrap aligned v0
  v2 = load.i64 notrap aligned v0+8
  return v2
  ro_slice_loads v1 v2 1
}
"#;
        let m = crate::parse::parse_module(src).unwrap();
        let fid = m.decls.func_by_name("scan_load").unwrap();
        assert_eq!(m.body(fid).unwrap().ro_slice_loads, vec![(crate::Value(1), crate::Value(2), 1)]);
        let text = crate::print::module_to_string(&m);
        let parsed = crate::parse::parse_module(&text).unwrap();
        assert_eq!(
            parsed.body(parsed.decls.func_by_name("scan_load").unwrap()).unwrap().ro_slice_loads,
            vec![(crate::Value(1), crate::Value(2), 1)]
        );
        let payload = encode_wire_module(&m).unwrap();
        let wire = decode_wire_module(&payload).unwrap();
        assert_eq!(
            wire.body(wire.decls.func_by_name("scan_load").unwrap()).unwrap().ro_slice_loads,
            vec![(crate::Value(1), crate::Value(2), 1)]
        );
        assert!(encode_binary_module(&m).is_err());

        // Framing decode supports forge-lto 7, 8 and the current 9.
        for header in [b"forge-lto 7 0 0 3\n", b"forge-lto 8 0 0 3\n", b"forge-lto 9 0 0 3\n"] {
            let mut framed = header.to_vec();
            write_binary_body(&mut framed, &payload).unwrap();
            let (decoded, start) = decode_split(framed).unwrap();
            assert_eq!(&decoded[..start], header);
            assert_eq!(&decoded[start..], payload.as_slice());
        }

        // Reserved opt_byte bits (0x40, 0x80) surface an explicit newer-forge message.
        let mut bad_fn = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut bad_fn), m.body(fid).unwrap(), false);
        bad_fn[1] |= 0x40;
        let entry = BinFuncEntry { id: fid, offset: 0, len: bad_fn.len() as u32, func_refs: Vec::new(), data_refs: Vec::new() };
        let err = decode_wire_func(&bad_fn, &entry, &m.decls, &mut WireDecodeScratch::default()).unwrap_err();
        assert!(err.to_string().contains("newer forge"), "expected newer-forge error, got: {err}");
    }

    #[test]
    fn decoded_bodies_reject_branch_argument_count_mismatches() {
        // A branch argument list is indexed by the target block's parameter
        // position: `heapfwd` reads `block_params(b)[k]` for the k-th argument,
        // `unroll` and the x86-64 ABI index it the same way, and `compact`
        // asserts on the dangling value a missing argument leaves. The verifier
        // rejects it; a body decoded from disk must be rejected before any
        // pass looks at it.
        let src = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  jump block1(v0)
block1(v1: i64):
  return v1
}
"#;
        for short in [true, false] {
            let mut m = crate::parse::parse_module(src).unwrap();
            let f = m.bodies[0].as_mut().unwrap();
            let jump = f.blocks[0].insts[0];
            let target = f.layout[1];
            let v = f.block_params(f.layout[0])[0];
            let args = if short { crate::ValueList::EMPTY } else { f.make_list(&[v, v]) };
            f.insts[jump.index()] = crate::InstData::Jump { dest: crate::BlockCall { block: target, args } };
            let wire = encode_wire_module(&m).unwrap();
            assert!(decode_wire_module(&wire).is_err(), "wire, short = {short}");
            let binary = encode_binary_module(&m).unwrap();
            assert!(decode_binary_module(&binary).is_err(), "binary, short = {short}");
        }
        // A consistent branch still decodes in both formats.
        let m = crate::parse::parse_module(src).unwrap();
        assert!(decode_wire_module(&encode_wire_module(&m).unwrap()).is_ok());
        assert!(decode_binary_module(&encode_binary_module(&m).unwrap()).is_ok());
    }

    #[test]
    fn binary_v3_module_decls_bincode_wire_compat() {
        // Pre-PR `forge-lto 3` bincode layout for `ModuleDecls` (without `data_aliases`).
        #[derive(serde::Serialize)]
        struct V3ModuleDecls<'a> {
            funcs: &'a [crate::FuncDecl],
            datas: &'a [crate::DataDecl],
            unwind: bool,
            no_trap_after_noreturn: bool,
            unreachable_traps: bool,
            personality: Option<FuncId>,
            whole_program: bool,
            home: &'a [u32],
            debug: &'a Option<Box<crate::DebugInfo>>,
        }
        #[derive(serde::Serialize)]
        struct V3BinIndex<'a> {
            decls: V3ModuleDecls<'a>,
            funcs: &'a [BinFuncEntry],
        }

        let src = r#"
unwind
data @val local rodata align 8 = "\2a\00\00\00\00\00\00\00"
func @f() -> i64 export {
block0:
  v0 = symbol_addr @val
  v1 = load.i64 v0
  return v1
}
"#;
        let m = crate::parse::parse_module(src).unwrap();
        let fid = m.decls.func_by_name("f").unwrap();
        let body = m.body(fid).unwrap();
        let body_bytes = bincode::DefaultOptions::new().serialize(body).unwrap();
        let entry = BinFuncEntry {
            id: fid,
            func_refs: Vec::new(),
            data_refs: vec![m.decls.data_by_name("val").unwrap()],
            offset: 0,
            len: body_bytes.len() as u32,
        };
        let v3_index = V3BinIndex {
            decls: V3ModuleDecls {
                funcs: &m.decls.funcs,
                datas: &m.decls.datas,
                unwind: m.decls.unwind,
                no_trap_after_noreturn: m.decls.no_trap_after_noreturn,
                unreachable_traps: m.decls.unreachable_traps,
                personality: m.decls.personality,
                whole_program: m.decls.whole_program,
                home: &m.decls.home,
                debug: &m.decls.debug,
            },
            funcs: &[entry],
        };
        let index_bytes = bincode::DefaultOptions::new().serialize(&v3_index).unwrap();
        let mut payload = Vec::with_capacity(4 + index_bytes.len() + body_bytes.len());
        payload.extend_from_slice(&(index_bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(&index_bytes);
        payload.extend_from_slice(&body_bytes);

        let decoded = decode_binary_module(&payload).expect("legacy forge-lto 3 payload must decode cleanly");
        assert_eq!(decoded.to_string(), m.to_string());
        assert_eq!(encode_binary_module(&m).unwrap(), payload);

        // Modules carrying data aliases still use forge-lto 7 and are rejected by forge-lto 3.
        let mut with_alias = m;
        let val_id = with_alias.decls.data_by_name("val").unwrap();
        with_alias.decls.add_data_alias("val_alias", val_id, crate::Linkage::Weak);
        assert!(encode_binary_module(&with_alias).is_err());
    }
}
