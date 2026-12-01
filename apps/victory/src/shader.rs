//! Survey shader containers: bitcode, console additions and native code.

pub(crate) mod scan;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::Result;
use victory_game::sgd5;
use victory_shader::gfx10::{self, Instruction};
use victory_shader::{Container, DxilProgram, FourCC, HwStage, ShaderError, native_programs};

/// Files above this size are skipped (read whole into memory for now).
pub(crate) const MAX_FILE: u64 = 2 << 30;

/// A shader container in a file: as is, or packed in an SGD5 record.
pub(crate) enum Source<'a> {
    Raw { offset: usize, data: &'a [u8] },
    Packed(sgd5::Record<'a>),
}

impl Source<'_> {
    /// The container bytes; `None` if a packed record is corrupt.
    pub(crate) fn bytes(&self) -> Option<Cow<'_, [u8]>> {
        match self {
            Source::Raw { data, .. } => Some(Cow::Borrowed(data)),
            Source::Packed(r) => r.unpack().map(Cow::Owned),
        }
    }

    pub(crate) fn label(&self) -> String {
        match self {
            Source::Raw { offset, .. } => format!("@{offset:#x}"),
            Source::Packed(r) => format!("@{:#x} {}", r.offset, r.name.unwrap_or("?")),
        }
    }
}

/// The packed records of SGD5 data, and every container stored as is (the
/// executable keeps some records uncompressed), found by its magic.
pub(crate) fn sources(data: &[u8]) -> Vec<Source<'_>> {
    let mut out: Vec<Source<'_>> = Vec::new();
    if sgd5::is_sgd5(data) {
        out.extend(sgd5::records(data).map(Source::Packed));
    }
    let raw = memchr::memmem::find_iter(data, b"DXBC")
        .filter(|&offset| Container::parse(&data[offset..]).is_ok())
        .map(|offset| Source::Raw {
            offset,
            data: &data[offset..],
        });
    out.extend(raw);
    out
}

#[derive(Default)]
struct Totals {
    containers: usize,
    with_dxil_part: usize,
    with_bitcode: usize,
    standard_layout: usize,
    xdat: usize,
    xbop: usize,
    kinds: BTreeMap<String, usize>,
    with_native: usize,
    native_stages: BTreeMap<HwStage, usize>,
    native_errors: BTreeMap<String, usize>,
    decoded: usize,
    instructions: usize,
    unnamed: BTreeMap<String, usize>,
    decode_errors: BTreeMap<&'static str, usize>,
    files_with_shaders: usize,
}

pub fn run(paths: Vec<PathBuf>, verbose: bool, disasm: bool) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    let mut t = Totals::default();
    let mut scan = scan::FileScan::new(MAX_FILE, verbose);
    for root in &paths {
        for (path, data) in scan.files(root) {
            let mut found_here = 0;
            for source in sources(&data) {
                let Some(bytes) = source.bytes() else {
                    eprintln!("corrupt record {}{}", path.display(), source.label());
                    continue;
                };
                let Ok(container) = Container::parse(&bytes) else {
                    continue;
                };
                found_here += 1;
                t.containers += 1;
                let dxil = container.part(FourCC::DXIL).or(container.part(FourCC::ACCC));
                t.with_dxil_part += usize::from(dxil.is_some());
                let program = dxil.and_then(|p| DxilProgram::parse(p.data).ok());
                let mut listing = Vec::new();
                // Independent of the bitcode: titles may strip it.
                let native = match dxil.map(|p| native_programs(p.data)) {
                    Some(Ok(programs)) if !programs.is_empty() => {
                        t.with_native += 1;
                        let mut list = Vec::new();
                        for n in &programs {
                            *t.native_stages.entry(n.stage).or_default() += 1;
                            list.push(format!("{:?} {} B", n.stage, n.code.len()));
                            if disasm {
                                listing.push(format!("    {:?} stage I/O: {:?}", n.stage, n.io));
                                listing.extend(n.layout.iter().map(|p| format!("    {p:?}")));
                                listing.extend(n.used.iter().map(|u| format!("    {u:?}")));
                            }
                            match gfx10::decode(&n.code) {
                                Ok(insts) => {
                                    t.decoded += 1;
                                    t.instructions += insts.len();
                                    for i in insts.iter().filter(|i| i.name().is_none()) {
                                        let key = format!("{:?} {:#x}", i.encoding, i.opcode);
                                        *t.unnamed.entry(key).or_default() += 1;
                                    }
                                    if disasm {
                                        listing.extend(
                                            insts.iter().map(|i| format_instruction(i, n.wave64)),
                                        );
                                    }
                                    if std::env::var_os("VICTORY_TRAVERSALS").is_some() {
                                        let (tests, found) = traversals(&insts, n.wave64);
                                        if tests > 0 {
                                            let covered: usize = found.iter().map(|t| t.tests).sum();
                                            let hash = blake3::hash(&bytes).to_hex();
                                            println!("TRAVERSALS #{} {}: {} node tests, {} loops covering {}", &hash[..16], source.label(), tests, found.len(), covered);
                                            let lib = victory_shader::trace::loops(&insts, n.wave64);
                                            let full = lib.iter().filter(|l| l.complete()).count();
                                            println!("    library: {} loops, {} with everything a ray query needs", lib.len(), full);
                                            for l in lib.iter().filter(|l| !l.complete()) {
                                                println!("    incomplete: {l:?}");
                                            }
                                            for t in &found {
                                                println!("    root {:#x} skip {:#x} head {:#x} join {:#x} tests {} commit [{}] ray {}", t.root, t.skip, t.head, t.join, t.tests, t.commit.join("; "), t.ray);
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    let reason = match e {
                                        ShaderError::Isa { reason, .. } => reason,
                                        _ => "other",
                                    };
                                    *t.decode_errors.entry(reason).or_default() += 1;
                                    list.push(format!("({e})"));
                                }
                            }
                        }
                        format!(", native {}", list.join(" "))
                    }
                    Some(Err(e)) => {
                        *t.native_errors.entry(e.to_string()).or_default() += 1;
                        format!(", native: {e}")
                    }
                    _ => String::new(),
                };
                let line = match &program {
                    Some(p) => {
                        t.with_bitcode += 1;
                        let x = p.xbox_extras();
                        t.standard_layout += usize::from(p.is_standard_layout());
                        t.xdat += usize::from(x.xdat);
                        t.xbop += usize::from(x.xbop);
                        *t.kinds.entry(format!("{:?}", p.kind)).or_default() += 1;
                        format!(
                            "{:?} sm{}.{} bitcode {} B, xdat {}, xbop {}",
                            p.kind,
                            p.shader_model.0,
                            p.shader_model.1,
                            p.bitcode.len(),
                            x.xdat,
                            x.xbop
                        )
                    }
                    None => "no parsable DXIL program".to_owned(),
                } + &native;
                let only = std::env::var("VICTORY_DISASM_ONLY").ok();
                let wanted = only.as_ref().is_none_or(|o| o.split(',').any(|h| blake3::hash(&bytes).to_hex().starts_with(h)));
                if verbose && wanted {
                    // As a run's log and a replay name it (`hash=`).
                    let hash = blake3::hash(&bytes).to_hex();
                    println!("{}{} #{}: {line}", path.display(), source.label(), &hash[..16]);
                    for l in &listing {
                        println!("{l}");
                    }
                }
            }
            t.files_with_shaders += usize::from(found_here > 0);
        }
    }
    println!(
        "containers found       {} (in {} files)",
        t.containers, t.files_with_shaders
    );
    println!("  with DXIL part       {}", t.with_dxil_part);
    println!("  with LLVM bitcode    {}", t.with_bitcode);
    println!("  PC-standard layout   {}", t.standard_layout);
    println!("  XDAT prefix          {}", t.xdat);
    println!("  xbop trailer         {}", t.xbop);
    for (k, n) in &t.kinds {
        println!("  {k:<20} {n}");
    }
    println!("  with native code     {}", t.with_native);
    for (stage, n) in &t.native_stages {
        println!("    {:<18} {n}", format!("{stage:?}"));
    }
    for (e, n) in &t.native_errors {
        println!("  native unreadable    {n}: {e}");
    }
    if t.with_native > 0 {
        println!(
            "  decoded programs     {} ({} instructions)",
            t.decoded, t.instructions
        );
        for (e, n) in &t.decode_errors {
            println!("  decode failed        {n}: {e}");
        }
        let mut unnamed: Vec<_> = t.unnamed.iter().collect();
        unnamed.sort_by_key(|&(_, n)| std::cmp::Reverse(*n));
        for (op, n) in unnamed.iter().take(10) {
            println!("  opcode not in table  {op} x{n}");
        }
    }
    if t.containers == 0 {
        println!("(none found: shaders may sit in compressed or encrypted archives)");
    }
    println!("{scan}");
    Ok(())
}

fn format_instruction(i: &Instruction, wave64: bool) -> String {
    let words: Vec<_> = i.words.iter().map(|w| format!("{w:08X}")).collect();
    let text = match i.name() {
        Some(_) => i.text(wave64),
        None => format!("<{:?} {:#x}>", i.encoding, i.opcode),
    };
    format!("    {:06x}: {:<44} {text}", i.offset, words.join(" "))
}

/// One traversal loop of a ray-tracing program (`VICTORY_TRAVERSALS=1`): the
/// load of its structure's root pointer, the branch that skips it when the
/// structure is empty, the loop's head and back edge, and where it joins.
struct Traversal {
    root: usize,
    skip: usize,
    head: usize,
    join: usize,
    tests: usize,
    /// The first node test's operands (node, extent, origin, direction,
    /// inverse direction), and the registers the commit of a hit writes
    /// (six `v_mov_b32` in a row).
    ray: String,
    commit: Vec<String>,
}

/// The traversal loops of a decoded program, found by the shape the title's
/// compiler gives them: `s_or_b32 sA, sA, 48` (the root's place in the
/// structure's header), `s_load_dword sR` from there, `s_cmp_gt_i32 sR, 0`
/// and `s_cbranch_scc0 SKIP`; later a backward `s_cbranch_scc0 HEAD` past the
/// root load, then `s_branch JOIN`.
fn traversals(insts: &[Instruction], wave64: bool) -> (usize, Vec<Traversal>) {
    let text: Vec<String> = insts.iter().map(|i| if i.name().is_some() { i.text(wave64) } else { String::new() }).collect();
    let target = |t: &str| t.rsplit("label_").next().and_then(|h| usize::from_str_radix(h.trim(), 16).ok());
    let tests = text.iter().filter(|t| t.starts_with("image_bvh")).count();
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
        let reg = text[load].trim_start_matches("s_load_dword ").split(',').next().unwrap_or("").to_owned();
        let cmp = (load + 1..(load + 40).min(insts.len())).find(|&j| text[j] == format!("s_cmp_gt_i32 {reg}, 0"));
        let Some(cmp) = cmp else {
            k += 1;
            continue;
        };
        let Some(sk) = (cmp + 1..(cmp + 12).min(insts.len())).find(|&j| text[j].starts_with("s_cbranch_scc0")) else {
            k += 1;
            continue;
        };
        let skip = target(&text[sk]).unwrap_or(0);
        // The back edge: the last backward branch to a head between the root
        // load and the skip target, followed by a branch out.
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
                found = Some((h, target(&text[j + 1]).unwrap_or(0), j));
            }
        }
        if let Some((head, join, back)) = found {
            let inside = (load..back).filter(|&j| text[j].starts_with("image_bvh")).count();
            let ray = (load..back).find(|&j| text[j].starts_with("image_bvh")).map(|j| text[j].clone()).unwrap_or_default();
            let mut commit = Vec::new();
            let mut j = load;
            while j < back {
                let run: Vec<usize> = (j..back).take_while(|&m| text[m].starts_with("v_mov_b32 v") && text[m].split(", ").nth(1).is_some_and(|x| x.starts_with('v'))).collect();
                if run.len() >= 5 {
                    commit = run.iter().map(|&m| text[m].trim_start_matches("v_mov_b32 ").to_owned()).collect();
                }
                j += run.len().max(1);
            }
            out.push(Traversal { root, skip, head, join, tests: inside, ray, commit });
            k = back + 1;
        } else {
            k += 1;
        }
    }
    (tests, out)
}
