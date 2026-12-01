//! What the title asks of its ray-tracing structure builder
//! (`XboxBvhBuilder.dll`), written down on the way to the builder
//! (`VICTORY_BVH_SPY=1`; off by default). The first step towards building the
//! structures with the host's own ray tracing (DXR): how many, of what kind,
//! of how many triangles and instances, in which formats.
//!
//! The builder's API is D3D12's ray-tracing one, as member functions of a
//! `XboxBvhBuilder` object (x64: `this` first). The title imports seven:
//! the constructor and destructor, `Set64BitMortonCodes`, and the four
//! watched here: `BuildRaytracingAccelerationStructureBatched2X`,
//! `RehydrateRaytracingAccelerationStructureBatched2X` (the static world's
//! structures, shipped built), `GetRaytracingAccelerationStructurePrebuildInfo`
//! and `CopyRaytracingAccelerationStructure`. Every call goes on to the
//! title's own builder unchanged.
//!
//! The Xbox-only descriptions (`D3D12XBOX_BUILD_..._BATCHED_DESC2`,
//! `D3D12XBOX_XDXR_STREAM_DESC`) are not documented: their first bytes are
//! written out raw, for their layout to be read from them.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

const DLL: &str = "xboxbvhbuilder.dll";

const BUILD: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const REHYDRATE: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";
const COPY: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";

const NAMES: [&str; 4] = [BUILD, REHYDRATE, PREBUILD, COPY];
static ORIGINALS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_SPY").is_some_and(|v| v == "1"))
}

/// Gives the title our four functions in place of the builder's, keeping the
/// builder's to call on.
pub struct Spy<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for Spy<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if !on() || !dll.eq_ignore_ascii_case(DLL) {
            return found;
        }
        match (&found, symbol) {
            (&Resolution::Found { address, .. }, ImportSymbol::Name { name, .. }) => {
                let Some(i) = NAMES.iter().position(|n| *n == name.as_str()) else {
                    return found;
                };
                ORIGINALS[i].store(address, Relaxed);
                static STARTED: std::sync::Once = std::sync::Once::new();
                STARTED.call_once(|| {
                    let _ = std::thread::Builder::new().name("victory-bvh-spy".into()).spawn(|| loop {
                        std::thread::sleep(std::time::Duration::from_secs(10));
                        status();
                        victory_gpu::rtx::game::status();
                    });
                });
                let ours = [build as *const () as usize, rehydrate as *const () as usize, prebuild as *const () as usize, copy as *const () as usize][i];
                tracing::info!(name = name.as_str(), original = format_args!("{address:#x}"), "BVH spy: the title's builder call goes through ours");
                Resolution::Found { address: ours, provenance: Provenance::Hle }
            }
            _ => found,
        }
    }
}

/// Triangle nodes and bytes of the serialized static structures seen.
static STATIC_NODES: AtomicU64 = AtomicU64::new(0);
static STATIC_BYTES: AtomicU64 = AtomicU64::new(0);

/// Calls so far, by function, and descriptions passed.
static CALLS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static DESCS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Per kind of what was described: top-level structures, bottom-level ones,
/// their geometries, triangles (index count / 3, or vertex count / 3
/// without indices), instances, and the count of each (vertex format, index
/// format) pair.
#[derive(Default)]
struct Census {
    top: u64,
    bottom: u64,
    geometries: u64,
    procedural: u64,
    triangles: u64,
    instances: u64,
    formats: std::collections::BTreeMap<(u32, u32), u64>,
    flags: std::collections::BTreeMap<u32, u64>,
    /// Geometries by where their vertices and indices lie: neither in a
    /// title buffer, indices only, vertices only, both.
    placed: [u64; 4],
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

fn census<T>(f: impl FnOnce(&mut Census) -> T) -> T {
    f(CENSUS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Census::default))
}

/// Whether call `n` of function `i` is written out in full (the first ten of
/// each, then every 1,000th).
fn detailed(i: usize) -> bool {
    let n = CALLS[i].fetch_add(1, Relaxed);
    n < 10 || n.is_multiple_of(1000)
}

fn hex(at: *const u8, len: usize) -> String {
    if at.is_null() {
        return "null".into();
    }
    // SAFETY: the title's description, readable for at least `len` bytes
    // (the sizes below are the PC structures' or less).
    let bytes = unsafe { std::slice::from_raw_parts(at, len) };
    bytes.chunks(8).map(|c| c.iter().rev().map(|b| format!("{b:02x}")).collect::<String>()).collect::<Vec<_>>().join(" ")
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (PC layout): type,
/// flags, count, layout, then the instances' address or the geometries'
/// pointer (or array).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Inputs {
    kind: u32,
    flags: u32,
    count: u32,
    layout: u32,
    descs: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (PC layout), triangles.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Geometry {
    kind: u32,
    flags: u32,
    transform: u64,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    index_buffer: u64,
    vertex_buffer: u64,
    vertex_stride: u64,
}

/// Counts what `inputs` describes into the census; a line for detailed calls.
/// The first vertices of a few geometries of each vertex format, read as
/// floats and as halves, and their transform: how the positions are coded.
fn sample(g: &Geometry) {
    static SAID: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let n = said.iter().filter(|s| s.0 == g.vertex_format).count();
    if n >= 4 || g.kind != 0 {
        return;
    }
    said.push((g.vertex_format, 0));
    let mut v = [0u8; 48];
    let stride = g.vertex_stride.clamp(1, 16) as usize;
    let mut ok = true;
    for k in 0..3 {
        // SAFETY: a copy that fails instead of faulting.
        ok &= unsafe { victory_gpu::safecopy::copy(v.as_mut_ptr().add(k * 16), (g.vertex_buffer as usize + k * stride) as *const u8, stride) };
    }
    let mut t = [0f32; 12];
    if g.transform != 0 {
        // SAFETY: as above.
        ok &= unsafe { victory_gpu::safecopy::copy(t.as_mut_ptr().cast(), g.transform as *const u8, 48) };
    }
    let floats: Vec<f32> = v.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let halves: Vec<f32> = v.chunks_exact(2).map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect();
    let snorm: Vec<f32> = v.chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32767.0).collect();
    tracing::info!(format = g.vertex_format, stride = g.vertex_stride, ok, ?floats, ?halves, ?snorm, transform = ?t, "BVH spy: vertices sampled (three, 16 bytes apart in the dump)");
}

/// For a few rehydrated geometries whose indices reach past their vertex
/// count: the first indices, the largest, how many are 0xffff, the vertex
/// count, the vertices' address and the indices'.
fn sample_indices(inputs: &Inputs) {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if inputs.kind != 1 || inputs.layout != 0 || SAID.load(Relaxed) >= 12 {
        return;
    }
    for k in 0..inputs.count.min(16) as usize {
        // SAFETY: an array of `count` geometry descriptions.
        let g = unsafe { *((inputs.descs as usize + k * size_of::<Geometry>()) as *const Geometry) };
        if g.kind != 0 || g.index_format == 0 {
            continue;
        }
        let n = g.index_count.min(1 << 16) as usize;
        let mut ix = vec![0u16; n];
        // SAFETY: a copy that fails instead of faulting.
        if !unsafe { victory_gpu::safecopy::copy(ix.as_mut_ptr().cast(), g.index_buffer as *const u8, n * 2) } {
            continue;
        }
        let most = ix.iter().copied().max().unwrap_or(0);
        if u32::from(most) < g.vertex_count {
            continue;
        }
        if SAID.fetch_add(1, Relaxed) >= 12 {
            return;
        }
        let restarts = ix.iter().filter(|&&i| i == 0xffff).count();
        let mut as32 = vec![0u32; n.min(12) / 2];
        // SAFETY: as above.
        unsafe { victory_gpu::safecopy::copy(as32.as_mut_ptr().cast(), g.index_buffer as *const u8, as32.len() * 4) };
        let first: Vec<u16> = ix.iter().take(24).copied().collect();
        tracing::info!(index_format = g.index_format, index_count = g.index_count, vertex_count = g.vertex_count, vertex_format = g.vertex_format, stride = g.vertex_stride, most, restarts, ?first, ?as32, index_buffer = format_args!("{:#x}", g.index_buffer), vertex_buffer = format_args!("{:#x}", g.vertex_buffer), transform = format_args!("{:#x}", g.transform), "BVH spy: rehydrated indices past their vertex count");
    }
}

fn half(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let m = f32::from(h & 0x3ff);
    s * match e {
        0 => m * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn note_inputs(inputs: &Inputs, say: bool, what: &str) {
    const TOP: u32 = 0;
    const ARRAY: u32 = 0;
    if inputs.kind == TOP {
        census(|c| {
            c.top += 1;
            c.instances += u64::from(inputs.count);
            *c.flags.entry(inputs.flags).or_default() += 1;
        });
        if say {
            tracing::info!(what, instances = inputs.count, flags = format_args!("{:#x}", inputs.flags), at = format_args!("{:#x}", inputs.descs), "BVH spy: a top-level structure");
        }
        return;
    }
    let geometry = |k: usize| -> Option<Geometry> {
        let at = if inputs.layout == ARRAY {
            inputs.descs as usize + k * size_of::<Geometry>()
        } else {
            // SAFETY: an array of pointers, `count` of them.
            unsafe { *((inputs.descs as usize + k * 8) as *const usize) }
        };
        // SAFETY: the title's geometry description.
        (at != 0).then(|| unsafe { *(at as *const Geometry) })
    };
    let mut triangles = 0u64;
    let mut first = None;
    census(|c| {
        c.bottom += 1;
        *c.flags.entry(inputs.flags | 0x8000_0000).or_default() += 1;
        for k in 0..inputs.count.min(4096) as usize {
            let Some(g) = geometry(k) else {
                continue;
            };
            first.get_or_insert(g);
            c.geometries += 1;
            sample(&g);
            if g.kind != 0 {
                c.procedural += 1;
                continue;
            }
            let t = u64::from(if g.index_format != 0 { g.index_count } else { g.vertex_count }) / 3;
            // Where the build would read its vertices and indices: inside one
            // title buffer (its host copy, contiguous) or not.
            let index_bytes = u64::from(g.index_count) * if matches!(g.index_format, 53 | 57) { 2 } else { 4 };
            let vertex_bytes = u64::from(g.vertex_count) * g.vertex_stride.max(1);
            let v_in = victory_gpu::rtx::in_title_buffer(g.vertex_buffer, vertex_bytes);
            let i_in = g.index_format == 0 || victory_gpu::rtx::in_title_buffer(g.index_buffer, index_bytes);
            c.placed[usize::from(v_in) * 2 + usize::from(i_in)] += 1;
            triangles += t;
            *c.formats.entry((g.vertex_format, g.index_format)).or_default() += 1;
        }
        c.triangles += triangles;
    });
    if say {
        tracing::info!(what, geometries = inputs.count, triangles, flags = format_args!("{:#x}", inputs.flags), first = ?first, "BVH spy: a bottom-level structure");
    }
}

/// Bytes of one `..._BATCHED_DESC2`.
const BATCHED: usize = 80;

type BuildFn = unsafe extern "system" fn(usize, usize, u32, *const u8);
type RehydrateFn = unsafe extern "system" fn(usize, usize, u32, *const u8, *const u64) -> i32;
type PrebuildFn = unsafe extern "system" fn(usize, *const Inputs, *const u8, *mut u64);
type CopyFn = unsafe extern "system" fn(usize, usize, u64, u64, u32);

unsafe extern "system" fn build(this: usize, list: usize, count: u32, descs: *const u8) {
    let say = detailed(0);
    DESCS[0].fetch_add(u64::from(count), Relaxed);
    // `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2`, 80
    // bytes (run 217): the PC build description (destination, the inputs,
    // source, scratch: 48 bytes), then the number of postbuild infos asked
    // for, a pointer to them, and two zero quadwords.
    for k in 0..count.min(4096) as usize {
        // SAFETY: `count` descriptions of 80 bytes.
        let inputs = unsafe { *(descs.add(k * BATCHED + 8) as *const Inputs) };
        note_inputs(&inputs, say && k < 2, "build");
    }
    if say {
        tracing::info!(count, first = hex(descs, 96), "BVH spy: BuildRaytracingAccelerationStructureBatched2X");
    }
    // The same structures built with the host's clusters, beside the
    // title's builder (`VICTORY_RTX=1`).
    victory_gpu::rtx::game::batched(list as *const victory_gpu::object::Object, descs, count);
    // SAFETY: the builder's own function, with the title's arguments.
    unsafe { std::mem::transmute::<usize, BuildFn>(ORIGINALS[0].load(Relaxed))(this, list, count, descs) }
}

unsafe extern "system" fn rehydrate(this: usize, list: usize, count: u32, descs: *const u8, sizes: *const u64) -> i32 {
    let say = detailed(1);
    DESCS[1].fetch_add(u64::from(count), Relaxed);
    // `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`: destination, the
    // inputs, source, scratch (48 bytes).
    for k in 0..count.min(4096) as usize {
        // SAFETY: `count` descriptions of the PC layout.
        let inputs = unsafe { *(descs.add(k * 48 + 8) as *const Inputs) };
        note_inputs(&inputs, say && k < 2, "rehydrate");
        sample_indices(&inputs);
        // The serialized structure's header (at the source, +32 in the
        // description): its triangle nodes (dword 3), at most two triangles
        // each, and its size (dword 14).
        // SAFETY: the description's source address, title memory.
        let source = unsafe { *(descs.add(k * 48 + 32) as *const u64) };
        let mut head = [0u32; 16];
        // SAFETY: a copy that fails instead of faulting.
        if source != 0 && unsafe { victory_gpu::safecopy::copy(head.as_mut_ptr().cast(), source as *const u8, 64) } {
            STATIC_NODES.fetch_add(u64::from(head[3]), Relaxed);
            STATIC_BYTES.fetch_add(u64::from(head[14]), Relaxed);
        }
    }
    if say {
        tracing::info!(count, first = hex(descs, 48), sizes = hex(sizes.cast(), 16), "BVH spy: RehydrateRaytracingAccelerationStructureBatched2X");
    }
    victory_gpu::rtx::game::rehydrated(descs, count);
    victory_gpu::rtx::game::rehydrate(list as *const victory_gpu::object::Object, descs, count);
    // SAFETY: as above.
    unsafe { std::mem::transmute::<usize, RehydrateFn>(ORIGINALS[1].load(Relaxed))(this, list, count, descs, sizes) }
}

unsafe extern "system" fn prebuild(this: usize, inputs: *const Inputs, stream: *const u8, info: *mut u64) {
    let say = detailed(2);
    // (Written out only: the structures are counted at their build.)
    if say && !inputs.is_null() {
        // SAFETY: the title's inputs.
        note_inputs(unsafe { &*inputs }, say, "prebuild");
    }
    // SAFETY: as above.
    unsafe { std::mem::transmute::<usize, PrebuildFn>(ORIGINALS[2].load(Relaxed))(this, inputs, stream, info) };
    if say {
        tracing::info!(stream = hex(stream, 64), result = hex(info.cast(), 24), "BVH spy: GetRaytracingAccelerationStructurePrebuildInfo");
    }
}

unsafe extern "system" fn copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    if detailed(3) {
        tracing::info!(dest = format_args!("{dest:#x}"), source = format_args!("{source:#x}"), mode, "BVH spy: CopyRaytracingAccelerationStructure");
    }
    // SAFETY: as above.
    unsafe { std::mem::transmute::<usize, CopyFn>(ORIGINALS[3].load(Relaxed))(this, list, dest, source, mode) }
}

/// A line of what was asked so far (call it every few seconds).
pub fn status() {
    tracing::info!(nodes = STATIC_NODES.load(Relaxed), mb = STATIC_BYTES.load(Relaxed) >> 20, "BVH spy: rehydrated static structures so far: triangle nodes (two triangles at most each), serialized size");
    if !on() {
        return;
    }
    let calls: Vec<u64> = CALLS.iter().map(|c| c.load(Relaxed)).collect();
    let descs: Vec<u64> = DESCS.iter().map(|c| c.load(Relaxed)).collect();
    census(|c| {
        tracing::info!(
            "BVH spy so far: builds {} ({} descriptions), rehydrations {} ({}), prebuild infos {}, copies {}; top-level {} with {} instances, bottom-level {} with {} geometries ({} procedural) and {} triangles; (vertex format, index format): {:?}; flags (bit 31: bottom): {:?}; geometries whose vertices / indices lie in a title buffer: both {}, vertices only {}, indices only {}, neither {}",
            calls[0], descs[0], calls[1], descs[1], calls[2], calls[3], c.top, c.instances, c.bottom, c.geometries, c.procedural, c.triangles, c.formats, c.flags, c.placed[3], c.placed[2], c.placed[1], c.placed[0]
        );
    });
}
