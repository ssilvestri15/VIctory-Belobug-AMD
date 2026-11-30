//! The title's bottom-level structures built with NVIDIA's clusters, beside
//! its own builder (`VICTORY_RTX=1`; off by default): a first stage, to
//! measure what it covers and costs before the traversal uses it.
//!
//! At each `BuildRaytracingAccelerationStructureBatched2X` of the title
//! (`victory-hle` `bvh_spy` hands its descriptions here), for each bottom
//! level of triangles with 32-bit float positions:
//!
//! - its topology (index buffer, count, format, vertex count) is cut into
//!   clusters once, from the title's indices read on the CPU
//!   ([`cluster::gathered`]: at most 256 triangles and 256 distinct vertices
//!   each, wherever they are numbered; run 221: in 1,191 of the title's
//!   topologies 70% of the triangles span more than 256 vertex numbers); the
//!   clusters' local indices and the title vertex number of each of their
//!   vertices are uploaded, cluster templates built, and their addresses read
//!   back when the list has run;
//! - once there, each frame's build gathers the positions from the title's
//!   vertex buffer (its host copy, brought up to date as a root view's) into
//!   cluster order with a small compute shader, instantiates all the call's
//!   clusters in one operation and builds its cluster bottom levels in a
//!   second.
//!
//! What the operations write goes to large buffers made once and used in
//! turn (rings): making buffers for every call cost 220 s of CPU in a run.
//! Nothing reads the results yet; what was done and skipped is counted.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::*;

/// How far each call goes (`VICTORY_RTX_STAGES`, diagnostics: 1 templates
/// only, 2 and the gathering of positions, 3 and the clusters'
/// instantiation, 4 and the bottom levels, the default).
fn stages() -> u32 {
    static STAGES: OnceLock<u32> = OnceLock::new();
    *STAGES.get_or_init(|| std::env::var("VICTORY_RTX_STAGES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4))
}

/// The per-frame operations' flags: `FAST_BUILD` (as the title asks of its
/// dynamic structures, 0xa), or `VICTORY_RTX_FLAGS` (0: none, 1 fast trace).
fn build_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| std::env::var("VICTORY_RTX_FLAGS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RTX").is_some_and(|v| v == "1"))
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` and
/// `D3D12_RAYTRACING_GEOMETRY_DESC` (triangles), as the title passes them.
#[repr(C)]
#[derive(Clone, Copy)]
struct Inputs {
    kind: u32,
    flags: u32,
    count: u32,
    layout: u32,
    descs: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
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

/// One `D3D12XBOX_..._BATCHED_DESC2`: the build description and 32 bytes.
const BATCHED: usize = 80;
const FLOAT3: u32 = DXGI_FORMAT_R32G32B32_FLOAT.0 as u32;

/// A topology: index buffer address, index count, index format, vertex count.
type Key = (u64, u32, u32, u32);

struct Topology {
    /// Per cluster: triangles, vertices, offset of its vertices among the
    /// topology's gathered ones.
    clusters: Vec<(u32, u32, u32)>,
    /// Vertices gathered per frame (all clusters').
    gathered: u32,
    /// Vertices of the title's buffer the indices use (highest index + 1).
    used: u32,
    /// The title vertex number of every gathered vertex (an upload buffer).
    remap: Option<ID3D12Resource>,
    templates: Option<Vec<u64>>,
    readback: Option<(ID3D12Resource, *const u64)>,
    #[allow(dead_code)]
    held: Vec<ID3D12Resource>,
    refused: bool,
}

// SAFETY: the mapped pointer is read under the table's lock only.
unsafe impl Send for Topology {}

/// A buffer made once and given out in turn, 256 bytes aligned; wraps when
/// it reaches its end (the card has long finished with its start by then).
struct Ring {
    buffer: ID3D12Resource,
    gpu: u64,
    size: u64,
    next: u64,
    /// Times it wrapped.
    laps: u64,
    /// Mapped (upload rings).
    cpu: *mut u8,
}

impl Ring {
    fn new(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> Option<Ring> {
        let buffer = buffer(device, heap, size, uav, state)?;
        let mut cpu = std::ptr::null_mut();
        if heap == D3D12_HEAP_TYPE_UPLOAD {
            // SAFETY: an upload buffer, mapped for its life.
            unsafe { buffer.Map(0, None, Some(&mut cpu)).ok()? };
        }
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Some(Ring { buffer, gpu, size, next: 0, laps: 0, cpu: cpu.cast() })
    }

    /// `bytes` of it: the offset.
    fn take(&mut self, bytes: u64) -> Option<u64> {
        let bytes = bytes.max(1).next_multiple_of(256);
        if bytes > self.size {
            return None;
        }
        if self.next + bytes > self.size {
            self.next = 0;
            self.laps += 1;
        }
        let at = self.next;
        self.next += bytes;
        Some(at)
    }

    /// Whether what was taken at `at` on lap `lap` is still there (not
    /// taken again since).
    fn holds(&self, lap: u64, at: u64) -> bool {
        lap == self.laps || (lap + 1 == self.laps && self.next <= at)
    }

    /// Copies `data` into an upload ring: its host address.
    fn put(&mut self, data: &[u8]) -> Option<u64> {
        let at = self.take(data.len() as u64)?;
        // SAFETY: a mapped upload buffer with room at `at`.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.cpu.add(at as usize), data.len()) };
        Some(self.gpu + at)
    }
}

struct Rings {
    upload: Ring,
    results: Ring,
    scratch: Ring,
    gathered: Ring,
    addresses: Ring,
    /// The title's instances with our bottom levels (top-level inputs).
    instances: Ring,
    root: ID3D12RootSignature,
    gather: ID3D12PipelineState,
    scatter: ID3D12PipelineState,
    extract: ID3D12PipelineState,
    patch_root: ID3D12RootSignature,
    patch: ID3D12PipelineState,
    /// Lasting: the address of our bottom level for each of the title's
    /// (by `State::ids`), 8 bytes each.
    map: ID3D12Resource,
    /// The lap and offset in the result ring of the last operation's
    /// results.
    last_result: (u64, u64),
}

/// A ring's size in MB (`VICTORY_RTX_<NAME>_MB`, else `default`).
fn ring_mb(name: &str, default: u64) -> u64 {
    std::env::var(format!("VICTORY_RTX_{name}_MB")).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Entries of the lasting map.
const MAP_ENTRIES: u32 = 1 << 21;

/// A compute pipeline from a compiled shader with its root signature in it.
fn pipeline(device: &ID3D12Device, shader: &[u8]) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    // SAFETY: plain creation from the compiled shader.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, shader).ok()?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
            ..Default::default()
        };
        let state: ID3D12PipelineState = device.CreateComputePipelineState(&desc).ok()?;
        Some((root, state))
    }
}

// SAFETY: used under its lock only.
unsafe impl Send for Rings {}

struct State {
    topologies: HashMap<Key, Topology>,
    /// Where the title builds its bottom levels (the destinations of its
    /// builds), and where its static ones are rehydrated.
    built: std::collections::HashSet<u64>,
    rehydrated: std::collections::HashSet<u64>,
    /// The title's bottom levels we built: their entries in the map.
    ids: HashMap<u64, u32>,
    /// The title's top levels: ours for each.
    tops: HashMap<u64, u64>,
    /// The title's bottom levels built by us each frame: the lap of the
    /// result ring and the offset of the batch that holds ours (they are
    /// gone once the ring passes them again).
    alive: HashMap<u64, [(u64, u64); 2]>,
    /// The lasting room of each of the title's per-frame bottom levels
    /// (address, bytes), and the room a bottom level of so many clusters
    /// may need.
    lasting: HashMap<u64, (u64, u64)>,
    bounds: HashMap<u32, u64>,
    clas_bounds: HashMap<(u32, u32), u64>,
    /// The title's rehydrated (static) bottom levels: their geometries, and
    /// ours of those a top level has used (built when first used, let go
    /// least recently used first past the budget).
    static_descs: HashMap<u64, Vec<Geometry>>,
    static_built: HashMap<u64, Built>,
    rooms: Rooms,
    /// Calls with top levels so far (for least recently used).
    tick: u64,
    /// The next entry of the map to give out.
    next_id: u32,
    store: Store,
    kept: KeptTops,
    rings: Option<Rings>,
}

/// One of our static bottom levels: its room and when a top level last used
/// it.
struct Built {
    at: u64,
    class: usize,
    last: u64,
}

/// Rooms for the static bottom levels: classes of 4 KiB times a power of
/// two, cut from lasting buffers; a room let go waits a second before it is
/// given out again (top levels built before may still be traced).
#[derive(Default)]
struct Rooms {
    store: Store,
    free: Vec<Vec<u64>>,
    cooling: std::collections::VecDeque<(std::time::Instant, usize, u64)>,
    /// Bytes in rooms given out.
    used: u64,
}

const ROOM_CLASSES: usize = 16;

fn class_bytes(class: usize) -> u64 {
    4096 << class
}

impl Rooms {
    fn class_of(bytes: u64) -> Option<usize> {
        (0..ROOM_CLASSES).find(|&c| class_bytes(c) >= bytes)
    }

    fn take(&mut self, device: &ID3D12Device, class: usize) -> Option<u64> {
        if self.free.len() < ROOM_CLASSES {
            self.free.resize(ROOM_CLASSES, Vec::new());
        }
        while let Some(&(when, c, at)) = self.cooling.front() {
            if when.elapsed().as_millis() < 1000 {
                break;
            }
            self.cooling.pop_front();
            self.free[c].push(at);
        }
        let at = match self.free[class].pop() {
            Some(at) => at,
            None => self.store.take(device, class_bytes(class))?,
        };
        self.used += class_bytes(class);
        Some(at)
    }

    fn give(&mut self, class: usize, at: u64) {
        self.used -= class_bytes(class);
        self.cooling.push_back((std::time::Instant::now(), class, at));
    }
}

/// Lasting room for the static bottom levels: buffers of 128 MB taken in
/// turn, never given back (yet).
#[derive(Default)]
struct Store {
    buffers: Vec<ID3D12Resource>,
    gpu: u64,
    used: u64,
}

const STORE_BYTES: u64 = 128 << 20;

impl Store {
    fn take(&mut self, device: &ID3D12Device, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(256);
        if bytes > STORE_BYTES {
            return None;
        }
        if self.buffers.is_empty() || self.used + bytes > STORE_BYTES {
            let b = buffer(device, D3D12_HEAP_TYPE_DEFAULT, STORE_BYTES, true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            // SAFETY: a live buffer.
            self.gpu = unsafe { b.GetGPUVirtualAddress() };
            self.buffers.push(b);
            self.used = 0;
        }
        let at = self.gpu + self.used;
        self.used += bytes;
        Some(at)
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

impl State {
    fn new() -> State {
        State { topologies: HashMap::new(), built: Default::default(), rehydrated: Default::default(), ids: HashMap::new(), tops: HashMap::new(), alive: HashMap::new(), lasting: HashMap::new(), bounds: HashMap::new(), clas_bounds: HashMap::new(), static_descs: HashMap::new(), static_built: HashMap::new(), rooms: Rooms::default(), tick: 0, next_id: 0, store: Store::default(), kept: KeptTops::default(), rings: None }
    }
}

/// Top levels seen, their instances: read from the CPU, unreadable, pointing
/// at a bottom level the title built, at one it rehydrated, at neither.
pub static TOP: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The title rehydrated `count` static structures (`D3D12_BUILD_..._DESC`,
/// 48 bytes each) at `descs`: their destinations noted.
pub fn rehydrated(descs: *const u8, count: u32) {
    if !on() || descs.is_null() {
        return;
    }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(State::new);
    for k in 0..count as usize {
        // SAFETY: the title's `count` descriptions of 48 bytes.
        let dest = unsafe { *(descs.add(k * 48) as *const u64) };
        state.rehydrated.insert(dest);
    }
}

/// A top level of the title's: what its instances point at.
fn note_top(built: &std::collections::HashSet<u64>, rehydrated: &std::collections::HashSet<u64>, inputs: &Inputs) {
    TOP[0].fetch_add(1, Relaxed);
    let n = inputs.count.min(16384) as usize;
    let mut instances = vec![[0u64; 8]; n];
    // SAFETY: a copy that fails instead of faulting.
    if !unsafe { crate::safecopy::copy(instances.as_mut_ptr().cast(), inputs.descs as *const u8, n * 64) } {
        TOP[2].fetch_add(n as u64, Relaxed);
        return;
    }
    for i in &instances {
        // `D3D12_RAYTRACING_INSTANCE_DESC`: the bottom level's address last.
        let blas = i[7];
        let k = if built.contains(&blas) {
            3
        } else if rehydrated.contains(&blas) {
            4
        } else {
            5
        };
        TOP[1].fetch_add(1, Relaxed);
        TOP[k].fetch_add(1, Relaxed);
    }
}

/// Counts since the start: geometries seen, in topologies refused, waiting
/// for templates, without their vertices in one title buffer, not float3
/// positions, instantiated; triangles instantiated; topologies made; bottom
/// levels built; microseconds of our CPU work.
/// Geometries of the title's per-frame builds with a transform of their own
/// (not applied to ours yet).
pub static TRANSFORMED: AtomicU64 = AtomicU64::new(0);

pub static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, bytes: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made).ok()? };
    made
}

fn upload(device: &ID3D12Device, bytes: &[u8]) -> Option<ID3D12Resource> {
    let b = buffer(device, D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, false, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    // SAFETY: a mapped upload buffer of at least that size.
    unsafe {
        let mut at = std::ptr::null_mut();
        b.Map(0, None, Some(&mut at)).ok()?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast::<u8>(), bytes.len());
        b.Unmap(0, None);
    }
    Some(b)
}

fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain old data.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), size_of_val(v)) }
}

fn barrier(list: &ID3D12GraphicsCommandList4, r: Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>) {
    let b = match r {
        None => D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
            ..Default::default()
        },
        Some((r, from, to)) => D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
            ..Default::default()
        },
    };
    // SAFETY: an open list.
    unsafe { list.ResourceBarrier(&[b]) };
}

const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const NPSR: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

impl Rings {
    fn new(device: &ID3D12Device) -> Option<Rings> {
        let (root, gather) = pipeline(device, include_bytes!("gather.cso"))?;
        // The same root signature's shape: its own pipeline under `root`.
        let (_, scatter) = pipeline(device, include_bytes!("scatter.cso"))?;
        let (_, extract) = pipeline(device, include_bytes!("extract.cso"))?;
        let (patch_root, patch) = pipeline(device, include_bytes!("patch.cso"))?;
        let mb = |n: u64| n << 20;
        Some(Rings {
            upload: Ring::new(device, D3D12_HEAP_TYPE_UPLOAD, mb(64), false, D3D12_RESOURCE_STATE_GENERIC_READ)?,
            results: Ring::new(device, D3D12_HEAP_TYPE_DEFAULT, mb(ring_mb("RESULTS", 256)), true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?,
            scratch: Ring::new(device, D3D12_HEAP_TYPE_DEFAULT, mb(ring_mb("SCRATCH", 32)), true, UAV)?,
            gathered: Ring::new(device, D3D12_HEAP_TYPE_DEFAULT, mb(ring_mb("GATHERED", 32)), true, UAV)?,
            addresses: Ring::new(device, D3D12_HEAP_TYPE_DEFAULT, mb(8), true, UAV)?,
            instances: Ring::new(device, D3D12_HEAP_TYPE_DEFAULT, mb(ring_mb("INSTANCES", 16)), true, UAV)?,
            root,
            gather,
            scatter,
            extract,
            patch_root,
            patch,
            map: buffer(device, D3D12_HEAP_TYPE_DEFAULT, u64::from(MAP_ENTRIES) * 8, true, UAV)?,
            last_result: (0, 0),
        })
    }

    /// Records a cluster operation over the arguments at `args` (`stride`
    /// bytes each), the results placed by the driver in the result ring; the
    /// address of the array it writes their addresses into.
    fn operate(&mut self, api: &Nvapi, device: &ID3D12Device5, list: &ID3D12GraphicsCommandList4, inputs: ClusterInputs, args: u64, stride: u64) -> Option<u64> {
        let req = api.requirements(device, &inputs)?;
        let result_at = self.results.take(req.result_max_bytes)?;
        self.last_result = (self.results.laps, result_at);
        let result = self.results.gpu + result_at;
        let scratch = self.scratch.gpu + self.scratch.take(req.scratch_bytes)?;
        let dest = self.addresses.gpu + self.addresses.take(8 * u64::from(inputs.max_arg_count))?;
        let op = ClusterOperation {
            inputs,
            batch_result: result,
            batch_scratch: scratch,
            destinations: AddressAndStride { address: dest, stride: 8 },
            arguments: AddressAndStride { address: args, stride },
            ..Default::default()
        };
        api.execute(list, &op).ok()?;
        barrier(list, None);
        Some(dest)
    }
}

/// The title's index format's bytes; 0 without indices.
fn index_bytes(format: u32) -> Option<u64> {
    match format {
        0 => Some(0),
        53 | 57 => Some(2),
        41 | 42 => Some(4),
        _ => None,
    }
}

/// The title's indices of a geometry, read on the CPU.
fn indices(g: &Geometry) -> Option<Vec<u32>> {
    let n = g.index_count as usize;
    match index_bytes(g.index_format)? {
        0 => Some((0..g.vertex_count).collect()),
        2 => {
            let mut v = vec![0u16; n];
            // SAFETY: a copy that fails instead of faulting.
            unsafe { crate::safecopy::copy(v.as_mut_ptr().cast(), g.index_buffer as *const u8, n * 2) }.then(|| v.into_iter().map(u32::from).collect())
        }
        _ => {
            let mut v = vec![0u32; n];
            // SAFETY: as above.
            unsafe { crate::safecopy::copy(v.as_mut_ptr().cast(), g.index_buffer as *const u8, n * 4) }.then_some(v)
        }
    }
}

/// Topologies refused, by why: indices not readable, an index past the
/// vertex count, upload failed, requirements refused, a buffer refused, the
/// template build refused, the readback refused.
pub static WHY: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

fn refused_for(why: usize) -> Topology {
    WHY[why].fetch_add(1, Relaxed);
    refused()
}

fn refused() -> Topology {
    Topology { clusters: Vec::new(), gathered: 0, used: 0, remap: None, templates: None, readback: None, held: Vec::new(), refused: true }
}

/// Cuts a topology into clusters and records its templates' build.
fn make_topology(geo: &Geometry, api: &Nvapi, device: &ID3D12Device5, base: &ID3D12Device, list: &ID3D12GraphicsCommandList4, rec: &crate::external::Recording<'_>, rings: &mut Rings) -> Topology {
    STATS[7].fetch_add(1, Relaxed);
    let Some(all) = indices(geo) else { return refused_for(0) };
    // The title may declare fewer vertices than its indices use: the
    // vertices read are those up to the highest index.
    let used = all.iter().copied().max().map_or(0, |m| m + 1);
    if used == 0 {
        return refused_for(1);
    }
    let clusters = cluster::gathered(&all);
    let mut local = Vec::new();
    let mut remap: Vec<u32> = Vec::new();
    let mut offsets = Vec::new();
    let mut shape = Vec::new();
    for c in &clusters {
        offsets.push(local.len() as u64);
        shape.push((c.triangles, c.vertices.len() as u32, remap.len() as u32));
        local.extend_from_slice(&c.local);
        remap.extend_from_slice(&c.vertices);
    }
    let n = clusters.len() as u32;
    let (Some(local_buf), Some(remap_buf)) = (upload(base, &local), upload(base, as_bytes(&remap))) else { return refused_for(2) };
    // SAFETY: a live buffer.
    let local_va = unsafe { local_buf.GetGPUVirtualAddress() };
    let args: Vec<TemplateArgs> = clusters
        .iter()
        .zip(&offsets)
        .map(|(c, &off)| TemplateArgs {
            cluster: TriangleClusterArgs {
                cluster_id: c.first_triangle,
                counts_and_formats: TriangleClusterArgs::counts(c.triangles, c.vertices.len() as u32, INDEX_8),
                index_stride: 1,
                vertex_stride: 12,
                index_buffer: local_va + off,
                ..Default::default()
            },
            instantiation_bounds: 0,
        })
        .collect();
    let t: u32 = clusters.iter().map(|c| c.triangles).sum();
    let Some(args_va) = rings.upload.put(as_bytes(&args)) else { return refused_for(2) };
    // The limits per cluster no larger than the totals (the driver refuses
    // the requirements otherwise: 4,237 topologies in run 223).
    let most_t = clusters.iter().map(|c| c.triangles).max().unwrap_or(1);
    let most_v = clusters.iter().map(|c| c.vertices.len() as u32).max().unwrap_or(1);
    let inputs = ClusterInputs { max_arg_count: n, kind: OP_BUILD_TEMPLATES, mode: MODE_IMPLICIT, desc: [FLOAT3, 0, 1, most_t, most_v, t, remap.len() as u32, 0], ..Default::default() };
    // Templates live as long as the topology: a buffer of their own.
    let Some(req) = api.requirements(device, &inputs) else { return refused_for(3) };
    let Some(store) = buffer(base, D3D12_HEAP_TYPE_DEFAULT, req.result_max_bytes, true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) else { return refused_for(4) };
    let Some(dest) = buffer(base, D3D12_HEAP_TYPE_DEFAULT, 8 * u64::from(n), true, UAV) else { return refused_for(4) };
    let Some(scratch_at) = rings.scratch.take(req.scratch_bytes) else { return refused_for(4) };
    // SAFETY: live buffers.
    let (store_va, dest_va) = unsafe { (store.GetGPUVirtualAddress(), dest.GetGPUVirtualAddress()) };
    let op = ClusterOperation {
        inputs,
        batch_result: store_va,
        batch_scratch: rings.scratch.gpu + scratch_at,
        destinations: AddressAndStride { address: dest_va, stride: 8 },
        arguments: AddressAndStride { address: args_va, stride: size_of::<TemplateArgs>() as u64 },
        ..Default::default()
    };
    if api.execute(list, &op).is_err() {
        return refused_for(5);
    }
    barrier(list, None);
    let Some(readback) = buffer(base, D3D12_HEAP_TYPE_READBACK, 8 * u64::from(n), false, D3D12_RESOURCE_STATE_COPY_DEST) else { return refused_for(6) };
    barrier(list, Some((&dest, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE)));
    // SAFETY: an open list over live buffers; the readback stays mapped as
    // long as the topology lives.
    let mapped = unsafe {
        list.CopyBufferRegion(&readback, 0, &dest, 0, 8 * u64::from(n));
        let mut at = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut at)).ok().map(|()| at as *const u64)
    };
    let Some(mapped) = mapped else { return refused_for(6) };
    for r in [&dest, &readback] {
        rec.keep(r);
    }
    Topology {
        clusters: shape,
        gathered: remap.len() as u32,
        used,
        remap: Some(remap_buf),
        templates: None,
        readback: Some((readback, mapped)),
        held: vec![store, local_buf, dest],
        refused: false,
    }
}

/// The descriptions of a title call, `count` of them at `descs`, built
/// beside the title's builder into the host list behind `list`.
/// The title's vertex format as DXR takes it.
fn vertex_format(f: u32) -> Option<DXGI_FORMAT> {
    match f {
        6 => Some(DXGI_FORMAT_R32G32B32_FLOAT),
        16 => Some(static_format()),
        10 | 13 => Some(DXGI_FORMAT(f as i32)),
        _ => None,
    }
}

/// What the title's vertex format 16 (8 bytes) is taken as
/// (`VICTORY_RTX_FORMAT16`: a DXGI number; R32G32_FLOAT by default, as the title's builder decodes it).
fn static_format() -> DXGI_FORMAT {
    static F: OnceLock<i32> = OnceLock::new();
    DXGI_FORMAT(*F.get_or_init(|| std::env::var("VICTORY_RTX_FORMAT16").ok().and_then(|v| v.parse().ok()).unwrap_or(DXGI_FORMAT_R32G32_FLOAT.0)))
}

/// Static bottom levels: built, (unused), refused for kind or format,
/// unreadable, without room, bytes built, let go.
pub static STATIC: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The title rehydrates `count` static bottom levels (`descs`, 48 bytes
/// each, their geometries whole): noted, ours built when a top level first
/// uses one ([`build_statics`]).
pub fn rehydrate(_list: *const crate::object::Object, descs: *const u8, count: u32) {
    if !on() || descs.is_null() || !static_on() {
        return;
    }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(State::new);
    for k in 0..count as usize {
        // SAFETY: the title's `count` descriptions of 48 bytes.
        let dest = unsafe { *(descs.add(k * 48) as *const u64) };
        let inputs = unsafe { *(descs.add(k * 48 + 8) as *const Inputs) };
        if inputs.kind != 1 || inputs.layout != 0 || inputs.count == 0 || inputs.count > 256 {
            STATIC[2].fetch_add(1, Relaxed);
            continue;
        }
        let geos: Vec<Geometry> = (0..inputs.count as usize)
            // SAFETY: an array of `count` geometry descriptions.
            .map(|g| unsafe { *((inputs.descs as usize + g * size_of::<Geometry>()) as *const Geometry) })
            .collect();
        let changed = state.static_descs.get(&dest).is_some_and(|old| old.iter().zip(&geos).any(|(a, b)| a.vertex_buffer != b.vertex_buffer || a.index_buffer != b.index_buffer) || old.len() != geos.len());
        if changed && let Some(b) = state.static_built.remove(&dest) {
            state.ids.remove(&dest);
            state.rooms.give(b.class, b.at);
            STATIC[6].fetch_add(1, Relaxed);
        }
        state.static_descs.insert(dest, geos);
    }
}

/// The most static bottom levels built in one call (`VICTORY_RTX_STATIC_PER_CALL`,
/// 64 by default), and the most room for them (`VICTORY_RTX_STATIC_MB`,
/// 384 by default).
fn static_limits() -> (usize, u64) {
    static L: OnceLock<(usize, u64)> = OnceLock::new();
    *L.get_or_init(|| {
        let n = std::env::var("VICTORY_RTX_STATIC_PER_CALL").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let mb: u64 = std::env::var("VICTORY_RTX_STATIC_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(384);
        (n, mb << 20)
    })
}

/// Builds ours of the static bottom levels the title's top levels `tops`
/// use and we have not (a few each call), from their vertices and indices
/// read from title memory by the CPU into the upload ring (not the title
/// buffers' host copies: refreshing those cost gigabytes of copies); lets go
/// the least recently used past the budget; enters them in the map.
#[allow(clippy::too_many_arguments)]
fn build_statics(device: &ID3D12Device5, base: &ID3D12Device, commands: &ID3D12GraphicsCommandList4, rec: &crate::external::Recording<'_>, rings: &mut Rings, descs: &HashMap<u64, Vec<Geometry>>, built: &mut HashMap<u64, Built>, rooms: &mut Rooms, ids: &mut HashMap<u64, u32>, next_id: &mut u32, tick: &mut u64, tops: &[(u64, Inputs)]) {
    if !static_on() || descs.is_empty() {
        return;
    }
    *tick += 1;
    let (most, budget) = static_limits();
    let mut want: Vec<u64> = Vec::new();
    for (_, inputs) in tops {
        if inputs.layout != 0 {
            continue;
        }
        let n = inputs.count as usize;
        let mut instances = vec![[0u64; 8]; n];
        // SAFETY: a copy that fails instead of faulting.
        if !unsafe { crate::safecopy::copy(instances.as_mut_ptr().cast(), inputs.descs as *const u8, n * 64) } {
            continue;
        }
        for i in &instances {
            if let Some(b) = built.get_mut(&i[7]) {
                b.last = *tick;
            } else if descs.contains_key(&i[7]) && !want.contains(&i[7]) && want.len() < most {
                want.push(i[7]);
            }
        }
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    for &dest in &want {
        if SAID.fetch_add(1, Relaxed) >= 8 {
            break;
        }
        let mut head = [0u32; 16];
        let mut node = [0u32; 16];
        // SAFETY: copies that fail instead of faulting.
        let ok = unsafe { crate::safecopy::copy(head.as_mut_ptr().cast(), dest as *const u8, 64) };
        let ok2 = ok && unsafe { crate::safecopy::copy(node.as_mut_ptr().cast(), (dest + u64::from(head[13])) as *const u8, 64) };
        let floats: Vec<f32> = node[..12].iter().map(|&w| f32::from_bits(w)).collect();
        tracing::info!(dest = format_args!("{dest:#x}"), ok, ok2, head = ?head.map(|w| format!("{w:#x}")), ?floats, ids = ?node[12..].iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>(), "RTX statics: a rehydrated structure as the CPU sees it when a top level first uses it");
    }
    if static_log_only() {
        return;
    }
    // The triangle nodes the title's builder decoded in place, read on the
    // card (the CPU's copy of them is zeros): out as triangles into the
    // gathered ring.
    let mut jobs: Vec<(u64, u32, u64)> = Vec::new();
    for dest in want {
        let mut head = [0u32; 16];
        // SAFETY: a copy that fails instead of faulting.
        if !unsafe { crate::safecopy::copy(head.as_mut_ptr().cast(), dest as *const u8, 64) } || head[0] >> 24 & 1 == 0 {
            STATIC[3].fetch_add(1, Relaxed);
            continue;
        }
        let n = head[3];
        if n == 0 || n > 1 << 20 {
            STATIC[2].fetch_add(1, Relaxed);
            continue;
        }
        let span = u64::from((n - 1) >> 11) * 0x20000 + u64::from(((n - 1) & 0x7ff) + 1) * 64;
        let Some(nodes) = rec.title_buffer_on_card(dest + u64::from(head[13]), span) else {
            STATIC[3].fetch_add(1, Relaxed);
            continue;
        };
        let Some(out_at) = rings.gathered.take(u64::from(n) * 72) else {
            STATIC[4].fetch_add(1, Relaxed);
            continue;
        };
        if jobs.is_empty() {
            // SAFETY: an open list; our root signature and pipeline.
            unsafe {
                commands.SetComputeRootSignature(&rings.root);
                commands.SetPipelineState(&rings.extract);
            }
        }
        let out = rings.gathered.gpu + out_at;
        // SAFETY: an open list; live buffers.
        unsafe {
            commands.SetComputeRoot32BitConstants(0, 2, [n, 0].as_ptr().cast(), 0);
            commands.SetComputeRootShaderResourceView(1, nodes);
            commands.SetComputeRootShaderResourceView(2, nodes);
            commands.SetComputeRootUnorderedAccessView(3, out);
            commands.Dispatch(n.div_ceil(64), 1, 1);
        }
        jobs.push((dest, n, out));
    }
    if jobs.is_empty() {
        return;
    }
    barrier(commands, None);
    barrier(commands, Some((&rings.gathered.buffer, UAV, NPSR)));
    let mut made: Vec<(u64, u64)> = Vec::new();
    let mut scratch_since = 0u64;
    for (dest, n, out) in jobs {
        let geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_UNKNOWN,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: 0,
                    VertexCount: n * 6,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: out, StrideInBytes: 12 },
                },
            },
        };
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: &geometry },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: a live device; the geometry lives through the call.
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let Some(class) = Rooms::class_of(info.ResultDataMaxSizeInBytes) else {
            STATIC[4].fetch_add(1, Relaxed);
            continue;
        };
        // Past the budget: the least recently used go first (not those of
        // this call).
        while rooms.used + class_bytes(class) > budget {
            let Some((&old, _)) = built.iter().filter(|(_, b)| b.last < *tick).min_by_key(|(_, b)| b.last) else { break };
            let b = built.remove(&old).unwrap();
            ids.remove(&old);
            rooms.give(b.class, b.at);
            STATIC[6].fetch_add(1, Relaxed);
        }
        if rooms.used + class_bytes(class) > budget {
            STATIC[4].fetch_add(1, Relaxed);
            continue;
        }
        let Some(at) = rooms.take(base, class) else {
            STATIC[4].fetch_add(1, Relaxed);
            continue;
        };
        let scratch_bytes = info.ScratchDataSizeInBytes.next_multiple_of(256);
        if scratch_since + scratch_bytes > rings.scratch.size {
            barrier(commands, None);
            scratch_since = 0;
        }
        let Some(scratch) = rings.scratch.take(scratch_bytes) else {
            rooms.give(class, at);
            STATIC[4].fetch_add(1, Relaxed);
            continue;
        };
        scratch_since += scratch_bytes;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: at,
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: rings.scratch.gpu + scratch,
        };
        // SAFETY: an open list; our buffers.
        unsafe { commands.BuildRaytracingAccelerationStructure(&desc, None) };
        STATIC[0].fetch_add(1, Relaxed);
        STATIC[5].fetch_add(info.ResultDataMaxSizeInBytes, Relaxed);
        built.insert(dest, Built { at, class, last: *tick });
        made.push((dest, at));
    }
    barrier(commands, None);
    barrier(commands, Some((&rings.gathered.buffer, NPSR, UAV)));
    if made.is_empty() {
        return;
    }
    barrier(commands, None);
    let ids_made: Vec<u32> = made
        .iter()
        .map(|(d, _)| {
            *ids.entry(*d).or_insert_with(|| {
                let n = *next_id % MAP_ENTRIES;
                *next_id += 1;
                n
            })
        })
        .collect();
    let addresses: Vec<u64> = made.iter().map(|m| m.1).collect();
    if let Some(slots) = rings.upload.put(as_bytes(&addresses)) {
        scatter(commands, rings, slots, &ids_made, false);
    }
}

/// `VICTORY_RTX_STATIC=log`: the static bottom levels are only looked at.
fn static_log_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RTX_STATIC").is_ok_and(|v| v == "log"))
}

/// Whether the static bottom levels are built (`VICTORY_RTX_STATIC`, on by
/// default).
fn static_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RTX_STATIC").map_or(true, |v| v != "0"))
}

/// Instances left out of our top levels: their bottom levels' ours passed
/// over by the result ring.
pub static STALE: AtomicU64 = AtomicU64::new(0);

/// Whether our top levels are built too (`VICTORY_RTX_TOP=1`; off by
/// default: nothing traces them yet, and runs 236 and 238 hung with them).
fn top_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RTX_TOP").is_ok_and(|v| v == "1") || victory_shader::trace::on())
}

/// Our top levels kept for the title's ray queries: per title structure,
/// where ours is, its room, and its slot past the table; the table the
/// title's programs look them up in (`victory_shader::emit::rayquery`).
#[derive(Default)]
struct KeptTops {
    places: HashMap<u64, (u64, u64, u32)>,
    store: Store,
    table: Option<(ID3D12Resource, *mut u32)>,
    next: u32,
}

// SAFETY: the table's mapping is written under the state's lock only.
unsafe impl Send for KeptTops {}

/// The ray queries' counters (`victory_shader::emit::stats_on`), mapped.
static STATS_VIEW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Title structures given a slot, refused one (slots or table full).
pub static KEPT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl KeptTops {
    /// Where ours for the title structure at `title` goes, with room for
    /// `bytes`; its slot and table entry made the first time.
    fn place(&mut self, device: &ID3D12Device, title: u64, bytes: u64) -> Option<u64> {
        use victory_shader::emit::{PROBES, RTX_SLOTS, TABLE_ENTRIES, table_hash, table_slot};
        let table = table_slot();
        if table == 0 {
            return None;
        }
        if self.table.is_none() {
            let host = crate::host::host()?;
            let (buffer, data) = host.upload_buffer(u64::from(TABLE_ENTRIES) * 8)?;
            // SAFETY: the buffer's whole mapping.
            unsafe { std::ptr::write_bytes(data, 0, TABLE_ENTRIES as usize * 8) };
            crate::descriptor::host::rtx_write(table, crate::descriptor::host::RtxDesc::Raw(buffer.clone(), TABLE_ENTRIES * 2));
            self.table = Some((buffer, data.cast()));
            if victory_shader::emit::stats_on() {
                // Counters the card adds to and the CPU reads: a buffer in
                // write-back memory the card reaches over the bus.
                let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
                let mut b: Option<ID3D12Resource> = None;
                // SAFETY: plain creation; mapped for its life.
                unsafe {
                    if device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut b).is_ok()
                        && let Some(b) = b
                    {
                        let mut p = std::ptr::null_mut();
                        if b.Map(0, None, Some(&mut p)).is_ok() {
                            std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
                            STATS_VIEW.store(p as usize, Relaxed);
                            crate::descriptor::host::rtx_write(table + RTX_SLOTS - 1, crate::descriptor::host::RtxDesc::RawUav(b.clone(), 64));
                            std::mem::forget(b);
                        }
                    }
                }
            }
        }
        if let Some(&(at, room, slot)) = self.places.get(&title) {
            if room >= bytes {
                return Some(at);
            }
            // Outgrown: new room, the same slot pointed at it.
            let at = self.store.take(device, bytes)?;
            self.places.insert(title, (at, bytes, slot));
            crate::descriptor::host::rtx_write(table + 1 + slot, crate::descriptor::host::RtxDesc::Structure(at));
            return Some(at);
        }
        if self.next >= RTX_SLOTS - 3 {
            KEPT[1].fetch_add(1, Relaxed);
            return None;
        }
        let key = (title >> 8) as u32;
        let (_, data) = self.table.as_ref()?;
        let h = table_hash(key);
        let entry = (0..PROBES).map(|p| (h + p) & (TABLE_ENTRIES - 1)).find(|&e| {
            // SAFETY: the table's mapping, 2 dwords an entry.
            unsafe { *data.add(e as usize * 2) == 0 }
        });
        let Some(entry) = entry else {
            KEPT[2].fetch_add(1, Relaxed);
            return None;
        };
        let at = self.store.take(device, bytes)?;
        let slot = self.next;
        self.next += 1;
        crate::descriptor::host::rtx_write(table + 1 + slot, crate::descriptor::host::RtxDesc::Structure(at));
        // SAFETY: as above. The slot first: a reader that sees the key sees it.
        unsafe {
            std::ptr::write_volatile(data.add(entry as usize * 2 + 1), slot);
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            std::ptr::write_volatile(data.add(entry as usize * 2), key);
        }
        self.places.insert(title, (at, bytes, slot));
        KEPT[0].fetch_add(1, Relaxed);
        Some(at)
    }
}

/// Copies our bottom levels' addresses (at `slots` in the gathered ring, as
/// the driver wrote them) to their entries `ids` in the lasting map.
fn scatter(commands: &ID3D12GraphicsCommandList4, rings: &mut Rings, slots: u64, ids: &[u32], in_gathered: bool) {
    let Some(at) = rings.upload.put(as_bytes(ids)) else { return };
    if in_gathered {
        barrier(commands, Some((&rings.gathered.buffer, UAV, NPSR)));
    }
    // SAFETY: an open list; live buffers; our root signature and pipeline.
    unsafe {
        commands.SetComputeRootSignature(&rings.root);
        commands.SetPipelineState(&rings.scatter);
        commands.SetComputeRoot32BitConstants(0, 2, [ids.len() as u32, 0].as_ptr().cast(), 0);
        commands.SetComputeRootShaderResourceView(1, slots);
        commands.SetComputeRootShaderResourceView(2, at);
        commands.SetComputeRootUnorderedAccessView(3, rings.map.GetGPUVirtualAddress());
        commands.Dispatch((ids.len() as u32).div_ceil(64), 1, 1);
    }
    if in_gathered {
        barrier(commands, Some((&rings.gathered.buffer, NPSR, UAV)));
    }
    barrier(commands, None);
}

/// `out[ids[i]] = words[i]` (8 bytes each), `words` in an upload ring and
/// `out` writable: the scatter shader into any buffer.
fn copy_words(commands: &ID3D12GraphicsCommandList4, rings: &mut Rings, words: u64, ids: &[u32], out: u64) {
    let Some(at) = rings.upload.put(as_bytes(ids)) else { return };
    // SAFETY: an open list; live buffers; our root signature and pipeline.
    unsafe {
        commands.SetComputeRootSignature(&rings.root);
        commands.SetPipelineState(&rings.scatter);
        commands.SetComputeRoot32BitConstants(0, 2, [ids.len() as u32, 0].as_ptr().cast(), 0);
        commands.SetComputeRootShaderResourceView(1, words);
        commands.SetComputeRootShaderResourceView(2, at);
        commands.SetComputeRootUnorderedAccessView(3, out);
        commands.Dispatch((ids.len() as u32).div_ceil(64), 1, 1);
    }
    barrier(commands, None);
}

/// Whether the title's per-frame bottom levels get lasting room of their
/// own (`VICTORY_RTX_LASTING=1`; off by default: nearly all are built again
/// every frame, and the explicit operations cost the card ~40 ms a frame
/// in run 232); else ours and their clusters stay in the result ring, left
/// out of top levels once it passes their clusters again.
fn lasting_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RTX_LASTING").is_ok_and(|v| v == "1"))
}

/// Lasting room for bottom levels: bytes taken, bytes left behind (a
/// bottom level that outgrew its room).
pub static LASTING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Builds our top levels for the title's of one call: their instances,
/// read where they are, with their bottom levels ours (those we have not
/// built, or whose ours is gone, left out). All instances are made in one
/// pass and the structures built one after the other with no barrier
/// between them. The title's destination and ours of each.
#[allow(clippy::too_many_arguments)]
fn top_levels(device: &ID3D12Device5, base: &ID3D12Device, commands: &ID3D12GraphicsCommandList4, rec: &crate::external::Recording<'_>, rings: &mut Rings, ids: &HashMap<u64, u32>, alive: &HashMap<u64, [(u64, u64); 2]>, kept: &mut KeptTops, tops: &[(u64, Inputs)]) -> Vec<(u64, u64)> {
    // Per top level: its title destination, instance count, made instances.
    let mut made: Vec<(u64, u32, u64)> = Vec::new();
    let mut patching = false;
    for (dest, inputs) in tops {
        if inputs.layout != 0 || inputs.count == 0 {
            TOP[6].fetch_add(1, Relaxed);
            continue;
        }
        let n = inputs.count as usize;
        let mut instances = vec![[0u64; 8]; n];
        // SAFETY: a copy that fails instead of faulting.
        if !unsafe { crate::safecopy::copy(instances.as_mut_ptr().cast(), inputs.descs as *const u8, n * 64) } {
            TOP[6].fetch_add(1, Relaxed);
            continue;
        }
        // Ours, where it is still there: in lasting room or in the result
        // ring not passed again since.
        let mut stale = 0u64;
        let which: Vec<u32> = instances
            .iter()
            .map(|i| {
                let Some(&id) = ids.get(&i[7]) else { return u32::MAX };
                match alive.get(&i[7]) {
                    Some(places) if !places.iter().all(|&(lap, at)| rings.results.holds(lap, at)) => {
                        stale += 1;
                        u32::MAX
                    }
                    _ => id,
                }
            })
            .collect();
        STALE.fetch_add(stale, Relaxed);
        TOP[9].fetch_add(which.iter().filter(|&&k| k != u32::MAX).count() as u64, Relaxed);
        let Some(source) = rec.title_buffer(inputs.descs, n as u64 * 64) else {
            TOP[7].fetch_add(1, Relaxed);
            continue;
        };
        let (Some(ids_at), Some(out_at)) = (rings.upload.put(as_bytes(&which)), rings.instances.take(n as u64 * 64)) else { continue };
        let out = rings.instances.gpu + out_at;
        if !patching {
            barrier(commands, Some((&rings.map, UAV, NPSR)));
            // SAFETY: an open list; our root signature and pipeline.
            unsafe {
                commands.SetComputeRootSignature(&rings.patch_root);
                commands.SetPipelineState(&rings.patch);
            }
            patching = true;
        }
        // SAFETY: an open list; live buffers.
        unsafe {
            commands.SetComputeRoot32BitConstants(0, 2, [n as u32, 0].as_ptr().cast(), 0);
            commands.SetComputeRootShaderResourceView(1, source);
            commands.SetComputeRootShaderResourceView(2, ids_at);
            commands.SetComputeRootShaderResourceView(3, rings.map.GetGPUVirtualAddress());
            commands.SetComputeRootUnorderedAccessView(4, out);
            commands.Dispatch((n as u32).div_ceil(64), 1, 1);
        }
        made.push((*dest, n as u32, out));
    }
    if !patching {
        return Vec::new();
    }
    barrier(commands, Some((&rings.map, NPSR, UAV)));
    barrier(commands, None);
    barrier(commands, Some((&rings.instances.buffer, UAV, NPSR)));
    let mut built = Vec::new();
    for (title, n, out) in made {
        let desc_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: if victory_shader::trace::on() { D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE } else { D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD },
            NumDescs: n,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: out },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: a live device; plain structures.
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&desc_inputs, &mut info) };
        // Where ours goes: for the title's ray queries (`VICTORY_RAYQUERY`),
        // a place of its own kept for that title structure, its view in a
        // kept slot; else the result ring.
        let dest = if victory_shader::trace::on() {
            let Some(at) = kept.place(base, title, info.ResultDataMaxSizeInBytes) else { continue };
            at
        } else {
            let Some(at) = rings.results.take(info.ResultDataMaxSizeInBytes) else { continue };
            rings.results.gpu + at
        };
        let Some(scratch_at) = rings.scratch.take(info.ScratchDataSizeInBytes) else { continue };
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: dest,
            Inputs: desc_inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: rings.scratch.gpu + scratch_at,
        };
        // SAFETY: an open list; our buffers.
        unsafe { commands.BuildRaytracingAccelerationStructure(&desc, None) };
        TOP[8].fetch_add(1, Relaxed);
        built.push((title, dest));
    }
    barrier(commands, None);
    barrier(commands, Some((&rings.instances.buffer, NPSR, UAV)));
    built
}

pub fn batched(list: *const crate::object::Object, descs: *const u8, count: u32) {
    if !on() || descs.is_null() {
        return;
    }
    let Some(api) = nvapi() else { return };
    let began = std::time::Instant::now();
    crate::external::record(list, |rec| {
        let Ok(commands) = rec.commands().cast::<ID3D12GraphicsCommandList4>() else { return };
        let Some(base) = crate::external::host_device() else { return };
        let Ok(device) = base.cast::<ID3D12Device5>() else { return };
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = guard.get_or_insert_with(State::new);
        if state.rings.is_none() {
            state.rings = Rings::new(&base);
        }
        let Some(rings) = state.rings.as_mut() else { return };
        let mut inst: Vec<InstantiateArgs> = Vec::new();
        // Each cluster's triangles and vertices, as `inst`.
        let mut tv: Vec<(u32, u32)> = Vec::new();
        let mut blas: Vec<(u32, u32)> = Vec::new();
        let (mut tris, mut verts) = (0u32, 0u32);
        let (mut most_t, mut most_v) = (1u32, 1u32);
        let mut gathering = false;
        let mut tops: Vec<(u64, Inputs)> = Vec::new();
        let mut dests: Vec<u64> = Vec::new();
        for k in 0..count as usize {
            // SAFETY: the title's `count` descriptions of 80 bytes; the
            // inputs at +8.
            let inputs = unsafe { *(descs.add(k * BATCHED + 8) as *const Inputs) };
            if inputs.kind == 0 {
                note_top(&state.built, &state.rehydrated, &inputs);
                // SAFETY: the destination, first in the description.
                tops.push((unsafe { *(descs.add(k * BATCHED) as *const u64) }, inputs));
                continue;
            }
            if inputs.kind != 1 {
                continue;
            }
            // SAFETY: the destination, first in the description.
            let dest = unsafe { *(descs.add(k * BATCHED) as *const u64) };
            state.built.insert(dest);
            let first = inst.len() as u32;
            let mut whole = true;
            for g in 0..inputs.count.min(4096) as usize {
                let at = if inputs.layout == 0 {
                    inputs.descs as usize + g * size_of::<Geometry>()
                } else {
                    // SAFETY: an array of pointers.
                    unsafe { *((inputs.descs as usize + g * 8) as *const usize) }
                };
                if at == 0 {
                    whole = false;
                    continue;
                }
                // SAFETY: the title's geometry description.
                let geo = unsafe { *(at as *const Geometry) };
                STATS[0].fetch_add(1, Relaxed);
                if geo.transform != 0 {
                    TRANSFORMED.fetch_add(1, Relaxed);
                }
                if geo.kind != 0 || !(geo.vertex_format == FLOAT3 || geo.vertex_format == 16 && geo.vertex_stride >= 8) {
                    STATS[4].fetch_add(1, Relaxed);
                    whole = false;
                    continue;
                }
                let key = (geo.index_buffer, geo.index_count, geo.index_format, geo.vertex_count);
                if !state.topologies.contains_key(&key) {
                    let t = make_topology(&geo, api, &device, &base, &commands, rec, rings);
                    state.topologies.insert(key, t);
                }
                let Some(topology) = state.topologies.get_mut(&key) else { continue };
                if topology.refused {
                    STATS[1].fetch_add(1, Relaxed);
                    whole = false;
                    continue;
                }
                if topology.templates.is_none()
                    && let Some((_, at)) = topology.readback
                {
                    let n = topology.clusters.len();
                    // SAFETY: a mapped readback of `n` addresses.
                    let got: Vec<u64> = (0..n).map(|i| unsafe { at.add(i).read_volatile() }).collect();
                    if got.iter().all(|&a| a != 0) {
                        topology.templates = Some(got);
                    }
                }
                let Some(templates) = topology.templates.clone() else {
                    STATS[2].fetch_add(1, Relaxed);
                    whole = false;
                    continue;
                };
                let bytes = u64::from(topology.used) * geo.vertex_stride;
                let Some(vertices) = rec.title_buffer(geo.vertex_buffer, bytes) else {
                    STATS[3].fetch_add(1, Relaxed);
                    whole = false;
                    continue;
                };
                if stages() < 2 {
                    continue;
                }
                // Gather the positions into cluster order.
                let Some(out_at) = rings.gathered.take(u64::from(topology.gathered) * 12) else {
                    whole = false;
                    continue;
                };
                if !gathering {
                    // SAFETY: an open list; our root signature and pipeline,
                    // replaced before the title's next dispatch.
                    unsafe {
                        commands.SetComputeRootSignature(&rings.root);
                        commands.SetPipelineState(&rings.gather);
                    }
                    gathering = true;
                }
                let out = rings.gathered.gpu + out_at;
                // SAFETY: an open list; live buffers.
                unsafe {
                    let remap = topology.remap.as_ref().map_or(0, |r| r.GetGPUVirtualAddress());
                    commands.SetComputeRoot32BitConstants(0, 2, [topology.gathered, geo.vertex_stride as u32 | if geo.vertex_format == 16 { 0x8000_0000 } else { 0 }].as_ptr().cast(), 0);
                    commands.SetComputeRootShaderResourceView(1, vertices);
                    commands.SetComputeRootShaderResourceView(2, remap);
                    commands.SetComputeRootUnorderedAccessView(3, out);
                    commands.Dispatch(topology.gathered.div_ceil(64), 1, 1);
                }
                for (&(t, v, off), &tmpl) in topology.clusters.iter().zip(&templates) {
                    inst.push(InstantiateArgs {
                        template: tmpl,
                        vertex_buffer: AddressAndStride { address: out + u64::from(off) * 12, stride: 12 },
                        geometry_index_offset: g as u32,
                        ..Default::default()
                    });
                    tv.push((t, v));
                    tris += t;
                    verts += v;
                    most_t = most_t.max(t);
                    most_v = most_v.max(v);
                }
                STATS[5].fetch_add(1, Relaxed);
                STATS[6].fetch_add(topology.clusters.iter().map(|c| u64::from(c.0)).sum::<u64>(), Relaxed);
            }
            let made = inst.len() as u32 - first;
            if whole && made > 0 {
                blas.push((first, made));
                dests.push(dest);
            } else {
                inst.truncate(first as usize);
                tv.truncate(first as usize);
            }
        }
        'bottom: {
        if inst.is_empty() || stages() < 3 {
            break 'bottom;
        }
        // The gathered positions, readable; all the call's clusters in one
        // operation, then its bottom levels.
        barrier(&commands, None);
        barrier(&commands, Some((&rings.gathered.buffer, UAV, NPSR)));
        let n = inst.len() as u32;
        // Lasting: each of the title's bottom levels gets room of its own for
        // its clusters and itself, kept and built over in place when the
        // title builds it again (a bottom level reads its clusters where
        // they are: they must last as long).
        let lasting: Option<(Vec<u64>, Vec<u64>)> = lasting_on().then(|| {
            let mut clas_at = Vec::with_capacity(inst.len());
            let mut blas_at = Vec::with_capacity(blas.len());
            for (&(first, count), d) in blas.iter().zip(&dests) {
                let mut sizes = Vec::with_capacity(count as usize);
                for &(t, v) in &tv[first as usize..(first + count) as usize] {
                    let b = match state.clas_bounds.get(&(t, v)) {
                        Some(&b) => b,
                        None => {
                            let one = ClusterInputs { max_arg_count: 1, flags: build_flags(), kind: OP_INSTANTIATE_TEMPLATES, mode: MODE_EXPLICIT, desc: [FLOAT3, 4096, 1, t, v, t, v, 0], ..Default::default() };
                            let b = api.requirements(&device, &one).map_or(0, |r| r.result_max_bytes);
                            state.clas_bounds.insert((t, v), b);
                            b
                        }
                    };
                    if b == 0 {
                        return None;
                    }
                    sizes.push(b.next_multiple_of(CLAS_ALIGNMENT));
                }
                let own = match state.bounds.get(&count) {
                    Some(&b) => b,
                    None => {
                        let mut one = ClusterInputs { max_arg_count: 1, flags: build_flags(), kind: OP_BUILD_BLAS_FROM_CLAS, mode: MODE_EXPLICIT, ..Default::default() };
                        one.desc[0] = count;
                        one.desc[1] = count;
                        let b = api.requirements(&device, &one).map_or(0, |r| r.result_max_bytes);
                        state.bounds.insert(count, b);
                        b
                    }
                };
                if own == 0 {
                    return None;
                }
                let clusters: u64 = sizes.iter().sum::<u64>().next_multiple_of(256);
                let bytes = clusters + own;
                let at = match state.lasting.get(d) {
                    Some(&(at, room)) if room >= bytes => at,
                    old => {
                        if let Some(&(_, room)) = old {
                            LASTING[1].fetch_add(room, Relaxed);
                        }
                        let at = state.store.take(&base, bytes)?;
                        LASTING[0].fetch_add(bytes.next_multiple_of(256), Relaxed);
                        state.lasting.insert(*d, (at, bytes));
                        at
                    }
                };
                let mut next = at;
                for size in sizes {
                    clas_at.push(next);
                    next += size;
                }
                blas_at.push(at + clusters);
            }
            Some((clas_at, blas_at))
        }).flatten();
        let clas = rings.upload.put(as_bytes(&inst)).and_then(|args| {
            if let Some((clas_at, _)) = &lasting {
                let inputs = ClusterInputs { max_arg_count: n, flags: build_flags(), kind: OP_INSTANTIATE_TEMPLATES, mode: MODE_EXPLICIT, desc: [FLOAT3, 4096, 1, most_t.min(tris), most_v.min(verts), tris, verts, 0], ..Default::default() };
                let req = api.requirements(&device, &inputs)?;
                let scratch = rings.scratch.gpu + rings.scratch.take(req.scratch_bytes)?;
                // The clusters' addresses, ours, into the address ring
                // (writable here; the bottom levels read them from it).
                let words = rings.upload.put(as_bytes(clas_at))?;
                let dest = rings.addresses.gpu + rings.addresses.take(8 * u64::from(n))?;
                let identity: Vec<u32> = (0..n).collect();
                copy_words(&commands, rings, words, &identity, dest);
                let op = ClusterOperation {
                    inputs,
                    batch_scratch: scratch,
                    destinations: AddressAndStride { address: dest, stride: 8 },
                    arguments: AddressAndStride { address: args, stride: size_of::<InstantiateArgs>() as u64 },
                    ..Default::default()
                };
                api.execute(&commands, &op).ok()?;
                barrier(&commands, None);
                return Some(dest);
            }
            let inputs = ClusterInputs { max_arg_count: n, flags: build_flags(), kind: OP_INSTANTIATE_TEMPLATES, mode: MODE_IMPLICIT, desc: [FLOAT3, 4096, 1, most_t.min(tris), most_v.min(verts), tris, verts, 0], ..Default::default() };
            rings.operate(api, &device, &commands, inputs, args, size_of::<InstantiateArgs>() as u64)
        });
        barrier(&commands, Some((&rings.gathered.buffer, NPSR, UAV)));
        let Some(clas) = clas else { break 'bottom };
        let clas_place = rings.last_result;
        if stages() < 4 {
            break 'bottom;
        }
        let most = blas.iter().map(|b| b.1).max().unwrap_or(1);
        let blas_args: Vec<ClusterBlasArgs> = blas.iter().map(|&(first, count)| ClusterBlasArgs { cluster_count: count, reserved: 0, cluster_addresses: clas + 8 * u64::from(first) }).collect();
        // The CLAS addresses are read by the build: the address ring
        // readable for it, then writable again.
        barrier(&commands, Some((&rings.addresses.buffer, UAV, NPSR)));
        let built = rings.upload.put(as_bytes(&blas_args)).and_then(|args| {
            if let Some((_, places)) = &lasting {
                let mut inputs = ClusterInputs { max_arg_count: blas_args.len() as u32, flags: build_flags(), kind: OP_BUILD_BLAS_FROM_CLAS, mode: MODE_EXPLICIT, ..Default::default() };
                inputs.desc[0] = n;
                inputs.desc[1] = most;
                let req = api.requirements(&device, &inputs)?;
                let scratch = rings.scratch.gpu + rings.scratch.take(req.scratch_bytes)?;
                // The destinations, written into the gathered ring (it must
                // be writable for the operation).
                let addresses = rings.upload.put(as_bytes(places))?;
                let dest = rings.gathered.gpu + rings.gathered.take(8 * places.len() as u64)?;
                let identity: Vec<u32> = (0..places.len() as u32).collect();
                copy_words(&commands, rings, addresses, &identity, dest);
                let op = ClusterOperation {
                    inputs,
                    batch_scratch: scratch,
                    destinations: AddressAndStride { address: dest, stride: 8 },
                    arguments: AddressAndStride { address: args, stride: size_of::<ClusterBlasArgs>() as u64 },
                    ..Default::default()
                };
                api.execute(&commands, &op).ok()?;
                barrier(&commands, None);
                for d in &dests {
                    state.alive.remove(d);
                }
                return Some((addresses, false));
            }
            let mut inputs = ClusterInputs { max_arg_count: blas_args.len() as u32, flags: build_flags(), kind: OP_BUILD_BLAS_FROM_CLAS, mode: MODE_IMPLICIT, ..Default::default() };
            inputs.desc[0] = n;
            inputs.desc[1] = most;
            let req = api.requirements(&device, &inputs)?;
            let result_at = rings.results.take(req.result_max_bytes)?;
            let lap = rings.results.laps;
            let result = rings.results.gpu + result_at;
            let scratch = rings.scratch.gpu + rings.scratch.take(req.scratch_bytes)?;
            // Ours reads its clusters where they are: it is gone when they
            // are or it is (it may lie past a wrap of the ring, before them).
            for d in &dests {
                state.alive.insert(*d, [clas_place, (lap, result_at)]);
            }
            // Where the bottom levels' addresses go: the gathered ring is
            // writable here (the address ring is being read).
            let dest = rings.gathered.gpu + rings.gathered.take(8 * blas_args.len() as u64)?;
            let op = ClusterOperation {
                inputs,
                batch_result: result,
                batch_scratch: scratch,
                destinations: AddressAndStride { address: dest, stride: 8 },
                arguments: AddressAndStride { address: args, stride: size_of::<ClusterBlasArgs>() as u64 },
                ..Default::default()
            };
            api.execute(&commands, &op).ok()?;
            barrier(&commands, None);
            Some((dest, true))
        });
        barrier(&commands, Some((&rings.addresses.buffer, NPSR, UAV)));
        if let Some((dest, in_gathered)) = built {
            STATS[8].fetch_add(blas_args.len() as u64, Relaxed);
            let next_id = &mut state.next_id;
            let ids: Vec<u32> = dests
                .iter()
                .map(|d| {
                    *state.ids.entry(*d).or_insert_with(|| {
                        let n = *next_id % MAP_ENTRIES;
                        *next_id += 1;
                        n
                    })
                })
                .collect();
            scatter(&commands, rings, dest, &ids, in_gathered);
        }
        }
        if top_on() && !tops.is_empty() {
            build_statics(&device, &base, &commands, rec, rings, &state.static_descs, &mut state.static_built, &mut state.rooms, &mut state.ids, &mut state.next_id, &mut state.tick, &tops);
            for (title, ours) in top_levels(&device, &base, &commands, rec, rings, &state.ids, &state.alive, &mut state.kept, &tops) {
                state.tops.insert(title, ours);
            }
        }
    });
    STATS[9].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// A line of the counts (every few seconds).
pub fn status() {
    if !on() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|a| a.load(Relaxed)).collect();
    tracing::info!(
        "RTX clusters so far: {} geometries seen; {} topologies made; {} in topologies refused, {} waiting for their templates, {} without their vertices in one title buffer, {} not float3 positions; {} instantiated ({} triangles); {} cluster bottom levels built; {:.1} s of our CPU",
        s[0], s[7], s[1], s[2], s[3], s[4], s[5], s[6], s[8], s[9] as f64 / 1e6
    );
    let t: Vec<u64> = TOP.iter().map(|a| a.load(Relaxed)).collect();
    tracing::info!("RTX top levels: {} built by the title; their instances {} read from the CPU ({} unreadable): {} point at bottom levels it built, {} at ones it rehydrated, {} at neither; ours: {} built ({} instances with our bottom levels), {} refused, {} not in one title buffer", t[0], t[1], t[2], t[3], t[4], t[5], t[8], t[9], t[6], t[7]);
    tracing::info!("RTX top levels: {} instances left out, their bottom levels passed over by the result ring ({} laps of it)", STALE.load(Relaxed), STATE.lock().ok().and_then(|g| g.as_ref().and_then(|s| s.rings.as_ref().map(|r| r.results.laps))).unwrap_or(0));
    tracing::info!("RTX clusters: {} geometries with a transform of their own", TRANSFORMED.load(Relaxed));
    tracing::info!("RTX lasting bottom levels: {} of the title's, {} MB taken, {} MB left behind", STATE.lock().ok().and_then(|g| g.as_ref().map(|s| s.lasting.len())).unwrap_or(0), LASTING[0].load(Relaxed) >> 20, LASTING[1].load(Relaxed) >> 20);
    tracing::info!("RTX ray queries: {} title structures with a kept one of ours, {} refused for want of slots, {} for a full table; traversal loops translated as ray queries {} ({} with the table)", KEPT[0].load(Relaxed), KEPT[1].load(Relaxed), KEPT[2].load(Relaxed), victory_shader::emit::TRACES[0].load(Relaxed), victory_shader::emit::TRACES[1].load(Relaxed));
    let view = STATS_VIEW.load(Relaxed);
    if view != 0 {
        // SAFETY: the counters' mapping, three dwords.
        let c: Vec<u32> = (0..3).map(|i| unsafe { std::ptr::read_volatile((view as *const u32).add(i)) }).collect();
        tracing::info!(rays = c[0], found = c[1], hits = c[2], "RTX ray queries on the card so far (lanes): rays, of them with their structure in the table, hits");
    }
    let st: Vec<u64> = STATIC.iter().map(|a| a.load(Relaxed)).collect();
    let (noted, held, used) = STATE.lock().ok().and_then(|g| g.as_ref().map(|s| (s.static_descs.len(), s.static_built.len(), s.rooms.used))).unwrap_or((0, 0, 0));
    tracing::info!("RTX static bottom levels: {} noted, {} held in {} MB of rooms; built {} ({} MB as asked), let go {}; refused: {} of a kind or format, {} unreadable, {} without room; {} geometries whose indices reach past their vertex count", noted, held, used >> 20, st[0], st[5] >> 20, st[6], st[2], st[3], st[4], st[7]);
    let w: Vec<u64> = WHY.iter().map(|a| a.load(Relaxed)).collect();
    tracing::info!("RTX clusters, topologies refused: {} indices not readable, {} an index past the vertex count, {} upload failed, {} requirements refused, {} a buffer refused, {} template build refused, {} readback refused", w[0], w[1], w[2], w[3], w[4], w[5], w[6]);
}
