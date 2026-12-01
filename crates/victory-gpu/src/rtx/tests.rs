//! On the card: a cluster from two triangles, a bottom level from it, a top
//! level over that, and four rays from a compute shader with `RayQuery`.
//! `cargo test -p victory-gpu --lib rtx -- --ignored --nocapture`

use super::*;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_1;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

#[test]
fn layouts_are_nvapis() {
    assert_eq!(size_of::<ClusterInputs>(), 48);
    assert_eq!(size_of::<ClusterOperation>(), 128);
    assert_eq!(std::mem::offset_of!(ClusterOperation, batch_result), 56);
    assert_eq!(size_of::<TriangleClusterArgs>(), 64);
    assert_eq!(size_of::<ClusterBlasArgs>(), 16);
    assert_eq!(size_of::<RequirementsParams>(), 24);
    assert_eq!(size_of::<ExecuteParams>(), 16);
}

struct Card {
    device: ID3D12Device5,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList4,
}

/// The NVIDIA adapter's device, or `None`.
fn card() -> Option<Card> {
    // SAFETY: plain object creation.
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory1().ok()?;
        let mut picked = None;
        for i in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(i) else { break };
            let desc = adapter.GetDesc1().ok()?;
            if desc.VendorId == 0x10de {
                picked = Some(adapter);
                break;
            }
        }
        let adapter = picked?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_1, &mut device).ok()?;
        let device: ID3D12Device5 = device?.cast().ok()?;
        let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).ok()?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
        let list: ID3D12GraphicsCommandList4 = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
        Some(Card { device, queue, allocator, list })
    }
}

impl Card {
    fn buffer(&self, heap: D3D12_HEAP_TYPE, bytes: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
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
        unsafe {
            self.device
                .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
                .expect("a buffer");
        }
        made.expect("a buffer")
    }

    /// An upload buffer holding `bytes`.
    fn upload(&self, bytes: &[u8]) -> ID3D12Resource {
        let b = self.buffer(D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, false, D3D12_RESOURCE_STATE_GENERIC_READ);
        // SAFETY: a mapped upload buffer of at least that size.
        unsafe {
            let mut at = std::ptr::null_mut();
            b.Map(0, None, Some(&mut at)).expect("mapped");
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast::<u8>(), bytes.len());
            b.Unmap(0, None);
        }
        b
    }

    fn run(&self) {
        // SAFETY: a closed list on its own queue, waited for.
        unsafe {
            self.list.Close().expect("the list closes");
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            self.queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);
            if let Err(e) = self.device.GetDeviceRemovedReason() {
                panic!("device removed: {e}");
            }
        }
    }
}

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    // SAFETY: plain old data.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), size_of_val(v)) }.to_vec()
}

fn barrier_uav(list: &ID3D12GraphicsCommandList4) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
        ..Default::default()
    };
    // SAFETY: an open list.
    unsafe { list.ResourceBarrier(&[b]) };
}

fn transition(list: &ID3D12GraphicsCommandList4, r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
    let b = D3D12_RESOURCE_BARRIER {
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
    };
    // SAFETY: an open list.
    unsafe { list.ResourceBarrier(&[b]) };
}

#[test]
#[ignore = "needs an NVIDIA card with cluster operations"]
fn a_cluster_bottom_level_is_hit_by_ray_queries_on_the_card() {
    let Some(card) = card() else {
        eprintln!("no NVIDIA adapter; skipped");
        return;
    };
    let api = nvapi().expect("NVAPI with the cluster functions");
    assert!(api.clusters(&card.device.cast().unwrap()), "the driver has no cluster operations");
    let va = |r: &ID3D12Resource| unsafe { r.GetGPUVirtualAddress() };
    let rtas = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    // A quad of two triangles at z = 1.
    let vertices: [f32; 12] = [-0.5, -0.5, 1.0, 0.5, -0.5, 1.0, 0.5, 0.5, 1.0, -0.5, 0.5, 1.0];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let vb = card.upload(&bytes(&vertices));
    let ib = card.upload(&bytes(&indices));

    // 1. The cluster (CLAS) from the triangles.
    let mut clas_inputs = ClusterInputs { max_arg_count: 1, kind: OP_BUILD_CLAS_FROM_TRIANGLES, mode: MODE_IMPLICIT, ..Default::default() };
    clas_inputs.desc = [DXGI_FORMAT_R32G32B32_FLOAT.0 as u32, 0, 1, 2, 4, 2, 4, 0];
    let clas_req = api.requirements(&card.device, &clas_inputs).expect("CLAS requirements");
    eprintln!("CLAS: {clas_req:?}");
    let clas_args = TriangleClusterArgs {
        counts_and_formats: TriangleClusterArgs::counts(2, 4, INDEX_16),
        index_stride: 2,
        vertex_stride: 12,
        index_buffer: va(&ib),
        vertex_buffer: va(&vb),
        ..Default::default()
    };
    let clas_args_buf = card.upload(&bytes(&[clas_args]));
    let clas_buf = card.buffer(D3D12_HEAP_TYPE_DEFAULT, clas_req.result_max_bytes, true, rtas);
    let clas_scratch = card.buffer(D3D12_HEAP_TYPE_DEFAULT, clas_req.scratch_bytes, true, uav);
    let clas_dest = card.buffer(D3D12_HEAP_TYPE_DEFAULT, 8, true, uav);
    let op = ClusterOperation {
        inputs: clas_inputs,
        batch_result: va(&clas_buf),
        batch_scratch: va(&clas_scratch),
        destinations: AddressAndStride { address: va(&clas_dest), stride: 8 },
        arguments: AddressAndStride { address: va(&clas_args_buf), stride: size_of::<TriangleClusterArgs>() as u64 },
        ..Default::default()
    };
    api.execute(&card.list, &op).expect("the CLAS build records");
    barrier_uav(&card.list);
    transition(&card.list, &clas_dest, uav, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // 2. The bottom level from the cluster.
    let mut blas_inputs = ClusterInputs { max_arg_count: 1, kind: OP_BUILD_BLAS_FROM_CLAS, mode: MODE_IMPLICIT, ..Default::default() };
    blas_inputs.desc[0] = 1;
    blas_inputs.desc[1] = 1;
    let blas_req = api.requirements(&card.device, &blas_inputs).expect("BLAS requirements");
    eprintln!("cluster BLAS: {blas_req:?}");
    let blas_args_buf = card.upload(&bytes(&[ClusterBlasArgs { cluster_count: 1, reserved: 0, cluster_addresses: va(&clas_dest) }]));
    let blas_buf = card.buffer(D3D12_HEAP_TYPE_DEFAULT, blas_req.result_max_bytes, true, rtas);
    let blas_scratch = card.buffer(D3D12_HEAP_TYPE_DEFAULT, blas_req.scratch_bytes, true, uav);
    let blas_dest = card.buffer(D3D12_HEAP_TYPE_DEFAULT, 8, true, uav);
    let op = ClusterOperation {
        inputs: blas_inputs,
        batch_result: va(&blas_buf),
        batch_scratch: va(&blas_scratch),
        destinations: AddressAndStride { address: va(&blas_dest), stride: 8 },
        arguments: AddressAndStride { address: va(&blas_args_buf), stride: size_of::<ClusterBlasArgs>() as u64 },
        ..Default::default()
    };
    api.execute(&card.list, &op).expect("the BLAS build records");
    barrier_uav(&card.list);

    // 3. The top level: one instance, identity, whose bottom level's address
    // the BLAS build wrote into `blas_dest`.
    let mut instance = [0u8; 64];
    for (i, v) in [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().enumerate() {
        instance[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    instance[48..52].copy_from_slice(&(0xffu32 << 24).to_le_bytes());
    let staging = card.upload(&instance);
    let instances = card.buffer(D3D12_HEAP_TYPE_DEFAULT, 64, false, D3D12_RESOURCE_STATE_COPY_DEST);
    transition(&card.list, &blas_dest, uav, D3D12_RESOURCE_STATE_COPY_SOURCE);
    // SAFETY: an open list over live buffers.
    unsafe {
        card.list.CopyBufferRegion(&instances, 0, &staging, 0, 64);
        card.list.CopyBufferRegion(&instances, 56, &blas_dest, 0, 8);
    }
    transition(&card.list, &instances, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    let top_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: va(&instances) },
    };
    let mut top_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain query.
    unsafe { card.device.GetRaytracingAccelerationStructurePrebuildInfo(&top_inputs, &mut top_info) };
    let tlas = card.buffer(D3D12_HEAP_TYPE_DEFAULT, top_info.ResultDataMaxSizeInBytes, true, rtas);
    let tlas_scratch = card.buffer(D3D12_HEAP_TYPE_DEFAULT, top_info.ScratchDataSizeInBytes, true, uav);
    let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: va(&tlas),
        Inputs: top_inputs,
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: va(&tlas_scratch),
    };
    // SAFETY: an open list; the buffers live until the list has run.
    unsafe { card.list.BuildRaytracingAccelerationStructure(&build, None) };
    barrier_uav(&card.list);

    // 4. The rays.
    let shader = include_bytes!("probe.cso");
    // SAFETY: plain creation from the compiled shader (its root signature
    // is in it).
    let (root, pipeline) = unsafe {
        let root: ID3D12RootSignature = card.device.CreateRootSignature(0, shader).expect("root signature");
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
            ..Default::default()
        };
        let pipeline: ID3D12PipelineState = card.device.CreateComputePipelineState(&desc).expect("pipeline");
        (root, pipeline)
    };
    let out = card.buffer(D3D12_HEAP_TYPE_DEFAULT, 32, true, uav);
    let readback = card.buffer(D3D12_HEAP_TYPE_READBACK, 32, false, D3D12_RESOURCE_STATE_COPY_DEST);
    // SAFETY: an open list.
    unsafe {
        card.list.SetComputeRootSignature(&root);
        card.list.SetPipelineState(&pipeline);
        card.list.SetComputeRootShaderResourceView(0, va(&tlas));
        card.list.SetComputeRootUnorderedAccessView(1, va(&out));
        card.list.Dispatch(1, 1, 1);
    }
    transition(&card.list, &out, uav, D3D12_RESOURCE_STATE_COPY_SOURCE);
    // SAFETY: an open list.
    unsafe { card.list.CopyBufferRegion(&readback, 0, &out, 0, 32) };
    card.run();
    let _keep = (&card.allocator, &vb, &ib, &clas_args_buf, &clas_buf, &clas_scratch, &blas_args_buf, &blas_buf, &blas_scratch, &staging, &tlas_scratch);

    let mut got = [0u32; 8];
    // SAFETY: a readback buffer of 32 bytes, the list done.
    unsafe {
        let mut at = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut at)).unwrap();
        std::ptr::copy_nonoverlapping(at.cast::<u32>(), got.as_mut_ptr(), 8);
        readback.Unmap(0, None);
    }
    let hits: Vec<(u32, f32)> = got.chunks(2).map(|c| (c[0], f32::from_bits(c[1]))).collect();
    eprintln!("rays: {hits:?}");
    assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), [0, 1, 1, 0], "which rays hit");
    for &(hit, t) in &hits {
        if hit == 1 {
            assert!((t - 2.0).abs() < 1e-4, "distance {t}");
        }
    }
}

impl Card {
    fn reset(&self) {
        // SAFETY: the list ran to the end (`run` waits).
        unsafe {
            self.allocator.Reset().unwrap();
            self.list.Reset(&self.allocator, None).unwrap();
        }
    }

    /// Records a cluster operation of `inputs` over the arguments in `args`
    /// (`stride` bytes each), with the driver placing the results: the
    /// result, scratch and address-array buffers.
    fn cluster_op(&self, api: &Nvapi, inputs: ClusterInputs, args: &ID3D12Resource, stride: u64) -> [ID3D12Resource; 3] {
        let req = api.requirements(&self.device, &inputs).expect("requirements");
        let rtas = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let result = self.buffer(D3D12_HEAP_TYPE_DEFAULT, req.result_max_bytes, true, rtas);
        let scratch = self.buffer(D3D12_HEAP_TYPE_DEFAULT, req.scratch_bytes, true, uav);
        let dest = self.buffer(D3D12_HEAP_TYPE_DEFAULT, 8 * u64::from(inputs.max_arg_count), true, uav);
        let va = |r: &ID3D12Resource| unsafe { r.GetGPUVirtualAddress() };
        let op = ClusterOperation {
            inputs,
            batch_result: va(&result),
            batch_scratch: va(&scratch),
            destinations: AddressAndStride { address: va(&dest), stride: 8 },
            arguments: AddressAndStride { address: va(args), stride },
            ..Default::default()
        };
        api.execute(&self.list, &op).expect("the cluster operation records");
        barrier_uav(&self.list);
        [result, scratch, dest]
    }

    /// From `clusters` CLAS whose addresses are in `clas_dest`: a cluster
    /// bottom level, a top level over it, the probe's four rays; their hits.
    fn trace_clusters(&self, api: &Nvapi, clas_dest: &ID3D12Resource, clusters: u32) -> Vec<(u32, f32)> {
        let va = |r: &ID3D12Resource| unsafe { r.GetGPUVirtualAddress() };
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        transition(&self.list, clas_dest, uav, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let mut blas_inputs = ClusterInputs { max_arg_count: 1, kind: OP_BUILD_BLAS_FROM_CLAS, mode: MODE_IMPLICIT, ..Default::default() };
        blas_inputs.desc[0] = clusters;
        blas_inputs.desc[1] = clusters;
        let args = self.upload(&bytes(&[ClusterBlasArgs { cluster_count: clusters, reserved: 0, cluster_addresses: va(clas_dest) }]));
        let blas = self.cluster_op(api, blas_inputs, &args, size_of::<ClusterBlasArgs>() as u64);
        let mut instance = [0u8; 64];
        for (i, v) in [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().enumerate() {
            instance[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        instance[48..52].copy_from_slice(&(0xffu32 << 24).to_le_bytes());
        let staging = self.upload(&instance);
        let instances = self.buffer(D3D12_HEAP_TYPE_DEFAULT, 64, false, D3D12_RESOURCE_STATE_COPY_DEST);
        transition(&self.list, &blas[2], uav, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: an open list over live buffers.
        unsafe {
            self.list.CopyBufferRegion(&instances, 0, &staging, 0, 64);
            self.list.CopyBufferRegion(&instances, 56, &blas[2], 0, 8);
        }
        transition(&self.list, &instances, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let top_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: va(&instances) },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: plain query.
        unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&top_inputs, &mut info) };
        let tlas = self.buffer(D3D12_HEAP_TYPE_DEFAULT, info.ResultDataMaxSizeInBytes, true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        let scratch = self.buffer(D3D12_HEAP_TYPE_DEFAULT, info.ScratchDataSizeInBytes, true, uav);
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: va(&tlas),
            Inputs: top_inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: va(&scratch),
        };
        // SAFETY: an open list.
        unsafe { self.list.BuildRaytracingAccelerationStructure(&build, None) };
        barrier_uav(&self.list);
        let shader = include_bytes!("probe.cso");
        // SAFETY: plain creation; an open list.
        let (readback, _keep) = unsafe {
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, shader).expect("root signature");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = self.device.CreateComputePipelineState(&desc).expect("pipeline");
            let out = self.buffer(D3D12_HEAP_TYPE_DEFAULT, 32, true, uav);
            let readback = self.buffer(D3D12_HEAP_TYPE_READBACK, 32, false, D3D12_RESOURCE_STATE_COPY_DEST);
            self.list.SetComputeRootSignature(&root);
            self.list.SetPipelineState(&pipeline);
            self.list.SetComputeRootShaderResourceView(0, va(&tlas));
            self.list.SetComputeRootUnorderedAccessView(1, va(&out));
            self.list.Dispatch(1, 1, 1);
            transition(&self.list, &out, uav, D3D12_RESOURCE_STATE_COPY_SOURCE);
            self.list.CopyBufferRegion(&readback, 0, &out, 0, 32);
            (readback, (root, pipeline, args, blas, staging, instances, tlas, scratch, out))
        };
        self.run();
        let mut got = [0u32; 8];
        // SAFETY: a readback buffer of 32 bytes, the list done.
        unsafe {
            let mut at = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut at)).unwrap();
            std::ptr::copy_nonoverlapping(at.cast::<u32>(), got.as_mut_ptr(), 8);
            readback.Unmap(0, None);
        }
        got.chunks(2).map(|c| (c[0], f32::from_bits(c[1]))).collect()
    }
}

/// A grid's vertices at depth `z`, (w + 1) by (h + 1), over [-0.5, 0.5].
fn grid_vertices(w: u32, h: u32, z: f32) -> Vec<f32> {
    let mut v = Vec::new();
    for y in 0..=h {
        for x in 0..=w {
            v.extend([-0.5 + x as f32 / w as f32, -0.5 + y as f32 / h as f32, z]);
        }
    }
    v
}

#[test]
#[ignore = "needs an NVIDIA card with cluster operations"]
fn templates_of_a_mesh_are_instantiated_from_its_own_vertex_buffer_and_moved() {
    let Some(card) = card() else {
        eprintln!("no NVIDIA adapter; skipped");
        return;
    };
    let api = nvapi().expect("NVAPI with the cluster functions");
    let va = |r: &ID3D12Resource| unsafe { r.GetGPUVirtualAddress() };
    let (w, h) = (40u32, 30u32);
    let mut indices = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let a = y * (w + 1) + x;
            indices.extend([a, a + 1, a + w + 2, a, a + w + 2, a + w + 1]);
        }
    }
    let (clusters, apart) = super::cluster::clusters(&indices);
    assert!(apart.is_empty());
    let n = clusters.len() as u32;
    let total_tris: u32 = clusters.iter().map(|c| c.triangles).sum();
    let total_verts: u32 = clusters.iter().map(|c| c.vertices).sum();
    eprintln!("{total_tris} triangles in {n} clusters");

    // The local indices of every cluster, one after the other.
    let mut local = Vec::new();
    let mut offsets = Vec::new();
    for c in &clusters {
        offsets.push(local.len() as u64);
        local.extend_from_slice(&c.local);
    }
    let local_buf = card.upload(&local);
    let desc = [DXGI_FORMAT_R32G32B32_FLOAT.0 as u32, 0, 1, 256, 256, total_tris, total_verts, 0];

    // 1. The templates, once.
    let template_args: Vec<TemplateArgs> = clusters
        .iter()
        .zip(&offsets)
        .enumerate()
        .map(|(i, (c, &off))| TemplateArgs {
            cluster: TriangleClusterArgs {
                cluster_id: i as u32,
                counts_and_formats: TriangleClusterArgs::counts(c.triangles, c.vertices, INDEX_8),
                index_stride: 1,
                vertex_stride: 12,
                index_buffer: va(&local_buf) + off,
                ..Default::default()
            },
            instantiation_bounds: 0,
        })
        .collect();
    let args = card.upload(&bytes(&template_args));
    let inputs = ClusterInputs { max_arg_count: n, kind: OP_BUILD_TEMPLATES, mode: MODE_IMPLICIT, desc, ..Default::default() };
    let templates = card.cluster_op(api, inputs, &args, size_of::<TemplateArgs>() as u64);
    let readback = card.buffer(D3D12_HEAP_TYPE_READBACK, 8 * u64::from(n), false, D3D12_RESOURCE_STATE_COPY_DEST);
    transition(&card.list, &templates[2], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    // SAFETY: an open list.
    unsafe { card.list.CopyBufferRegion(&readback, 0, &templates[2], 0, 8 * u64::from(n)) };
    card.run();
    let mut addresses = vec![0u64; n as usize];
    // SAFETY: the readback holds `n` addresses.
    unsafe {
        let mut at = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut at)).unwrap();
        std::ptr::copy_nonoverlapping(at.cast::<u64>(), addresses.as_mut_ptr(), n as usize);
        readback.Unmap(0, None);
    }
    assert!(addresses.iter().all(|&a| a != 0), "every template placed");

    // 2. Instantiated from a vertex buffer as the title's: every cluster
    // reads it from its base vertex on; then again after the mesh moved.
    for (z, expect) in [(1.0f32, 2.0f32), (2.0, 3.0)] {
        card.reset();
        let vb = card.upload(&bytes(&grid_vertices(w, h, z)));
        let inst: Vec<InstantiateArgs> = clusters
            .iter()
            .zip(&addresses)
            .map(|(c, &t)| InstantiateArgs {
                template: t,
                vertex_buffer: AddressAndStride { address: va(&vb) + u64::from(c.base_vertex) * 12, stride: 12 },
                ..Default::default()
            })
            .collect();
        let args = card.upload(&bytes(&inst));
        let inputs = ClusterInputs { max_arg_count: n, kind: OP_INSTANTIATE_TEMPLATES, mode: MODE_IMPLICIT, desc, ..Default::default() };
        let clas = card.cluster_op(api, inputs, &args, size_of::<InstantiateArgs>() as u64);
        let hits = card.trace_clusters(api, &clas[2], n);
        eprintln!("mesh at z = {z}: rays {hits:?}");
        let _keep = (&vb, &args, &clas, &templates, &local_buf);
        assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), [0, 1, 1, 0], "which rays hit at z = {z}");
        for &(hit, t) in &hits {
            if hit == 1 {
                assert!((t - expect).abs() < 1e-3, "distance {t} at z = {z}");
            }
        }
    }
}
