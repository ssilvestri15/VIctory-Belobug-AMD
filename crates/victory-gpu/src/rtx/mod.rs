//! The host's own ray tracing, for the title's structures: NVIDIA's cluster
//! acceleration structures ("RTX Mega Geometry", NVAPI) to build the many
//! small bottom-level structures the title asks its builder for each frame
//! (`victory-hle` `bvh_spy`: about 100,000 in four minutes, a few to a few
//! thousand triangles each), and ordinary DXR for the top level.
//!
//! This first part is the NVAPI binding and a test on the card that builds a
//! cluster (CLAS) from triangles, a bottom level from the cluster, a top level
//! over it, and traces rays at it with `RayQuery` from a compute shader.
//!
//! The NVAPI structures are those of NVIDIA's `nvapi.h` (MIT), laid out
//! field for field; the functions are found by id through
//! `nvapi_QueryInterface` in the driver's `nvapi64.dll`.

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// NVAPI's function ids (`nvapi_interface.h`).
mod id {
    pub const INITIALIZE: u32 = 0x0150_e828;
    pub const GET_RAYTRACING_CAPS: u32 = 0x85a6_c2a0;
    pub const CLUSTER_REQUIREMENTS: u32 = 0x5c91_63f4;
    pub const CLUSTER_EXECUTE: u32 = 0x67c7_98af;
}

/// `NVAPI_D3D12_RAYTRACING_CAPS_TYPE_CLUSTER_OPERATIONS`.
const CAPS_CLUSTER_OPERATIONS: i32 = 3;

/// `NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_TYPE`.
pub const OP_BUILD_BLAS_FROM_CLAS: u32 = 1;
pub const OP_BUILD_CLAS_FROM_TRIANGLES: u32 = 2;
/// `..._MODE_IMPLICIT_DESTINATIONS`: the driver places the results in one
/// buffer and writes their addresses.
pub const MODE_IMPLICIT: u32 = 0;
/// `..._MODE_EXPLICIT_DESTINATIONS`: each result where its address says.
pub const MODE_EXPLICIT: u32 = 1;
/// `..._INDEX_FORMAT_16BIT` (of the cluster argument's 4-bit field).
pub const INDEX_16: u32 = 2;

/// `NVAPI_D3D12_RAYTRACING_CLAS_BYTE_ALIGNMENT`.
pub const CLAS_ALIGNMENT: u64 = 128;

/// `NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_INPUTS`: the
/// union is the triangles' description (eight words), the largest of three.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ClusterInputs {
    pub max_arg_count: u32,
    pub flags: u32,
    pub kind: u32,
    pub mode: u32,
    /// `trianglesDesc` (vertex format, max geometry index, max unique
    /// geometries per argument, max triangles per argument, max vertices per
    /// argument, max total triangles, max total vertices, min truncated
    /// position bits) or `clasDesc` (max total CLAS, max CLAS per argument).
    pub desc: [u32; 8],
}

/// `NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_REQUIREMENTS_INFO`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ClusterRequirements {
    pub result_max_bytes: u64,
    pub scratch_bytes: u64,
}

#[repr(C)]
struct RequirementsParams {
    version: u32,
    input: *const ClusterInputs,
    info: *mut ClusterRequirements,
}

/// `D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct AddressAndStride {
    pub address: u64,
    pub stride: u64,
}

/// `NVAPI_D3D12_RAYTRACING_MULTI_INDIRECT_CLUSTER_OPERATION_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ClusterOperation {
    pub inputs: ClusterInputs,
    pub address_resolution_flags: u32,
    pub batch_result: u64,
    pub batch_scratch: u64,
    pub destinations: AddressAndStride,
    pub result_sizes: AddressAndStride,
    pub arguments: AddressAndStride,
    pub argument_count: u64,
}

#[repr(C)]
struct ExecuteParams {
    version: u32,
    desc: *const ClusterOperation,
}

/// `NVAPI_D3D12_RAYTRACING_ACCELERATION_STRUCTURE_MULTI_INDIRECT_TRIANGLE_CLUSTER_ARGS`
/// (64 bytes): the third word holds triangle count (9 bits), vertex count
/// (9), truncated position bits (6), index format (4), micromap index
/// format (4).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct TriangleClusterArgs {
    pub cluster_id: u32,
    pub cluster_flags: u32,
    pub counts_and_formats: u32,
    pub base_geometry_index_and_flags: u32,
    pub index_stride: u16,
    pub vertex_stride: u16,
    pub geometry_index_stride: u16,
    pub micromap_index_stride: u16,
    pub index_buffer: u64,
    pub vertex_buffer: u64,
    pub geometry_index_buffer: u64,
    pub micromap_array: u64,
    pub micromap_index_buffer: u64,
}

impl TriangleClusterArgs {
    pub fn counts(triangles: u32, vertices: u32, index_format: u32) -> u32 {
        (triangles & 0x1ff) | (vertices & 0x1ff) << 9 | (index_format & 0xf) << 24
    }
}

/// `NVAPI_D3D12_RAYTRACING_ACCELERATION_STRUCTURE_MULTI_INDIRECT_CLUSTER_ARGS`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ClusterBlasArgs {
    pub cluster_count: u32,
    pub reserved: u32,
    pub cluster_addresses: u64,
}

/// `..._TYPE_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES` and
/// `..._TYPE_INSTANTIATE_CLUSTER_TEMPLATES`.
pub const OP_BUILD_TEMPLATES: u32 = 3;
pub const OP_INSTANTIATE_TEMPLATES: u32 = 4;
/// `..._INDEX_FORMAT_8BIT`.
pub const INDEX_8: u32 = 1;

/// `NVAPI_D3D12_RAYTRACING_ACCELERATION_STRUCTURE_MULTI_INDIRECT_TRIANGLE_TEMPLATE_ARGS`
/// (72 bytes): the cluster arguments and the instantiation bounds.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct TemplateArgs {
    pub cluster: TriangleClusterArgs,
    pub instantiation_bounds: u64,
}

/// `NVAPI_D3D12_RAYTRACING_ACCELERATION_STRUCTURE_MULTI_INDIRECT_INSTANTIATE_TEMPLATE_ARGS`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct InstantiateArgs {
    pub cluster_id_offset: u32,
    pub geometry_index_offset: u32,
    pub template: u64,
    pub vertex_buffer: AddressAndStride,
}

/// `MAKE_NVAPI_VERSION`: the structure's size and the version above it.
const fn version<T>(v: u32) -> u32 {
    size_of::<T>() as u32 | v << 16
}

type QueryInterface = unsafe extern "C" fn(u32) -> *const c_void;
type Initialize = unsafe extern "C" fn() -> i32;
type GetCaps = unsafe extern "C" fn(*mut c_void, i32, *mut c_void, usize) -> i32;
type Requirements = unsafe extern "C" fn(*mut c_void, *const RequirementsParams) -> i32;
type Execute = unsafe extern "C" fn(*mut c_void, *const ExecuteParams) -> i32;

/// The NVAPI functions used here.
pub struct Nvapi {
    caps: GetCaps,
    requirements: Requirements,
    execute: Execute,
}

/// NVAPI, initialized, or `None` without an NVIDIA driver that has the
/// cluster functions.
pub fn nvapi() -> Option<&'static Nvapi> {
    static API: OnceLock<Option<Nvapi>> = OnceLock::new();
    API.get_or_init(|| {
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        // SAFETY: the driver's DLL and its one documented export; the
        // functions it hands out have the signatures of `nvapi.h`.
        unsafe {
            let dll = LoadLibraryW(windows::core::w!("nvapi64.dll")).ok()?;
            let query: QueryInterface = std::mem::transmute(GetProcAddress(dll, windows::core::s!("nvapi_QueryInterface"))?);
            let get = |id: u32| {
                let f = query(id);
                (!f.is_null()).then_some(f)
            };
            let init: Initialize = std::mem::transmute(get(id::INITIALIZE)?);
            if init() != 0 {
                return None;
            }
            Some(Nvapi {
                caps: std::mem::transmute(get(id::GET_RAYTRACING_CAPS)?),
                requirements: std::mem::transmute(get(id::CLUSTER_REQUIREMENTS)?),
                execute: std::mem::transmute(get(id::CLUSTER_EXECUTE)?),
            })
        }
    })
    .as_ref()
}

impl Nvapi {
    /// Whether `device` builds cluster acceleration structures.
    pub fn clusters(&self, device: &ID3D12Device) -> bool {
        let mut caps = 0u32;
        // SAFETY: a live device and a word to write the caps into.
        let status = unsafe { (self.caps)(device.as_raw(), CAPS_CLUSTER_OPERATIONS, (&raw mut caps).cast(), 4) };
        status == 0 && caps & 1 != 0
    }

    /// The memory a cluster operation of `inputs` needs.
    pub fn requirements(&self, device: &ID3D12Device5, inputs: &ClusterInputs) -> Option<ClusterRequirements> {
        let mut info = ClusterRequirements::default();
        let params = RequirementsParams { version: version::<RequirementsParams>(1), input: inputs, info: &mut info };
        // SAFETY: a live device; the parameters live through the call.
        let status = unsafe { (self.requirements)(device.as_raw(), &params) };
        (status == 0).then_some(info)
    }

    /// Records the cluster operation `op` into `list`.
    pub fn execute(&self, list: &ID3D12GraphicsCommandList4, op: &ClusterOperation) -> Result<(), i32> {
        let params = ExecuteParams { version: version::<ExecuteParams>(1), desc: op };
        // SAFETY: an open list; the description lives through the call
        // (NVAPI reads it at once).
        let status = unsafe { (self.execute)(list.as_raw(), &params) };
        if status == 0 { Ok(()) } else { Err(status) }
    }
}

pub mod cluster;
pub mod game;

/// Whether `[address, address + len)` of title memory lies in one title
/// buffer, whose host copy holds it contiguous (what a cluster or DXR build
/// reads its vertices and indices from); else it is pages apart.
pub fn in_title_buffer(address: u64, len: u64) -> bool {
    crate::shadow::in_buffer(address, len).is_some()
}

#[cfg(test)]
mod tests;
