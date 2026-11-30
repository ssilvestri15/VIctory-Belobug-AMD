// The title's top-level instances (D3D12_RAYTRACING_INSTANCE_DESC, 64 bytes)
// with their bottom levels ours: the address from the map at ids[i], or none
// (the instance left out) where ids[i] is ~0.
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0)"
struct Params { uint count; uint unused; };
ConstantBuffer<Params> p : register(b0);
ByteAddressBuffer instances : register(t0);
ByteAddressBuffer ids : register(t1);
ByteAddressBuffer map : register(t2);
RWByteAddressBuffer result : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= p.count)
        return;
    uint at = id.x * 64;
    result.Store4(at, instances.Load4(at));
    result.Store4(at + 16, instances.Load4(at + 16));
    result.Store4(at + 32, instances.Load4(at + 32));
    uint k = ids.Load(id.x * 4);
    uint2 blas = k == 0xffffffff ? uint2(0, 0) : map.Load2(k * 8);
    result.Store4(at + 48, uint4(instances.Load2(at + 48), blas));
}
