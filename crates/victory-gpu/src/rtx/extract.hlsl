// The triangles of a static structure the title's builder rehydrated in
// place: its triangle nodes (64 bytes, in runs of 2,048 every 128 KiB), each
// four vertices of three floats and one or two triangles ((0,1,2), and
// (1,3,2) unless the dword at 56 is ~0), out as three float3 each; a missing
// second triangle is made inactive (NaN).
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), SRV(t1), UAV(u0)"
struct Params { uint count; uint unused; };
ConstantBuffer<Params> p : register(b0);
ByteAddressBuffer nodes : register(t0);
ByteAddressBuffer unused : register(t1);
RWByteAddressBuffer result : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= p.count)
        return;
    uint at = (id.x >> 11) * 0x20000 + (id.x & 0x7ff) * 64;
    uint3 v0 = nodes.Load3(at), v1 = nodes.Load3(at + 12), v2 = nodes.Load3(at + 24), v3 = nodes.Load3(at + 36);
    bool second = nodes.Load(at + 56) != 0xffffffff;
    uint o = id.x * 72;
    result.Store3(o, v0);
    result.Store3(o + 12, v1);
    result.Store3(o + 24, v2);
    uint3 nan = uint3(0x7fc00000, 0x7fc00000, 0x7fc00000);
    result.Store3(o + 36, second ? v1 : nan);
    result.Store3(o + 48, second ? v3 : nan);
    result.Store3(o + 60, second ? v2 : nan);
}
