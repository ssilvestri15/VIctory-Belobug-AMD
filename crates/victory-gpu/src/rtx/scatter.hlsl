// Copies the addresses of our bottom levels, which the driver wrote in build
// order, to their places in the lasting map: map[ids[i]] = slots[i], for
// `rtx::game` (the title's top levels name its bottom levels; the map says
// where ours for them are).
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), SRV(t1), UAV(u0)"
struct Params { uint count; uint unused; };
ConstantBuffer<Params> p : register(b0);
ByteAddressBuffer slots : register(t0);
ByteAddressBuffer ids : register(t1);
RWByteAddressBuffer map : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= p.count)
        return;
    map.Store2(ids.Load(id.x * 4) * 8, slots.Load2(id.x * 8));
}
