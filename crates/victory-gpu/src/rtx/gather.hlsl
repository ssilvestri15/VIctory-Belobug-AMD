// Gathers vertex positions (three floats each) from the title's vertex buffer
// into cluster order: out[i] = vertices[remap[i]], for `rtx::game`. The
// stride's top bit: the positions are two floats (the title's format 16,
// R32G32_FLOAT: z is 0, as the title's builder reads it).
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), SRV(t1), UAV(u0)"
struct Params { uint count; uint stride; };
ConstantBuffer<Params> p : register(b0);
ByteAddressBuffer vertices : register(t0);
ByteAddressBuffer remap : register(t1);
RWByteAddressBuffer result : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= p.count)
        return;
    uint stride = p.stride & 0xffff;
    uint from = remap.Load(id.x * 4) * stride;
    if (p.stride & 0x80000000)
    {
        result.Store3(id.x * 12, uint3(vertices.Load2(from), 0));
    }
    else
        result.Store3(id.x * 12, vertices.Load3(from));
}
