// Four parallel rays at a quad of two triangles (x and y in [-0.5, 0.5], z = 1):
// the middle two hit at t = 2, the outer two miss. For `rtx::tests`.
#define RS "SRV(t0), UAV(u0)"
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer result : register(u0);

[RootSignature(RS)]
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = float3(-0.75 + 0.5 * id.x, 0.25, -1.0);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 100;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, 0, 0xff, ray);
    q.Proceed();
    bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    result.Store2(id.x * 8, uint2(hit ? 1 : 0, asuint(hit ? q.CommittedRayT() : -1.0)));
}
