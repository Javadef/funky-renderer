// raymarch.frag.hlsl - Simple SDF raymarching demo
// Renders a sphere + ground plane using the same camera as the app.

// Uniforms (set 0, binding 0)
struct RaymarchFrame {
    float4x4 view;
    float4x4 proj;
    float4x4 inv_view;
    float4x4 inv_proj;
    float4 camera_pos_time;   // xyz = camera position, w = time (seconds)
    float4 light_dir;         // xyz = light direction
    float4 resolution;        // xy = (width,height), zw = (1/width,1/height)
};

[[vk::binding(0, 0)]]
cbuffer RaymarchFrameBuffer : register(b0, space0) {
    RaymarchFrame frame;
};

float sdSphere(float3 p, float r) {
    return length(p) - r;
}

float sdPlane(float3 p, float3 n, float h) {
    // plane: dot(p,n) + h = 0
    return dot(p, n) + h;
}

float mapScene(float3 p) {
    // Sphere hovering above ground
    float dSphere = sdSphere(p - float3(0.0, 0.8, 0.0), 0.8);
    float dGround = sdPlane(p, float3(0.0, 1.0, 0.0), 0.0);
    return min(dSphere, dGround);
}

float3 estimateNormal(float3 p) {
    const float e = 0.001;
    float dx = mapScene(p + float3(e, 0, 0)) - mapScene(p - float3(e, 0, 0));
    float dy = mapScene(p + float3(0, e, 0)) - mapScene(p - float3(0, e, 0));
    float dz = mapScene(p + float3(0, 0, e)) - mapScene(p - float3(0, 0, e));
    return normalize(float3(dx, dy, dz));
}

float3 shade(float3 p, float3 n) {
    float3 l = normalize(frame.light_dir.xyz);
    float ndotl = max(dot(n, l), 0.0);

    // Simple ground checker
    float3 base;
    if (abs(mapScene(p) - sdPlane(p, float3(0,1,0), 0.0)) < 0.01) {
        float2 c = floor(p.xz * 2.0);
        float checker = fmod(c.x + c.y, 2.0);
        base = lerp(float3(0.12, 0.12, 0.12), float3(0.22, 0.22, 0.22), checker);
    } else {
        base = float3(0.9, 0.65, 0.2);
    }

    float3 ambient = 0.10 * base;
    float3 diffuse = ndotl * base;
    return ambient + diffuse;
}

struct PSIn {
    float4 position : SV_Position;
};

float4 main(PSIn input) : SV_Target {
    float2 uv = input.position.xy * frame.resolution.zw;

    // Convert to NDC (-1..1).
    // Note: CPU-side projection already flips Y for Vulkan, so do NOT flip again here.
    float2 ndc = float2(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0);

    // Unproject two points in view space to build a ray direction.
    // Using z=0 and z=1 makes this tolerant to Vulkan (0..1) vs GL (-1..1) style depth.
    float4 p0 = mul(frame.inv_proj, float4(ndc, 0.0, 1.0));
    float4 p1 = mul(frame.inv_proj, float4(ndc, 1.0, 1.0));
    p0.xyz /= max(p0.w, 1e-6);
    p1.xyz /= max(p1.w, 1e-6);

    float3 ray_dir_view = normalize(p1.xyz - p0.xyz);
    float3 ray_dir_ws = normalize(mul((float3x3)frame.inv_view, ray_dir_view));
    float3 ray_origin = frame.camera_pos_time.xyz;

    // Raymarch
    const int MAX_STEPS = 96;
    const float HIT_EPS = 0.001;
    const float MAX_DIST = 100.0;

    float t = 0.0;
    float d = 0.0;
    [loop]
    for (int i = 0; i < MAX_STEPS; i++) {
        float3 p = ray_origin + ray_dir_ws * t;
        d = mapScene(p);
        if (d < HIT_EPS) {
            float3 n = estimateNormal(p);
            float3 col = shade(p, n);
            return float4(col, 1.0);
        }
        // If we're inside geometry (negative SDF), still march forward.
        t += max(abs(d), 0.01);
        if (t > MAX_DIST) break;
    }

    // Sky gradient
    float3 sky = lerp(float3(0.55, 0.75, 0.95), float3(0.15, 0.25, 0.40), saturate(ray_dir_ws.y * 0.5 + 0.5));
    return float4(sky, 1.0);
}
