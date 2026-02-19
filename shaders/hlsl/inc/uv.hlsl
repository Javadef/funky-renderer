// uv.hlsl - UV and coordinate space conversion utilities
// Based on Tiny Glade / Kajiya conventions

#ifndef UV_HLSL
#define UV_HLSL

// Vulkan uses Y-down for UV, but clip space is Y-up
// This constant adjusts for that difference
#define CLIP_SPACE_UV_Y_DIR -1

// Convert clip-space XY [-1,1] to UV [0,1]
float2 cs_to_uv(float2 cs) {
    return cs * float2(0.5, CLIP_SPACE_UV_Y_DIR * 0.5) + float2(0.5, 0.5);
}

// Convert UV [0,1] to clip-space XY [-1,1]
float2 uv_to_cs(float2 uv) {
    return (uv - 0.5.xx) * float2(2.0, CLIP_SPACE_UV_Y_DIR * 2.0);
}

// Convert NDC position to UV
float2 ndc_to_uv(float3 ndc) {
    return cs_to_uv(ndc.xy);
}

// Linearize reverse-Z depth (Vulkan: 0=far, 1=near with reverse-Z)
// For standard Vulkan depth (0=near, 1=far):
float linearize_depth(float depth, float near_plane, float far_plane) {
    return near_plane * far_plane / (far_plane - depth * (far_plane - near_plane));
}

// For reverse-Z with infinite far plane:
// z_linear = near / depth
float linearize_depth_reverse_z(float depth, float near_plane) {
    return near_plane / max(depth, 0.0001);
}

// Get reciprocal depth (for linear interpolation in screen space)
float depth_to_rcp(float depth) {
    return 1.0 / max(depth, 0.0001);
}

float rcp_to_depth(float rcp_depth) {
    return 1.0 / max(rcp_depth, 0.0001);
}

#endif // UV_HLSL
