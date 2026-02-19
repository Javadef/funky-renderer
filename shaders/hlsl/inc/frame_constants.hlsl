// frame_constants.hlsl - Per-frame uniform buffer and transforms
// Based on Tiny Glade / Kajiya conventions

#ifndef FRAME_CONSTANTS_HLSL
#define FRAME_CONSTANTS_HLSL

#define CASCADE_COUNT 4

// Main uniform buffer - must match Rust UniformBufferObject
struct FrameConstants {
    float4x4 view;
    float4x4 proj;
    float4 camera_pos;
    float4 light_dir;
    
    // Cascaded shadow maps
    float4x4 light_view_proj[CASCADE_COUNT];
    float4 cascade_splits;          // x,y,z,w = split distances
    float4 shadow_map_size;         // x,y = size, z,w = 1/size
    
    // Debug flags: x=debug cascades, y=use PCSS, z=shadow TAA, w=frame index
    float4 debug_flags;
    // Shadow bias: x=pcf slope-scale (softness), y=min-bias
    float4 shadow_bias;
    
    // Previous frame view-proj for temporal reprojection
    float4x4 prev_view_proj;

    // Contact shadow params:
    // x = enabled (0/1)
    // y = max distance (world units)
    // z = thickness (view-depth units)
    // w = steps
    float4 contact_shadow_params;
};

// Bind to constant buffer slot 0, set 0
[[vk::binding(0, 0)]]
cbuffer FrameConstantsBuffer : register(b0, space0) {
    FrameConstants frame;
};

// Helper functions for coordinate transforms
float3 position_world_to_view(float3 pos_ws) {
    return mul(frame.view, float4(pos_ws, 1.0)).xyz;
}

float4 position_world_to_clip(float3 pos_ws) {
    float4 view_pos = mul(frame.view, float4(pos_ws, 1.0));
    return mul(frame.proj, view_pos);
}

float3 position_world_to_sample(float3 pos_ws) {
    float4 clip = position_world_to_clip(pos_ws);
    return clip.xyz / clip.w;
}

float4 direction_world_to_clip(float3 dir_ws) {
    float4 view_dir = mul(frame.view, float4(dir_ws, 0.0));
    return mul(frame.proj, view_dir);
}

float3 position_clip_to_world(float4 pos_cs) {
    // Inverse projection then inverse view
    // Note: For accuracy, pass inverse matrices from CPU
    return float3(0, 0, 0); // Placeholder - implement with inverse matrices
}

// Get camera position
float3 get_camera_pos() {
    return frame.camera_pos.xyz;
}

// Get light direction (normalized, pointing toward light)
float3 get_light_dir() {
    return normalize(frame.light_dir.xyz);
}

// Get frame index for temporal effects
uint get_frame_index() {
    return uint(frame.debug_flags.w);
}

// Check if feature is enabled
bool is_debug_cascades_enabled() {
    return frame.debug_flags.x > 0.5;
}

bool is_pcss_enabled() {
    return frame.debug_flags.y > 0.5;
}

bool is_shadow_taa_enabled() {
    return frame.debug_flags.z > 0.5;
}

// Get shadow softness parameter
float get_shadow_softness() {
    return frame.shadow_bias.x;
}

bool is_contact_shadows_enabled() {
    return frame.contact_shadow_params.x > 0.5;
}

float get_contact_shadow_max_distance() {
    return frame.contact_shadow_params.y;
}

float get_contact_shadow_thickness() {
    return frame.contact_shadow_params.z;
}

uint get_contact_shadow_steps() {
    return uint(frame.contact_shadow_params.w);
}

#endif // FRAME_CONSTANTS_HLSL
