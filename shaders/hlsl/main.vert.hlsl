// main.vert.hlsl - Main vertex shader
// HLSL version targeting Vulkan via SPIR-V

#include "inc/frame_constants.hlsl"

// Push constants - must match Rust PushConstants
struct PushConstants {
    float4x4 model;
    int use_texture;
    int3 _pad;
};

[[vk::push_constant]]
PushConstants pc;

// Vertex input - must match GltfVertex layout
struct VSInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 color : COLOR;
    [[vk::location(2)]] float3 normal : NORMAL;
    [[vk::location(3)]] float2 tex_coord : TEXCOORD0;
};

// Vertex output / Fragment input
struct VSOutput {
    float4 position : SV_Position;
    [[vk::location(0)]] float3 color : COLOR;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float2 tex_coord : TEXCOORD0;
    [[vk::location(3)]] float3 world_pos : TEXCOORD1;
    [[vk::location(4)]] float view_depth : TEXCOORD2;
    [[vk::location(5)]] float4 clip_pos : TEXCOORD3;      // Current frame clip position
    [[vk::location(6)]] float4 prev_clip_pos : TEXCOORD4; // Previous frame clip position for TAA
};

VSOutput main(VSInput input) {
    VSOutput output;
    
    // World space position
    float4 world_pos = mul(pc.model, float4(input.position, 1.0));
    output.world_pos = world_pos.xyz;
    
    // View space position
    float4 view_pos = mul(frame.view, world_pos);
    output.view_depth = -view_pos.z; // Positive distance in front of camera
    
    // Clip space position
    float4 clip_pos = mul(frame.proj, view_pos);
    output.position = clip_pos;
    output.clip_pos = clip_pos;
    
    // Previous frame clip position for temporal reprojection
    output.prev_clip_pos = mul(frame.prev_view_proj, world_pos);
    
    // Transform normal to world space (assumes uniform scale)
    float3x3 normal_matrix = (float3x3)pc.model;
    output.normal = normalize(mul(normal_matrix, input.normal));
    
    // Pass through vertex attributes
    output.color = input.color;
    output.tex_coord = input.tex_coord;
    
    return output;
}
