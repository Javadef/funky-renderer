// shadow.vert.hlsl - Shadow map vertex shader
// Renders depth-only for cascaded shadow maps

#include "inc/frame_constants.hlsl"

// Push constants for shadow rendering
struct ShadowPushConstants {
    float4x4 model;
    int cascade_index;
    int3 _pad;
};

[[vk::push_constant]]
ShadowPushConstants pc;

// Vertex input
struct VSInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 color : COLOR;
    [[vk::location(2)]] float3 normal : NORMAL;
    [[vk::location(3)]] float2 tex_coord : TEXCOORD0;
};

// Vertex output
struct VSOutput {
    float4 position : SV_Position;
};

VSOutput main(VSInput input) {
    VSOutput output;
    
    // Transform to world space
    float4 world_pos = mul(pc.model, float4(input.position, 1.0));
    
    // Transform to light clip space using the cascade's view-proj matrix
    output.position = mul(frame.light_view_proj[pc.cascade_index], world_pos);
    
    return output;
}
