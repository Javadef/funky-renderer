// depth_prepass.frag.hlsl - Writes reciprocal view-depth (1/view_depth) to an R32_SFLOAT color target
// Used for dual-sampled depth in screen-space contact shadow raymarching.

#include "inc/frame_constants.hlsl"

// Must match main.vert.hlsl output locations
struct PSInput {
    float4 position : SV_Position;
    [[vk::location(0)]] float3 color : COLOR;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float2 tex_coord : TEXCOORD0;
    [[vk::location(3)]] float3 world_pos : TEXCOORD1;
    [[vk::location(4)]] float view_depth : TEXCOORD2;
    [[vk::location(5)]] float4 clip_pos : TEXCOORD3;
    [[vk::location(6)]] float4 prev_clip_pos : TEXCOORD4;
};

float main(PSInput input) : SV_Target0 {
    // Store reciprocal depth so bilinear filtering behaves well under perspective.
    return 1.0 / max(input.view_depth, 1e-4);
}
