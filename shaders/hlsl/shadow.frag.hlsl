// shadow.frag.hlsl - Shadow map fragment shader
// Depth-only output for shadow map rendering

// No output needed - depth buffer is written automatically
// This shader exists for completeness and potential future depth modifications

struct PSInput {
    float4 position : SV_Position;
};

// Optional: output linear depth if needed
// float main(PSInput input) : SV_Target {
//     return input.position.z;
// }

void main(PSInput input) {
    // Depth is written automatically by the rasterizer
    // No explicit output needed for standard shadow mapping
}
