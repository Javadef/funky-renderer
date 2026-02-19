// raymarch.vert.hlsl - Fullscreen triangle
// No vertex buffers; uses SV_VertexID

struct VSOut {
    float4 position : SV_Position;
};

VSOut main(uint vertex_id : SV_VertexID) {
    VSOut o;

    // Fullscreen triangle
    float2 pos;
    if (vertex_id == 0) pos = float2(-1.0, -1.0);
    else if (vertex_id == 1) pos = float2( 3.0, -1.0);
    else pos = float2(-1.0,  3.0);

    o.position = float4(pos, 0.0, 1.0);
    return o;
}
