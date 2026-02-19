// noise.hlsl - Noise functions for temporal and spatial variation
// Based on Tiny Glade / Call of Duty techniques

#ifndef NOISE_HLSL
#define NOISE_HLSL

// Interleaved Gradient Noise - much less visible pattern than sin-hash
// From: http://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare
float interleaved_gradient_noise(float2 screen_pos) {
    float3 magic = float3(0.06711056, 0.00583715, 52.9829189);
    return frac(magic.z * frac(dot(screen_pos, magic.xy)));
}

// Frame-animated IGN for TAA convergence
float interleaved_gradient_noise_animated(float2 screen_pos, uint frame_index) {
    // Use R2 sequence for better temporal distribution (less flickering)
    const float PLASTIC = 1.32471795724;
    float temporal_offset = frac(float(frame_index) / PLASTIC);
    float2 animated_pos = screen_pos + temporal_offset * 107.0;
    return interleaved_gradient_noise(animated_pos);
}

// Generate rotation angle for shadow sampling
// Uses golden ratio temporal sequence for smooth convergence
float shadow_frame_phi(float2 screen_pos, uint frame_index, bool animate) {
    float base_phi = interleaved_gradient_noise(screen_pos) * 6.2831853; // 2*PI
    
    if (animate) {
        // Golden angle rotation per frame - converges smoothly over ~8 frames
        const float GOLDEN_ANGLE = 2.39996323; // radians (137.5 degrees)
        base_phi += float(frame_index) * GOLDEN_ANGLE;
    }
    return base_phi;
}

// 2x2 rotation matrix
float2x2 rot2(float angle) {
    float s = sin(angle);
    float c = cos(angle);
    return float2x2(c, -s, s, c);
}

// Vogel disk sampling - better distribution than Poisson, parametric
float2 vogel_disk_sample(int sample_index, int sample_count, float phi) {
    const float GOLDEN_ANGLE = 2.4; // radians
    float r = sqrt((float(sample_index) + 0.5) / float(sample_count));
    float theta = float(sample_index) * GOLDEN_ANGLE + phi;
    return float2(r * cos(theta), r * sin(theta));
}

// Blue noise approximation using R2 sequence
float2 r2_sequence(int index) {
    const float PLASTIC = 1.32471795724; // Plastic constant
    const float A1 = 1.0 / PLASTIC;
    const float A2 = 1.0 / (PLASTIC * PLASTIC);
    return frac(float2(0.5, 0.5) + float(index) * float2(A1, A2));
}

// Hash function for random seeds
uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

uint hash2(uint2 v) {
    return hash(v.x ^ hash(v.y));
}

// Random float in [0,1] from uint
float uint_to_float(uint x) {
    return float(x) * (1.0 / 4294967296.0);
}

#endif // NOISE_HLSL
