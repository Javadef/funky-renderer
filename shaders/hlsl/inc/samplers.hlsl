// samplers.hlsl - Sampler definitions for Vulkan HLSL shaders
// Based on Tiny Glade / Kajiya conventions

#ifndef SAMPLERS_HLSL
#define SAMPLERS_HLSL

// Sampler naming convention:
// l = linear, n = nearest
// l = clamp, r = repeat, m = mirror
// c = clamp to edge
//
// Format: sampler_[mag][min][wrap]
// e.g., sampler_llc = linear_linear_clamp

// Common sampler types - these will be bound from Rust code
// Linear-Linear-Clamp (bilinear filtering, clamp to edge)
SamplerState sampler_llc : register(s0, space2);

// Nearest-Nearest-Clamp (point sampling, clamp to edge)
SamplerState sampler_nnc : register(s1, space2);

// Linear-Linear-Repeat (bilinear filtering, repeat wrap)
SamplerState sampler_llr : register(s2, space2);

// Shadow comparison sampler (for hardware PCF)
SamplerComparisonState sampler_shadow : register(s3, space2);

#endif // SAMPLERS_HLSL
