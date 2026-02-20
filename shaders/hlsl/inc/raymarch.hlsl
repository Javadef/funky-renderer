// raymarch.hlsl - Screen-space ray marching for shadows, reflections, GI
// Based on Tomasz Stachowiak's implementation (Tiny Glade / Kajiya)
// Copyright (c) 2023 Tomasz Stachowiak - MIT / Apache 2.0 License

#ifndef RAYMARCH_HLSL
#define RAYMARCH_HLSL

#include "inc/uv.hlsl"


// ============================================================================
// Root Finder Input - base structure for distance functions
// ============================================================================

struct RootFinderInput {
    // Distance to the surface we're trying to find a root for
    float distance;
    // Whether to consider this sample valid for intersection
    // Used for allowing ray to travel behind surfaces
    bool valid;
};

// Extended distance info with penetration depth
struct DistanceWithPenetration {
    float distance;
    bool valid;
    // Conservative estimate of depth the ray penetrates the marched surface
    float penetration;
};

// ============================================================================
// Depth Ray March Result
// ============================================================================

struct DepthRayMarchResult {
    // True if the raymarch hit something
    bool hit;
    
    // In case of a hit: normalized distance (0..1 as lerp factor over ray)
    // In case of a miss: furthest the ray traveled
    float hit_t;
    
    // UV corresponding to hit_t
    float2 hit_uv;
    
    // How far the hit point penetrates into the surface
    // Non-zero due to limited march precision
    float hit_penetration;
    
    // Penetration as fraction of depth_thickness (0..1)
    float hit_penetration_frac;
};

// ============================================================================
// Dual-Sampled Depth - The Magic Trick
// ============================================================================

// Sample depth with BOTH linear and point filtering
// This is the key insight from Tiny Glade for artifact-free ray marching:
// - Linear fixes "duplo brick" stair-stepping artifacts
// - Point fixes "shrink-wrap" false shadows at edges
// Combined, they eliminate both issues!

struct DualDepthSample {
    float linear_depth;     // Bilinear filtered (smooth surface)
    float point_depth;      // Point sampled (discrete surface)
    float max_depth;        // max(linear, point) - for intersection tests
    float min_depth;        // min(linear, point) - for penetration tests
};

// Sample depth using TWO separate combined-image-samplers (Vulkan compatible)
// This version works with Vulkan's combined image sampler bindings
DualDepthSample sample_depth_dual_vulkan(
    Texture2D<float> depth_tex_linear,
    SamplerState linear_sampler,
    Texture2D<float> depth_tex_nearest,
    SamplerState point_sampler,
    float2 uv
) {
    DualDepthSample result;
    
    // Sample from the linear-filtered texture+sampler binding
    float raw_linear = depth_tex_linear.SampleLevel(linear_sampler, uv, 0);
    
    // Sample from the nearest-filtered texture+sampler binding
    float raw_point = depth_tex_nearest.SampleLevel(point_sampler, uv, 0);
    
    // Convert to linear depth (reciprocal for proper interpolation)
    result.linear_depth = 1.0 / max(raw_linear, 0.0001);
    result.point_depth = 1.0 / max(raw_point, 0.0001);
    
    // The magic: use both to reject false occlusions
    result.max_depth = max(result.linear_depth, result.point_depth);
    result.min_depth = min(result.linear_depth, result.point_depth);
    
    return result;
}

DualDepthSample sample_depth_dual(
    Texture2D<float> depth_tex,
    SamplerState linear_sampler,
    SamplerState point_sampler,
    float2 uv
) {
    DualDepthSample result;
    
    // Sample with bilinear filtering - reconstructs smooth surface
    float raw_linear = depth_tex.SampleLevel(linear_sampler, uv, 0);
    
    // Sample with nearest filtering - discrete "duplo brick" surface
    float raw_point = depth_tex.SampleLevel(point_sampler, uv, 0);
    
    // Convert to linear depth (reciprocal for proper interpolation)
    result.linear_depth = 1.0 / max(raw_linear, 0.0001);
    result.point_depth = 1.0 / max(raw_point, 0.0001);
    
    // The magic: use both to reject false occlusions
    result.max_depth = max(result.linear_depth, result.point_depth);
    result.min_depth = min(result.linear_depth, result.point_depth);
    
    return result;
}

// Alternative using manual bilinear (when hardware filtering not supported on depth)
DualDepthSample sample_depth_dual_manual(
    Texture2D<float> depth_tex,
    SamplerState point_sampler,
    float2 uv,
    float2 tex_size
) {
    DualDepthSample result;
    
    // Manual bilinear interpolation
    float4 depth_vals = depth_tex.GatherRed(point_sampler, uv, 0);
    float2 frac_px = frac(uv * tex_size - 0.5);
    float linear_raw = lerp(
        lerp(depth_vals.w, depth_vals.z, frac_px.x),
        lerp(depth_vals.x, depth_vals.y, frac_px.x),
        frac_px.y
    );
    
    float point_raw = depth_tex.SampleLevel(point_sampler, uv, 0);
    
    result.linear_depth = 1.0 / max(linear_raw, 0.0001);
    result.point_depth = 1.0 / max(point_raw, 0.0001);
    result.max_depth = max(result.linear_depth, result.point_depth);
    result.min_depth = min(result.linear_depth, result.point_depth);
    
    return result;
}

// ============================================================================
// Depth Ray March - Main Structure
// ============================================================================

struct DepthRayMarch {
    // Number of linear steps for initial intersection search (must not be zero)
    uint linear_steps;
    
    // Exponent for linear march (1.0 = equidistant, >1.0 = closer detail)
    float linear_march_exponent;
    
    // Number of bisection refinement steps after initial hit
    uint bisection_steps;
    
    // Whether to use secant method for final refinement
    bool use_secant;
    
    // Jitter for temporal variation (0..1 range)
    float jitter;
    
    // Clip space coordinates (w=1) of ray start and end
    float3 ray_start_cs;
    float3 ray_end_cs;
    
    // Allow ray to pass over invalid occlusions (for contact shadows)
    bool march_behind_surfaces;
    
    // Use only nearest sampling (faster but more aliased)
    bool use_sloppy_march;
    
    // Assumed thickness of depth buffer fragments
    float depth_thickness;
    
    // Depth buffer size in pixels
    float2 depth_tex_size;
    
    // Note: depth textures are passed to raymarch function directly
    // to work with Vulkan's combined image sampler bindings
};

// ============================================================================
// Factory Functions (Builder Pattern)
// ============================================================================

DepthRayMarch DepthRayMarch_create(float2 depth_tex_size) {
    DepthRayMarch result = (DepthRayMarch)0;
    result.linear_steps = 8;
    result.linear_march_exponent = 1.0;
    result.bisection_steps = 0;
    result.use_secant = false;
    result.jitter = 1.0;
    result.march_behind_surfaces = false;
    result.use_sloppy_march = false;
    result.depth_thickness = 0.5;
    result.depth_tex_size = depth_tex_size;
    return result;
}

// ============================================================================
// Ray Clipping to View Frustum
// ============================================================================

// Clip ray to NDC bounds and set up march parameters
void clip_ray_to_frustum(
    inout float3 ray_start,
    inout float3 ray_end,
    bool infinite
) {
    float3 delta = ray_end - ray_start;
    
    // Clip ray start to view frustum
    float3 near_edge = select(delta < 0, float3(1, 1, 1), float3(-1, -1, 0));
    float3 dist_to_near = (near_edge - ray_start) / (delta + 0.0001);
    float max_dist_to_near = max(dist_to_near.x, dist_to_near.y);
    ray_start = ray_start + delta * max(0.0, max_dist_to_near);
    
    // Recompute delta after moving start
    delta = ray_end - ray_start;
    
    // Clip ray end to view frustum
    float3 far_edge = select(delta >= 0, float3(1, 1, 1), float3(-1, -1, 0));
    float3 dist_to_far = (far_edge - ray_start) / (delta + 0.0001);
    float min_dist_to_far = min(min(dist_to_far.x, dist_to_far.y), dist_to_far.z);
    
    if (infinite) {
        delta = delta * min_dist_to_far;
    } else {
        delta = delta * min(1.0, min_dist_to_far);
    }
    
    ray_end = ray_start + delta;
}

// ============================================================================
// Main Ray March Function
// ============================================================================

DepthRayMarchResult raymarch_depth(
    DepthRayMarch params,
    Texture2D<float> depth_tex,
    SamplerState linear_sampler,
    SamplerState point_sampler
) {
    DepthRayMarchResult result;
    result.hit = false;
    result.hit_t = 0.0;
    result.hit_uv = float2(0, 0);
    result.hit_penetration = 0.0;
    result.hit_penetration_frac = 0.0;
    
    float3 ray_dir = params.ray_end_cs - params.ray_start_cs;
    
    float min_t = 0.0;
    float max_t = 1.0;
    
    float min_penetration = 0.0;
    float max_penetration = 0.0;
    
    bool intersected = false;
    
    // ===================
    // Linear March Phase
    // ===================
    
    [loop]
    for (uint step = 0; step < params.linear_steps; ++step) {
        // Compute sample position with jitter and optional exponent
        float t = pow((float(step) + params.jitter) / float(params.linear_steps), 
                      params.linear_march_exponent);
        
        float3 sample_cs = params.ray_start_cs + ray_dir * t;
        float2 sample_uv = cs_to_uv(sample_cs.xy);
        
        // Bounds check
        if (any(sample_uv < 0.0) || any(sample_uv > 1.0)) {
            min_t = t;
            continue;
        }
        
        // Sample depth with dual-filtering magic
        DualDepthSample depth;
        if (params.use_sloppy_march) {
            // Fast path: point sampling only
            float raw = depth_tex.SampleLevel(point_sampler, sample_uv, 0);
            depth.point_depth = 1.0 / max(raw, 0.0001);
            depth.linear_depth = depth.point_depth;
            depth.max_depth = depth.point_depth;
            depth.min_depth = depth.point_depth;
        } else {
            depth = sample_depth_dual(depth_tex, linear_sampler, point_sampler, sample_uv);
        }
        
        // Ray depth in linear space
        float ray_linear_depth = 1.0 / max(sample_cs.z, 0.0001);
        
        // Distance to surface (negative = behind surface)
        float distance = depth.max_depth * 1.000002 - ray_linear_depth;
        
        // Penetration depth
        float penetration = ray_linear_depth - depth.min_depth;
        
        // Check if valid (not too far behind surface)
        bool valid = true;
        if (params.march_behind_surfaces) {
            valid = penetration < params.depth_thickness;
        }
        
        if (distance < 0.0 && valid) {
            // Intersection found!
            max_t = t;
            max_penetration = penetration;
            intersected = true;
            break;
        } else {
            // No intersection yet, keep marching
            min_t = t;
            min_penetration = penetration;
        }
    }
    
    result.hit_t = min_t;
    
    // =====================
    // Bisection Refinement
    // =====================
    
    if (intersected && params.bisection_steps > 0) {
        float ref_min_t = min_t;
        float ref_max_t = max_t;
        
        [loop]
        for (uint step = 0; step < params.bisection_steps; ++step) {
            float mid_t = (ref_min_t + ref_max_t) * 0.5;
            float3 sample_cs = params.ray_start_cs + ray_dir * mid_t;
            float2 sample_uv = cs_to_uv(sample_cs.xy);
            
            DualDepthSample depth = sample_depth_dual(
                depth_tex, linear_sampler, point_sampler, sample_uv);
            
            float ray_linear_depth = 1.0 / max(sample_cs.z, 0.0001);
            float distance = depth.max_depth * 1.000002 - ray_linear_depth;
            float penetration = ray_linear_depth - depth.min_depth;
            
            bool valid = !params.march_behind_surfaces || penetration < params.depth_thickness;
            
            if (distance < 0.0 && valid) {
                ref_max_t = mid_t;
                max_penetration = penetration;
            } else {
                ref_min_t = mid_t;
                min_penetration = penetration;
            }
        }
        
        result.hit_t = ref_max_t;
    }
    
    // ================
    // Secant Method
    // ================
    
    if (intersected && params.use_secant) {
        // One final secant step for sub-pixel accuracy
        float3 min_cs = params.ray_start_cs + ray_dir * min_t;
        float3 max_cs = params.ray_start_cs + ray_dir * max_t;
        
        float2 min_uv = cs_to_uv(min_cs.xy);
        float2 max_uv = cs_to_uv(max_cs.xy);
        
        DualDepthSample min_depth = sample_depth_dual(
            depth_tex, linear_sampler, point_sampler, min_uv);
        DualDepthSample max_depth = sample_depth_dual(
            depth_tex, linear_sampler, point_sampler, max_uv);
        
        float min_ray_depth = 1.0 / max(min_cs.z, 0.0001);
        float max_ray_depth = 1.0 / max(max_cs.z, 0.0001);
        
        float min_dist = min_depth.max_depth - min_ray_depth;
        float max_dist = max_depth.max_depth - max_ray_depth;
        
        float total_dist = min_dist + (-max_dist);
        if (total_dist > 0.0001) {
            float secant_t = lerp(min_t, max_t, min_dist / total_dist);
            
            // Validate secant result
            float3 secant_cs = params.ray_start_cs + ray_dir * secant_t;
            float2 secant_uv = cs_to_uv(secant_cs.xy);
            DualDepthSample secant_depth = sample_depth_dual(
                depth_tex, linear_sampler, point_sampler, secant_uv);
            float secant_ray_depth = 1.0 / max(secant_cs.z, 0.0001);
            float secant_dist = secant_depth.max_depth - secant_ray_depth;
            
            // Only accept if it improves upon bisection result
            if (abs(secant_dist) < min_dist * 0.9) {
                result.hit_t = secant_t;
                max_penetration = secant_ray_depth - secant_depth.min_depth;
            }
        }
    }
    
    // Fill in result
    if (intersected) {
        result.hit = true;
        float3 hit_cs = params.ray_start_cs + ray_dir * result.hit_t;
        result.hit_uv = cs_to_uv(hit_cs.xy);
        result.hit_penetration = max_penetration;
        result.hit_penetration_frac = saturate(max_penetration / params.depth_thickness);
    }
    
    return result;
}

// ============================================================================
// Contact Shadow - Vulkan Compatible Version
// ============================================================================

// Ray march from a world position toward the light for contact shadows
// This version accepts two separate texture+sampler pairs for Vulkan compatibility
DepthRayMarchResult raymarch_contact_shadow(
    float3 world_pos,
    float3 light_dir,
    float max_distance,
    float4x4 view_matrix,
    float4x4 proj_matrix,
    Texture2D<float> depth_tex_linear,
    Texture2D<float> depth_tex_nearest,
    float2 depth_tex_size,
    SamplerState linear_sampler,
    SamplerState point_sampler,
    float jitter
) {
    DepthRayMarchResult result;
    result.hit = false;
    result.hit_t = 0.0;
    result.hit_uv = float2(0, 0);
    result.hit_penetration = 0.0;
    result.hit_penetration_frac = 0.0;
    
    // Transform ray to clip space
    float4 start_clip = mul(proj_matrix, mul(view_matrix, float4(world_pos, 1.0)));
    float4 end_clip = mul(proj_matrix, mul(view_matrix, float4(world_pos + light_dir * max_distance, 1.0)));
    
    float3 start_cs = start_clip.xyz / start_clip.w;
    float3 end_cs = end_clip.xyz / end_clip.w;
    
    // Clip to frustum
    clip_ray_to_frustum(start_cs, end_cs, false);
    
    float3 ray_dir = end_cs - start_cs;
    float depth_thickness = 0.5;
    
    const uint LINEAR_STEPS = 8;
    const uint BISECTION_STEPS = 4;
    
    float min_t = 0.0;
    float max_t = 1.0;
    float max_penetration = 0.0;
    bool intersected = false;
    
    // Linear march phase
    [loop]
    for (uint step = 0; step < LINEAR_STEPS; ++step) {
        float t = (float(step) + jitter) / float(LINEAR_STEPS);
        float3 sample_cs = start_cs + ray_dir * t;
        float2 sample_uv = cs_to_uv(sample_cs.xy);
        
        if (any(sample_uv < 0.0) || any(sample_uv > 1.0)) {
            min_t = t;
            continue;
        }
        
        // Dual-sampling for artifact-free marching (Tiny Glade technique)
        DualDepthSample depth = sample_depth_dual_vulkan(
            depth_tex_linear, linear_sampler,
            depth_tex_nearest, point_sampler,
            sample_uv
        );
        
        float ray_linear_depth = 1.0 / max(sample_cs.z, 0.0001);
        float distance = depth.max_depth * 1.000002 - ray_linear_depth;
        float penetration = ray_linear_depth - depth.min_depth;
        
        bool valid = penetration < depth_thickness;
        
        if (distance < 0.0 && valid) {
            max_t = t;
            max_penetration = penetration;
            intersected = true;
            break;
        } else {
            min_t = t;
        }
    }
    
    // Bisection refinement
    if (intersected && BISECTION_STEPS > 0) {
        float ref_min_t = min_t;
        float ref_max_t = max_t;
        
        [loop]
        for (uint step = 0; step < BISECTION_STEPS; ++step) {
            float mid_t = (ref_min_t + ref_max_t) * 0.5;
            float3 sample_cs = start_cs + ray_dir * mid_t;
            float2 sample_uv = cs_to_uv(sample_cs.xy);
            
            DualDepthSample depth = sample_depth_dual_vulkan(
                depth_tex_linear, linear_sampler,
                depth_tex_nearest, point_sampler,
                sample_uv
            );
            
            float ray_linear_depth = 1.0 / max(sample_cs.z, 0.0001);
            float distance = depth.max_depth * 1.000002 - ray_linear_depth;
            float penetration = ray_linear_depth - depth.min_depth;
            
            bool valid = penetration < depth_thickness;
            
            if (distance < 0.0 && valid) {
                ref_max_t = mid_t;
                max_penetration = penetration;
            } else {
                ref_min_t = mid_t;
            }
        }
        
        result.hit_t = ref_max_t;
    } else {
        result.hit_t = min_t;
    }
    
    if (intersected) {
        result.hit = true;
        float3 hit_cs = start_cs + ray_dir * result.hit_t;
        result.hit_uv = cs_to_uv(hit_cs.xy);
        result.hit_penetration = max_penetration;
        result.hit_penetration_frac = saturate(max_penetration / depth_thickness);
    }
    
    return result;
}

// ============================================================================
// Contact Shadow - View-depth + single texture version
// ============================================================================

// Variant that works with a reciprocal *view-depth* buffer (raw = 1/view_depth),
// and does not assume clip-space Z is reciprocal depth.
// Also uses a single depth texture with two samplers.
DepthRayMarchResult raymarch_contact_shadow_viewdepth_rcp(
    float3 world_pos,
    float3 normal_ws,
    float3 light_dir,
    float max_distance,
    float4x4 view_matrix,
    float4x4 proj_matrix,
    Texture2D<float> depth_rcp_tex,
    SamplerState linear_sampler,
    SamplerState point_sampler,
    float jitter,
    uint linear_steps,
    uint bisection_steps,
    float depth_thickness
) {
    DepthRayMarchResult result;
    result.hit = false;
    result.hit_t = 0.0;
    result.hit_uv = float2(0, 0);
    result.hit_penetration = 0.0;
    result.hit_penetration_frac = 0.0;

    // -----------------------------------------------------------------------
    // SAME-SURFACE REJECTION — dual comparison (origin + ray)
    //
    // Two failure modes for single-comparison approaches:
    //
    // 1. Origin-only comparison fails on CURVED surfaces (spheres):
    //    depth changes gradually → exceeds threshold → false hit at terminator.
    //
    // 2. Ray-only comparison fails on FLAT surfaces (cubes):
    //    depth buffer stays constant (flat face), ray moves away →
    //    difference grows → threshold expires → ray hits own face from behind.
    //
    // Fix: reject if scene depth is close to EITHER the origin depth OR
    // the ray's expected depth. This handles both flat and curved geometry.
    // -----------------------------------------------------------------------

    // 1. Project the origin to screen to get its depth-buffer value
    float4 origin_vs4 = mul(view_matrix, float4(world_pos, 1.0));
    float  origin_view_depth = -origin_vs4.z;
    float4 origin_cs4 = mul(proj_matrix, origin_vs4);
    float3 origin_ndc = origin_cs4.xyz / origin_cs4.w;
    float2 origin_uv  = origin_ndc.xy * 0.5 + 0.5;

    // Sample the depth buffer at the origin pixel for the flat-surface check.
    float origin_raw = depth_rcp_tex.SampleLevel(point_sampler, origin_uv, 0);
    float origin_scene_depth = 1.0 / max(origin_raw, 0.0001);

    // Thresholds scaled by view depth for distance independence.
    // Generous thresholds prevent the ray from hitting the surface it started on.
    float origin_threshold = origin_view_depth * 0.12;  // flat surface check
    float ray_threshold    = origin_view_depth * 0.08;   // curved surface check

    // Normal offset to clear the source surface for the first step.
    float normal_offset = 0.08;
    float3 start_ws = world_pos + normal_ws * normal_offset;
    float3 end_ws = start_ws + light_dir * max_distance;

    float min_t = 0.0;
    float max_t = 1.0;
    float max_penetration = 0.0;
    bool intersected = false;

    uint steps = max(linear_steps, 1u);
    float3 ray_dir_ws = end_ws - start_ws;

    [loop]
    for (uint step = 0; step < steps; ++step) {
        float t = (float(step) + jitter) / float(steps);
        float3 p_ws = start_ws + ray_dir_ws * t;
        float4 p_vs4 = mul(view_matrix, float4(p_ws, 1.0));
        float view_depth = -p_vs4.z;

        if (view_depth <= 0.001) {
            min_t = t;
            continue;
        }

        float4 p_cs4 = mul(proj_matrix, p_vs4);
        float3 ndc = p_cs4.xyz / p_cs4.w;
        float2 uv = ndc.xy * 0.5 + 0.5;

        if (any(uv < 0.0) || any(uv > 1.0)) {
            min_t = t;
            continue;
        }

        DualDepthSample depth = sample_depth_dual(depth_rcp_tex, linear_sampler, point_sampler, uv);

        // ---- Dual same-surface rejection ----
        // Reject if scene depth matches EITHER the origin depth (flat surfaces)
        // OR the ray's expected depth (curved surfaces).
        // On a flat surface (cube): scene depth stays near origin → origin check catches it.
        // On a curved surface (sphere): scene depth tracks ray → ray check catches it.
        float diff_from_origin = abs(depth.max_depth - origin_scene_depth);
        float diff_from_ray    = abs(depth.max_depth - view_depth);
        if (diff_from_origin < origin_threshold || diff_from_ray < ray_threshold) {
            min_t = t;
            continue;
        }

        float distance = depth.max_depth * 1.000002 - view_depth;
        float penetration = view_depth - depth.min_depth;
        bool valid = penetration < depth_thickness;

        if (distance < 0.0 && valid) {
            max_t = t;
            max_penetration = penetration;
            intersected = true;
            break;
        } else {
            min_t = t;
        }
    }

    if (intersected && bisection_steps > 0u) {
        float ref_min_t = min_t;
        float ref_max_t = max_t;

        [loop]
        for (uint step = 0; step < bisection_steps; ++step) {
            float mid_t = (ref_min_t + ref_max_t) * 0.5;
            float3 p_ws = start_ws + ray_dir_ws * mid_t;
            float4 p_vs4 = mul(view_matrix, float4(p_ws, 1.0));
            float view_depth = -p_vs4.z;

            float4 p_cs4 = mul(proj_matrix, p_vs4);
            float3 ndc = p_cs4.xyz / p_cs4.w;
            float2 uv = ndc.xy * 0.5 + 0.5;

            DualDepthSample depth = sample_depth_dual(depth_rcp_tex, linear_sampler, point_sampler, uv);

            float distance = depth.max_depth * 1.000002 - view_depth;
            float penetration = view_depth - depth.min_depth;
            bool valid = penetration < depth_thickness;

            if (distance < 0.0 && valid) {
                ref_max_t = mid_t;
                max_penetration = penetration;
            } else {
                ref_min_t = mid_t;
            }
        }

        result.hit_t = ref_max_t;
    } else {
        result.hit_t = min_t;
    }

    if (intersected) {
        result.hit = true;
        float3 hit_ws = start_ws + ray_dir_ws * result.hit_t;
        float4 hit_vs4 = mul(view_matrix, float4(hit_ws, 1.0));
        float4 hit_cs4 = mul(proj_matrix, hit_vs4);
        float3 hit_ndc = hit_cs4.xyz / hit_cs4.w;
        result.hit_uv = hit_ndc.xy * 0.5 + 0.5;
        result.hit_penetration = max_penetration;
        result.hit_penetration_frac = saturate(max_penetration / depth_thickness);
    }

    return result;
}

// ============================================================================
// SSR (Screen Space Reflections) Convenience Function
// ============================================================================

DepthRayMarchResult raymarch_ssr(
    float3 ray_start_cs,
    float3 reflection_dir_ws,
    float4x4 view_matrix,
    float4x4 proj_matrix,
    Texture2D<float> depth_tex,
    float2 depth_tex_size,
    SamplerState linear_sampler,
    SamplerState point_sampler,
    float jitter,
    float roughness
) {
    // Transform reflection direction to clip space
    float4 dir_clip = mul(proj_matrix, mul(view_matrix, float4(reflection_dir_ws, 0.0)));
    
    // End point in clip space
    float4 end_clip = float4(ray_start_cs, 1.0) + dir_clip;
    end_clip /= (end_clip.w >= 0 ? 1 : -1) * max(1e-10, abs(end_clip.w));
    
    float3 ray_end_cs = end_clip.xyz;
    
    // Clip to frustum (infinite ray)
    clip_ray_to_frustum(ray_start_cs, ray_end_cs, true);
    
    // Set up ray march parameters (more steps for SSR quality)
    DepthRayMarch params = DepthRayMarch_create(depth_tex_size);
    params.linear_steps = 16;
    params.bisection_steps = 4;
    params.use_secant = true;
    params.depth_thickness = 0.25;
    params.march_behind_surfaces = false;
    params.jitter = jitter;
    params.ray_start_cs = ray_start_cs;
    params.ray_end_cs = ray_end_cs;
    
    // Adjust step count based on roughness (rough = fewer steps needed)
    if (roughness > 0.5) {
        params.linear_steps = 8;
        params.bisection_steps = 2;
    }
    
    return raymarch_depth(params, depth_tex, linear_sampler, point_sampler);
}

#endif // RAYMARCH_HLSL
