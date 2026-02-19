// main.frag.hlsl - glTF lighting + Tiny-Glade-style CSM shadows (PCF/PCSS)
// This shader expects the Rust side to bind:
// - set=0 binding=0: FrameConstants UBO (see inc/frame_constants.hlsl)
// - set=0 binding=1: albedo texture (SAMPLED_IMAGE)
// - set=0 binding=2: albedo sampler (SAMPLER)
// - set=0 binding=3: shadow map array (SAMPLED_IMAGE, view type 2D_ARRAY)
// - set=0 binding=4: shadow comparison sampler (SAMPLER with compareEnable)
// - set=0 binding=5: shadow depth sampler (SAMPLER, non-compare; typically point)
// - set=0 binding=6: scene reciprocal depth (SAMPLED_IMAGE, R32_SFLOAT)
// - set=0 binding=7: scene depth linear sampler (SAMPLER)
// - set=0 binding=8: scene depth nearest sampler (SAMPLER)

#include "inc/frame_constants.hlsl"
#include "inc/noise.hlsl"
#include "inc/raymarch.hlsl"

// Push constants - must match Rust PushConstants
struct PushConstants {
    float4x4 model;
    int use_texture;
    int3 _pad;
};

[[vk::push_constant]]
PushConstants pc;

// Textures and samplers - Set 0
[[vk::binding(1, 0)]]
Texture2D<float4> albedo_texture : register(t1, space0);
[[vk::binding(2, 0)]]
SamplerState albedo_sampler : register(s2, space0);

[[vk::binding(3, 0)]]
Texture2DArray<float> shadow_map : register(t3, space0);
[[vk::binding(4, 0)]]
SamplerComparisonState shadow_sampler : register(s4, space0);
[[vk::binding(5, 0)]]
SamplerState shadow_depth_sampler : register(s5, space0);

[[vk::binding(6, 0)]]
Texture2D<float> scene_depth_rcp : register(t6, space0);
[[vk::binding(7, 0)]]
SamplerState depth_sampler_linear : register(s7, space0);
[[vk::binding(8, 0)]]
SamplerState depth_sampler_nearest : register(s8, space0);

// Shadow TAA history (ping-pong)
[[vk::binding(9, 0)]]
Texture2D<float2> shadow_history_read : register(t9, space0);
[[vk::binding(10, 0)]]
SamplerState shadow_history_sampler : register(s10, space0);
[[vk::binding(11, 0)]]
RWTexture2D<float2> shadow_history_write : register(u11, space0);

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

struct ShadowResult {
    float value;                    // Final shadow value (0=shadow, 1=lit)
    float m1;                       // Mean (unused for now)
    float m2;                       // Mean squared (unused for now)
    float kernel_radius_texels;     // PCF/PCSS kernel radius
};

float compute_contact_shadow(float3 world_pos, float3 normal_ws, float3 light_dir, float2 screen_pos) {
    if (!is_contact_shadows_enabled()) {
        return 1.0;
    }

    float NdotL = dot(normal_ws, light_dir);
    if (NdotL <= 0.0) {
        return 1.0;
    }

    // Contact shadows add micro-detail at edges/silhouettes.
    // Near the shadow terminator (low NdotL), smooth curved surfaces have
    // no micro-detail — the terminator is just diffuse falloff.
    // Fade out contact shadows there to prevent self-intersection artifacts.
    // Wide fade range (up to 0.5) ensures the hairy band is fully eliminated.
    float terminator_fade = smoothstep(0.15, 0.5, NdotL);
    if (terminator_fade < 0.01) {
        return 1.0;
    }

    float max_dist = max(get_contact_shadow_max_distance(), 0.0);
    uint steps = max(get_contact_shadow_steps(), 1u);
    // Increase thickness to avoid self-intersection on curved surfaces
    float thickness = max(get_contact_shadow_thickness(), 0.002);

    float jitter = interleaved_gradient_noise_animated(screen_pos, get_frame_index());

    // The library function already applies a normal offset internally,
    // so we pass the original world_pos (no double-offset).

    // Reuse the library raymarch implementation, but in view-depth space (compatible with our
    // reciprocal view-depth prepass buffer).
    DepthRayMarchResult r = raymarch_contact_shadow_viewdepth_rcp(
        world_pos,
        normal_ws,
        light_dir,
        max_dist,
        frame.view,
        frame.proj,
        scene_depth_rcp,
        depth_sampler_linear,
        depth_sampler_nearest,
        jitter,
        steps,
        4u,
        thickness
    );

    if (!r.hit) {
        return 1.0;
    }

    // Weight shadow by hit distance (far hits = weaker) and penetration depth
    float strength = 1.0 - smoothstep(0.0, 0.7, r.hit_t);
    float penetration_fade = 1.0 - smoothstep(0.0, 1.0, r.hit_penetration_frac);

    float shadow_amount = strength * penetration_fade * terminator_fade * 0.9;
    return 1.0 - shadow_amount;
}

// ============================================================================
// Cascade Selection
// ============================================================================

/// Fade shadow to 1.0 (fully lit) near the last cascade's far boundary.
/// This prevents hard shadow cutoff at cam_far.
float shadow_cascade_fade(float view_depth) {
    float cascade_far = frame.cascade_splits.w;  // last cascade split = cam_far
    // Start fading at 90% of the last cascade's range
    float fade_start = cascade_far * 0.90;
    return 1.0 - smoothstep(fade_start, cascade_far, view_depth);
}

int select_cascade(float view_depth) {
    if (view_depth < frame.cascade_splits.x) return 0;
    if (view_depth < frame.cascade_splits.y) return 1;
    if (view_depth < frame.cascade_splits.z) return 2;
    return 3;
}

void select_cascade_blend(float view_depth, out int c0, out int c1, out float t) {
    float s0 = frame.cascade_splits.x;
    float s1 = frame.cascade_splits.y;
    float s2 = frame.cascade_splits.z;

    float f0 = max(0.10 * s0, 0.5);
    float f1 = max(0.10 * s1, 0.5);
    float f2 = max(0.10 * s2, 0.5);

    if (view_depth > s0 - f0 && view_depth < s0 + f0) {
        c0 = 0; c1 = 1;
        t = smoothstep(s0 - f0, s0 + f0, view_depth);
        return;
    }
    if (view_depth > s1 - f1 && view_depth < s1 + f1) {
        c0 = 1; c1 = 2;
        t = smoothstep(s1 - f1, s1 + f1, view_depth);
        return;
    }
    if (view_depth > s2 - f2 && view_depth < s2 + f2) {
        c0 = 2; c1 = 3;
        t = smoothstep(s2 - f2, s2 + f2, view_depth);
        return;
    }

    c0 = select_cascade(view_depth);
    c1 = c0;
    t = 0.0;
}

// ============================================================================
// Normal-Mapped Shadow Bias Helper
// ============================================================================
// When normal maps are added, call this instead of using the vertex normal
// directly for shadow bias. It computes a bias that accounts for the
// difference between the geometric (vertex) normal and the shading (normal-
// mapped) normal so that bump-mapped flat surfaces don't self-shadow.
//
// Usage (future): float3 biased_pos = apply_normal_map_shadow_bias(
//     world_pos, geom_normal, shading_normal, light_dir, cascade_scale);

float3 apply_normal_map_shadow_bias(
    float3 world_pos,
    float3 geom_normal,
    float3 shading_normal,
    float3 light_dir,
    float cascade_scale
) {
    float NdotL_geom = max(dot(geom_normal, light_dir), 0.05);
    float NdotL_shade = max(dot(shading_normal, light_dir), 0.05);

    // Base normal bias along the shading normal
    float base_bias = 0.004 * (1.0 - NdotL_shade) * cascade_scale;

    // Extra bias for large divergence between geometric and shading normals.
    // This prevents false self-shadowing on flat geometry with heavy bump.
    float normal_divergence = 1.0 - saturate(dot(geom_normal, shading_normal));
    float divergence_bias = 0.006 * normal_divergence * cascade_scale;

    return world_pos + shading_normal * (base_bias + divergence_bias);
}

// ============================================================================
// PCSS Blocker Search
// ============================================================================

float find_blocker_depth(
    int cascade_index,
    float2 uv,
    float receiver_depth,
    float search_radius,
    float2 texel_size,
    float phi
) {
    float blocker_sum = 0.0;
    float blocker_count = 0.0;
    const int BLOCKER_SAMPLES = 16;

    [unroll]
    for (int i = 0; i < BLOCKER_SAMPLES; i++) {
        float2 offset = vogel_disk_sample(i, BLOCKER_SAMPLES, phi) * search_radius * texel_size;
        float depth = shadow_map.SampleLevel(
            shadow_depth_sampler,
            float3(uv + offset, float(cascade_index)),
            0
        );
        if (depth < receiver_depth) {
            blocker_sum += depth;
            blocker_count += 1.0;
        }
    }

    return (blocker_count > 0.0) ? (blocker_sum / blocker_count) : -1.0;
}

// ============================================================================
// PCSS with Contact Hardening
// ============================================================================

ShadowResult shadow_pcss(
    int cascade_index,
    float3 world_pos,
    float3 normal_ws,
    float NdotL,
    float2 screen_pos
) {
    ShadowResult result;
    result.value = 1.0;
    result.m1 = 1.0;
    result.m2 = 1.0;
    result.kernel_radius_texels = 0.0;

    // --- Project to light space with generous normal offset ---
    // Tiny Glade approach: shadow maps handle MACRO structure only.
    // Moderate normal offset eliminates self-shadow without excessive peter-panning.
    // Contact ray march recovers edge detail.
    float cascade_scale = 1.0 + float(cascade_index) * 0.5;
    float3 light_dir = get_light_dir();
    float normal_offset = 0.008 * cascade_scale;
    // Small light-direction push to clear shadow map edge on flat geometry (cubes)
    float NdotL_safe = max(NdotL, 0.001);
    float light_bias = normal_offset * saturate((1.0 - NdotL_safe) / NdotL_safe);
    light_bias = min(light_bias, 0.02 * cascade_scale);
    float3 biased_pos = world_pos + normal_ws * normal_offset + light_dir * light_bias;

    float4 light_clip = mul(frame.light_view_proj[cascade_index], float4(biased_pos, 1.0));
    float3 proj = light_clip.xyz / light_clip.w;
    float2 uv = proj.xy * 0.5 + 0.5;
    float receiver_depth = proj.z;

    if (any(uv < 0.0) || any(uv > 1.0))
        return result;

    float2 texel_size = frame.shadow_map_size.zw;
    float light_size = get_shadow_softness() * 2.0;

    // Shared rotation angle for this pixel
    float phi = shadow_frame_phi(screen_pos, get_frame_index(), false);

    // --- Blocker search ---
    float blocker_depth = find_blocker_depth(
        cascade_index, uv, receiver_depth, light_size, texel_size, phi);

    if (blocker_depth < 0.0) {
        // No blocker found — fully lit (single center tap as safety)
        float c = shadow_map.SampleCmpLevelZero(
            shadow_sampler, float3(uv, float(cascade_index)), receiver_depth);
        result.value = c;
        result.m1 = c;
        result.m2 = c;
        return result;
    }

    // --- Compute penumbra width ---
    float penumbra = (receiver_depth - blocker_depth) / max(blocker_depth, 1e-6);
    float filter_radius = clamp(penumbra * light_size, 2.0, light_size * 3.0);

    // --- PCF filtering ---
    const int PCF_SAMPLES = 32;
    float shadow_sum = 0.0;
    float shadow_sum2 = 0.0;

    [unroll]
    for (int i = 0; i < PCF_SAMPLES; i++) {
        float2 offset = vogel_disk_sample(i, PCF_SAMPLES, phi) * filter_radius * texel_size;
        float s = shadow_map.SampleCmpLevelZero(
            shadow_sampler,
            float3(uv + offset, float(cascade_index)),
            receiver_depth
        );
        shadow_sum += s;
        shadow_sum2 += s * s;
    }

    result.m1 = shadow_sum / float(PCF_SAMPLES);
    result.m2 = shadow_sum2 / float(PCF_SAMPLES);
    result.value = result.m1;
    result.kernel_radius_texels = filter_radius;
    return result;
}

// ============================================================================
// Standard PCF
// ============================================================================

ShadowResult shadow_pcf(
    int cascade_index,
    float3 world_pos,
    float3 normal_ws,
    float NdotL,
    float2 screen_pos
) {
    ShadowResult result;
    result.value = 1.0;
    result.m1 = 1.0;
    result.m2 = 1.0;
    result.kernel_radius_texels = 1.0;

    // Tiny Glade approach: moderate normal offset for macro-only shadow maps.
    // Contact ray march recovers edge detail.
    float cascade_scale = 1.0 + float(cascade_index) * 0.5;
    float3 light_dir = get_light_dir();
    float normal_offset = 0.008 * cascade_scale;
    float NdotL_safe = max(NdotL, 0.001);
    float light_bias = normal_offset * saturate((1.0 - NdotL_safe) / NdotL_safe);
    light_bias = min(light_bias, 0.02 * cascade_scale);
    float3 biased_pos = world_pos + normal_ws * normal_offset + light_dir * light_bias;

    float4 light_clip = mul(frame.light_view_proj[cascade_index], float4(biased_pos, 1.0));
    float3 proj = light_clip.xyz / light_clip.w;
    float2 uv = proj.xy * 0.5 + 0.5;
    float receiver_depth = proj.z;

    if (any(uv < 0.0) || any(uv > 1.0))
        return result;

    float2 texel_size = frame.shadow_map_size.zw;
    float radius_texels = max(get_shadow_softness(), 2.0);

    float phi = shadow_frame_phi(screen_pos, get_frame_index(), false);
    const int TAP_COUNT = 16;
    float sum = 0.0;
    float sum2 = 0.0;

    [unroll]
    for (int i = 0; i < TAP_COUNT; i++) {
        float2 offset = vogel_disk_sample(i, TAP_COUNT, phi) * radius_texels * texel_size;
        float s = shadow_map.SampleCmpLevelZero(
            shadow_sampler,
            float3(uv + offset, float(cascade_index)),
            receiver_depth
        );
        sum += s;
        sum2 += s * s;
    }

    result.m1 = sum / float(TAP_COUNT);
    result.m2 = sum2 / float(TAP_COUNT);
    result.value = result.m1;
    result.kernel_radius_texels = radius_texels;
    return result;
}

ShadowResult compute_shadow(
    int cascade_index,
    float3 world_pos,
    float3 normal_ws,
    float NdotL,
    float2 screen_pos
) {
    if (is_pcss_enabled()) {
        return shadow_pcss(cascade_index, world_pos, normal_ws, NdotL, screen_pos);
    }
    return shadow_pcf(cascade_index, world_pos, normal_ws, NdotL, screen_pos);
}

ShadowResult mix_shadow_result(ShadowResult a, ShadowResult b, float t) {
    ShadowResult r;
    r.value = lerp(a.value, b.value, t);
    r.m1 = lerp(a.m1, b.m1, t);
    r.m2 = lerp(a.m2, b.m2, t);
    r.kernel_radius_texels = lerp(a.kernel_radius_texels, b.kernel_radius_texels, t);
    return r;
}

// ============================================================================
// Shadow TAA (Temporal Anti-Aliasing)
// ============================================================================

float apply_shadow_taa(
    ShadowResult current,
    float3 world_pos,
    float4 clip_pos,
    float4 prev_clip_pos,
    float2 screen_pos,
    float2 screen_size
) {
    float current_shadow = current.value;
    float out_shadow = current_shadow;
    
    // Store current-frame depth for next frame's disocclusion rejection
    float ndc_depth = (clip_pos.w != 0.0) ? (clip_pos.z / clip_pos.w) : 1.0;
    ndc_depth = saturate(ndc_depth);
    
    if (is_shadow_taa_enabled()) {
        float2 current_uv = screen_pos / screen_size;
        
        if (prev_clip_pos.w > 0.0) {
            float3 prev_ndc = prev_clip_pos.xyz / prev_clip_pos.w;
            float2 prev_uv = prev_ndc.xy * 0.5 + 0.5;
            
            bool in_bounds = all(prev_uv >= 0.0) && all(prev_uv <= 1.0) && 
                             prev_ndc.z >= 0.0 && prev_ndc.z <= 1.0;
            
            if (in_bounds) {
                float2 history = shadow_history_read.SampleLevel(shadow_history_sampler, prev_uv, 0);
                float history_shadow = history.x;
                float history_depth = history.y;
                
                // Disocclusion / mismatch rejection
                float motion = length(prev_uv - current_uv);
                float depth_delta = abs(history_depth - prev_ndc.z);
                
                bool disoccluded = motion > 0.05 || depth_delta > 0.05;
                
                if (disoccluded) {
                    out_shadow = current_shadow;
                    shadow_history_write[int2(screen_pos)] = float2(out_shadow, ndc_depth);
                    return out_shadow;
                }
                
                // Variance-based clamping (Tiny Glade shadow TAA)
                float variance = max(0.0, current.m2 - current.m1 * current.m1);
                float stdev = sqrt(variance) + 0.001;
                float softness = saturate(current.kernel_radius_texels / 8.0);
                
                float sigma = lerp(3.0, 1.5, softness);
                float lo = current.m1 - sigma * stdev;
                float hi = current.m1 + sigma * stdev;
                float history_clamped = clamp(history_shadow, lo, hi);
                
                float history_weight = lerp(0.92, 0.80, softness);
                out_shadow = lerp(current_shadow, history_clamped, history_weight);
            }
        }
    }
    
    shadow_history_write[int2(screen_pos)] = float2(out_shadow, ndc_depth);
    return out_shadow;
}

// ============================================================================
// Main Fragment Shader
// ============================================================================

float4 main(PSInput input) : SV_Target {
    float4 tex_color = (pc.use_texture != 0)
        ? albedo_texture.Sample(albedo_sampler, input.tex_coord)
        : float4(1.0, 1.0, 1.0, 1.0);

    float3 normal = normalize(input.normal);
    float3 light_dir = get_light_dir();
    float3 view_dir = normalize(get_camera_pos() - input.world_pos);

    float NdotL = dot(normal, light_dir);
    float diff = max(NdotL, 0.0);

    // Wrap diffuse: smooth terminator instead of hard cutoff
    float wrap = 0.5;
    float diff_wrap = saturate((NdotL + wrap) / ((1.0 + wrap) * (1.0 + wrap)));

    float shadow = 1.0;
    if (diff_wrap > 0.0) {
        int c0, c1;
        float t;
        select_cascade_blend(input.view_depth, c0, c1, t);

        float2 screen_pos = input.position.xy;
        ShadowResult s0 = compute_shadow(c0, input.world_pos, normal, max(NdotL, 0.0), screen_pos);

        if (t > 0.0 && c1 != c0) {
            ShadowResult s1 = compute_shadow(c1, input.world_pos, normal, max(NdotL, 0.0), screen_pos);
            s0 = mix_shadow_result(s0, s1, t);
        }

        shadow = s0.value;

        // Contact shadows
        float contact = compute_contact_shadow(input.world_pos, normal, light_dir, screen_pos);
        shadow = min(shadow, contact);

        // Shadow TAA: temporally accumulate and stabilize
        s0.value = shadow;
        uint2 hist_dims;
        shadow_history_write.GetDimensions(hist_dims.x, hist_dims.y);
        float2 screen_size = float2(hist_dims);
        shadow = apply_shadow_taa(
            s0,
            input.world_pos,
            input.clip_pos,
            input.prev_clip_pos,
            screen_pos,
            screen_size
        );

        // Fade shadows to fully-lit near the last cascade's far boundary
        // so they don't abruptly cut off at cam_far
        float fade = shadow_cascade_fade(input.view_depth);
        shadow = lerp(1.0, shadow, fade);
    }

    float3 base_color = tex_color.rgb * input.color;

    // Hemisphere ambient
    float3 sky_color = float3(0.45, 0.50, 0.65);
    float3 ground_color = float3(0.25, 0.22, 0.18);
    float hemi = normal.y * 0.5 + 0.5;
    float3 ambient = lerp(ground_color, sky_color, hemi) * base_color;

    // Directional diffuse with shadow
    float3 light_color = float3(1.4, 1.3, 1.1);
    float3 diffuse = light_color * diff_wrap * shadow * base_color;

    // Fill light: soft back-light
    float3 fill_light_dir = normalize(float3(-0.5, 0.3, -0.8));
    float fill_NdotL = dot(normal, fill_light_dir);
    float fill_wrap = saturate((fill_NdotL + 0.5) / 1.5);
    float3 fill = 0.20 * fill_wrap * base_color;

    // Rim light: brightens silhouette edges facing toward the light
    float rim = 1.0 - saturate(dot(normal, view_dir));
    rim = pow(rim, 3.0) * saturate(NdotL + 0.3) * 0.25;
    float3 rim_color = float3(0.9, 0.85, 0.7) * rim;

    float3 half_dir = normalize(light_dir + view_dir);
    float spec = pow(max(dot(normal, half_dir), 0.0), 32.0);
    float spec_factor = (pc.use_texture != 0) ? 1.0 : 0.0;
    float3 specular = float3(0.3, 0.3, 0.3) * spec * shadow * spec_factor;

    float3 result = ambient + diffuse + fill + rim_color + specular;
    return float4(result, tex_color.a);
}

#if 0
    int cascade_index,
    float3 world_pos,
    float3 normal_ws,
    float NdotL,
    float2 screen_pos
) {
    if (is_pcss_enabled()) {
        return shadow_pcss(cascade_index, world_pos, normal_ws, NdotL, screen_pos);
    } else {
        return shadow_pcf(cascade_index, world_pos, normal_ws, NdotL, screen_pos);
    }
}

ShadowResult mix_shadow_result(ShadowResult a, ShadowResult b, float t) {
    ShadowResult r;
    r.value = lerp(a.value, b.value, t);
    r.m1 = lerp(a.m1, b.m1, t);
    r.m2 = lerp(a.m2, b.m2, t);
    r.kernel_radius_texels = lerp(a.kernel_radius_texels, b.kernel_radius_texels, t);
    return r;
}

// ============================================================================
// Contact Shadows via Ray Marching (Tiny Glade Style)
// ============================================================================

float compute_contact_shadow(
    float3 world_pos,
    float3 normal,
    float3 light_dir,
    float2 screen_pos,
    float2 screen_size
) {
    // Skip backfaces
    float NdotL = dot(normal, light_dir);
    if (NdotL <= 0.0) {
        return 1.0;
    }
    
    // Offset start position to avoid self-intersection
    float3 start_pos = world_pos + normal * 0.01;
    
    // Trace distance (short range for contact shadows)
    float trace_distance = 2.0;
    
    // Animated jitter for TAA convergence
    float jitter = interleaved_gradient_noise_animated(
        screen_pos, get_frame_index());
    
    // Ray march using Tiny Glade dual-sampling technique
    // Pass both texture+sampler pairs for Vulkan combined image sampler compatibility
    DepthRayMarchResult raymarch_result = raymarch_contact_shadow(
        start_pos,
        light_dir,
        trace_distance,
        frame.view,
        frame.proj,
        scene_depth_linear,
        scene_depth_nearest,
        screen_size,
        depth_sampler_linear,
        depth_sampler_nearest,
        jitter
    );
    
    if (raymarch_result.hit) {
        // Soft falloff based on hit distance (closer hits = darker)
        float shadow_strength = 1.0 - smoothstep(0.0, 0.5, raymarch_result.hit_t);
        
        // Fade based on penetration (thin surfaces = softer shadow)
        float penetration_fade = 1.0 - smoothstep(0.0, 1.0, raymarch_result.hit_penetration_frac);
        
        return 1.0 - shadow_strength * penetration_fade * 0.9;
    }
    
    return 1.0;
}

// ============================================================================
// Main Fragment Shader
// ============================================================================

float4 main(PSInput input) : SV_Target {
    // Sample texture unless disabled
    float4 tex_color = (pc.use_texture != 0) 
        ? albedo_texture.Sample(albedo_sampler, input.tex_coord) 
        : float4(1.0, 1.0, 1.0, 1.0);
    
    float3 normal = normalize(input.normal);
    float3 light_dir = get_light_dir();
    float3 view_dir = normalize(get_camera_pos() - input.world_pos);
    
    // Directional light diffuse
    float NdotL = dot(normal, light_dir);
    float diff = max(NdotL, 0.0);
    
    // NOTE: Shadows are temporarily disabled in this shader while the Rust side
    // only binds UBO + albedo texture. Once shadow resources are wired up on the
    // Rust side, re-enable the Tiny Glade shadow pipeline.
    float shadow = 1.0;
    
    // Secondary fill light from opposite side
    float3 fill_light_dir = normalize(float3(-0.5, 0.3, -0.8));
    float fill_diff = max(dot(normal, fill_light_dir), 0.0) * 0.3;
    
    // Specular highlight (Blinn-Phong)
    float3 half_dir = normalize(light_dir + view_dir);
    float spec = pow(max(dot(normal, half_dir), 0.0), 32.0);
    
    // Combine lighting with texture
    float3 base_color = tex_color.rgb * input.color;

    float3 ambient = 0.25 * base_color;

#endif
