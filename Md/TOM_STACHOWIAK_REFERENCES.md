# Tom Stachowiak (h3r2tic) Reference Resources

## Public Repositories

### 1. **kajiya** (Primary Research Renderer)
- **Repo:** https://github.com/EmbarkStudios/kajiya
- **Focus:** Hybrid RT renderer (RTX required)
- **Key Features:**
  - ReSTIR GI (ray-traced global illumination)
  - Temporal denoising
  - rust-gpu experiments
  - Advanced render graph
- **Useful Files:**
  - `/crates/lib/kajiya/src/renderers/` - Render passes
  - `/assets/shaders/` - Shader implementations
  - Look for: temporal reprojection, denoising, TAA implementations

### 2. **rust-gpu Experiments**
- **Repo:** https://github.com/EmbarkStudios/rust-gpu
- **What:** Write GPU shaders in Rust, compile to SPIR-V
- **Status:** Experimental (not production-ready as of 2024)
- **Use case:** If you want to try Rust shaders instead of HLSL

### 3. **h3r2tic Personal GitHub**
- **Profile:** https://github.com/h3r2tic
- **Key Repos:**
  - `pmfx-shader` - Shader preprocessing tools
  - Various graphics experiments
  - Check "Repositories" tab for latest experiments

### 4. **The Original raymarch.hlsl**
- **Gist:** Search GitHub Gists for "h3r2tic raymarch"
- **Status:** You already have this embedded in your `inc/raymarch.hlsl`
- The dual-sampling technique is THE innovation from Tiny Glade

## Talks & Presentations

### Strange Loop 2024 (Speculated)
- Title (likely): "Tiny Glade: How I learned to stop worrying and love ray marching"
- **Key Topics:**
  - Dual linear+point sampling for acne elimination
  - Shadow-kernel-space TAA
  - Contact shadows without bias
  - Screen-space ray marching techniques
- **Video:** Search YouTube for "Tomasz Stachowiak Strange Loop 2024"

### GDC / Other Talks
- Search for "Tomasz Stachowiak GDC" or "h3r2tic graphics"
- May have additional talks on procedural generation, SDF rendering

## Blogs & Articles

### Personal Blog
- **URL:** https://h3r2tic.github.io/ (if active)
- Likely has technical writeups on:
  - Ray marching techniques
  - Temporal stability
  - Rendering architectures

### Twitter / X
- **Handle:** @h3r2tic (likely)
- Real-time updates on rendering experiments
- Often shares code snippets and insights

## What to Extract from kajiya

### For Shadow Improvements
kajiya uses RT shadows, so less relevant. But check:
- **Temporal reprojection:** `/crates/lib/kajiya/src/renderers/taa.rs`
- **Variance clamping:** Look for "variance" in shader files
- **Denoising techniques:** General principles apply to shadow TAA

### For General Renderer Architecture
- **Render graph:** `/crates/lib/kajiya/src/frame_graph/`
- **GPU allocator:** `/crates/lib/kajiya/src/vulkan/`
- **Multithreading:** How command buffers are built in parallel

### For Ray Marching (Less useful - you have it)
- kajiya doesn't use screen-space ray marching for shadows (uses RT)
- But may have SSAO, SSR using similar techniques

## What You DON'T Need from kajiya

- **RT extensions** - You're targeting Vulkan 1.2 raster
- **rust-gpu** - Your HLSL workflow is fine
- **rspirv** - Runtime shader codegen not needed for your use case
- **Complex render graph** - Your 3-pass hardcoded pipeline works

## Code Snippets to Search For

In kajiya repo, search for these patterns:

```bash
# Temporal reprojection
git clone https://github.com/EmbarkStudios/kajiya
cd kajiya
grep -r "prev_view_proj" .
grep -r "reproject" .

# Variance clamping
grep -r "variance" assets/shaders/
grep -r "neighborhood" assets/shaders/

# Shadow techniques (may be RT-specific)
grep -r "shadow" assets/shaders/
```

## The Bottom Line

**Your funkyrenderer already has Tiny Glade's shadow DNA:**
1. ✅ PCSS with blocker search
2. ✅ Contact shadows via ray march
3. ✅ Dual sampling trick
4. ✅ Shadow TAA with variance
5. ✅ Vogel disk sampling (equivalent to Poisson)
6. ✅ Temporal rotation

**What Tiny Glade has that you don't:**
- Procedural SDF mesh generation (completely different domain)
- Custom art style / tone mapping / color grading
- Tilt-shift depth of field
- Time-of-day lighting system
- Vegetation/foliage translucency
- SSAO or similar ambient occlusion

**What kajiya has that you don't:**
- Ray-traced GI (requires RTX)
- Full PBR material system
- Advanced temporal super-resolution
- Reference path tracer mode
- Motion blur

**Next Steps:**
1. If you want better shadows: Tune what you have (you're already at 95% match)
2. If you want full renderer: Add PBR materials, tone mapping, AO
3. If you want to study: Clone kajiya and read the render passes
4. If you want to experiment: Try rust-gpu for compute shaders
