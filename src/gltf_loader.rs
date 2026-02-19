use std::path::Path;

/// Vertex layout matching the HLSL shaders (pos, color, normal, texcoord)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub color: [f32; 3],
    pub normal: [f32; 3],
    pub tex_coord: [f32; 2],
}

pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

pub struct ImageData {
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

pub struct BoundingBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

pub struct GltfModel {
    pub meshes: Vec<Mesh>,
    pub images: Vec<ImageData>,
    pub bounds: BoundingBox,
}

impl GltfModel {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let path_ref = path.as_ref();
        println!("  Loading: {:?}", path_ref);

        let (document, buffers, raw_images) = gltf::import(path_ref)?;

        let mut meshes = Vec::new();
        let mut bbox_min = [f32::MAX; 3];
        let mut bbox_max = [f32::MIN; 3];

        for mesh in document.meshes() {
            for primitive in mesh.primitives() {
                let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));

                let positions: Vec<[f32; 3]> = reader
                    .read_positions()
                    .ok_or("Missing positions")?
                    .collect();

                for p in &positions {
                    for i in 0..3 {
                        bbox_min[i] = bbox_min[i].min(p[i]);
                        bbox_max[i] = bbox_max[i].max(p[i]);
                    }
                }

                let normals: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|n| n.collect())
                    .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);

                let tex_coords: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|tc| tc.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

                let colors: Vec<[f32; 3]> = reader
                    .read_colors(0)
                    .map(|c| c.into_rgb_f32().collect())
                    .unwrap_or_else(|| vec![[1.0, 1.0, 1.0]; positions.len()]);

                let indices: Vec<u32> = reader
                    .read_indices()
                    .ok_or("Missing indices")?
                    .into_u32()
                    .collect();

                let vertices: Vec<Vertex> = (0..positions.len())
                    .map(|i| Vertex {
                        pos: positions[i],
                        color: colors[i],
                        normal: normals[i],
                        tex_coord: tex_coords[i],
                    })
                    .collect();

                println!(
                    "  Mesh: {} verts, {} indices",
                    vertices.len(),
                    indices.len()
                );
                meshes.push(Mesh { vertices, indices });
            }
        }

        // Convert glTF images to RGBA8
        let mut images = Vec::new();
        for img in &raw_images {
            let rgba_pixels = match img.format {
                gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
                gltf::image::Format::R8G8B8 => {
                    let mut rgba = Vec::with_capacity(img.pixels.len() / 3 * 4);
                    for chunk in img.pixels.chunks(3) {
                        rgba.push(chunk[0]);
                        rgba.push(chunk[1]);
                        rgba.push(chunk[2]);
                        rgba.push(255);
                    }
                    rgba
                }
                _ => {
                    println!("  Skipping image with unsupported format");
                    continue;
                }
            };
            println!("  Texture: {}x{}", img.width, img.height);
            images.push(ImageData {
                pixels: rgba_pixels,
                width: img.width,
                height: img.height,
            });
        }

        let bounds = BoundingBox {
            min: bbox_min,
            max: bbox_max,
        };
        println!(
            "  AABB: [{:.1}, {:.1}, {:.1}] — [{:.1}, {:.1}, {:.1}]",
            bbox_min[0], bbox_min[1], bbox_min[2],
            bbox_max[0], bbox_max[1], bbox_max[2],
        );

        Ok(GltfModel { meshes, images, bounds })
    }
}

// ============================================================================
// Procedural primitives
// ============================================================================

/// Generate a unit cube centered at origin (side length = 1).
/// Each face has its own vertices so normals are correct (hard edges).
pub fn generate_cube() -> GltfModel {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // Six faces: +X, -X, +Y, -Y, +Z, -Z
    let faces: &[([f32; 3], [[f32; 3]; 4])] = &[
        // normal,  4 corner positions (CCW from outside)
        ([1.0, 0.0, 0.0], [
            [0.5, -0.5,  0.5], [0.5, -0.5, -0.5],
            [0.5,  0.5, -0.5], [0.5,  0.5,  0.5],
        ]),
        ([-1.0, 0.0, 0.0], [
            [-0.5, -0.5, -0.5], [-0.5, -0.5,  0.5],
            [-0.5,  0.5,  0.5], [-0.5,  0.5, -0.5],
        ]),
        ([0.0, 1.0, 0.0], [
            [-0.5, 0.5,  0.5], [ 0.5, 0.5,  0.5],
            [ 0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        ]),
        ([0.0, -1.0, 0.0], [
            [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5],
            [ 0.5, -0.5,  0.5], [-0.5, -0.5,  0.5],
        ]),
        ([0.0, 0.0, 1.0], [
            [-0.5, -0.5, 0.5], [ 0.5, -0.5, 0.5],
            [ 0.5,  0.5, 0.5], [-0.5,  0.5, 0.5],
        ]),
        ([0.0, 0.0, -1.0], [
            [ 0.5, -0.5, -0.5], [-0.5, -0.5, -0.5],
            [-0.5,  0.5, -0.5], [ 0.5,  0.5, -0.5],
        ]),
    ];

    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        for (i, pos) in corners.iter().enumerate() {
            let u = if i == 1 || i == 2 { 1.0 } else { 0.0 };
            let v = if i == 2 || i == 3 { 1.0 } else { 0.0 };
            vertices.push(Vertex {
                pos: *pos,
                color: [1.0, 0.6, 0.1], // orange
                normal: *normal,
                tex_coord: [u, v],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    GltfModel {
        meshes: vec![Mesh { vertices, indices }],
        images: Vec::new(),
        bounds: BoundingBox {
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
        },
    }
}

/// Generate a UV sphere centered at origin with radius 0.5.
pub fn generate_sphere(stacks: u32, slices: u32) -> GltfModel {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for stack in 0..=stacks {
        let phi = std::f32::consts::PI * stack as f32 / stacks as f32;
        let y = 0.5 * phi.cos();
        let r = 0.5 * phi.sin();
        let v = stack as f32 / stacks as f32;

        for slice in 0..=slices {
            let theta = 2.0 * std::f32::consts::PI * slice as f32 / slices as f32;
            let x = r * theta.cos();
            let z = r * theta.sin();
            let u = slice as f32 / slices as f32;

            let nx = phi.sin() * theta.cos();
            let ny = phi.cos();
            let nz = phi.sin() * theta.sin();

            vertices.push(Vertex {
                pos: [x, y, z],
                color: [1.0, 0.6, 0.1], // orange
                normal: [nx, ny, nz],
                tex_coord: [u, v],
            });
        }
    }

    let row_len = slices + 1;
    for stack in 0..stacks {
        for slice in 0..slices {
            let a = stack * row_len + slice;
            let b = a + 1;
            let c = a + row_len;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    GltfModel {
        meshes: vec![Mesh { vertices, indices }],
        images: Vec::new(),
        bounds: BoundingBox {
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
        },
    }
}
