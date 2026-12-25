//! Puts meshes together from simple parts.

use std::f32::consts::{PI, TAU};

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

#[derive(Default)]
pub struct Builder {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    /// Make rounded parts from fewer triangles, for things seen from afar.
    pub coarse: bool,
}

impl Builder {
    pub fn vertex(&mut self, position: Vec3, normal: Vec3, uv: [f32; 2], color: Vec3) -> u32 {
        self.positions.push(position);
        self.normals.push(normal.normalize_or(Vec3::Y));
        self.uvs.push(uv);
        self.colors.push([color.x, color.y, color.z, 1.0]);
        self.positions.len() as u32 - 1
    }

    /// A flat square of leaves. `normal` is for lighting, not the way it faces.
    pub fn leaves(&mut self, center: Vec3, right: Vec3, up: Vec3, normal: Vec3, color: Vec3) {
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| {
            let uv = [x * 0.5 + 0.5, 0.5 - y * 0.5];
            self.vertex(center + right * x + up * y, normal, uv, color)
        });
        let [a, b, c, d] = corners;
        self.indices.extend([a, b, c, a, c, d]);
    }

    /// A tapering branch or trunk.
    pub fn limb(&mut self, from: Vec3, to: Vec3, thickness: [f32; 2], color: Vec3) {
        let sides = if self.coarse { 4 } else { 7 };
        let along = (to - from).normalize_or(Vec3::Y);
        let (right, forward) = along.any_orthonormal_pair();
        let first = self.positions.len() as u32;
        for i in 0..=sides {
            let angle = i as f32 / sides as f32 * TAU;
            let out = right * angle.cos() + forward * angle.sin();
            for (end, radius) in [(from, thickness[0]), (to, thickness[1])] {
                self.vertex(end + out * radius, out, [0.0, 0.0], color);
            }
        }
        for i in 0..sides {
            let a = first + i * 2;
            self.indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }

    /// A stretched ball, turned by `turn`.
    pub fn blob(&mut self, center: Vec3, size: Vec3, turn: Quat, color: Vec3) {
        let (around, rings) = if self.coarse { (6, 4) } else { (10, 6) };
        let first = self.positions.len() as u32;
        for ring in 0..=rings {
            let down = ring as f32 / rings as f32 * PI;
            for i in 0..=around {
                let angle = i as f32 / around as f32 * TAU;
                let out = Vec3::new(
                    down.sin() * angle.cos(),
                    down.cos(),
                    down.sin() * angle.sin(),
                );
                self.vertex(
                    center + turn * (out * size),
                    turn * (out / size),
                    [0.0, 0.0],
                    color,
                );
            }
        }
        for ring in 0..rings {
            for i in 0..around {
                let a = first + ring * (around + 1) + i;
                let b = a + around + 1;
                // At each pole, one of the two triangles would have no area.
                if ring > 0 {
                    self.indices.extend([a, a + 1, b]);
                }
                if ring < rings - 1 {
                    self.indices.extend([b, a + 1, b + 1]);
                }
            }
        }
    }

    /// A box. `half` is half its size each way.
    pub fn block(&mut self, center: Vec3, half: Vec3, turn: Quat, color: Vec3) {
        for (out, right) in [
            (Vec3::X, Vec3::Z),
            (Vec3::NEG_X, Vec3::Y),
            (Vec3::Y, Vec3::X),
            (Vec3::NEG_Y, Vec3::Z),
            (Vec3::Z, Vec3::Y),
            (Vec3::NEG_Z, Vec3::X),
        ] {
            let up = out.cross(right);
            let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
            let corners = corners.map(|(x, y)| center + turn * ((out + right * x + up * y) * half));
            self.face(&corners, color);
        }
    }

    /// A roof with its ridge from side to side. `size` is half its width, its height
    /// and half its depth. The ends are walls.
    pub fn gable(&mut self, at: Vec3, size: Vec3, color: Vec3, wall: Vec3) {
        const THICK: f32 = 0.14;
        let point = |x: f32, y: f32, z: f32| at + Vec3::new(x, y, z) * size;
        for side in [-1.0, 1.0] {
            let down = Vec3::Y * THICK;
            let slope = [
                point(-side, 0.0, side),
                point(side, 0.0, side),
                point(side, 1.0, 0.0),
                point(-side, 1.0, 0.0),
            ];
            self.face(&slope, color);
            let [a, b, c, d] = slope;
            self.face(&[b - down, a - down, d - down, c - down], color * 0.6);
            self.face(&[a - down, b - down, b, a], color * 0.8);
            let end = side * 0.92;
            let near = [
                point(end, 0.0, side),
                point(end, 0.0, -side),
                point(end, 0.98, 0.0),
            ];
            self.face(&near, wall);
        }
        self.face(
            &[
                point(-1.0, 0.0, 1.0),
                point(-1.0, 0.0, -1.0),
                point(1.0, 0.0, -1.0),
                point(1.0, 0.0, 1.0),
            ],
            color * 0.5,
        );
    }

    /// A flat shape with its corners counterclockwise, seen from outside.
    pub fn face(&mut self, corners: &[Vec3], color: Vec3) {
        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        let first = self.positions.len() as u32;
        for &corner in corners {
            self.vertex(corner, normal, [0.0, 0.0], color);
        }
        for i in 2..corners.len() as u32 {
            self.indices.extend([first, first + i - 1, first + i]);
        }
    }

    /// Every second square of leaves, larger to make up for the others.
    pub fn fewer_leaves(&self) -> Self {
        let mut fewer = Self::default();
        for corners in (0..self.positions.len()).step_by(8) {
            let square = corners..corners + 4;
            let center = self.positions[square.clone()].iter().sum::<Vec3>() / 4.0;
            let first = fewer.positions.len() as u32;
            for i in square {
                fewer
                    .positions
                    .push(center + (self.positions[i] - center) * 1.35);
                fewer.normals.push(self.normals[i]);
                fewer.uvs.push(self.uvs[i]);
                fewer.colors.push(self.colors[i]);
            }
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| first + i);
            fewer.indices.extend([a, b, c, a, c, d]);
        }
        fewer
    }

    pub fn build(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
        .with_inserted_indices(Indices::U32(self.indices))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fewer_leaves_keeps_every_second_square() {
        for (squares, kept) in [(4, 2), (5, 3)] {
            let mut builder = Builder::default();
            for i in 0..squares {
                let at = Vec3::X * i as f32;
                builder.leaves(at, Vec3::X, Vec3::Y, Vec3::Z, Vec3::ONE);
            }
            let fewer = builder.fewer_leaves();
            assert_eq!(fewer.positions.len(), kept * 4);
            assert_eq!(fewer.indices.len(), kept * 6);
        }
    }

    /// Triangles must face the same way as their normals, or they aren't drawn.
    #[test]
    fn parts_face_outwards() {
        for coarse in [false, true] {
            let mut builder = Builder {
                coarse,
                ..default()
            };
            let size = Vec3::new(1.0, 2.0, 0.5);
            builder.blob(Vec3::X, size, Quat::from_rotation_z(0.5), Vec3::ONE);
            builder.limb(Vec3::ZERO, Vec3::new(1.0, 3.0, 0.0), [0.3, 0.1], Vec3::ONE);
            for triangle in builder.indices.chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|i| builder.positions[triangle[i] as usize]);
                let across = (b - a).cross(c - a);
                assert!(across.length() > 1e-5, "no area: {a} {b} {c}");
                let normal = builder.normals[triangle[1] as usize];
                assert!(across.dot(normal) > 0.0, "faces inwards: {a} {b} {c}");
            }
        }
    }
}
