//! Darkness over what the player doesn't see.

use bevy::{
    asset::{RenderAssetUsages, embedded_asset},
    image::ImageSampler,
    light::NotShadowCaster,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::render_resource::{
        AsBindGroup, CompareFunction, Extent3d, RenderPipelineDescriptor, ShaderType,
        SpecializedMeshPipelineError, TextureDimension, TextureFormat,
    },
    shader::ShaderRef,
};
use cairnhold_sim::{Cell, Map, View, Visibility};

use crate::{
    Match,
    loading::{MakeWorld, world_made},
    terrain::drawn_height,
};

/// How dark explored ground is that isn't in sight.
const EXPLORED: f32 = 0.64;
/// How fast it lifts and falls. Most of it happens in a second divided by this.
const FADE: f32 = 5.0;

#[derive(Clone, Copy, Debug, ShaderType)]
struct Area {
    size: Vec2,
    low: f32,
    span: f32,
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
struct FogMaterial {
    #[texture(0)]
    #[sampler(1)]
    cells: Handle<Image>,
    #[uniform(2)]
    area: Area,
}

impl Material for FogMaterial {
    fn fragment_shader() -> ShaderRef {
        crate::terrain::embedded("fog.wesl")
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    /// Puts it after everything else that is transparent.
    fn depth_bias(&self) -> f32 {
        1.0e6
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if let Some(depth) = &mut descriptor.depth_stencil {
            // Over things in front of it too.
            depth.depth_compare = Some(CompareFunction::Always);
        }
        Ok(())
    }
}

#[derive(Resource)]
struct Fog {
    image: Handle<Image>,
    material: Handle<FogMaterial>,
    /// How dark each cell is drawn, from 0 to 1.
    dark: Vec<f32>,
}

pub struct FogPlugin;

impl Plugin for FogPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "fog.wesl");
        app.add_plugins(MaterialPlugin::<FogMaterial>::default())
            .add_systems(MakeWorld, spawn)
            .add_systems(Update, fade.run_if(world_made));
    }
}

pub fn cells(map: &Map) -> impl Iterator<Item = Cell> + use<> {
    let (width, height) = (map.width(), map.height());
    (0..height).flat_map(move |y| (0..width).map(move |x| Cell::new(x, y)))
}

pub fn darkness(view: View, cell: Cell) -> f32 {
    match view.visibility(cell) {
        Visibility::Hidden => 1.0,
        Visibility::Explored => EXPLORED,
        Visibility::Visible => 0.0,
    }
}

fn byte(share: f32) -> u8 {
    (share.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn spawn(
    mut commands: Commands,
    current: Res<Match>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<FogMaterial>>,
) {
    let (map, view) = (current.0.map(), current.view());
    let dark: Vec<f32> = cells(map).map(|cell| darkness(view, cell)).collect();
    let heights: Vec<f32> = cells(map)
        .map(|cell| cell.center())
        .map(|middle| drawn_height(map, middle.x.to_f32(), middle.y.to_f32()))
        .collect();
    let low = heights.iter().copied().fold(f32::MAX, f32::min);
    let span = heights.iter().copied().fold(f32::MIN, f32::max) - low;
    // Not zero on flat ground.
    let span = span.max(1.0);
    let data = dark
        .iter()
        .zip(&heights)
        .flat_map(|(&dark, height)| [byte(dark), byte((height - low) / span), 0, 255])
        .collect();
    let extent = Extent3d {
        width: map.width() as u32,
        height: map.height() as u32,
        depth_or_array_layers: 1,
    };
    let mut image = Image::new(
        extent,
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    // Beyond the map it is as at the edge.
    image.sampler = ImageSampler::linear();
    let image = images.add(image);
    let size = Vec2::new(map.size().x.to_f32(), map.size().y.to_f32());
    let material = materials.add(FogMaterial {
        cells: image.clone(),
        area: Area { size, low, span },
    });
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(3000.0, 3000.0))),
        MeshMaterial3d(material.clone()),
        Transform::from_xyz(size.x / 2.0, 2.0, -size.y / 2.0),
        NotShadowCaster,
    ));
    commands.insert_resource(Fog {
        image,
        material,
        dark,
    });
}

/// Moves the darkness towards what the player sees now.
fn fade(
    time: Res<Time<Real>>,
    current: Res<Match>,
    mut fog: ResMut<Fog>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<FogMaterial>>,
) {
    let view = current.view();
    let share = 1.0 - (-FADE * time.delta_secs()).exp();
    let mut changed = Vec::new();
    for (i, cell) in cells(current.0.map()).enumerate() {
        let wanted = darkness(view, cell);
        let now = fog.dark[i];
        if now != wanted {
            let next = now + (wanted - now) * share;
            let next = if (next - wanted).abs() < 0.004 {
                wanted
            } else {
                next
            };
            fog.dark[i] = next;
            changed.push((i, byte(next)));
        }
    }
    if changed.is_empty() {
        return;
    }
    if let Some(mut image) = images.get_mut(&fog.image)
        && let Some(data) = &mut image.data
    {
        for (i, dark) in changed {
            data[i * 4] = dark;
        }
    }
    // The material must take up the new texture.
    if let Some(mut material) = materials.get_mut(&fog.material) {
        material.cells = fog.image.clone();
    }
}
