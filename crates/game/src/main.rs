//! The Cairnhold window: rendering, input and interface.

mod noise;
mod scenery;
mod screenshot;
mod terrain;

use bevy::{
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    pbr::{DistanceFog, FogFalloff},
    post_process::bloom::Bloom,
    prelude::*,
};
use cairnhold_sim::{Fx, Sim, TICKS_PER_SECOND};

use scenery::SceneryPlugin;
use screenshot::ScreenshotPlugin;
use terrain::{TerrainPlugin, to_world};

/// Colour of the far distance.
const HAZE: Color = Color::srgb(0.70, 0.76, 0.78);

/// The running match, advanced at a fixed rate whatever the frame rate.
#[derive(Resource)]
struct Match(Sim);

fn main() -> AppExit {
    let screenshot = match screenshot::path_from_args(std::env::args().skip(1)) {
        Ok(path) => path,
        Err(error) => {
            eprintln!("{error}\nusage: cairnhold-game [--screenshot FILE.png]");
            return AppExit::error();
        }
    };

    let mut app = App::new();
    if let Some(path) = screenshot {
        app.add_plugins((screenshot::windowless_plugins(), ScreenshotPlugin { path }));
    } else {
        app.add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Cairnhold".into(),
                resolution: (1280, 720).into(),
                ..default()
            }),
            ..default()
        }));
    }
    app.insert_resource(ClearColor(HAZE))
        .insert_resource(Time::<Fixed>::from_hz(f64::from(TICKS_PER_SECOND)))
        .insert_resource(Match(Sim::new(0)))
        .insert_resource(DirectionalLightShadowMap { size: 4096 })
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.62, 0.76, 1.0),
            brightness: 620.0,
            ..default()
        })
        .add_plugins((TerrainPlugin, SceneryPlugin))
        .add_systems(Startup, spawn_light_and_camera)
        .add_systems(FixedUpdate, step_match);
    app.run()
}

fn step_match(mut current: ResMut<Match>) {
    current.0.step();
}

fn spawn_light_and_camera(mut commands: Commands, current: Res<Match>) {
    // Low in the west, for long shadows and warm light.
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(1.0, 0.86, 0.68),
            illuminance: 12_500.0,
            shadow_maps_enabled: true,
            ..default()
        },
        CascadeShadowConfigBuilder {
            num_cascades: 4,
            first_cascade_far_bound: 45.0,
            maximum_distance: 260.0,
            ..default()
        }
        .build(),
        Transform::from_xyz(-8.0, 6.5, -3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let map = current.0.map();
    let center = to_world(map, map.size() * Fx::HALF);
    commands.spawn((
        Camera3d::default(),
        Bloom::NATURAL,
        DistanceFog {
            color: HAZE,
            directional_light_color: Color::srgba(1.0, 0.85, 0.6, 0.35),
            directional_light_exponent: 12.0,
            falloff: FogFalloff::from_visibility_squared(900.0),
        },
        Transform::from_translation(center + Vec3::new(8.0, 38.0, 52.0))
            .looking_at(center, Vec3::Y),
    ));
}
