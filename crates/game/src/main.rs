//! The Cairnhold window: rendering, input and interface.

mod camera;
mod noise;
mod options;
mod scenery;
mod screenshot;
mod terrain;

use bevy::{
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    prelude::*,
};
use cairnhold_sim::{Sim, TICKS_PER_SECOND};

use camera::CameraPlugin;
use options::Options;
use scenery::SceneryPlugin;
use screenshot::ScreenshotPlugin;
use terrain::TerrainPlugin;

/// Colour of the far distance.
const HAZE: Color = Color::srgb(0.70, 0.76, 0.78);

/// The running match, advanced at a fixed rate whatever the frame rate.
#[derive(Resource)]
struct Match(Sim);

fn main() -> AppExit {
    let options = match Options::parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}\n\n{}", options::USAGE);
            return AppExit::error();
        }
    };

    let mut app = App::new();
    if let Some(path) = options.screenshot {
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
        .add_plugins((
            TerrainPlugin,
            SceneryPlugin,
            CameraPlugin {
                start: options.view,
            },
        ))
        .add_systems(Startup, spawn_light)
        .add_systems(FixedUpdate, step_match);
    app.run()
}

fn step_match(mut current: ResMut<Match>) {
    current.0.step();
}

fn spawn_light(mut commands: Commands) {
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
}
