//! The Cairnhold window: rendering, input and interface.

mod screenshot;

use bevy::prelude::*;
use cairnhold_sim::{Sim, TICKS_PER_SECOND};

use screenshot::ScreenshotPlugin;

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
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Cairnhold".into(),
            resolution: (1280, 720).into(),
            ..default()
        }),
        ..default()
    }))
    .insert_resource(ClearColor(Color::srgb(0.62, 0.72, 0.75)))
    .insert_resource(Time::<Fixed>::from_hz(f64::from(TICKS_PER_SECOND)))
    .insert_resource(Match(Sim::new(0)))
    .add_systems(Startup, spawn_scene)
    .add_systems(FixedUpdate, step_match);
    if let Some(path) = screenshot {
        app.add_plugins(ScreenshotPlugin { path });
    }
    app.run()
}

fn step_match(mut current: ResMut<Match>) {
    current.0.step();
}

/// A cairn beside a river: a stand-in until terrain exists.
fn spawn_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(40.0, 40.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.33, 0.42, 0.25))),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(5.0, 40.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.12, 0.38, 0.42),
            perceptual_roughness: 0.2,
            ..default()
        })),
        Transform::from_xyz(-5.0, 0.02, 0.0),
    ));

    let stone = materials.add(Color::srgb(0.71, 0.69, 0.62));
    let sphere = meshes.add(Sphere::new(1.0));
    // Flattened stones, widest at the bottom: (radius, height, turn).
    let stones = [
        (1.5, 0.5, 0.0),
        (1.15, 0.42, 0.9),
        (0.8, 0.36, 2.1),
        (0.45, 0.3, 0.4),
    ];
    let mut top = 0.0;
    for (radius, height, turn) in stones {
        commands.spawn((
            Mesh3d(sphere.clone()),
            MeshMaterial3d(stone.clone()),
            Transform::from_xyz(0.0, top + height, 0.0)
                .with_rotation(Quat::from_rotation_y(turn))
                .with_scale(Vec3::new(radius, height, radius * 0.85)),
        ));
        // Overlap a little, so the stones rest on each other.
        top += height * 1.8;
    }

    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(6.0, 9.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(5.0, 6.0, 9.0).looking_at(Vec3::new(-1.0, 1.0, 0.0), Vec3::Y),
    ));
}
