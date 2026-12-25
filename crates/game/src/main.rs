//! The Cairnhold window: rendering, input and interface.

mod bench;
mod builder;
mod buildings;
mod camera;
mod loading;
mod menu;
mod models;
mod mounts;
mod noise;
mod options;
mod projectiles;
mod scenery;
mod screenshot;
mod selection;
mod settings;
mod soldiers;
mod terrain;

use std::time::Duration;

use bevy::{camera::visibility::RenderLayers, prelude::*};
use cairnhold_sim::{
    Command, Destination, Faction, Fx, GameData, PlayerId, Sim, TICKS_PER_SECOND, Vec2,
};

use bench::BenchPlugin;
use buildings::BuildingsPlugin;
use camera::CameraPlugin;
use loading::{LoadingPlugin, loaded};
use menu::MenuPlugin;
use options::{Options, View};
use projectiles::ProjectilesPlugin;
use scenery::{SHADOWS_ONLY, SceneryPlugin};
use screenshot::ScreenshotPlugin;
use selection::SelectionPlugin;
use settings::{Preset, Settings, SettingsPlugin, drawn_size};
use soldiers::SoldiersPlugin;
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

    let windowless = options.bench || options.screenshot.is_some();
    let mut settings = if windowless {
        // The same picture on every computer.
        Settings {
            quality: Preset::High.quality(),
            ..default()
        }
    } else {
        Settings::load()
    };
    if let Some(preset) = options.quality {
        settings.quality = preset.quality();
    }

    let mut app = App::new();
    if windowless {
        let frame = if options.bench {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(1.0 / 60.0)
        };
        app.add_plugins((
            screenshot::windowless_plugins(frame),
            ScreenshotPlugin {
                path: options.screenshot,
                size: drawn_size(UVec2::new(1920, 1080), settings.quality.resolution),
            },
        ));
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
        .insert_resource(Match(if options.bench {
            bench::marching_armies()
        } else {
            let mut sim = first_match();
            if options.fight {
                start_fight(&mut sim);
            }
            sim
        }))
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.62, 0.76, 1.0),
            brightness: 620.0,
            ..default()
        })
        .add_plugins((
            LoadingPlugin,
            SettingsPlugin { settings },
            TerrainPlugin,
            SceneryPlugin,
            SoldiersPlugin,
            ProjectilesPlugin,
            BuildingsPlugin {
                placing: options.build,
            },
            CameraPlugin {
                // The benchmark's view must not depend on where armies start.
                start: options.view.or(options.bench.then_some(View {
                    east: 96.0,
                    north: 96.0,
                    distance: 62.0,
                    turn: 0.0,
                })),
            },
            SelectionPlugin {
                all: options.select_all,
            },
        ))
        .add_systems(Startup, spawn_light)
        .add_systems(FixedUpdate, step_match.run_if(loaded));
    if !windowless {
        app.add_plugins(MenuPlugin {
            open: options.settings,
            // Graphics for one run only aren't kept.
            save: options.quality.is_none(),
        });
    }
    if options.bench {
        app.add_plugins(BenchPlugin);
    }
    app.run()
}

/// Two small armies that walk onto the field, until matches can be set up.
fn first_match() -> Sim {
    let data = GameData::builtin().unwrap_or_else(|error| panic!("{error}"));
    let mut sim = Sim::new(0);
    for (player, [infantry, pikes], east, north, facing) in [
        (0, ["bridgeward", "reedguard"], 133, 62, 1),
        (1, ["mossbound", "thornhedge"], 122, 100, -1),
    ] {
        let (player, facing) = (PlayerId(player), Vec2::from_ints(0, facing));
        found_fortress(&mut sim, player);
        let battalions = (0..3)
            .map(|i| {
                let kind = if i == 1 { pikes } else { infantry };
                let at = Vec2::from_ints(east - 11 + 11 * i, north) - facing * Fx::from_int(14);
                sim.spawn(player, &data.battalions[kind], at, facing)
            })
            .collect();
        let to = Destination {
            at: Vec2::from_ints(east, north),
            facing: Some(facing),
        };
        sim.order(player, Command::Move { battalions, to });
        // Archers behind them.
        let at = Vec2::from_ints(east, north) - facing * Fx::from_int(12);
        let archers = ["weirbow", "burrcaster"][usize::from(player.0)];
        sim.spawn(player, &data.battalions[archers], at, facing);
        // Riders on the open flank.
        let at = Vec2::from_ints(east + 23, north) - facing * Fx::from_int(4);
        let riders = ["fordlance", "rootstag"][usize::from(player.0)];
        sim.spawn(player, &data.battalions[riders], at, facing);
    }
    // Gives out the orders, so the camera can start where the army is going.
    sim.step();
    sim
}

/// Puts a player's fortress behind where their army starts.
fn found_fortress(sim: &mut Sim, player: PlayerId) {
    let (faction, kind, east, north, turns) = if player == PlayerId(0) {
        (Faction::Valemark, "bridgehold", 146, 30, 2)
    } else {
        (Faction::HollowCourt, "heartwood", 124, 138, 0)
    };
    sim.join(player, faction);
    if let Some(site) = sim.nearest_site(player, kind, Vec2::from_ints(east, north), turns) {
        sim.found(player, kind, site)
            .unwrap_or_else(|refusal| panic!("{refusal}"));
    }
}

/// Sends each battalion after the one opposite.
fn start_fight(sim: &mut Sim) {
    let ids = |player| {
        let own = sim.battalions().iter().filter(|b| b.owner() == player);
        own.map(|b| b.id()).collect::<Vec<_>>()
    };
    let (ours, theirs) = (ids(PlayerId(0)), ids(PlayerId(1)));
    for (a, b) in ours.into_iter().zip(theirs) {
        for (player, from, target) in [(0, a, b), (1, b, a)] {
            let battalions = vec![from];
            sim.order(PlayerId(player), Command::Attack { battalions, target });
        }
    }
}

fn step_match(mut current: ResMut<Match>) {
    current.0.step();
}

fn spawn_light(mut commands: Commands) {
    // Low in the west, for long shadows and warm light. The settings say which
    // shadows it casts.
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(1.0, 0.86, 0.68),
            illuminance: 12_500.0,
            ..default()
        },
        RenderLayers::from_layers(&[0, SHADOWS_ONLY]),
        Transform::from_xyz(-8.0, 6.5, -3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
