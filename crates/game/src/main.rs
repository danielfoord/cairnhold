//! The Cairnhold window: rendering, input and interface.

mod actors;
mod bench;
mod builder;
mod buildings;
mod camera;
mod ending;
mod engines;
mod fog;
mod hud;
mod keys;
mod library;
mod loading;
mod look;
mod matches;
mod menu;
mod minimap;
mod mipmaps;
mod models;
mod neutral;
mod noise;
mod options;
mod orders;
mod pages;
#[cfg(test)]
mod play_tests;
mod powers;
mod projectiles;
mod records;
mod replay;
mod saving;
mod scenery;
mod screenshot;
mod selection;
mod settings;
mod sky;
mod soldiers;
mod terrain;
mod training;
mod walls;

use std::time::Duration;

use bevy::{camera::visibility::RenderLayers, prelude::*, window::WindowResizeConstraints};
use cairnhold_ai::Ai;
use cairnhold_sim::{
    Command, Destination, Faction, Fx, GameData, PlayerId, Rally, Sim, TICKS_PER_SECOND, Vec2,
};

use actors::ActorsPlugin;
use bench::BenchPlugin;
use buildings::BuildingsPlugin;
use camera::CameraPlugin;
use ending::EndingPlugin;
use engines::EnginesPlugin;
use fog::FogPlugin;
use hud::{HudPlugin, SMALLEST};
use library::LibraryPlugin;
use loading::{LoadingPlugin, loaded};
use look::{LookPlugin, Style};
use matches::{Lasting, MatchesPlugin, Terms};
use menu::{MenuPlugin, Page};
use minimap::MinimapPlugin;
use neutral::NeutralPlugin;
use options::{Options, View};
use pages::PagesPlugin;
use powers::PowersPlugin;
use projectiles::ProjectilesPlugin;
use records::{Feed, Shelf, Tape};
use replay::ReplayPlugin;
use saving::SavingPlugin;
use scenery::{SHADOWS_ONLY, SceneryPlugin};
use screenshot::ScreenshotPlugin;
use selection::{PLAYER, SelectionPlugin};
use settings::{Preset, Settings, SettingsPlugin, drawn_size};
use soldiers::SoldiersPlugin;
use terrain::TerrainPlugin;
use training::TrainingPlugin;

/// Colour of the far distance.
const HAZE: Color = Color::srgb(0.70, 0.76, 0.78);

/// Towards the sun: low in the west, for long shadows and warm light.
const SUN: Vec3 = Vec3::new(-8.0, 6.5, -3.0);

/// The running match, advanced at a fixed rate whatever the frame rate, and through whose
/// eyes it is seen.
#[derive(Resource)]
struct Match(Sim, PlayerId);

/// The players run by the computer.
#[derive(Resource)]
struct Opponents(Vec<Ai>);

impl Match {
    fn new(sim: Sim) -> Self {
        Self(sim, PLAYER)
    }

    /// What the player at this computer may see. Everything drawn comes from here.
    fn view(&self) -> cairnhold_sim::View<'_> {
        self.0.view(self.1)
    }
}

fn main() -> AppExit {
    let options = match Options::parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}\n\n{}", options::USAGE);
            return AppExit::error();
        }
    };

    let is_scene = options.is_scene();
    let title = options.opens_title();
    let terms = Terms::from(&options);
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
                size: drawn_size(
                    options.size.unwrap_or(UVec2::new(1920, 1080)),
                    settings.quality.resolution,
                ),
                clicks: options.clicks,
                point: options.point,
            },
        ));
    } else {
        app.add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Cairnhold".into(),
                resolution: options.size.unwrap_or(SMALLEST.as_uvec2()).into(),
                resize_constraints: WindowResizeConstraints {
                    min_width: SMALLEST.x,
                    min_height: SMALLEST.y,
                    ..default()
                },
                ..default()
            }),
            ..default()
        }));
    }
    let mut opponents = if is_scene || title {
        Vec::new()
    } else {
        vec![Ai::new(PlayerId(1), options.level.unwrap_or_default())]
    };
    let mut tape = Tape::new(0);
    let is_recorded = !is_scene && !title && !options.ending;
    let folder = if windowless { None } else { settings::folder() };
    app.insert_resource(Shelf(options.records.or(folder)));
    app.insert_resource(ClearColor(HAZE))
        .insert_resource(Time::<Fixed>::from_hz(f64::from(TICKS_PER_SECOND)))
        .insert_resource(Match::new(if title {
            // Nobody is in it, and nothing shows it.
            Sim::new(0)
        } else if options.bench {
            bench::marching_armies()
        } else {
            let mut sim = if options.fight {
                full_armies()
            } else if is_scene {
                first_match()
            } else {
                terms.sim(0)
            };
            sim = sim.with(options.rules);
            if is_scene {
                sim.add_neutrals();
            }
            if options.fight {
                start_fight(&mut sim);
            }
            if options.reveal || options.fight {
                for player in [0, 1] {
                    sim.reveal_map(PlayerId(player));
                }
            }
            if options.upgraded {
                let all: Vec<_> = sim.battalions().iter().map(|b| b.id()).collect();
                all.into_iter().for_each(|id| sim.fit_out(id));
            }
            if options.town {
                // First, as the town spends the money.
                begin_farm(&mut sim);
                found_town(&mut sim);
            }
            for _ in 0..options.skip * TICKS_PER_SECOND {
                if sim.ending().is_some() {
                    break;
                }
                records::step(&mut sim, &mut opponents, Some(&mut tape), None);
            }
            if options.ending && sim.ending().is_none() {
                sim.order(PlayerId(1), Command::Surrender);
                sim.step();
            }
            sim
        }))
        .insert_resource(Opponents(opponents))
        .insert_resource(Style(if is_scene {
            Faction::Valemark
        } else {
            terms.side
        }))
        .insert_resource(terms)
        .add_plugins((
            (
                LoadingPlugin {
                    stay: options.loading,
                    title,
                },
                MatchesPlugin,
                (SavingPlugin, ReplayPlugin),
                LookPlugin,
            ),
            SettingsPlugin { settings },
            (TerrainPlugin, FogPlugin),
            SceneryPlugin,
            (SoldiersPlugin, ActorsPlugin),
            (ProjectilesPlugin, EnginesPlugin),
            BuildingsPlugin {
                placing: options.build,
            },
            CameraPlugin {
                // The benchmark's view must not depend on where armies start.
                start: options.view.or(options.bench.then_some(View {
                    east: 188.0,
                    north: 156.0,
                    distance: 49.0,
                    turn: 0.0,
                })),
            },
            SelectionPlugin {
                all: options.select_all,
                building: options.select,
            },
            TrainingPlugin,
        ))
        .add_plugins((PowersPlugin, NeutralPlugin))
        .add_systems(Startup, spawn_light)
        .add_systems(
            FixedUpdate,
            step_match.run_if(loaded).run_if(ending::goes_on),
        );
    if !windowless || options.interface {
        app.add_plugins((
            MenuPlugin {
                page: if title { Page::Title } else { Page::None },
                settings: options.settings,
                // Graphics for one run only aren't kept.
                save: options.quality.is_none() && !windowless,
            },
            (PagesPlugin, LibraryPlugin),
            HudPlugin,
            EndingPlugin,
            MinimapPlugin,
        ));
    }
    if is_recorded {
        app.insert_resource(tape);
    }
    if options.bench {
        app.add_plugins(BenchPlugin);
    }
    app.run()
}

/// How a match begins, until matches can be set up: a fortress, two battalions and a
/// builder each, which leaves room to train more.
fn first_match() -> Sim {
    set_up(false)
}

/// The same with an army of every kind of unit.
fn full_armies() -> Sim {
    set_up(true)
}

fn set_up(full: bool) -> Sim {
    let data = GameData::builtin().unwrap_or_else(|error| panic!("{error}"));
    let mut sim = Sim::new(0);
    for (player, [infantry, pikes], east, north, facing) in [
        (0, ["bridgeward", "reedguard"], 283, 92, 1),
        (1, ["mossbound", "thornhedge"], 272, 130, -1),
    ] {
        let (player, facing) = (PlayerId(player), Vec2::from_ints(0, facing));
        found_fortress(&mut sim, player);
        let battalions = if full { 0..3 } else { 0..1 }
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
        if !full {
            continue;
        }
        // Riders on the open flank.
        let at = Vec2::from_ints(east + 23, north) - facing * Fx::from_int(4);
        let riders = ["fordlance", "rootstag"][usize::from(player.0)];
        sim.spawn(player, &data.battalions[riders], at, facing);
    }
    for (player, kind, east, north) in [(0, "fordwright", 284, 74), (1, "rootwright", 286, 152)] {
        let at = Vec2::from_ints(east, north);
        let facing = Vec2::from_ints(0, 1);
        sim.spawn(PlayerId(player), &data.battalions[kind], at, facing);
    }
    // Gives out the orders, so the camera can start where the army is going.
    sim.step();
    sim
}

/// Puts a player's fortress behind where their army starts.
fn found_fortress(sim: &mut Sim, player: PlayerId) {
    let (faction, kind, east, north, turns) = if player == PlayerId(0) {
        (Faction::Valemark, "bridgehold", 296, 60, 2)
    } else {
        (Faction::HollowCourt, "heartwood", 274, 168, 0)
    };
    sim.join(player, faction);
    if let Some(site) = sim.nearest_site(player, kind, Vec2::from_ints(east, north), turns) {
        sim.found(player, kind, site)
            .unwrap_or_else(|refusal| panic!("{refusal}"));
    }
}

/// Gives the player one of each building, with some battalions on their way.
fn found_town(sim: &mut Sim) {
    let player = PlayerId(0);
    let Some(faction) = sim.player(player).map(|player| player.faction) else {
        return;
    };
    let buildings = &sim.data().buildings;
    let kinds: Vec<String> = buildings
        .iter()
        .filter(|(_, stats)| stats.faction == faction && !stats.haven && !stats.raised)
        .map(|(kind, _)| kind.clone())
        .collect();
    let place = Vec2::from_ints(272, 96);
    for kind in kinds {
        if let Some(site) = sim.nearest_site(player, &kind, place, 0) {
            let _ = sim.found(player, &kind, site);
        }
    }
    let training: Vec<_> = sim
        .buildings()
        .iter()
        .filter(|building| building.owner() == player)
        .filter_map(|b| Some((b.id(), b.stats().trains.first()?.clone())))
        .collect();
    for (building, kind) in training {
        sim.order(player, Command::Train { building, kind });
        let rally = Rally::To(Vec2::from_ints(278, 108));
        sim.order(player, Command::SetRally { building, rally });
    }
}

/// Has the player's builders start a farm.
fn begin_farm(sim: &mut Sim) {
    let player = PlayerId(0);
    let own = sim.battalions().iter().filter(|b| b.owner() == player);
    let builders: Vec<_> = own.filter(|b| b.is_builder()).map(|b| b.id()).collect();
    let near = Vec2::from_ints(292, 84);
    if let Some(site) = sim.nearest_site(player, "millstead", near, 0) {
        let kind = "millstead".into();
        let order = Command::Build {
            builders,
            kind,
            site,
        };
        sim.order(player, order);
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

fn step_match(
    mut current: ResMut<Match>,
    mut opponents: ResMut<Opponents>,
    mut tape: Option<ResMut<Tape>>,
    mut feed: Option<ResMut<Feed>>,
) {
    let (sim, opponents) = (&mut current.0, &mut opponents.0);
    records::step(sim, opponents, tape.as_deref_mut(), feed.as_deref_mut());
}

fn spawn_light(mut commands: Commands) {
    // The settings say which shadows it casts.
    commands.spawn((
        Lasting,
        DirectionalLight {
            color: Color::srgb(1.0, 0.86, 0.68),
            illuminance: 12_500.0,
            ..default()
        },
        RenderLayers::from_layers(&[0, SHADOWS_ONLY]),
        Transform::from_translation(SUN).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
