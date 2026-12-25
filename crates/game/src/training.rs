//! The selected building: what it trains, what waits in it, and where they go.

use bevy::{light::NotShadowCaster, prelude::*, ui_widgets::Activate};
use cairnhold_sim::{Building, BuildingId, CannotTrain, Command, Map, Rally, Sim};

use crate::{
    Match,
    builder::Builder,
    buildings::{GOLD, WARNING, height_of},
    menu::{EDGE, FAINT, Menu, PANEL, TEXT, button_look, label},
    models,
    selection::{MarkLook, PLAYER, Selection},
    terrain::drawn_height,
};

pub struct TrainingPlugin;

#[derive(Component)]
struct Panel;

/// What a button in the panel does.
#[derive(Component, Clone, Debug, PartialEq)]
enum Action {
    Train(BuildingId, String),
    Cancel(BuildingId, usize),
    Repair(BuildingId),
}

/// How far the first in the queue is.
#[derive(Component)]
struct Progress;

/// Why something can't be trained.
#[derive(Component)]
struct Obstacle;

/// The line around the selected building.
#[derive(Component)]
struct Outline;

#[derive(Component)]
struct Flag;

/// What the panel shows. It is made again when this changes.
#[derive(Clone, PartialEq)]
struct Shown {
    building: BuildingId,
    finished: bool,
    damaged: bool,
    repairing: bool,
    queue: Vec<String>,
}

impl Plugin for TrainingPlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(act)
            .add_systems(Startup, setup.run_if(resource_exists::<Menu>))
            .add_systems(
                Update,
                (
                    (show_panel, write_panel).chain(),
                    show_outline.run_if(resource_exists::<MarkLook>),
                    show_flag,
                )
                    .run_if(resource_exists::<Menu>),
            );
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Panel,
        Node {
            position_type: PositionType::Absolute,
            bottom: px(10),
            right: px(10),
            width: px(260),
            flex_direction: FlexDirection::Column,
            row_gap: px(5),
            padding: UiRect::all(px(10)),
            border: UiRect::all(px(1)),
            ..default()
        },
        BackgroundColor(PANEL),
        BorderColor::all(EDGE),
        GlobalZIndex(20),
        Visibility::Hidden,
    ));
    commands.spawn((
        Flag,
        Mesh3d(meshes.add(models::rally_flag())),
        MeshMaterial3d(materials.add(StandardMaterial {
            cull_mode: None,
            perceptual_roughness: 0.9,
            ..default()
        })),
        Visibility::Hidden,
    ));
}

/// The player's selected building, if it still stands.
fn selected<'a>(sim: &'a Sim, selection: &Selection) -> Option<&'a Building> {
    let building = sim.building(selection.building()?)?;
    (building.owner() == PLAYER).then_some(building)
}

fn show_panel(
    mut commands: Commands,
    current: Res<Match>,
    selection: Res<Selection>,
    panel: Single<(Entity, &mut Visibility), With<Panel>>,
    mut shown: Local<Option<Shown>>,
) {
    let sim = &current.0;
    let building = selected(sim, &selection);
    let next = building.map(|building| Shown {
        building: building.id(),
        finished: building.is_finished(),
        damaged: building.is_damaged(),
        repairing: building.is_repairing(),
        queue: building.queue().iter().map(|t| t.kind.clone()).collect(),
    });
    if *shown == next {
        return;
    }
    let (panel, mut visibility) = panel.into_inner();
    commands.entity(panel).despawn_children();
    *visibility = match building {
        Some(_) => Visibility::Inherited,
        None => Visibility::Hidden,
    };
    *shown = next;
    let Some(building) = building else { return };
    let name = |kind: &str| {
        let stats = sim.data().battalions.get(kind);
        stats.map_or(String::new(), |stats| stats.name.clone())
    };
    commands.entity(panel).with_children(|panel| {
        panel.spawn(label(&building.stats().name, 18.0, TEXT));
        if building.is_finished() {
            for kind in &building.stats().trains {
                let cost = sim
                    .data()
                    .battalions
                    .get(kind)
                    .map_or(0, |stats| stats.cost);
                panel.spawn((
                    Action::Train(building.id(), kind.clone()),
                    button_look(percent(100), JustifyContent::SpaceBetween),
                    children![
                        label(&format!("Train {}", name(kind)), 14.0, TEXT),
                        label(&cost.to_string(), 14.0, FAINT)
                    ],
                ));
                panel.spawn((
                    Obstacle,
                    Action::Train(building.id(), kind.clone()),
                    label("", 12.0, WARNING),
                ));
            }
        }
        panel.spawn((Progress, label("", 14.0, GOLD)));
        if building.is_damaged() {
            let text = if building.is_repairing() {
                "Stop repairs"
            } else {
                "Repair"
            };
            panel.spawn((
                Action::Repair(building.id()),
                button_look(percent(100), JustifyContent::Center),
                children![label(text, 14.0, TEXT)],
            ));
        }
        for (place, training) in building.queue().iter().enumerate() {
            panel.spawn((
                Action::Cancel(building.id(), place),
                button_look(percent(100), JustifyContent::SpaceBetween),
                children![
                    label(&name(&training.kind), 13.0, FAINT),
                    label("cancel", 12.0, FAINT)
                ],
            ));
        }
        if building.is_finished() && !building.stats().trains.is_empty() {
            panel.spawn(label("Right click sets where they go", 12.0, FAINT));
        }
    });
}

/// Keeps the numbers up to date.
fn write_panel(
    current: Res<Match>,
    selection: Res<Selection>,
    mut progress: Query<&mut Text, (With<Progress>, Without<Obstacle>)>,
    mut obstacles: Query<(&Action, &mut Text, &mut Node), With<Obstacle>>,
) {
    let Some(building) = selected(&current.0, &selection) else {
        return;
    };
    for mut text in &mut progress {
        let now = status(building);
        if text.0 != now {
            text.0 = now;
        }
    }
    for (action, mut text, mut node) in &mut obstacles {
        let Action::Train(id, kind) = action else {
            continue;
        };
        let answer = current.0.can_train(PLAYER, *id, kind);
        let now = answer.map_or_else(|reason: CannotTrain| reason.to_string(), |()| String::new());
        if text.0 != now {
            node.display = if now.is_empty() {
                Display::None
            } else {
                Display::Flex
            };
            text.0 = now;
        }
    }
}

fn status(building: &Building) -> String {
    let percent = |progress: f32| (progress * 100.0).floor();
    if !building.is_finished() {
        return format!("Building: {}%", percent(building.progress().to_f32()));
    }
    let rank = match building.rank() {
        0 => String::new(),
        rank => format!("  rank {rank}"),
    };
    let (health, full) = (building.health().to_f32(), building.full_health().to_f32());
    let state = format!("{health:.0}/{full:.0} health{rank}");
    match building.queue() {
        [] => state,
        [first, waiting @ ..] => {
            let done = percent(first.progress().to_f32());
            format!("{state}\nTraining: {done}%, {} waiting", waiting.len())
        }
    }
}

fn act(click: On<Activate>, actions: Query<&Action>, mut current: ResMut<Match>) {
    let command = match actions.get(click.entity).cloned() {
        Ok(Action::Train(building, kind)) => Command::Train { building, kind },
        Ok(Action::Cancel(building, place)) => Command::CancelTraining { building, place },
        Ok(Action::Repair(building)) => Command::Repair { building },
        Err(_) => return,
    };
    current.0.order(PLAYER, command);
}

/// A line on the ground around a building.
fn outline(map: &Map, building: &Building) -> Mesh {
    let site = building.site();
    let size = site.extent(building.stats().size);
    let side = cairnhold_sim::CELL_SIZE as f32;
    let (west, south) = (site.corner.x as f32 * side, site.corner.y as f32 * side);
    let (east, north) = (west + size.0 as f32 * side, south + size.1 as f32 * side);
    let out = 0.8;
    let corners = [
        Vec2::new(west - out, south - out),
        Vec2::new(east + out, south - out),
        Vec2::new(east + out, north + out),
        Vec2::new(west - out, north + out),
    ];
    let mut f = Builder {
        coarse: true,
        ..default()
    };
    let on_ground = |at: Vec2| Vec3::new(at.x, drawn_height(map, at.x, at.y) + 0.22, -at.y);
    for (i, &from) in corners.iter().enumerate() {
        let to = corners[(i + 1) % 4];
        let steps = from.distance(to).ceil() as i32;
        for step in 0..steps {
            let point = |step: i32| on_ground(from.lerp(to, step as f32 / steps as f32));
            f.limb(point(step), point(step + 1), [0.07, 0.07], Vec3::ONE);
        }
    }
    f.build()
}

fn show_outline(
    mut commands: Commands,
    current: Res<Match>,
    selection: Res<Selection>,
    look: Res<MarkLook>,
    outlines: Query<Entity, With<Outline>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut shown: Local<Option<BuildingId>>,
) {
    let building = selected(&current.0, &selection);
    let id = building.map(|building| building.id());
    if *shown == id {
        return;
    }
    *shown = id;
    for outline in &outlines {
        commands.entity(outline).despawn();
    }
    if let Some(building) = building {
        commands.spawn((
            Outline,
            Mesh3d(meshes.add(outline(current.0.map(), building))),
            MeshMaterial3d(look.selected.clone()),
            NotShadowCaster,
        ));
    }
}

fn show_flag(
    current: Res<Match>,
    selection: Res<Selection>,
    flag: Single<(&mut Transform, &mut Visibility), With<Flag>>,
) {
    let (mut transform, mut visibility) = flag.into_inner();
    let rally = selected(&current.0, &selection).and_then(|building| building.rally());
    let at = match rally {
        Some(Rally::To(at)) => Some(at),
        Some(Rally::Join(battalion)) => current.0.battalion(battalion).map(|b| b.position()),
        None => None,
    };
    visibility.set_if_neq(match at {
        Some(_) => Visibility::Inherited,
        None => Visibility::Hidden,
    });
    if let Some(at) = at {
        let (x, y) = (at.x.to_f32(), at.y.to_f32());
        let height = drawn_height(current.0.map(), x, y);
        transform.set_if_neq(Transform::from_xyz(x, height, -y));
    }
}

/// The nearest building along a line of sight: one of the player's, or an enemy's.
pub fn building_under(sim: &Sim, ray: Ray3d, ours: bool) -> Option<BuildingId> {
    /// Metres above its yard that still count as part of a building.
    const TALL: f32 = 5.0;
    let own: Vec<(&Building, f32)> = sim
        .buildings()
        .iter()
        .filter(|building| (building.owner() == PLAYER) == ours)
        .map(|building| {
            (
                building,
                height_of(sim.map(), building.stats(), building.site()),
            )
        })
        .collect();
    (1..1600).find_map(|step| {
        let at = ray.get_point(step as f32 * 0.25);
        let hit = own.iter().find(|(building, base)| {
            at.y < base + TALL && building.covers(crate::terrain::point(at.x, -at.z))
        });
        hit.map(|(building, _)| building.id())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn down_on(x: f32, z: f32) -> Ray3d {
        // From the south, like the camera.
        let to = Vec3::new(x, 0.0, z);
        let from = to + Vec3::new(0.0, 40.0, 30.0);
        Ray3d::new(from, Dir3::new(to - from).unwrap())
    }

    #[test]
    fn a_click_on_a_building_finds_it() {
        let sim = crate::first_match();
        let [ours, theirs] = sim.buildings() else {
            panic!("two fortresses");
        };
        let at = |building: &Building| {
            let at = building.position();
            down_on(at.x.to_f32(), -at.y.to_f32())
        };
        assert_eq!(building_under(&sim, at(ours), true), Some(ours.id()));
        assert_eq!(building_under(&sim, at(theirs), true), None);
        assert_eq!(building_under(&sim, at(theirs), false), Some(theirs.id()));
        assert_eq!(building_under(&sim, down_on(90.0, -90.0), true), None);
    }

    #[test]
    fn an_army_has_room_to_grow_at_the_start() {
        let mut sim = crate::first_match();
        let points = sim.command_points(PLAYER);
        assert!(points.fits(60), "{points:?}");
        let near = sim.buildings()[0].position();
        let site = sim.nearest_site(PLAYER, "muster_hall", near, 0).unwrap();
        let hall = sim.found(PLAYER, "muster_hall", site).unwrap();
        assert_eq!(status(sim.building(hall).unwrap()), "3000/3000 health");
        for kind in ["bridgeward", "bridgeward"] {
            let (building, kind) = (hall, kind.into());
            sim.order(PLAYER, Command::Train { building, kind });
        }
        for _ in 0..100 {
            sim.step();
        }
        let shown = status(sim.building(hall).unwrap());
        assert_eq!(
            shown, "3000/3000 health\nTraining: 25%, 0 waiting",
            "only one fits"
        );
    }
}
