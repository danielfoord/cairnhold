//! The buttons with what the selection can do, and what happens on a click. `orders` says
//! which there are. Also the line around the selected building, and its flag.

use std::f32::consts::TAU;

use bevy::{light::NotShadowCaster, prelude::*, ui_widgets::Activate};
use cairnhold_sim::{BattalionId, Building, BuildingId, Command, Map, Rally, Sim, Stance};

use crate::{
    Match,
    builder::Builder,
    buildings::{GOLD, Placing, WARNING, height_of},
    hud::{About, Tip, keys_of},
    keys::Keys,
    loading::MakeWorld,
    look::{BOLD, Picture, cover, label_in, picture_button, rim},
    matches::PerMatch,
    menu::Menu,
    models,
    orders::{MOST, Order, Price, State, orders},
    powers::{Aim, Aiming},
    replay::watching,
    selection::{MarkLook, PLAYER, Selection},
    settings::Settings,
    terrain::drawn_height,
};

/// Buttons in a row.
const ACROSS: usize = 6;

pub struct TrainingPlugin;

/// One of the places for a button, from the upper left.
#[derive(Component)]
struct Cell(usize);

/// What a button does.
#[derive(Component, Clone, Debug, PartialEq)]
pub enum Action {
    /// Has the next click place a building of this kind.
    Build(String),
    Train(BuildingId, String),
    Cancel(BuildingId, usize),
    Repair(BuildingId),
    Sell(BuildingId),
    /// Locks a gate, or unlocks it.
    Gate(BuildingId),
    Research(BuildingId, String),
    StopResearch(BuildingId),
    /// Buys its next level.
    Improve(BuildingId),
    /// For all selected battalions that can have it.
    Upgrade(String),
    Stance(Stance),
    /// Change between blades and bows.
    Swap,
    Poison,
    /// Has the next click pick an enemy to shoot poison at.
    Volley,
    /// Of a hero, by its name.
    Ability(BattalionId, String),
}

/// The line around the selected building.
#[derive(Component)]
struct Outline;

#[derive(Component)]
struct Flag;

impl Plugin for TrainingPlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(act)
            .add_systems(MakeWorld, setup.run_if(resource_exists::<Menu>))
            .add_systems(
                Update,
                (
                    show_orders,
                    show_outline.run_if(resource_exists::<MarkLook>),
                    show_flag,
                )
                    .run_if(resource_exists::<Menu>.and_then(not(watching))),
            );
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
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
pub fn selected<'a>(sim: &'a Sim, selection: &Selection) -> Option<&'a Building> {
    let building = sim.building(selection.building()?)?;
    (building.owner() == PLAYER).then_some(building)
}

/// The places for buttons, in the frame of the interface.
pub fn add_cells(frame: &mut ChildSpawnerCommands) {
    for place in 0..MOST {
        let (row, column) = (place / ACROSS, place % ACROSS);
        frame.spawn((
            Cell(place),
            picture_button(Node {
                position_type: PositionType::Absolute,
                left: px(586 + 46 * column as i32),
                top: px(95 + 47 * row as i32),
                width: px(40),
                height: px(41),
                overflow: Overflow::clip(),
                ..default()
            }),
            Visibility::Hidden,
        ));
    }
}

fn show_orders(
    mut commands: Commands,
    current: Res<Match>,
    selection: Res<Selection>,
    placing: Option<Res<Placing>>,
    settings: Option<Res<Settings>>,
    cells: Query<(Entity, &Cell)>,
    mut shown: PerMatch<[Option<Order>; MOST]>,
) {
    if cells.is_empty() {
        return;
    }
    let shown = shown.get();
    let placing = placing.as_ref().and_then(|placing| placing.kind());
    let mut now = orders(&current.0, &selection, placing).into_iter();
    let has_new_keys = settings
        .as_ref()
        .is_some_and(|settings| settings.is_changed());
    let keys = keys_of(settings.as_deref());
    let now: [Option<Order>; MOST] = std::array::from_fn(|_| now.next());
    for (entity, &Cell(place)) in &cells {
        if now[place] == shown[place] && !has_new_keys {
            continue;
        }
        let mut cell = commands.entity(entity);
        cell.despawn_children().remove::<Action>();
        let Some(order) = &now[place] else {
            cell.remove::<About>().insert(Visibility::Hidden);
            continue;
        };
        if let Some(action) = &order.does {
            cell.insert(action.clone());
        }
        cell.insert((about(order), Visibility::Inherited))
            .with_children(|cell| draw(cell, order, &keys));
    }
    *shown = now;
}

/// What to say about an order.
pub fn about(order: &Order) -> About {
    About(Tip {
        name: order.name.clone(),
        price: match order.price {
            Price::Free => String::new(),
            Price::Costs(money) => money.to_string(),
            Price::Pays(money) => format!("+{money}"),
        },
        text: order.about.clone(),
        why: order.state.words(),
        key: order.key,
    })
}

/// What is on an order's button.
pub fn draw(cell: &mut ChildSpawnerCommands, order: &Order, keys: &Keys) {
    let icon = Picture::icon(&order.icon);
    let works = matches!(
        order.state,
        State::Ready | State::On | State::Waits { .. } | State::TooExpensive(_)
    );
    cell.spawn((cover(), if works { icon } else { icon.dimmed() }));
    if let State::Waits { left, of } = order.state {
        // What is dark goes away like the hand of a clock.
        let done = 1.0 - left as f32 / of.max(1) as f32;
        let shade = Color::srgba(0.0, 0.0, 0.0, 0.72);
        let stops = vec![
            AngularColorStop::new(Color::NONE, 0.0),
            AngularColorStop::new(Color::NONE, done * TAU),
            AngularColorStop::new(shade, done * TAU),
            AngularColorStop::new(shade, TAU),
        ];
        let sweep = ConicGradient::new(UiPosition::CENTER, stops);
        cell.spawn((cover(), BackgroundGradient::from(sweep)));
    }
    cell.spawn(rim());
    if order.state == State::On {
        let edge = Node {
            border: UiRect::all(px(2)),
            ..cover()
        };
        cell.spawn((edge, BorderColor::all(GOLD), Pickable::IGNORE));
    }
    let over = match order.state {
        State::Waits { left, .. } => Some((left.to_string(), 19.0, Color::WHITE)),
        State::Locked(level) => Some((level.to_string(), 17.0, GOLD)),
        _ => None,
    };
    if let Some((text, size, color)) = over {
        cell.spawn((cover(), Pickable::IGNORE))
            .with_child(label_in(BOLD, &text, size, color));
    }
    if let Some(key) = order.key.and_then(|deed| keys.short(deed)) {
        cell.spawn(key_mark(key));
    }
    let price = match order.price {
        Price::Costs(money) => money.to_string(),
        Price::Pays(money) => format!("+{money}"),
        Price::Free => return,
    };
    let color = if matches!(order.state, State::TooExpensive(_)) {
        WARNING
    } else {
        GOLD
    };
    let corner = Node {
        position_type: PositionType::Absolute,
        right: px(2),
        bottom: px(0),
        ..default()
    };
    cell.spawn((corner, Pickable::IGNORE))
        .with_child(label_in(BOLD, &price, 13.0, color));
}

/// The key for a button, in its corner.
pub fn key_mark(key: &str) -> impl Bundle {
    (
        Node {
            position_type: PositionType::Absolute,
            left: px(0),
            top: px(0),
            min_width: px(14),
            height: px(16),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        },
        BackgroundColor(Color::srgba(0.043, 0.055, 0.063, 0.88)),
        Pickable::IGNORE,
        children![label_in(BOLD, key, 13.0, crate::look::TEXT)],
    )
}

fn act(
    click: On<Activate>,
    actions: Query<&Action>,
    selection: Res<Selection>,
    mut aiming: Option<ResMut<Aiming>>,
    mut current: ResMut<Match>,
) {
    let command = match actions.get(click.entity).cloned() {
        // `buildings` takes it from here.
        Ok(Action::Build(_)) => return,
        Ok(Action::Train(building, kind)) => Command::Train { building, kind },
        Ok(Action::Cancel(building, place)) => Command::CancelTraining { building, place },
        Ok(Action::Sell(building)) => Command::Sell { building },
        Ok(Action::Repair(building)) => Command::Repair { building },
        Ok(Action::Gate(building)) => Command::ToggleGate { building },
        Ok(Action::Research(building, upgrade)) => Command::Research { building, upgrade },
        Ok(Action::Improve(building)) => Command::Improve { building },
        Ok(Action::StopResearch(building)) => Command::CancelResearch { building },
        Ok(Action::Upgrade(upgrade)) => Command::Upgrade {
            battalions: selection.battalions().iter().copied().collect(),
            upgrade,
        },
        Ok(Action::Stance(stance)) => Command::SetStance {
            battalions: selection.battalions().iter().copied().collect(),
            stance,
        },
        Ok(Action::Poison) => Command::PoisonBlades {
            battalions: selection.battalions().iter().copied().collect(),
        },
        Ok(Action::Volley) => {
            let chosen = selection.battalions().iter();
            let ready = chosen
                .filter_map(|&id| current.0.battalion(id)?.can_shoot_poison())
                .reduce(|a, b| a || b);
            if let Some(aiming) = aiming.as_mut().filter(|_| ready == Some(true)) {
                aiming.0 = Some(Aim::Poison);
            }
            return;
        }
        Ok(Action::Swap) => Command::SwapWeapons {
            battalions: selection.battalions().iter().copied().collect(),
        },
        Ok(Action::Ability(hero, ability)) => Command::UseAbility { hero, ability },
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
    mut shown: PerMatch<Option<BuildingId>>,
) {
    let shown = shown.get();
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

/// The nearest building along a line of sight: one of the player's, or one that they
/// can attack.
pub fn building_under(sim: &Sim, ray: Ray3d, ours: bool) -> Option<BuildingId> {
    building_where(sim, ray, |building| {
        (building.owner() == PLAYER) == ours && !building.is_free()
    })
}

/// The nearest building of some sort along a line of sight.
pub fn building_where(
    sim: &Sim,
    ray: Ray3d,
    wanted: impl Fn(&Building) -> bool,
) -> Option<BuildingId> {
    /// Metres above its yard that still count as part of a building.
    const TALL: f32 = 5.0;
    let own: Vec<(&Building, f32)> = sim
        .view(PLAYER)
        .buildings()
        .filter(|building| wanted(building))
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
    use crate::menu::{MenuPlugin, Page};

    fn down_on(x: f32, z: f32) -> Ray3d {
        // From the south, like the camera.
        let to = Vec3::new(x, 0.0, z);
        let from = to + Vec3::new(0.0, 40.0, 30.0);
        Ray3d::new(from, Dir3::new(to - from).unwrap())
    }

    #[test]
    fn a_click_on_a_building_finds_it() {
        let mut sim = crate::first_match();
        let hidden = sim.clone();
        sim.reveal_map(PLAYER);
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
        assert_eq!(building_under(&hidden, at(theirs), false), None);
        assert_eq!(building_under(&sim, down_on(90.0, -90.0), true), None);
    }

    /// An app with only the buttons.
    fn panel_of(sim: Sim, selection: Selection) -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Image>()
            .init_asset::<Mesh>()
            .init_asset::<StandardMaterial>()
            .init_resource::<ButtonInput<KeyCode>>()
            .insert_resource(crate::settings::Settings::default())
            .insert_resource(selection)
            .insert_resource(Match::new(sim))
            .add_plugins((
                MenuPlugin {
                    page: Page::None,
                    settings: false,
                    save: false,
                },
                TrainingPlugin,
            ))
            .add_systems(Startup, |mut commands: Commands| {
                commands.spawn(Node::default()).with_children(add_cells);
            });
        app.update();
        app
    }

    fn press(app: &mut App, wanted: &Action) {
        let world = app.world_mut();
        let mut buttons = world.query::<(Entity, &Action)>();
        let found = buttons.iter(world).find(|(_, action)| *action == wanted);
        let entity = found
            .unwrap_or_else(|| panic!("no button for {wanted:?}"))
            .0;
        world.trigger(Activate { entity });
        world.resource_mut::<Match>().0.step();
        app.update();
    }

    #[test]
    fn buttons_give_orders() {
        let mut sim = crate::first_match();
        sim.grant(PLAYER, 5000);
        let own = sim.battalions()[0].id();
        let mut app = panel_of(sim, Selection::of([own]));
        press(&mut app, &Action::Stance(Stance::Hold));
        let sim = &app.world().resource::<Match>().0;
        assert_eq!(sim.battalion(own).unwrap().stance(), Stance::Hold);

        let mut sim = sim.clone();
        let near = sim.buildings()[0].position();
        let site = sim.nearest_site(PLAYER, "muster_hall", near, 0).unwrap();
        let hall = sim.found(PLAYER, "muster_hall", site).unwrap();
        let mut app = panel_of(sim, Selection::of_building(hall));
        press(&mut app, &Action::Train(hall, "bridgeward".into()));
        let sim = &app.world().resource::<Match>().0;
        assert_eq!(sim.building(hall).unwrap().queue().len(), 1);
    }

    #[test]
    fn those_who_can_change_weapons_have_buttons_for_it() {
        let mut sim = crate::first_match();
        let data = cairnhold_sim::GameData::builtin().unwrap();
        let mut put = |kind: &str, east| {
            let at = cairnhold_sim::Vec2::from_ints(east, 60);
            let north = cairnhold_sim::Vec2::from_ints(0, 1);
            sim.spawn(PLAYER, &data.battalions[kind], at, north)
        };
        let (stags, moss) = (put("rootstag", 110), put("mossbound", 130));
        let mut app = panel_of(sim, Selection::of([stags, moss]));
        press(&mut app, &Action::Swap);
        press(&mut app, &Action::Poison);
        let sim = &app.world().resource::<Match>().0;
        assert!(sim.battalion(stags).unwrap().has_bow_out());
        assert_eq!(sim.battalion(moss).unwrap().can_poison(), Some(false));
    }

    #[test]
    fn an_army_has_room_to_grow_at_the_start() {
        let mut sim = crate::first_match();
        let points = sim.command_points(PLAYER);
        assert!(points.fits(60), "{points:?}");
        let near = sim.buildings()[0].position();
        let site = sim.nearest_site(PLAYER, "muster_hall", near, 0).unwrap();
        let hall = sim.found(PLAYER, "muster_hall", site).unwrap();
        for kind in ["bridgeward", "bridgeward"] {
            let (building, kind) = (hall, kind.into());
            sim.order(PLAYER, Command::Train { building, kind });
        }
        for _ in 0..100 {
            sim.step();
        }
        let queue = sim.building(hall).unwrap().queue();
        assert_eq!(queue.len(), 1, "only one fits");
        let done = queue[0].progress().to_f32();
        assert_eq!((done * 100.0).floor(), 25.0);
    }
}
