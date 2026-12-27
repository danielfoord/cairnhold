//! Lets the player choose and use their side's powers, and marks where powers work.

use bevy::{light::NotShadowCaster, prelude::*, ui_widgets::Activate, window::PrimaryWindow};
use cairnhold_sim::{
    CELL_SIZE, CannotUse, Command, DamageType, Fx, Map, Power, PowerEffect, Sim, TICKS_PER_SECOND,
    Zone,
};

use crate::{
    Match,
    builder::Builder,
    buildings::{GOLD, Placing},
    hud::{About, GAP, Interface, LEFT, panel, tip_line},
    loading::loaded,
    look::{FAINT, TEXT, button_look, label},
    menu::Menu,
    selection::{PLAYER, Selection, enemy_at, ground_under},
    soldiers::Drawn,
    terrain::{drawn_height, point},
};

const OWN: Vec3 = Vec3::new(0.25, 0.85, 0.75);
const DANGER: Vec3 = Vec3::new(1.0, 0.16, 0.08);
const REFUSED: Vec3 = Vec3::new(0.45, 0.10, 0.08);
/// Metres that arrows of a strike fall in a second.
const FALL: f32 = 55.0;
/// Seconds before a strike lands at which they come into view.
const IN_VIEW: f32 = 0.7;

pub struct PowersPlugin;

/// What the next click is for.
#[derive(Resource, Default)]
pub struct Aiming(pub Option<Aim>);

#[derive(Clone, Debug, PartialEq)]
pub enum Aim {
    Power(String),
    /// A volley of poison from the selected archers.
    Poison,
}

#[derive(Resource, Default)]
struct Open(bool);

/// Opens and closes the list.
#[derive(Component)]
pub struct Toggle;

#[derive(Component)]
struct List;

#[derive(Component)]
pub struct PowerButton(pub String);

/// Says whether a power can be chosen or used now.
#[derive(Component)]
struct State(String);

/// A mark on the ground. They are made again for each frame.
#[derive(Component)]
struct Mark;

#[derive(Resource)]
struct MarkPaint(Handle<StandardMaterial>);

impl Plugin for PowersPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Aiming>()
            .init_resource::<Open>()
            .add_observer(press)
            .add_systems(Startup, setup)
            .add_systems(
                Update,
                (toggle_by_key, show_list, write_toggle, write_states)
                    .run_if(resource_exists::<Menu>),
            )
            // After the selection has had its clicks, as for buildings.
            .add_systems(
                PostUpdate,
                (
                    clear_marks,
                    mark_zones,
                    mark_outposts,
                    (aim, aim_poison).run_if(resource_exists::<Menu>.and_then(loaded)),
                )
                    .chain()
                    .before(TransformSystems::Propagate),
            );
    }
}

fn setup(
    mut commands: Commands,
    mut materials: ResMut<Assets<StandardMaterial>>,
    current: Res<Match>,
    menu: Option<Res<Menu>>,
) {
    commands.insert_resource(MarkPaint(materials.add(StandardMaterial {
        unlit: true,
        ..default()
    })));
    let Some(faction) = current.0.player(PLAYER).map(|player| player.faction) else {
        return;
    };
    if menu.is_none() {
        return;
    }
    let corner = Node {
        position_type: PositionType::Absolute,
        top: px(46),
        left: px(GAP),
        ..default()
    };
    commands.spawn(corner).with_child((
        Toggle,
        About("What your side has earned by fighting. Key: P.".into()),
        button_look(Val::Auto, JustifyContent::Center),
        children![label("", 15.0, GOLD)],
    ));
    let powers = current.0.data().powers.iter();
    let mut own: Vec<(&String, &Power)> = powers
        .filter(|(_, power)| power.faction == faction)
        .collect();
    own.sort_by_key(|(_, power)| (power.cost, &power.name));
    let list = (
        List,
        Visibility::Hidden,
        panel(Node {
            position_type: PositionType::Absolute,
            top: px(82),
            left: px(GAP),
            width: px(LEFT + 50.0),
            ..default()
        }),
    );
    commands.spawn(list).with_children(|list| {
        let mut row = 0;
        for (id, power) in own {
            if power.cost != row {
                row = power.cost;
                list.spawn(label(&format!("{row} points"), 12.0, FAINT));
            }
            list.spawn((
                PowerButton(id.clone()),
                About(about(power)),
                button_look(percent(100), JustifyContent::SpaceBetween),
                children![
                    label(&power.name, 14.0, TEXT),
                    (State(id.clone()), label("", 12.0, FAINT))
                ],
            ));
        }
        list.spawn(tip_line("Choose one with your points, then use it."));
    });
}

/// What a power does, and what helps against it.
fn about(power: &Power) -> String {
    let range = power.range.to_f32();
    let time = |seconds: Fx| seconds.to_f32();
    let what = match &power.does {
        PowerEffect::Heal { percent } => {
            format!("Soldiers within {range} m get {percent}% of their health back.")
        }
        PowerEffect::Mend { health } => {
            let health = health.to_f32();
            format!("Buildings within {range} m get {health} health back.")
        }
        PowerEffect::Bless { seconds, .. } => format!(
            "Your battalions fight better within {range} m, for {} s.",
            time(*seconds)
        ),
        PowerEffect::Reveal { seconds } => format!(
            "Shows any place, {range} m around, for {} s.",
            time(*seconds)
        ),
        PowerEffect::Tithe { percent } => {
            format!("Pays {percent}% of the bounty on whatever falls to you.")
        }
        PowerEffect::Strike {
            warning, friends, ..
        } => {
            let whom = if *friends { "everyone" } else { "enemies" };
            let warning = time(*warning);
            format!("Harms {whom} within {range} m, {warning} s after you use it.")
        }
        PowerEffect::Summon { count, seconds, .. } => {
            format!("Brings {count} battalions for {} s.", time(*seconds))
        }
    };
    format!("{what} Against it: {}", power.answer)
}

fn toggle_by_key(keys: Res<ButtonInput<KeyCode>>, menu: Res<Menu>, mut open: ResMut<Open>) {
    if keys.just_pressed(KeyCode::KeyP) && !menu.is_open() {
        open.0 = !open.0;
    }
}

fn press(
    click: On<Activate>,
    toggles: Query<(), With<Toggle>>,
    powers: Query<&PowerButton>,
    mut open: ResMut<Open>,
    mut aiming: ResMut<Aiming>,
    mut placing: ResMut<Placing>,
    mut current: ResMut<Match>,
) {
    if toggles.contains(click.entity) {
        open.0 = !open.0;
    }
    let Ok(PowerButton(power)) = powers.get(click.entity) else {
        return;
    };
    if !current.0.has_power(PLAYER, power) {
        let power = power.clone();
        current.0.order(PLAYER, Command::ChoosePower { power });
    } else if is_ready(&current.0, power) {
        placing.stop();
        aiming.0 = Some(Aim::Power(power.clone()));
    }
}

fn is_ready(sim: &Sim, power: &str) -> bool {
    let power_stats = sim.data().powers.get(power);
    power_stats.is_some_and(|power| power.reload > Fx::ZERO)
        && sim.power_ready_in(PLAYER, power) == Fx::ZERO
}

fn show_list(open: Res<Open>, mut lists: Query<&mut Visibility, With<List>>) {
    for mut visibility in &mut lists {
        visibility.set_if_neq(if open.0 {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

fn write_toggle(
    current: Res<Match>,
    toggles: Query<&Children, With<Toggle>>,
    mut texts: Query<&mut Text>,
) {
    let points = current.0.points(PLAYER);
    let part = (current.0.next_point(PLAYER).to_f32() * 100.0).floor();
    let now = format!("Powers: {points} points, {part}%");
    for child in toggles.iter().flatten() {
        if let Ok(mut text) = texts.get_mut(*child)
            && text.0 != now
        {
            text.0.clone_from(&now);
        }
    }
}

/// What to say beside a power, and whether it is worth a look.
fn state(sim: &Sim, power: &str) -> (String, Color) {
    if sim.has_power(PLAYER, power) {
        let left = sim.power_ready_in(PLAYER, power).to_f32().ceil() as u32;
        return if left > 0 {
            (format!("{}:{:02}", left / 60, left % 60), FAINT)
        } else if is_ready(sim, power) {
            ("Use".into(), GOLD)
        } else {
            ("Always on".into(), GOLD)
        };
    }
    match sim.can_choose(PLAYER, power) {
        Ok(()) => ("Choose".into(), TEXT),
        Err(CannotUse::TooFewPoints) => ("Too few".into(), FAINT),
        Err(_) => ("Locked".into(), FAINT),
    }
}

fn write_states(current: Res<Match>, mut states: Query<(&State, &mut Text, &mut TextColor)>) {
    for (State(power), mut text, mut color) in &mut states {
        let (now, look) = state(&current.0, power);
        if text.0 != now {
            text.0 = now;
        }
        color.set_if_neq(TextColor(look));
    }
}

fn clear_marks(
    mut commands: Commands,
    marks: Query<(Entity, &Mesh3d), With<Mark>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    for (mark, mesh) in &marks {
        meshes.remove(&mesh.0);
        commands.entity(mark).despawn();
    }
}

fn draw(commands: &mut Commands, meshes: &mut Assets<Mesh>, paint: &MarkPaint, shape: Builder) {
    commands.spawn((
        Mark,
        Mesh3d(meshes.add(shape.build())),
        MeshMaterial3d(paint.0.clone()),
        NotShadowCaster,
    ));
}

/// A line around a place, along the ground.
fn circle(f: &mut Builder, map: &Map, at: Vec2, range: f32, color: Vec3) {
    let steps = (range * 3.0).ceil().max(12.0) as usize;
    let on_ground = |step: usize| {
        let angle = step as f32 / steps as f32 * std::f32::consts::TAU;
        let at = at + Vec2::from_angle(angle) * range;
        Vec3::new(at.x, drawn_height(map, at.x, at.y) + 0.25, -at.y)
    };
    for step in 0..steps {
        f.limb(on_ground(step), on_ground(step + 1), [0.11, 0.11], color);
    }
}

/// Marks where powers work: the player's own, and every strike before it lands.
fn mark_zones(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    paint: Res<MarkPaint>,
    fixed: Res<Time<Fixed>>,
    current: Res<Match>,
) {
    let sim = &current.0;
    for zone in sim.zones() {
        if !zone.strikes && zone.owner != PLAYER {
            continue;
        }
        let mut f = Builder {
            coarse: true,
            ..default()
        };
        let at = Vec2::new(zone.at.x.to_f32(), zone.at.y.to_f32());
        let range = zone.range.to_f32();
        let color = if zone.strikes { DANGER } else { OWN };
        circle(&mut f, sim.map(), at, range, color);
        if zone.strikes {
            let now = sim.tick() as f32 + fixed.overstep_fraction();
            let left = (zone.until as f32 - now).max(0.0);
            // A second line closes in on the first until it lands.
            let part = 1.0 - left / (zone.until - zone.since).max(1) as f32;
            circle(&mut f, sim.map(), at, range * part.max(0.02), color);
            rain(&mut f, sim, zone, at, left / TICKS_PER_SECOND as f32);
        }
        draw(&mut commands, &mut meshes, &paint, f);
    }
}

/// Marks outposts that someone is taking, with a second line that shows how far.
fn mark_outposts(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    paint: Res<MarkPaint>,
    current: Res<Match>,
) {
    for building in current.view().buildings() {
        let stats = building.stats();
        let (Some(outpost), Some((by, part))) = (stats.outpost, building.taken_by()) else {
            continue;
        };
        let mut f = Builder {
            coarse: true,
            ..default()
        };
        let at = building.position();
        let at = Vec2::new(at.x.to_f32(), at.y.to_f32());
        let half = (stats.size.0 * CELL_SIZE) as f32 / 2.0;
        let range = half + outpost.range.to_f32();
        let color = if by == PLAYER { OWN } else { DANGER };
        circle(&mut f, current.0.map(), at, range, color);
        let inner = half + (range - half) * part.to_f32();
        circle(&mut f, current.0.map(), at, inner, color);
        draw(&mut commands, &mut meshes, &paint, f);
    }
}

/// Arrows on their way down, for a strike of arrows.
fn rain(f: &mut Builder, sim: &Sim, zone: &Zone, at: Vec2, left: f32) {
    let does = sim.data().powers.get(&zone.power).map(|power| &power.does);
    let falls = matches!(
        does,
        Some(PowerEffect::Strike {
            kind: DamageType::Arrow,
            ..
        })
    );
    if !falls || left > IN_VIEW {
        return;
    }
    let along = Vec3::new(0.25, -1.0, 0.1).normalize();
    for i in 0..170 {
        // Even over the circle: each a golden angle on from the last.
        let out = ((i as f32 + 0.5) / 170.0).sqrt() * zone.range.to_f32();
        let place = at + Vec2::from_angle(i as f32 * 2.399_963) * out;
        let ground = Vec3::new(place.x, drawn_height(sim.map(), place.x, place.y), -place.y);
        let late = (i * 37 % 100) as f32 / 100.0 * 0.12;
        let tip = ground - along * FALL * (left + late);
        let color = Vec3::new(0.16, 0.11, 0.07);
        f.limb(tip - along * 1.5, tip, [0.035, 0.035], color);
    }
}

/// Marks the enemy under the pointer, and has the selected archers shoot poison at them
/// on a click.
fn aim_poison(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    paint: Res<MarkPaint>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<Camera3d>>,
    drawn: Query<(&Drawn, &GlobalTransform)>,
    (menu, selection): (Res<Menu>, Res<Selection>),
    interface: Interface,
    mut current: ResMut<Match>,
    mut aiming: ResMut<Aiming>,
) {
    if aiming.0 != Some(Aim::Poison) {
        return;
    }
    let gives_up = keys.just_pressed(KeyCode::Escape) || buttons.just_pressed(MouseButton::Right);
    if gives_up || selection.battalions().is_empty() {
        aiming.0 = None;
        return;
    }
    if menu.is_open() || interface.is_under_pointer() {
        return;
    }
    let Some(pointer) = window.cursor_position() else {
        return;
    };
    let (camera, eye) = *camera;
    let Some(target) = enemy_at(pointer, &current.0, camera, eye, &drawn) else {
        return;
    };
    if let Some(enemy) = current.0.battalion(target) {
        let at = Vec2::new(enemy.position().x.to_f32(), enemy.position().y.to_f32());
        let mut f = Builder {
            coarse: true,
            ..default()
        };
        circle(&mut f, current.0.map(), at, 6.0, REFUSED);
        draw(&mut commands, &mut meshes, &paint, f);
    }
    if buttons.just_pressed(MouseButton::Left) {
        let battalions = selection.battalions().iter().copied().collect();
        let order = Command::ShootPoison { battalions, target };
        current.0.order(PLAYER, order);
        aiming.0 = None;
    }
}

/// Shows where the power would work, and uses it on a click.
fn aim(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    paint: Res<MarkPaint>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<Camera3d>>,
    menu: Res<Menu>,
    interface: Interface,
    mut current: ResMut<Match>,
    mut aiming: ResMut<Aiming>,
) {
    let Some(Aim::Power(power)) = aiming.0.clone() else {
        return;
    };
    if keys.just_pressed(KeyCode::Escape) || buttons.just_pressed(MouseButton::Right) {
        aiming.0 = None;
        return;
    }
    if menu.is_open() || interface.is_under_pointer() {
        return;
    }
    let pointer = window.cursor_position().unwrap_or(window.size() / 2.0);
    let (camera, eye) = *camera;
    let ray = camera.viewport_to_world(eye, pointer).ok();
    let Some(at) = ray.and_then(|ray| ground_under(current.0.map(), ray)) else {
        return;
    };
    let range = current.0.data().powers.get(&power);
    let range = range.map_or(0.0, |power| power.range.to_f32());
    let target = point(at.x, at.y);
    let can = current.0.can_use(PLAYER, &power, target).is_ok();
    let mut f = Builder {
        coarse: true,
        ..default()
    };
    let color = if can { OWN } else { REFUSED };
    circle(&mut f, current.0.map(), at, range, color);
    draw(&mut commands, &mut meshes, &paint, f);
    if can && buttons.just_pressed(MouseButton::Left) {
        let at = target;
        current.0.order(PLAYER, Command::UsePower { power, at });
        aiming.0 = None;
    }
}
