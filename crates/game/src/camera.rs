//! The player's view: a camera that circles a point on the ground.

use std::f32::consts::TAU;

use bevy::{
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit},
    pbr::{DistanceFog, FogFalloff},
    post_process::bloom::Bloom,
    prelude::*,
    window::PrimaryWindow,
};
use cairnhold_sim::{Map, Sim};

use crate::{
    HAZE, Match,
    keys::{Deed, Wanted},
    loading::loaded,
    matches::{Lasting, SetUp},
    menu::{Menu, closed},
    options::View,
    selection::PLAYER,
    terrain::drawn_height,
};

/// Metres of the camera above the ground it looks at, zoomed all the way in and out,
/// from the source: `DefaultCameraMinHeight` and `DefaultCameraMaxHeight`.
const LOWEST: f32 = 12.0;
const HIGHEST: f32 = 30.0;
/// Degrees it looks down from the horizon at every zoom: `DefaultCameraPitchAngle`.
const PITCH: f32 = 37.5;
/// Degrees that it sees across a screen of 4:3, as in the source's engine. Wider
/// screens see more at the sides.
const ACROSS: f32 = 50.0;
/// Lowest the camera may be above the ground, in metres.
const CLEARANCE: f32 = 3.0;
/// Pixels from the window's edge where the view starts to scroll.
const EDGE: f32 = 6.0;

pub struct CameraPlugin {
    pub start: Option<View>,
}

/// What the camera looks at. The camera itself is placed from this.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct Focus {
    /// Metres east and north.
    at: Vec2,
    distance: f32,
    /// Radians clockwise from looking north.
    turn: f32,
}

/// Where the player is steering to. `Focus` follows it smoothly.
#[derive(Resource)]
pub struct Goal(Focus);

impl Goal {
    #[cfg(test)]
    pub fn at(&self) -> Vec2 {
        self.0.at
    }

    /// Moves the view to a place in metres east and north.
    pub fn look_at(&mut self, at: Vec2, map: &Map) {
        self.0 = Focus { at, ..self.0 }.limited(map);
    }
}

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        let sim = &app.world().resource::<Match>().0;
        let focus = self.start.map_or(Focus::first(sim), |start| Focus {
            at: Vec2::new(start.east, start.north),
            distance: start.distance,
            turn: start.turn.to_radians(),
        });
        let focus = focus.limited(sim.map());
        app.insert_resource(focus)
            .insert_resource(Goal(focus))
            .add_systems(Startup, spawn)
            .add_systems(SetUp, start_again)
            .add_systems(
                Update,
                (
                    steer.run_if(resource_exists::<Menu>.and_then(closed)),
                    follow,
                    place,
                )
                    .chain()
                    .run_if(loaded),
            );
    }
}

/// Where the player looks first: at their army if they have one already, or else at
/// their fortress.
fn first_sight(sim: &Sim) -> Option<Vec2> {
    army_middle(sim).or_else(|| {
        let mut own = sim.buildings().iter().filter(|b| b.owner() == PLAYER);
        let at = own.find(|b| b.stats().haven)?.position();
        Some(Vec2::new(at.x.to_f32(), at.y.to_f32()))
    })
}

/// The middle of where the player's battalions stand or are going, if there are any.
/// Builders don't count.
fn army_middle(sim: &Sim) -> Option<Vec2> {
    let own: Vec<Vec2> = sim
        .battalions()
        .iter()
        .filter(|battalion| battalion.owner() == PLAYER && !battalion.is_builder())
        .map(|battalion| {
            battalion
                .destination()
                .map_or(battalion.position(), |to| to.at)
        })
        .map(|at| Vec2::new(at.x.to_f32(), at.y.to_f32()))
        .collect();
    (!own.is_empty()).then(|| own.iter().sum::<Vec2>() / own.len() as f32)
}

/// Metres from the camera to what it looks at, zoomed all the way in.
fn nearest() -> f32 {
    LOWEST / PITCH.to_radians().sin()
}

/// The same, zoomed all the way out.
fn farthest() -> f32 {
    HIGHEST / PITCH.to_radians().sin()
}

fn lens() -> PerspectiveProjection {
    let up = (ACROSS.to_radians() / 2.0).tan() * 3.0 / 4.0;
    PerspectiveProjection {
        fov: 2.0 * up.atan(),
        ..default()
    }
}

fn map_size(map: &Map) -> Vec2 {
    Vec2::new(map.size().x.to_f32(), map.size().y.to_f32())
}

impl Focus {
    /// Where a match begins.
    fn first(sim: &Sim) -> Self {
        Self {
            at: first_sight(sim).unwrap_or(map_size(sim.map()) / 2.0),
            distance: farthest(),
            turn: 0.0,
        }
    }

    /// Kept on the map and within the zoom limits.
    fn limited(self, map: &Map) -> Self {
        Self {
            at: self.at.clamp(Vec2::ZERO, map_size(map)),
            distance: self.distance.clamp(nearest(), farthest()),
            turn: self.turn,
        }
    }

    /// Moved by `amount` as seen on screen: x to the right, y away.
    fn panned(self, amount: Vec2) -> Self {
        let away = Vec2::new(self.turn.sin(), self.turn.cos());
        let right = Vec2::new(away.y, -away.x);
        Self {
            at: self.at + right * amount.x + away * amount.y,
            ..self
        }
    }

    fn camera(self, map: &Map) -> Transform {
        let pitch = PITCH.to_radians();
        let target = Vec3::new(
            self.at.x,
            drawn_height(map, self.at.x, self.at.y).max(0.0),
            -self.at.y,
        );
        let back = Vec3::new(-self.turn.sin(), 0.0, self.turn.cos());
        let mut eye = target + (back * pitch.cos() + Vec3::Y * pitch.sin()) * self.distance;
        eye.y = eye
            .y
            .max(drawn_height(map, eye.x, -eye.z).max(0.0) + CLEARANCE);
        Transform::from_translation(eye).looking_at(target, Vec3::Y)
    }
}

fn spawn(mut commands: Commands, focus: Res<Focus>, current: Res<Match>) {
    commands.spawn((
        Lasting,
        Camera3d::default(),
        Projection::Perspective(lens()),
        focus.camera(current.0.map()),
        Bloom::NATURAL,
        DistanceFog {
            color: HAZE,
            directional_light_color: Color::srgba(1.0, 0.85, 0.6, 0.35),
            directional_light_exponent: 12.0,
            falloff: FogFalloff::from_visibility_squared(900.0),
        },
    ));
}

fn start_again(
    current: Res<Match>,
    mut focus: ResMut<Focus>,
    mut goal: ResMut<Goal>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
) {
    let (sim, map) = (&current.0, current.0.map());
    *focus = Focus::first(sim).limited(map);
    goal.0 = *focus;
    // While the match loads too, as what is in view is what gets ready.
    **camera = focus.camera(map);
}

/// Which way the pointer pushes the view: nonzero only at the window's edges.
fn edge_push(pointer: Vec2, window: Vec2) -> Vec2 {
    let push = |at: f32, size: f32| f32::from(at >= size - EDGE) - f32::from(at <= EDGE);
    // Window positions count downwards.
    Vec2::new(push(pointer.x, window.x), -push(pointer.y, window.y))
}

fn steer(
    mut goal: ResMut<Goal>,
    current: Res<Match>,
    keys: Option<Res<ButtonInput<KeyCode>>>,
    wanted: Wanted,
    buttons: Option<Res<ButtonInput<MouseButton>>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    time: Res<Time<Real>>,
) {
    let (Some(keys), Some(buttons), Some(window)) = (keys, buttons, window) else {
        return;
    };
    // The arrows always move the view.
    let is = |deed, arrow| f32::from(wanted.is(deed) || keys.pressed(arrow));
    let mut push = Vec2::new(
        is(Deed::MoveRight, KeyCode::ArrowRight) - is(Deed::MoveLeft, KeyCode::ArrowLeft),
        is(Deed::MoveAway, KeyCode::ArrowUp) - is(Deed::MoveBack, KeyCode::ArrowDown),
    );
    if window.focused
        && let Some(pointer) = window.cursor_position()
    {
        push += edge_push(pointer, window.size());
    }
    let mut next = goal.0;
    let seconds = seconds(&time);
    // Faster from higher up, so the ground crosses the screen at a steady rate.
    next = next.panned(push.clamp_length_max(1.0) * next.distance * 0.9 * seconds);
    let turn = f32::from(wanted.is(Deed::TurnRight)) - f32::from(wanted.is(Deed::TurnLeft));
    next.turn += turn * 1.8 * seconds;
    if buttons.pressed(MouseButton::Middle) {
        next.turn += motion.delta.x * 0.005;
    }
    let notches = match scroll.unit {
        MouseScrollUnit::Line => scroll.delta.y,
        MouseScrollUnit::Pixel => scroll.delta.y / 40.0,
    };
    next.distance *= 0.88_f32.powf(notches);
    goal.0 = next.limited(current.0.map());
}

/// Since the last frame, whatever the match's own time does. No more than a slow frame
/// takes, so that nothing jumps after a long one.
fn seconds(time: &Time<Real>) -> f32 {
    time.delta_secs().min(0.25)
}

fn follow(mut focus: ResMut<Focus>, mut goal: ResMut<Goal>, time: Res<Time<Real>>) {
    let share = 1.0 - (-14.0 * seconds(&time)).exp();
    focus.at = focus.at.lerp(goal.0.at, share);
    focus.distance = focus.distance.lerp(goal.0.distance, share);
    focus.turn = focus.turn.lerp(goal.0.turn, share);
    // Unwind whole turns from both together, so nothing jumps.
    if focus.turn.abs() > TAU {
        let whole = TAU * focus.turn.signum();
        focus.turn -= whole;
        goal.0.turn -= whole;
    }
}

fn place(
    focus: Res<Focus>,
    current: Res<Match>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
) {
    **camera = focus.camera(current.0.map());
}

#[cfg(test)]
mod tests {
    use cairnhold_sim::{Faction, Place};

    use super::*;

    fn focus(x: f32, y: f32, distance: f32, turn: f32) -> Focus {
        Focus {
            at: Vec2::new(x, y),
            distance,
            turn,
        }
    }

    #[test]
    fn a_match_starts_at_the_players_own_fortress() {
        for place in Place::ALL {
            let sim = Sim::skirmish_in(place, 0, [Faction::Valemark, Faction::HollowCourt]);
            let start = place.starts().next().unwrap();
            let start = Vec2::new(start.x.to_f32(), start.y.to_f32());
            let at = first_sight(&sim).unwrap();
            assert!(at.distance(start) < 2.0, "{place:?}: {at} for {start}");
            // The edge of the map doesn't push the view away.
            assert_eq!(focus(at.x, at.y, 50.0, 0.0).limited(sim.map()).at, at);
        }
        assert_eq!(first_sight(&Sim::new(0)), None);
    }

    #[test]
    fn starts_at_the_players_own_army() {
        let sim = crate::first_match();
        let middle = army_middle(&sim).unwrap();
        assert_eq!(first_sight(&sim), Some(middle));
        for battalion in sim.battalions().iter().filter(|b| !b.is_builder()) {
            let at = Vec2::new(
                battalion.position().x.to_f32(),
                battalion.position().y.to_f32(),
            );
            assert_eq!(battalion.owner() == PLAYER, at.distance(middle) < 20.0);
        }
        assert_eq!(army_middle(&Sim::new(0)), None);
    }

    #[test]
    fn stays_on_the_map_and_within_zoom_limits() {
        let map = Map::river_valley(0);
        let far = focus(-50.0, 9_999.0, 9_999.0, 0.0).limited(&map);
        assert_eq!(far, focus(0.0, map_size(&map).y, farthest(), 0.0));
        assert_eq!(focus(9.0, 9.0, 0.0, 0.0).limited(&map).distance, nearest());
    }

    #[test]
    fn heights_angle_and_lens_are_those_of_the_source() {
        let map = Map::river_valley(0);
        let middle = map_size(&map) / 2.0;
        // 120 and 300 there, where 10 are a metre.
        for (zoom, height) in [(0.0, 12.0), (9_999.0, 30.0)] {
            let focus = focus(middle.x, middle.y, zoom, 0.0).limited(&map);
            let camera = focus.camera(&map);
            let ground = drawn_height(&map, middle.x, middle.y).max(0.0);
            let above = camera.translation.y - ground;
            assert!((above - height).abs() < 0.01, "{above} m, not {height}");
            let down = (-camera.forward().y).asin().to_degrees();
            assert!((down - 37.5).abs() < 0.01, "looks down {down} degrees");
        }
        let up = (lens().fov / 2.0).tan();
        let across = 2.0 * (up * 4.0 / 3.0).atan().to_degrees();
        assert!((across - 50.0).abs() < 0.01, "{across} degrees across");
    }

    #[test]
    fn stays_above_the_ground_everywhere() {
        let map = Map::river_valley(0);
        for i in 0..2_000 {
            let place = focus(
                (i * 37 % 193) as f32,
                (i * 71 % 193) as f32,
                [nearest(), 30.0, farthest()][i % 3],
                i as f32,
            );
            let eye = place.camera(&map).translation;
            let above = eye.y - drawn_height(&map, eye.x, -eye.z);
            assert!(above > CLEARANCE - 0.01, "{above} above ground: {place:?}");
        }
    }

    #[test]
    fn panning_follows_the_screen() {
        let north = focus(50.0, 50.0, 50.0, 0.0).panned(Vec2::Y);
        assert!(north.at.distance(Vec2::new(50.0, 51.0)) < 0.001);
        // Turned to face east: away is east, and right is south.
        let east = focus(50.0, 50.0, 50.0, TAU / 4.0);
        assert!(east.panned(Vec2::Y).at.distance(Vec2::new(51.0, 50.0)) < 0.001);
        assert!(east.panned(Vec2::X).at.distance(Vec2::new(50.0, 49.0)) < 0.001);
    }

    #[test]
    fn camera_faces_the_way_it_is_turned() {
        let map = Map::river_valley(0);
        let forward = focus(90.0, 90.0, 50.0, TAU / 4.0).camera(&map).forward();
        assert!(forward.x > 0.5 && forward.z.abs() < 0.01, "{forward:?}");
    }

    #[test]
    fn scrolls_only_at_the_edges() {
        let window = Vec2::new(800.0, 600.0);
        assert_eq!(edge_push(Vec2::new(400.0, 300.0), window), Vec2::ZERO);
        assert_eq!(edge_push(Vec2::new(799.0, 300.0), window), Vec2::X);
        assert_eq!(edge_push(Vec2::new(400.0, 1.0), window), Vec2::Y);
    }
}
