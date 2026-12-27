//! Watches a match again: a bar with the time and what happened, at any speed, through
//! the eyes of either side or of both.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use bevy::{
    ecs::{schedule::ScheduleLabel, system::SystemParam},
    prelude::*,
    ui::ComputedUiTargetCamera,
    ui_widgets::Activate,
};
use cairnhold_ai::Ai;
use cairnhold_sim::{PlayerId, Sim, TICKS_PER_SECOND};

use crate::{
    Match, Opponents,
    loading::{Loading, MakeWorld, loaded},
    look::{BOLD, FAINT, Skin, TEXT, TITLE, button_of, label, label_in},
    matches::{place_name, side_name},
    menu::{Menu, Page, closed},
    pages::{self, add_button},
    records::{self, About, Feed, Moment, clock},
    selection::PLAYER,
    step_match,
};

const SPEEDS: [u32; 4] = [1, 2, 4, 8];
/// A player who doesn't exist, from whom nothing is hidden.
const EVERYONE: PlayerId = PlayerId(u8::MAX);
/// Whose eyes there are, in the order of the buttons.
pub const EYES: [PlayerId; 3] = [EVERYONE, PLAYER, PlayerId(1)];
/// The most copies of the match to keep, for going back.
const COPIES: u64 = 12;
/// How long to look for a place in the match before the next frame.
const SLICE: Duration = Duration::from_millis(40);
/// The width in pixels that the line of the match has at least, and that a letter over
/// it takes.
const LINE: f32 = 1300.0;
const LETTER: f32 = 9.0;
const FIRE: Color = Color::srgb(0.89, 0.48, 0.20);
const MARK: Color = Color::srgb(0.94, 0.91, 0.83);

pub struct ReplayPlugin;

/// Draws the match as it is now, after everything that followed it was taken away.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
pub struct Redraw;

/// For what is drawn of soldiers, buildings and arrows, and is made again when missing.
#[derive(Component)]
pub struct Follows;

/// The replay that is on.
#[derive(Resource)]
pub struct Watching {
    about: About,
    speed: usize,
    eyes: usize,
    is_paused: bool,
    /// Where on the line the pointer has the knob, from 0 to 1.
    held: Option<f32>,
    /// The tick to go to.
    to: Option<u64>,
    /// How the match was at some ticks.
    copies: BTreeMap<u64, Copy>,
}

struct Copy {
    sim: Sim,
    opponents: Vec<Ai>,
    feed: Feed,
}

/// What a button on the bar does.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Play,
    Speed(usize),
    See(usize),
}

/// The line of the match, from its start to its end.
#[derive(Component)]
pub struct Line;

/// The part of it that was watched.
#[derive(Component)]
struct Watched;

/// Where it is now.
#[derive(Component)]
struct Knob;

#[derive(Component)]
struct PlayWord;

#[derive(Component)]
struct Now;

/// A run condition: this is a replay, which nobody plays.
pub fn watching(watching: Option<Res<Watching>>) -> bool {
    watching.is_some()
}

impl Plugin for ReplayPlugin {
    fn build(&self, app: &mut App) {
        app.init_schedule(Redraw)
            .add_observer(act)
            .add_observer(hold)
            .add_observer(drag)
            .add_observer(let_go)
            .add_observer(end_drag)
            .add_systems(MakeWorld, setup)
            .add_systems(FixedUpdate, remember.after(step_match).run_if(loaded))
            .add_systems(
                Update,
                (
                    press_keys.run_if(resource_exists::<Menu>.and_then(closed)),
                    seek,
                    show,
                )
                    .chain()
                    .run_if(watching)
                    .run_if(loaded),
            );
    }
}

impl Watching {
    /// `sim` and the others are the match at its start.
    pub fn new(about: About, sim: Sim, opponents: Vec<Ai>, feed: Feed) -> Self {
        let start = Copy {
            sim,
            opponents,
            feed,
        };
        Self {
            about,
            speed: 0,
            eyes: 0,
            is_paused: false,
            held: None,
            to: None,
            copies: [(0, start)].into(),
        }
    }

    pub fn is_seeking(&self) -> bool {
        self.to.is_some()
    }

    fn is_over(&self, sim: &Sim) -> bool {
        sim.ending().is_some() || sim.tick() >= self.about.ticks
    }

    /// Whether to keep a copy of this tick: every minute, or less often in long matches.
    fn wants(&self, tick: u64) -> bool {
        let minute = u64::from(60 * TICKS_PER_SECOND);
        let apart = minute.max(self.about.ticks / COPIES + 1);
        tick.is_multiple_of(apart) && !self.copies.contains_key(&tick)
    }

    /// The copy to go on from to a tick, if that is quicker than from where it is now.
    fn before(&self, to: u64, now: u64) -> Option<&Copy> {
        let (tick, copy) = self.copies.range(..=to).next_back()?;
        (to < now || *tick > now).then_some(copy)
    }

    fn go_to_held(&mut self) {
        if let Some(at) = self.held.take() {
            self.to = Some((at * self.about.ticks as f32) as u64);
        }
    }

    /// Goes on, or stops. At the end it starts again.
    fn toggle(&mut self, sim: &Sim) {
        if self.is_over(sim) {
            self.to = Some(0);
            self.is_paused = false;
        } else {
            self.is_paused ^= true;
        }
    }
}

fn remember(
    watching: Option<ResMut<Watching>>,
    current: Res<Match>,
    opponents: Option<Res<Opponents>>,
    feed: Option<Res<Feed>>,
) {
    if let (Some(mut watching), Some(opponents), Some(feed)) = (watching, opponents, feed)
        && watching.wants(current.0.tick())
    {
        let copy = Copy {
            sim: current.0.clone(),
            opponents: opponents.0.clone(),
            feed: feed.clone(),
        };
        watching.copies.insert(current.0.tick(), copy);
    }
}

/// Time stands still in menus and when a replay is stopped, and goes faster if wanted.
pub fn keep_time(
    menu: Option<Res<Menu>>,
    watching: Option<Res<Watching>>,
    time: Option<ResMut<Time<Virtual>>>,
) {
    let Some(mut time) = time else { return };
    let is_open = menu.is_some_and(|menu| menu.is_open());
    let is_stopped = watching
        .as_ref()
        .is_some_and(|watching| watching.is_paused || watching.to.is_some());
    let speed = watching.map_or(1, |watching| SPEEDS[watching.speed]) as f32;
    if time.is_paused() != (is_open || is_stopped) {
        if is_open || is_stopped {
            time.pause();
        } else {
            time.unpause();
        }
    }
    if time.relative_speed() != speed {
        time.set_relative_speed(speed);
    }
}

fn act(
    click: On<Activate>,
    actions: Query<&Action>,
    watching: Option<ResMut<Watching>>,
    current: Option<ResMut<Match>>,
    mut commands: Commands,
) {
    let (Ok(&action), Some(mut watching), Some(mut current)) =
        (actions.get(click.entity), watching, current)
    else {
        return;
    };
    match action {
        Action::Play => watching.toggle(&current.0),
        Action::Speed(speed) => watching.speed = speed,
        Action::See(eyes) => {
            watching.eyes = eyes;
            current.1 = EYES[eyes];
            commands.queue(redraw);
        }
    }
}

fn press_keys(
    keys: Option<Res<ButtonInput<KeyCode>>>,
    mut watching: ResMut<Watching>,
    current: Res<Match>,
) {
    if keys.is_some_and(|keys| keys.just_pressed(KeyCode::Space)) {
        watching.toggle(&current.0);
    }
}

/// Where on the line a pointer is, from 0 to 1.
#[derive(SystemParam)]
struct Place<'w, 's> {
    line: Query<
        'w,
        's,
        (
            &'static ComputedNode,
            &'static UiGlobalTransform,
            &'static ComputedUiTargetCamera,
        ),
        With<Line>,
    >,
    cameras: Query<'w, 's, &'static Camera>,
}

impl Place<'_, '_> {
    fn of(&self, on: Entity, pointer: &Pointer) -> Option<f32> {
        let (node, transform, camera) = self.line.get(on).ok()?;
        let scale = self.cameras.get(camera.get()?).ok()?;
        let at = pointer.position * scale.target_scaling_factor().unwrap_or(1.0);
        let at = node.normalize_point(*transform, at)?;
        // The middle is 0. The ends are easier to hit than their one pixel.
        Some((at.x * 1.01 + 0.5).clamp(0.0, 1.0))
    }
}

/// While the button is held on the line, only the knob moves.
fn hold(press: On<PointerPress>, place: Place, watching: Option<ResMut<Watching>>) {
    if press.button == PointerButton::Primary
        && let (Some(at), Some(mut watching)) = (place.of(press.entity, &press.pointer), watching)
    {
        watching.held = Some(at);
    }
}

fn drag(drag: On<PointerDrag>, place: Place, watching: Option<ResMut<Watching>>) {
    if let (Some(at), Some(mut watching)) = (place.of(drag.entity, &drag.pointer), watching)
        && watching.held.is_some()
    {
        watching.held = Some(at);
    }
}

/// Goes to where the button is let go.
fn let_go(_: On<PointerRelease>, watching: Option<ResMut<Watching>>) {
    if let Some(mut watching) = watching {
        watching.go_to_held();
    }
}

/// The same after a drag, which can end where there is nothing to let go on.
fn end_drag(_: On<PointerDragEnd>, watching: Option<ResMut<Watching>>) {
    if let Some(mut watching) = watching {
        watching.go_to_held();
    }
}

/// Goes on to the tick that is wanted, from the nearest copy before it. A long way takes
/// several frames.
fn seek(world: &mut World) {
    let Some(to) = world.resource::<Watching>().to else {
        return;
    };
    let start = Instant::now();
    let is_there = world.resource_scope(|world, mut watching: Mut<Watching>| {
        world.resource_scope(|world, mut current: Mut<Match>| {
            if let Some(copy) = watching.before(to, current.0.tick()) {
                current.0 = copy.sim.clone();
                world.insert_resource(Opponents(copy.opponents.clone()));
                world.insert_resource(copy.feed.clone());
            }
            while current.0.tick() < to && !watching.is_over(&current.0) {
                if start.elapsed() > SLICE {
                    return false;
                }
                world.resource_scope(|world, mut feed: Mut<Feed>| {
                    let mut opponents = world.resource_mut::<Opponents>();
                    records::step(&mut current.0, &mut opponents.0, None, Some(&mut feed));
                });
                if watching.wants(current.0.tick()) {
                    let copy = Copy {
                        sim: current.0.clone(),
                        opponents: world.resource::<Opponents>().0.clone(),
                        feed: world.resource::<Feed>().clone(),
                    };
                    watching.copies.insert(current.0.tick(), copy);
                }
            }
            watching.to = None;
            true
        })
    });
    if is_there {
        redraw(world);
    }
}

/// Takes away all that is drawn of the match, and draws it as it is now. Otherwise those
/// who aren't there yet would fall down dead.
fn redraw(world: &mut World) {
    let mut drawn = world.query_filtered::<Entity, With<Follows>>();
    let drawn: Vec<Entity> = drawn.iter(world).collect();
    for part in drawn {
        if let Ok(part) = world.get_entity_mut(part) {
            part.despawn();
        }
    }
    if *world.resource::<Loading>() == Loading::Done {
        world.run_schedule(Redraw);
    }
}

/// Where the marks on the line are, from 0 to 1, and which have room for their words. The
/// ones that matter most come first.
fn marks(moments: &[(u64, Moment)], ticks: u64) -> Vec<(f32, Option<&'static str>)> {
    let mut order: Vec<usize> = (0..moments.len()).collect();
    order.sort_by_key(|&place| match moments[place].1 {
        Moment::FortressFalls => 0,
        Moment::HeroFalls => 1,
        Moment::FirstFight => 2,
        Moment::BuildingLost => 3,
    });
    let mut taken: Vec<(f32, f32)> = Vec::new();
    let mut marks: Vec<_> = moments
        .iter()
        .map(|(tick, _)| (*tick as f32 / ticks.max(1) as f32, None))
        .collect();
    for place in order {
        let words = moments[place].1.words();
        let (left, right) = span(marks[place].0, words);
        if taken.iter().all(|other| right < other.0 || other.1 < left) {
            taken.push((left, right));
            marks[place].1 = Some(words);
        }
    }
    marks
}

/// How much of the line some words take that are over a place on it. They don't stick out
/// of it at the ends.
fn span(at: f32, words: &str) -> (f32, f32) {
    let wide = words.len() as f32 * LETTER / LINE;
    let left = (at - wide / 2.0).clamp(0.0, 1.0 - wide);
    (left, left + wide)
}

fn setup(watching: Option<Res<Watching>>, feed: Option<Res<Feed>>, mut commands: Commands) {
    let (Some(watching), Some(feed)) = (watching, feed) else {
        return;
    };
    let about = &watching.about;
    let corner = |left, right| Node {
        position_type: PositionType::Absolute,
        left,
        right,
        top: px(20),
        ..default()
    };
    let name = Node {
        flex_direction: FlexDirection::Column,
        padding: UiRect::axes(px(30), px(20)),
        ..corner(px(24), auto())
    };
    let [own, enemy] = [about.terms.side, about.terms.enemy].map(side_name);
    let sides = format!("{}, {own} against {enemy}", place_name(about.terms.place));
    commands.spawn((
        name,
        Skin::Slab,
        GlobalZIndex(20),
        children![
            label_in(TITLE, "Replay", 26.0, TEXT),
            label(&sides, 19.0, FAINT)
        ],
    ));
    commands
        .spawn((corner(auto(), px(24)), GlobalZIndex(20)))
        .with_children(|corner| {
            let leave = pages::Action::Go(Page::Replays);
            add_button(corner, leave, Skin::Stone, "Leave", (px(130), 54.0, 21.0));
        });
    let bar = Node {
        position_type: PositionType::Absolute,
        left: px(24),
        right: px(24),
        bottom: px(22),
        padding: UiRect::new(px(38), px(38), px(30), px(24)),
        flex_direction: FlexDirection::Column,
        row_gap: px(12),
        ..default()
    };
    commands
        .spawn((bar, Skin::Slab, GlobalZIndex(20)))
        .with_children(|bar| {
            add_line(bar, &marks(feed.moments(), about.ticks));
            add_controls(bar, &watching);
        });
}

fn add_line(bar: &mut ChildSpawnerCommands, marks: &[(f32, Option<&'static str>)]) {
    let line = Node {
        width: percent(100),
        height: px(44),
        ..default()
    };
    let part = |left: f32, top: f32, width: Val, height: f32| Node {
        position_type: PositionType::Absolute,
        left: percent(left * 100.0),
        top: px(top),
        width,
        height: px(height),
        ..default()
    };
    bar.spawn((Line, line)).with_children(|line| {
        let groove = Node {
            border: UiRect::all(px(1)),
            ..part(0.0, 28.0, percent(100), 10.0)
        };
        line.spawn((
            groove,
            BackgroundColor(Color::srgb(0.043, 0.055, 0.043)),
            BorderColor::all(Color::srgb(0.49, 0.40, 0.22)),
        ));
        let watched = part(0.0, 29.0, px(0), 8.0);
        line.spawn((Watched, watched, BackgroundColor(FIRE)));
        for (at, words) in marks {
            line.spawn((part(*at, 24.0, px(3), 17.0), BackgroundColor(MARK)));
            if let Some(words) = words {
                let (left, right) = span(*at, words);
                let room = Node {
                    justify_content: JustifyContent::Center,
                    ..part(left, 0.0, percent((right - left) * 100.0), 22.0)
                };
                line.spawn(room).with_child(label(words, 17.0, TEXT));
            }
        }
        let knob = Node {
            margin: UiRect::left(px(-8)),
            border: UiRect::all(px(2)),
            ..part(0.0, 22.0, px(16), 22.0)
        };
        line.spawn((
            Knob,
            knob,
            BackgroundColor(MARK),
            BorderColor::all(Color::srgb(0.10, 0.11, 0.10)),
        ));
    });
}

fn add_controls(bar: &mut ChildSpawnerCommands, watching: &Watching) {
    let row = |gap: f32| Node {
        align_items: AlignItems::Center,
        column_gap: px(gap),
        ..default()
    };
    let whole = Node {
        width: percent(100),
        justify_content: JustifyContent::SpaceBetween,
        ..row(20.0)
    };
    let button = |width: f32| Node {
        min_width: px(width),
        height: px(46),
        padding: UiRect::horizontal(px(16)),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    };
    let choice = |row: &mut ChildSpawnerCommands, action: Action, text: &str| {
        row.spawn((
            action,
            button_of(skin(action, watching), button(54.0)),
            children![label_in(BOLD, text, 18.0, TEXT)],
        ));
    };
    bar.spawn(whole).with_children(|whole| {
        whole.spawn(row(8.0)).with_children(|row| {
            row.spawn((
                Action::Play,
                button_of(Skin::Stone, button(92.0)),
                children![(PlayWord, label_in(BOLD, "Pause", 19.0, TEXT))],
            ));
            let now = Node {
                margin: UiRect::left(px(12)),
                ..default()
            };
            row.spawn((Now, now, label_in(BOLD, "0:00", 22.0, TEXT)));
            let length = format!("of {}", clock(watching.about.ticks));
            row.spawn(label(&length, 19.0, FAINT));
        });
        whole.spawn(row(8.0)).with_children(|row| {
            row.spawn(label("Speed", 19.0, TEXT));
            for (place, speed) in SPEEDS.iter().enumerate() {
                choice(row, Action::Speed(place), &format!("{speed}×"));
            }
        });
        whole.spawn(row(8.0)).with_children(|row| {
            row.spawn(label("See as", 19.0, TEXT));
            let terms = &watching.about.terms;
            let mut names = [side_name(terms.side), side_name(terms.enemy)];
            if terms.side == terms.enemy {
                names = ["You", "Enemy"];
            }
            for (place, name) in ["Everyone", names[0], names[1]].iter().enumerate() {
                choice(row, Action::See(place), name);
            }
        });
    });
}

fn skin(action: Action, watching: &Watching) -> Skin {
    let is_chosen = match action {
        Action::Play => false,
        Action::Speed(speed) => watching.speed == speed,
        Action::See(eyes) => watching.eyes == eyes,
    };
    if is_chosen { Skin::Chosen } else { Skin::Stone }
}

/// Shows on the bar how far it is.
fn show(
    watching: Res<Watching>,
    current: Res<Match>,
    buttons: Query<(Entity, &Action, &Skin)>,
    mut parts: Query<(&mut Node, Has<Knob>), Or<(With<Knob>, With<Watched>)>>,
    mut texts: Query<(&mut Text, Has<Now>), Or<(With<Now>, With<PlayWord>)>>,
    mut commands: Commands,
) {
    let tick = current.0.tick();
    let watched = tick as f32 / watching.about.ticks.max(1) as f32;
    // The knob is where the pointer has it, and then where the match will be.
    let knob = match (watching.held, watching.to) {
        (Some(at), _) => at,
        (None, Some(to)) => to as f32 / watching.about.ticks.max(1) as f32,
        (None, None) => watched,
    };
    for (mut node, is_knob) in &mut parts {
        if is_knob {
            node.left = percent(knob * 100.0);
        } else {
            node.width = percent(watched * 100.0);
        }
    }
    let word = if watching.is_over(&current.0) {
        "Again"
    } else if watching.is_paused {
        "Play"
    } else {
        "Pause"
    };
    for (mut text, is_now) in &mut texts {
        let wanted = if is_now { clock(tick) } else { word.into() };
        if text.0 != wanted {
            text.0 = wanted;
        }
    }
    if watching.is_changed() {
        for (button, action, now) in &buttons {
            let wanted = skin(*action, &watching);
            if *now != wanted {
                commands.entity(button).try_insert(wanted);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_over_the_line_leave_each_other_room() {
        let mut moments = vec![(100, Moment::FirstFight), (9_990, Moment::FortressFalls)];
        moments.extend((0..30).map(|i| (5_000 + i * 10, Moment::BuildingLost)));
        moments.push((5_100, Moment::HeroFalls));
        let marks = marks(&moments, 10_000);
        assert_eq!(marks.len(), moments.len(), "each has its mark");
        let words: Vec<_> = marks.iter().filter_map(|mark| mark.1).collect();
        assert_eq!(words, ["First fight", "Fortress falls", "Hero falls"]);
        let mut spans: Vec<_> = marks
            .iter()
            .filter_map(|(at, words)| Some(span(*at, (*words)?)))
            .collect();
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(spans[0].0 >= 0.0 && spans[2].1 <= 1.0, "{spans:?}");
        assert!(spans.is_sorted_by(|a, b| a.1 < b.0), "{spans:?}");
    }

    #[test]
    fn copies_are_kept_each_minute_but_never_many() {
        let terms = crate::matches::Terms::default();
        for (ticks, most) in [(6_000, 6), (22_000, 13), (90_000, 13)] {
            let about = About {
                version: String::new(),
                name: String::new(),
                when: 0,
                terms: terms.clone(),
                seed: 0,
                ticks,
                won: None,
            };
            let feed = Feed::new(records::Course::default());
            let watching = Watching::new(about, terms.sim(0), Vec::new(), feed);
            let kept = (0..=ticks).filter(|tick| watching.wants(*tick)).count();
            assert!((2..=most).contains(&kept), "{kept} for {ticks}");
            assert!(
                watching.before(5, 9).is_some(),
                "the start is there from the start"
            );
            assert!(watching.before(9, 5).is_none(), "nothing is nearer");
        }
    }
}
