//! What a match is started with, and how one gives way to the next without closing the
//! game.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bevy::{
    ecs::{schedule::ScheduleLabel, system::SystemParam},
    prelude::*,
    window::PrimaryWindow,
};
use cairnhold_ai::{Ai, Skill};
use cairnhold_sim::{Faction, HouseRules, Map, Place, PlayerId, Sim};
use serde::{Deserialize, Serialize};

use crate::{
    Match, Opponents,
    loading::{self, Loading},
    look::Style,
    options::Options,
    records::{self, About, Course, Feed, Tape},
    replay::{self, Watching},
    saving,
    settings::Settings,
};

/// A map's land is always the same, so that players can learn it.
const LAND: u64 = 0;

/// What was chosen for a match.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Terms {
    pub side: Faction,
    pub enemy: Faction,
    pub place: Place,
    pub skill: Skill,
    pub rules: HouseRules,
}

/// Puts back whatever belongs to one match. Runs before `MakeWorld`, for every match that
/// is started from a menu.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
pub struct SetUp;

/// Counts the matches.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct Round(u32);

/// For what stays from match to match. Everything else that is drawn goes with its match.
#[derive(Component)]
pub struct Lasting;

/// Like `Local`, but as new in every match.
#[derive(SystemParam)]
pub struct PerMatch<'w, 's, T: Default + Send + 'static> {
    round: Option<Res<'w, Round>>,
    kept: Local<'s, (Round, T)>,
}

pub struct MatchesPlugin;

impl Default for Terms {
    fn default() -> Self {
        Self {
            side: Faction::Valemark,
            enemy: Faction::HollowCourt,
            place: Place::default(),
            skill: Skill::default(),
            rules: HouseRules::default(),
        }
    }
}

impl From<&Options> for Terms {
    fn from(options: &Options) -> Self {
        let default = Self::default();
        let side = options.side.unwrap_or(default.side);
        Self {
            side,
            enemy: match side {
                Faction::HollowCourt => Faction::Valemark,
                _ => Faction::HollowCourt,
            },
            place: options.place.unwrap_or_default(),
            skill: options.level.unwrap_or_default(),
            rules: options.rules,
        }
    }
}

impl Terms {
    /// The match at its start.
    pub fn sim(&self, seed: u64) -> Sim {
        let map = Map::of(self.place, LAND);
        Sim::skirmish_on(map, seed, [self.side, self.enemy]).with(self.rules)
    }

    pub fn words(&self) -> String {
        format!("{}, {} enemy", place_name(self.place), self.skill_name())
    }

    /// Who fights whom.
    pub fn sides(&self) -> String {
        let [own, enemy] = [self.side, self.enemy].map(side_name);
        format!("{own} against {enemy}, {}", self.skill_name())
    }

    fn skill_name(&self) -> String {
        format!("{:?}", self.skill).to_lowercase()
    }
}

pub fn place_name(place: Place) -> &'static str {
    match place {
        Place::Valley => "The valley",
        Place::Highland => "The highland",
    }
}

pub fn side_name(side: Faction) -> &'static str {
    match side {
        Faction::Valemark => "Valemark",
        Faction::HollowCourt => "Hollow Court",
        Faction::Neutral => "Nobody",
    }
}

impl<T: Default + Send + 'static> PerMatch<'_, '_, T> {
    pub fn get(&mut self) -> &mut T {
        let round = self.round.as_deref().copied().unwrap_or_default();
        if self.kept.0 != round {
            *self.kept = (round, T::default());
        }
        &mut self.kept.1
    }
}

impl Plugin for MatchesPlugin {
    fn build(&self, app: &mut App) {
        app.init_schedule(SetUp)
            .init_resource::<Round>()
            .add_systems(Update, rest.run_if(resource_changed::<Loading>));
    }
}

/// The camera draws nothing while there is no match. Without a window it has to, as
/// menus are drawn with it.
fn rest(
    loading: Res<Loading>,
    windows: Query<(), With<PrimaryWindow>>,
    mut cameras: Query<&mut Camera, With<Camera3d>>,
) {
    let works = *loading != Loading::Title || windows.is_empty();
    for mut camera in &mut cameras {
        if camera.is_active != works {
            camera.is_active = works;
        }
    }
}

/// Another for each match, so that no two go the same way.
pub fn new_seed() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(0, |now| now.as_nanos() as u64)
}

/// A match that is played again up to where it was left, and to which tick.
#[derive(Resource)]
pub struct CatchUp(u64);

impl CatchUp {
    /// How far a match has come, from 0 to 1.
    pub fn share(&self, sim: &Sim) -> f32 {
        sim.tick() as f32 / self.0.max(1) as f32
    }
}

/// How long to play on before the message is drawn again.
const SLICE: Duration = Duration::from_millis(40);

/// Goes on with a match from where it was left.
pub fn resume(world: &mut World, terms: Terms, seed: u64, course: Course, ticks: u64) {
    begin(world, terms, seed);
    world.insert_resource(Feed::new(course));
    world.insert_resource(CatchUp(ticks));
}

/// Shows a match again from its start.
pub fn watch(world: &mut World, about: About, course: Course) {
    begin(world, about.terms.clone(), about.seed);
    world.remove_resource::<Tape>();
    let feed = Feed::new(course);
    let mut current = world.resource_mut::<Match>();
    current.1 = replay::EYES[0];
    let sim = current.0.clone();
    let opponents = world.resource::<Opponents>().0.clone();
    world.insert_resource(Watching::new(about, sim, opponents, feed.clone()));
    world.insert_resource(feed);
}

/// Plays on for a moment towards where the match was left. Returns whether it is there.
pub fn catch_up(world: &mut World) -> bool {
    let Some(CatchUp(until)) = world.remove_resource() else {
        return true;
    };
    let start = Instant::now();
    let sim = &mut world.remove_resource::<Match>();
    let opponents = &mut world.remove_resource::<Opponents>();
    let tape = &mut world.remove_resource::<Tape>();
    let feed = &mut world.remove_resource::<Feed>();
    let mut is_there = true;
    if let (Some(sim), Some(opponents), Some(tape), Some(feed)) =
        (&mut *sim, &mut *opponents, &mut *tape, &mut *feed)
    {
        while sim.0.tick() < until && sim.0.ending().is_none() {
            if start.elapsed() > SLICE {
                is_there = false;
                break;
            }
            records::step(&mut sim.0, &mut opponents.0, Some(tape), Some(feed));
        }
        if is_there && let Some(tick) = feed.strayed {
            error!("the match went another way than it did, from tick {tick}");
        }
    }
    fn put<T: Resource>(world: &mut World, back: &mut Option<T>) {
        if let Some(back) = back.take() {
            world.insert_resource(back);
        }
    }
    put(world, sim);
    put(world, opponents);
    put(world, tape);
    if is_there {
        // The camera and the rest start from how the match is now.
        world.run_schedule(SetUp);
    } else {
        put(world, feed);
        world.insert_resource(CatchUp(until));
    }
    is_there
}

/// Starts a match in place of the last one, if there was one.
pub fn begin(world: &mut World, terms: Terms, seed: u64) {
    leave(world);
    world.resource_mut::<Round>().0 += 1;
    world.insert_resource(Match::new(terms.sim(seed)));
    world.insert_resource(Opponents(vec![Ai::new(PlayerId(1), terms.skill)]));
    world.insert_resource(Style(terms.side));
    world.insert_resource(terms);
    world.insert_resource(Tape::new(seed));
    world.run_schedule(SetUp);
    // New trees and grass have to follow them too.
    world.resource_mut::<Settings>().set_changed();
    loading::start(world);
}

/// Takes everything away that belongs to the match. It is saved first, if it isn't over.
pub fn leave(world: &mut World) {
    if *world.resource::<Loading>() == Loading::Done
        && let Err(error) = world.run_system_cached(saving::autosave)
    {
        error!("can't save the match: {error}");
    }
    world.remove_resource::<Tape>();
    world.remove_resource::<Feed>();
    world.remove_resource::<CatchUp>();
    world.remove_resource::<Watching>();
    world.insert_resource(Loading::Title);
    type Drawn = Or<(With<Transform>, With<Node>)>;
    let mut roots = world.query_filtered::<Entity, (Drawn, Without<ChildOf>, Without<Lasting>)>();
    let roots: Vec<Entity> = roots.iter(world).collect();
    for root in roots {
        // It may have gone with another one.
        if let Ok(root) = world.get_entity_mut(root) {
            root.despawn();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_match_has_what_was_chosen() {
        let terms = Terms {
            side: Faction::HollowCourt,
            enemy: Faction::Valemark,
            place: Place::Highland,
            skill: Skill::Hard,
            rules: HouseRules {
                morale: true,
                floods: false,
            },
        };
        let sim = terms.sim(7);
        let side = |player| sim.player(PlayerId(player)).unwrap().faction;
        assert_eq!([side(0), side(1)], [terms.side, terms.enemy]);
        assert_eq!(sim.map().place(), Place::Highland);
        assert_eq!(sim.house_rules(), terms.rules);
        assert_eq!(terms.words(), "The highland, hard enemy");
        assert_eq!(terms.sides(), "Hollow Court against Valemark, hard");
    }

    #[test]
    fn the_land_is_the_same_in_every_match() {
        let heights = |seed| {
            let sim = Terms::default().sim(seed);
            let at = |i| cairnhold_sim::Vec2::from_ints(i * 7 % 370, i * 11 % 300);
            (0..400)
                .map(|i| sim.map().height_at(at(i)))
                .collect::<Vec<_>>()
        };
        assert_eq!(heights(0), heights(new_seed()));
    }

    #[test]
    fn what_belongs_to_a_match_starts_again_with_the_next() {
        fn count(mut kept: PerMatch<u32>, mut seen: ResMut<Seen>) {
            *kept.get() += 1;
            seen.0 = *kept.get();
        }
        #[derive(Resource)]
        struct Seen(u32);
        let mut app = App::new();
        app.insert_resource(Seen(0))
            .init_resource::<Round>()
            .add_systems(Update, count);
        app.update();
        app.update();
        assert_eq!(app.world().resource::<Seen>().0, 2);
        app.world_mut().resource_mut::<Round>().0 += 1;
        app.update();
        assert_eq!(app.world().resource::<Seen>().0, 1);
    }
}
