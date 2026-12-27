//! Matches that were played, as they are kept in files: what was chosen for each, and what
//! the player ordered on which tick. The rules always make the same match of that, so it
//! can be gone on with or watched again.

use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use bevy::prelude::*;
use cairnhold_ai::Ai;
use cairnhold_sim::{Command, Ending, PlayerId, Sim, TICKS_PER_SECOND};
use serde::{Deserialize, Serialize};

use crate::{
    matches::{Terms, place_name},
    selection::PLAYER,
};

/// The name of the save that the game makes by itself.
pub const AUTOSAVE: &str = "Autosave";
/// Replays that are kept. The oldest goes first.
pub const MOST_REPLAYS: usize = 50;
/// Ticks between two checks that a match goes as it did.
pub const CHECK: u64 = 60 * TICKS_PER_SECOND as u64;
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// What a list says about a match. It is the first line of the file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct About {
    /// Of the game that made it.
    pub version: String,
    pub name: String,
    /// Seconds since 1970.
    pub when: u64,
    pub terms: Terms,
    pub seed: u64,
    /// How long it was played.
    pub ticks: u64,
    /// Whether the player won. None if it hasn't ended, or nobody did.
    pub won: Option<bool>,
}

/// Something worth finding again in a replay.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Moment {
    FirstFight,
    BuildingLost,
    HeroFalls,
    FortressFalls,
}

/// How a match went. It is the rest of the file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Course {
    /// With the tick on which each ran.
    orders: Vec<(u64, Command)>,
    /// Hashes of the match after some ticks.
    checks: Vec<(u64, u64)>,
    pub moments: Vec<(u64, Moment)>,
}

/// Keeps the course of the match that is on.
#[derive(Resource, Default)]
pub struct Tape {
    pub seed: u64,
    pub course: Course,
    fought: bool,
    /// For each player: buildings lost, fortresses and heroes, one tick ago.
    had: [(u32, usize, usize); 2],
}

/// Gives the orders of a course again.
#[derive(Resource, Clone)]
pub struct Feed {
    course: Course,
    given: usize,
    /// The tick from which the match went another way.
    pub strayed: Option<u64>,
}

impl Moment {
    pub fn words(self) -> &'static str {
        match self {
            Self::FirstFight => "First fight",
            Self::BuildingLost => "Building lost",
            Self::HeroFalls => "Hero falls",
            Self::FortressFalls => "Fortress falls",
        }
    }
}

impl About {
    /// Where it was played and for how long.
    pub fn place(&self) -> String {
        format!("{}, {}", place_name(self.terms.place), clock(self.ticks))
    }

    /// Whether this version has the rules that it was played with.
    pub fn fits(&self) -> bool {
        self.version == VERSION
    }
}

impl Tape {
    pub fn new(seed: u64) -> Self {
        Self { seed, ..default() }
    }

    fn hear(&mut self, sim: &Sim) {
        let orders = sim.given(PLAYER).iter().cloned();
        let tick = sim.tick() + 1;
        self.course.orders.extend(orders.map(|order| (tick, order)));
    }

    fn note(&mut self, sim: &Sim) {
        let tick = sim.tick();
        if tick.is_multiple_of(CHECK) || sim.ending().is_some() {
            self.course.checks.push((tick, sim.state_hash()));
        }
        for (player, had) in (0..).map(PlayerId).zip(&mut self.had) {
            let Some(state) = sim.player(player) else {
                continue;
            };
            let tally = state.tally();
            let buildings = sim.buildings().iter().filter(|b| b.owner() == player);
            let heroes = sim.battalions().iter().filter(|b| b.owner() == player);
            let has = (
                tally.lost,
                buildings.filter(|b| b.stats().haven).count(),
                heroes.filter(|b| b.is_hero()).count(),
            );
            let mut happens = |moment| self.course.moments.push((tick, moment));
            if !self.fought && tally.fallen > 0 {
                self.fought = true;
                happens(Moment::FirstFight);
            }
            if has.0 > had.0 {
                happens(if has.1 < had.1 {
                    Moment::FortressFalls
                } else {
                    Moment::BuildingLost
                });
            }
            if has.2 < had.2 {
                happens(Moment::HeroFalls);
            }
            *had = has;
        }
    }
}

impl Feed {
    pub fn new(course: Course) -> Self {
        Self {
            course,
            given: 0,
            strayed: None,
        }
    }

    pub fn moments(&self) -> &[(u64, Moment)] {
        &self.course.moments
    }

    fn give(&mut self, sim: &mut Sim) {
        let next = sim.tick() + 1;
        while let Some((tick, order)) = self.course.orders.get(self.given)
            && *tick <= next
        {
            sim.order(PLAYER, order.clone());
            self.given += 1;
        }
    }

    fn check(&mut self, sim: &Sim) {
        let checks = &self.course.checks;
        if let Ok(place) = checks.binary_search_by_key(&sim.tick(), |(tick, _)| *tick)
            && self.strayed.is_none()
            && checks[place].1 != sim.state_hash()
        {
            self.strayed = Some(sim.tick());
        }
    }
}

/// Plays one tick. With a feed, the player's orders come from that.
pub fn step(
    sim: &mut Sim,
    opponents: &mut [Ai],
    mut tape: Option<&mut Tape>,
    feed: Option<&mut Feed>,
) {
    let mut feed = feed;
    if let Some(feed) = &mut feed {
        feed.give(sim);
    }
    if let Some(tape) = &mut tape {
        tape.hear(sim);
    }
    cairnhold_ai::step(sim, opponents);
    if let Some(tape) = tape {
        tape.note(sim);
    }
    if let Some(feed) = feed {
        feed.check(sim);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Save,
    Replay,
}

/// A match in a list.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub file: PathBuf,
    pub about: About,
}

impl Entry {
    /// Where its picture is, if it has one.
    pub fn picture(&self) -> PathBuf {
        self.file.with_extension("jpg")
    }
}

/// Where matches are kept. Nowhere if there is no folder.
#[derive(Resource, Clone, Debug, Default)]
pub struct Shelf(pub Option<PathBuf>);

impl Shelf {
    fn folder(&self, kind: Kind) -> Option<PathBuf> {
        let name = match kind {
            Kind::Save => "saves",
            Kind::Replay => "replays",
        };
        Some(self.0.as_ref()?.join(name))
    }

    /// What is kept, the newest first. Files that can't be read are left alone.
    pub fn list(&self, kind: Kind) -> Vec<Entry> {
        let files = self
            .folder(kind)
            .and_then(|folder| fs::read_dir(folder).ok());
        let mut entries: Vec<Entry> = files
            .into_iter()
            .flatten()
            .filter_map(|file| {
                let file = file.ok()?.path();
                if file.extension()? != "match" {
                    return None;
                }
                match read_about(&file) {
                    Ok(about) => Some(Entry { file, about }),
                    Err(error) => {
                        warn!("can't read {}: {error}", file.display());
                        None
                    }
                }
            })
            .collect();
        entries.sort_by(|a, b| (b.about.when, &b.file).cmp(&(a.about.when, &a.file)));
        entries
    }

    /// Keeps a match, in place of a save that has the same name. Returns its file.
    pub fn keep(&self, kind: Kind, about: &About, course: &Course) -> Result<PathBuf, String> {
        let folder = self.folder(kind).ok_or("there is no folder for matches")?;
        let old = self.list(kind);
        let same = old.iter().find(|entry| entry.about.name == about.name);
        let file = match same.filter(|_| kind == Kind::Save) {
            Some(entry) => entry.file.clone(),
            None => {
                let free = |number: &u64| !folder.join(format!("{number}.match")).exists();
                let number = (about.when..).find(free).unwrap_or(about.when);
                folder.join(format!("{number}.match"))
            }
        };
        write(&file, about, course)?;
        // It shows what was there before.
        let _ = fs::remove_file(file.with_extension("jpg"));
        if kind == Kind::Replay {
            // The new one counts too.
            for entry in old.iter().skip(MOST_REPLAYS - 1) {
                self.remove(entry)?;
            }
        }
        Ok(file)
    }

    /// The save that the game made by itself, if this version can go on with it.
    pub fn autosave(&self) -> Option<Entry> {
        let mut saves = self.list(Kind::Save).into_iter();
        saves.find(|entry| entry.about.name == AUTOSAVE && entry.about.fits())
    }

    pub fn remove(&self, entry: &Entry) -> Result<(), String> {
        let _ = fs::remove_file(entry.picture());
        fs::remove_file(&entry.file).map_err(|error| error.to_string())
    }
}

fn read_about(file: &Path) -> Result<About, String> {
    let file = fs::File::open(file).map_err(|error| error.to_string())?;
    let mut line = String::new();
    BufReader::new(file)
        .read_line(&mut line)
        .map_err(|error| error.to_string())?;
    ron::from_str(&line).map_err(|error| error.to_string())
}

/// How a kept match went.
pub fn read(file: &Path) -> Result<Course, String> {
    let text = fs::read_to_string(file).map_err(|error| error.to_string())?;
    let (_, course) = text.split_once('\n').ok_or("it ends too early")?;
    ron::from_str(course).map_err(|error| error.to_string())
}

fn write(file: &Path, about: &About, course: &Course) -> Result<(), String> {
    let line = ron::to_string(about).map_err(|error| error.to_string())?;
    let rest = ron::to_string(course).map_err(|error| error.to_string())?;
    // Beside the old file first, so that a failure can't leave half a file.
    let new = file.with_extension("new");
    file.parent()
        .map_or(Ok(()), fs::create_dir_all)
        .and_then(|()| fs::write(&new, format!("{line}\n{rest}\n")))
        .and_then(|()| fs::rename(&new, file))
        .map_err(|error| error.to_string())
}

/// How long a match has gone on, in minutes and seconds.
pub fn clock(ticks: u64) -> String {
    let seconds = ticks / u64::from(TICKS_PER_SECOND);
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

/// Whether the player won, if somebody did.
pub fn won(sim: &Sim) -> Option<bool> {
    match sim.ending()? {
        Ending::Won(player) => Some(player == PLAYER),
        Ending::Draw => None,
    }
}

#[cfg(test)]
pub mod tests {
    use cairnhold_ai::Skill;
    use cairnhold_sim::{Destination, HouseRules, Stance, Vec2 as Point};

    use super::*;

    /// A folder of its own for each test, which goes with it.
    pub struct Folder(PathBuf);

    impl Folder {
        pub fn new(name: &str) -> Self {
            let id = std::process::id();
            let path = std::env::temp_dir().join(format!("cairnhold-{name}-{id}"));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }

        pub fn shelf(&self) -> Shelf {
            Shelf(Some(self.0.clone()))
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn about(name: &str, when: u64) -> About {
        About {
            version: VERSION.into(),
            name: name.into(),
            when,
            terms: Terms::default(),
            seed: 3,
            ticks: 90,
            won: None,
        }
    }

    fn opponents(terms: &Terms) -> Vec<Ai> {
        vec![Ai::new(PlayerId(1), terms.skill)]
    }

    /// Plays with orders that depend on what is there, as a player's do.
    fn play(terms: &Terms, seed: u64, ticks: u64) -> (Sim, Tape) {
        let mut sim = terms.sim(seed);
        let (mut enemy, mut tape) = (opponents(terms), Tape::new(seed));
        for tick in 0..ticks {
            let own = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
            let battalions: Vec<_> = own.map(|b| b.id()).collect();
            if tick % 97 == 5 {
                // Not at whole metres, as the pointer never is.
                let at = Point::from_ints(60 + tick as i32 % 50, 80)
                    + Point::from_ints(1, 2) * cairnhold_sim::Fx::ratio(tick as i32, 7919);
                let to = Destination { at, facing: None };
                sim.order(PLAYER, Command::Move { battalions, to });
            } else if tick % 211 == 7 {
                let stance = Stance::Pursue;
                sim.order(PLAYER, Command::SetStance { battalions, stance });
                let near = sim.buildings()[0].position();
                let builders = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
                let builders = builders.map(|b| b.id()).collect();
                if let Some(site) = sim.nearest_site(PLAYER, "millstead", near, 0) {
                    let kind = "millstead".into();
                    let order = Command::Build {
                        builders,
                        kind,
                        site,
                    };
                    sim.order(PLAYER, order);
                }
            }
            step(&mut sim, &mut enemy, Some(&mut tape), None);
        }
        (sim, tape)
    }

    /// Plays a course again, as far as it went.
    fn again(terms: &Terms, seed: u64, course: Course, ticks: u64) -> (Sim, Tape, Feed) {
        let mut sim = terms.sim(seed);
        let (mut enemy, mut tape) = (opponents(terms), Tape::new(seed));
        let mut feed = Feed::new(course);
        for _ in 0..ticks {
            step(&mut sim, &mut enemy, Some(&mut tape), Some(&mut feed));
        }
        (sim, tape, feed)
    }

    #[test]
    fn a_match_from_a_file_goes_exactly_as_it_did() {
        let folder = Folder::new("exact");
        let terms = Terms {
            skill: Skill::Hard,
            rules: HouseRules {
                morale: true,
                floods: true,
            },
            ..Terms::default()
        };
        let ticks = 2 * CHECK + 50;
        let (first, tape) = play(&terms, 11, ticks);
        assert!(tape.course.orders.len() > 20, "too few orders to tell");
        assert_eq!(tape.course.checks.len(), 2);
        let about = About {
            terms: terms.clone(),
            ..about("Try", 5)
        };
        let shelf = folder.shelf();
        let file = shelf.keep(Kind::Save, &about, &tape.course).unwrap();
        assert_eq!(shelf.list(Kind::Save)[0].about, about);
        let course = read(&file).unwrap();
        assert_eq!(course, tape.course);

        let (second, copy, feed) = again(&terms, 11, course, ticks);
        assert_eq!(second.state_hash(), first.state_hash());
        assert_eq!(feed.strayed, None);
        assert_eq!(copy.course, tape.course, "what goes on from it is whole");
    }

    #[test]
    fn it_shows_when_a_match_goes_another_way() {
        let terms = Terms::default();
        let (_, tape) = play(&terms, 11, CHECK + 1);
        let mut other = tape.course.clone();
        other.orders.remove(0);
        let (.., feed) = again(&terms, 11, other, CHECK + 1);
        assert_eq!(feed.strayed, Some(CHECK));
    }

    /// A match between two computer players, one of whom plays for the player.
    fn duel(terms: &Terms, seed: u64, is_enough: impl Fn(&Sim, &Tape) -> bool) -> (Sim, Tape) {
        let mut sim = terms.sim(seed);
        let (mut enemy, mut tape) = (opponents(terms), Tape::new(seed));
        let mut own = Ai::new(PLAYER, Skill::Hard);
        while sim.ending().is_none() && !is_enough(&sim, &tape) {
            for command in own.think(sim.view(PLAYER)) {
                sim.order(PLAYER, command);
            }
            step(&mut sim, &mut enemy, Some(&mut tape), None);
        }
        (sim, tape)
    }

    #[test]
    fn a_fight_is_noted_once_and_goes_the_same_again() {
        let terms = Terms {
            skill: Skill::Hard,
            ..default()
        };
        let first = |tape: &Tape| {
            let moments = tape.course.moments.iter();
            let mut fights = moments.filter(|(_, moment)| *moment == Moment::FirstFight);
            (fights.next().map(|(tick, _)| *tick), fights.count())
        };
        let (sim, tape) = duel(&terms, 3, |sim, tape| {
            first(tape).0.is_some_and(|tick| sim.tick() > tick + 600)
        });
        assert!(sim.ending().is_none(), "they fight before the end");
        assert_eq!(first(&tape).1, 0, "only one is the first");
        let ticks = sim.tick();
        let (same, taped, feed) = again(&terms, 3, tape.course.clone(), ticks);
        assert_eq!(same.state_hash(), sim.state_hash());
        assert_eq!(taped.course, tape.course);
        assert_eq!(feed.strayed, None);
    }

    #[test]
    fn moments_are_noted_once() {
        let mut sim = crate::first_match();
        let (mut tape, mut nobody) = (Tape::default(), Vec::new());
        step(&mut sim, &mut nobody, Some(&mut tape), None);
        assert_eq!(tape.course.moments, []);
        sim.order(PlayerId(1), Command::Surrender);
        step(&mut sim, &mut nobody, Some(&mut tape), None);
        step(&mut sim, &mut nobody, Some(&mut tape), None);
        assert_eq!(won(&sim), Some(true));
    }

    #[test]
    fn a_save_replaces_the_one_with_its_name() {
        let folder = Folder::new("names");
        let shelf = folder.shelf();
        assert_eq!(shelf.list(Kind::Save), []);
        for (name, when) in [("One", 10), ("Two", 20), ("One", 30)] {
            let about = about(name, when);
            shelf.keep(Kind::Save, &about, &Course::default()).unwrap();
        }
        let saves = shelf.list(Kind::Save);
        let names: Vec<_> = saves
            .iter()
            .map(|entry| (entry.about.name.as_str(), entry.about.when))
            .collect();
        assert_eq!(names, [("One", 30), ("Two", 20)], "the newest first");
        shelf.remove(&saves[0]).unwrap();
        assert_eq!(shelf.list(Kind::Save).len(), 1);
    }

    #[test]
    fn only_the_last_fifty_replays_stay() {
        let folder = Folder::new("fifty");
        let shelf = folder.shelf();
        for when in 0..MOST_REPLAYS as u64 + 3 {
            // Two that end in the same second are still two.
            let about = about("Won in the valley", 100 + when / 2 * 2);
            let file = shelf.keep(Kind::Replay, &about, &Course::default());
            fs::write(file.unwrap().with_extension("jpg"), "picture").unwrap();
        }
        let replays = shelf.list(Kind::Replay);
        assert_eq!(replays.len(), MOST_REPLAYS);
        assert_eq!(replays.last().unwrap().about.when, 102);
        let files = fs::read_dir(folder.0.join("replays")).unwrap().count();
        assert_eq!(files, 2 * MOST_REPLAYS, "pictures go with their replays");
    }

    #[test]
    fn a_save_names_its_version() {
        let folder = Folder::new("version");
        let shelf = folder.shelf();
        let old = About {
            version: "0.0.9".into(),
            ..about("Old", 1)
        };
        shelf.keep(Kind::Save, &old, &Course::default()).unwrap();
        fs::write(folder.0.join("saves/broken.match"), "nonsense").unwrap();
        let saves = shelf.list(Kind::Save);
        assert_eq!(saves.len(), 1, "what can't be read is left out");
        assert_eq!(saves[0].about.version, "0.0.9");
        assert!(!saves[0].about.fits());
        assert!(about("New", 2).fits());
    }
}
