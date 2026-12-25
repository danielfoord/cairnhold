//! The rules of Cairnhold, with no rendering, input or clock.
//!
//! This crate must stay deterministic: the same seed and commands always give
//! the same state. It therefore doesn't depend on Bevy.

mod battalion;
mod command;
mod data;
mod fixed;
mod hash;
mod map;
mod orders;
mod path;
mod rng;
mod steering;

use std::collections::BTreeSet;

pub use battalion::{Battalion, BattalionId, Destination, Soldier};
pub use command::{Command, CommandQueue, PlayerId};
pub use data::{BattalionStats, DataError, Faction, GameData};
pub use fixed::{Fx, Vec2};
pub use hash::first_difference;
pub use map::{CELL_SIZE, Cell, Ground, Map, WATER_LEVEL};
pub use rng::Rng;

/// Simulation steps per second of game time.
pub const TICKS_PER_SECOND: u32 = 20;

/// A running match.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Sim {
    seed: u64,
    tick: u64,
    rng: Rng,
    map: Map,
    commands: CommandQueue,
    surrendered: BTreeSet<PlayerId>,
    /// In order of their IDs.
    battalions: Vec<Battalion>,
    next_battalion: u32,
    next_soldier: u32,
}

impl Sim {
    pub fn new(seed: u64) -> Self {
        Self::on_map(seed, Map::river_valley(seed))
    }

    pub fn on_map(seed: u64, map: Map) -> Self {
        Self {
            seed,
            tick: 0,
            rng: Rng::new(seed),
            map,
            commands: CommandQueue::default(),
            surrendered: BTreeSet::new(),
            battalions: Vec::new(),
            next_battalion: 0,
            next_soldier: 0,
        }
    }

    /// Adds a battalion in formation, on the nearest ground that can be walked on.
    /// For setting up a match, not for use during one.
    pub fn spawn(
        &mut self,
        owner: PlayerId,
        stats: &BattalionStats,
        position: Vec2,
        facing: Vec2,
    ) -> BattalionId {
        let id = BattalionId(self.next_battalion);
        self.next_battalion += 1;
        let position = self.map.nearest_open_point(position, position);
        let mut battalion = Battalion::new(
            id,
            owner,
            stats.clone(),
            position,
            facing,
            self.next_soldier,
        );
        self.next_soldier += stats.soldiers;
        for slot in 0..battalion.soldiers.len() {
            battalion.soldiers[slot].position = steering::place(&self.map, &battalion, slot);
        }
        self.battalions.push(battalion);
        id
    }

    /// Gives a command for the next tick.
    pub fn order(&mut self, player: PlayerId, command: Command) {
        self.schedule(self.tick + 1, player, command);
    }

    /// Gives a command for a chosen tick. One in the past runs on the next tick.
    pub fn schedule(&mut self, tick: u64, player: PlayerId, command: Command) {
        self.commands.push(tick.max(self.tick + 1), player, command);
    }

    /// Advances the match by one tick.
    pub fn step(&mut self) {
        self.tick += 1;
        for (player, command) in self.commands.take_due(self.tick) {
            if !self.surrendered.contains(&player) {
                self.apply(player, command);
            }
        }
        for battalion in &mut self.battalions {
            battalion.step(&self.map);
        }
        steering::step(&self.map, &mut self.battalions);
    }

    fn apply(&mut self, player: PlayerId, command: Command) {
        match command {
            Command::Surrender => {
                self.surrendered.insert(player);
            }
            Command::Move { battalions, to } => self.move_battalions(player, &battalions, to),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn map(&self) -> &Map {
        &self.map
    }

    pub fn battalions(&self) -> &[Battalion] {
        &self.battalions
    }

    pub fn battalion(&self, id: BattalionId) -> Option<&Battalion> {
        let index = self.battalions.binary_search_by_key(&id, |b| b.id).ok()?;
        self.battalions.get(index)
    }

    /// Ticks played so far.
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// A hash of everything that affects the rest of the match.
    pub fn state_hash(&self) -> u64 {
        hash::stable_hash(self)
    }

    pub fn has_surrendered(&self, player: PlayerId) -> bool {
        self.surrendered.contains(&player)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_advances_one_tick() {
        let mut sim = Sim::new(7);
        sim.step();
        assert_eq!((sim.seed(), sim.tick()), (7, 1));
    }

    #[test]
    fn commands_run_on_their_tick() {
        let mut sim = Sim::new(0);
        sim.schedule(2, PlayerId(1), Command::Surrender);
        sim.step();
        assert!(!sim.has_surrendered(PlayerId(1)));
        sim.step();
        assert!(sim.has_surrendered(PlayerId(1)));
    }

    #[test]
    fn players_move_only_their_own_battalions() {
        let data = GameData::builtin().unwrap();
        let mut sim = Sim::new(0);
        let at = Vec2::from_ints(20, 20);
        let ids = [0, 1].map(|player| {
            let stats = &data.battalions["reedguard"];
            sim.spawn(PlayerId(player), stats, at, Vec2::ZERO)
        });
        let to = Destination {
            at: Vec2::from_ints(30, 20),
            facing: None,
        };
        let battalions = ids.to_vec();
        sim.order(PlayerId(0), Command::Move { battalions, to });
        sim.step();
        let positions = ids.map(|id| sim.battalion(id).unwrap().position());
        assert!(positions[0].x > at.x);
        assert_eq!(positions[1], at);
    }

    #[test]
    fn late_commands_run_on_the_next_tick() {
        let mut sim = Sim::new(0);
        sim.step();
        sim.schedule(0, PlayerId(0), Command::Surrender);
        sim.step();
        assert!(sim.has_surrendered(PlayerId(0)));
    }
}
