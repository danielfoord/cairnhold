//! The rules of Cairnhold, with no rendering, input or clock.
//!
//! This crate must stay deterministic: the same seed and commands always give
//! the same state. It therefore doesn't depend on Bevy.

mod command;
mod data;
mod fixed;
mod hash;
mod map;
mod rng;

use std::collections::BTreeSet;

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
}

impl Sim {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            tick: 0,
            rng: Rng::new(seed),
            map: Map::river_valley(seed),
            commands: CommandQueue::default(),
            surrendered: BTreeSet::new(),
        }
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
    }

    fn apply(&mut self, player: PlayerId, command: Command) {
        match command {
            Command::Surrender => {
                self.surrendered.insert(player);
            }
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn map(&self) -> &Map {
        &self.map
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
    fn late_commands_run_on_the_next_tick() {
        let mut sim = Sim::new(0);
        sim.step();
        sim.schedule(0, PlayerId(0), Command::Surrender);
        sim.step();
        assert!(sim.has_surrendered(PlayerId(0)));
    }
}
