//! Players run by the computer. They get what a player sees, as a `View`, and answer
//! with the same commands that a player gives.
//!
//! The rules for `cairnhold-sim` hold here too: the same match must give the same
//! commands on every machine.

mod army;
mod economy;
mod sites;

use std::collections::BTreeMap;

use army::Army;
use cairnhold_sim::{Command, PlayerId, Sim, TICKS_PER_SECOND, View};

/// Ticks between decisions.
const EVERY: u64 = TICKS_PER_SECOND as u64;

/// Has the computer's players decide, then advances the match by one tick.
pub fn step(sim: &mut Sim, players: &mut [Ai]) {
    for ai in players {
        for command in ai.think(sim.view(ai.player)) {
            sim.order(ai.player, command);
        }
    }
    sim.step();
}

/// A player run by the computer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ai {
    player: PlayerId,
    /// Kinds of buildings that found no place, with the tick to look again.
    no_place: BTreeMap<String, u64>,
    army: Army,
}

impl Ai {
    pub fn new(player: PlayerId) -> Self {
        Self {
            player,
            no_place: BTreeMap::new(),
            army: Army::default(),
        }
    }

    pub fn player(&self) -> PlayerId {
        self.player
    }

    /// What the player does now. Call this once for each tick, before the match takes
    /// it, with the player's own view. Most of the time the answer is nothing.
    pub fn think(&mut self, view: View) -> Vec<Command> {
        // Players take turns, so that not all of them think in the same tick.
        let turn = view.tick() + u64::from(self.player.0) * 7;
        let mut orders = Vec::new();
        if turn.is_multiple_of(EVERY) {
            self.run_economy(view, &mut orders);
            self.run_army(view, &mut orders);
        }
        orders
    }
}
