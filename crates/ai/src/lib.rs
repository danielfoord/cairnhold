//! Players run by the computer. They get what a player sees, as a `View`, and answer
//! with the same commands that a player gives.
//!
//! The rules for `cairnhold-sim` hold here too: the same match must give the same
//! commands on every machine.

mod army;
mod economy;
mod gifts;
mod sites;
mod skill;

use std::collections::BTreeMap;

use army::Army;
use cairnhold_sim::{
    Armour, BattalionId, Command, DamageType, PlayerId, Sim, TICKS_PER_SECOND, View,
};
pub use skill::Skill;

/// Ticks for which it remembers the enemies it has seen.
const MEMORY: u64 = 180 * TICKS_PER_SECOND as u64;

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
    skill: Skill,
    /// Kinds of buildings that found no place, with the tick to look again.
    no_place: BTreeMap<String, u64>,
    army: Army,
    seen: BTreeMap<BattalionId, Sighting>,
}

/// An enemy that the player has seen.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Sighting {
    armour: Armour,
    kind: DamageType,
    strength: i64,
    tick: u64,
}

impl Ai {
    pub fn new(player: PlayerId, skill: Skill) -> Self {
        Self {
            player,
            skill,
            no_place: BTreeMap::new(),
            army: Army::default(),
            seen: BTreeMap::new(),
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
        if turn.is_multiple_of(self.skill.habits().every * u64::from(TICKS_PER_SECOND)) {
            self.watch(view);
            self.run_economy(view, &mut orders);
            self.run_army(view, &mut orders);
        }
        orders
    }

    /// Remembers the enemies in sight, and forgets those seen long ago.
    fn watch(&mut self, view: View) {
        let now = view.tick();
        self.seen.retain(|_, enemy| enemy.tick + MEMORY > now);
        let is_enemy = |id: PlayerId| id != self.player && id != PlayerId::NOBODY;
        let fighters = view.battalions().filter(|b| !b.is_builder());
        for enemy in fighters.filter(|b| is_enemy(b.owner())) {
            let stats = enemy.stats();
            let attack = stats.ranged.map_or(stats.attack, |ranged| ranged.attack);
            let sighting = Sighting {
                armour: stats.armour,
                kind: attack.kind,
                strength: army::strength(enemy),
                tick: now,
            };
            self.seen.insert(enemy.id(), sighting);
        }
    }
}
