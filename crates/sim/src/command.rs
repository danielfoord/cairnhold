//! Orders from players, and the queue that puts them in a fixed order.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{BattalionId, BuildingId, Cell, Destination, Rally, Site, Stance, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PlayerId(pub u8);

/// Everything a player can do to a match.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Command {
    /// Give up. The player's later commands are ignored.
    Surrender,
    /// Send battalions somewhere. Any that aren't the player's are skipped.
    Move {
        battalions: Vec<BattalionId>,
        to: Destination,
    },
    /// Send battalions somewhere, fighting the enemies they meet on the way.
    AttackMove {
        battalions: Vec<BattalionId>,
        to: Destination,
    },
    /// Say how battalions react to enemies when they have no orders.
    SetStance {
        battalions: Vec<BattalionId>,
        stance: Stance,
    },
    /// Have battalions put poison on their blades, if they have any and it is ready.
    PoisonBlades { battalions: Vec<BattalionId> },
    /// Have battalions shoot poison at an enemy one, if they can and it is ready.
    ShootPoison {
        battalions: Vec<BattalionId>,
        target: BattalionId,
    },
    /// Have battalions that carry both blades and bows change to the other.
    SwapWeapons { battalions: Vec<BattalionId> },
    /// Send battalions after an enemy one, until it is gone.
    Attack {
        battalions: Vec<BattalionId>,
        target: BattalionId,
    },
    /// Send battalions to tear an enemy building down.
    AttackBuilding {
        battalions: Vec<BattalionId>,
        building: BuildingId,
    },
    /// Give a building up for part of its price, or for all of it if it isn't finished.
    Sell { building: BuildingId },
    /// Have a piece of a wall start repairing itself, or stop.
    Repair { building: BuildingId },
    /// Start a building, and send the nearest of some builders to put it up. Nothing
    /// happens if it can't stand there or none of them is the player's. Gates and stairs
    /// need no builder.
    Build {
        builders: Vec<BattalionId>,
        kind: String,
        site: Site,
    },
    /// Send the nearest of some builders to finish or repair a building of the player's.
    Work {
        builders: Vec<BattalionId>,
        building: BuildingId,
    },
    /// Start the pieces of a wall between two cells. Nothing happens if the player
    /// can't pay for all that can stand.
    BuildWall { kind: String, from: Cell, to: Cell },
    /// Lock a gate, so that nobody gets through, or unlock it.
    ToggleGate { building: BuildingId },
    /// Pay for a battalion and add it to a building's queue, if there is room.
    Train { building: BuildingId, kind: String },
    /// Take a battalion out of a queue and get its price back. 0 is the first.
    CancelTraining { building: BuildingId, place: usize },
    /// Pay for research in a building.
    Research {
        building: BuildingId,
        upgrade: String,
    },
    /// Pay for a building's next level.
    Improve { building: BuildingId },
    /// Stop a building's research, or work on its level, and get the price back.
    CancelResearch { building: BuildingId },
    /// Buy an upgrade for each of some battalions.
    Upgrade {
        battalions: Vec<BattalionId>,
        upgrade: String,
    },
    /// Spend points on a power.
    ChoosePower { power: String },
    /// Use a power somewhere. Nothing happens if it isn't ready.
    UsePower { power: String, at: Vec2 },
    /// Have a hero use an ability. Nothing happens if it isn't ready.
    UseAbility { hero: BattalionId, ability: String },
    /// Say where a building's new battalions go.
    SetRally { building: BuildingId, rally: Rally },
}

/// Commands waiting for their tick.
///
/// Within a tick they run by player, then in the order each player gave them.
/// The order in which different players' commands arrive makes no difference,
/// as it can't be the same on every machine.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CommandQueue {
    waiting: BTreeMap<(u64, PlayerId), Vec<Command>>,
}

impl CommandQueue {
    pub fn push(&mut self, tick: u64, player: PlayerId, command: Command) {
        self.waiting
            .entry((tick, player))
            .or_default()
            .push(command);
    }

    /// The commands of a player that are due on `tick`, in the order they were given.
    pub fn due(&self, tick: u64, player: PlayerId) -> &[Command] {
        self.waiting.get(&(tick, player)).map_or(&[], Vec::as_slice)
    }

    /// Removes and returns the commands due at or before `tick`.
    pub fn take_due(&mut self, tick: u64) -> Vec<(PlayerId, Command)> {
        let later = self.waiting.split_off(&(tick + 1, PlayerId(0)));
        let due = std::mem::replace(&mut self.waiting, later);
        due.into_iter()
            .flat_map(|((_, player), commands)| commands.into_iter().map(move |c| (player, c)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrival_order_between_players_does_not_matter() {
        let (mut a, mut b) = (CommandQueue::default(), CommandQueue::default());
        a.push(3, PlayerId(1), Command::Surrender);
        a.push(3, PlayerId(0), Command::Surrender);
        b.push(3, PlayerId(0), Command::Surrender);
        b.push(3, PlayerId(1), Command::Surrender);
        let due = a.take_due(3);
        assert_eq!(due, b.take_due(3));
        assert_eq!(due[0].0, PlayerId(0));
    }

    #[test]
    fn commands_wait_for_their_tick() {
        let mut queue = CommandQueue::default();
        queue.push(5, PlayerId(0), Command::Surrender);
        assert!(queue.take_due(4).is_empty());
        assert_eq!(queue.take_due(5).len(), 1);
        assert!(queue.take_due(5).is_empty());
    }
}
