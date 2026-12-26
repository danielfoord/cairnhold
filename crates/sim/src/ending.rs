//! How a match ends, and what each player did in it.

use crate::{Building, Player, PlayerId, Sim};

/// What came of a match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ending {
    Won(PlayerId),
    /// Nobody is left.
    Draw,
}

/// What a player did in a match.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Tally {
    /// Money that came in, without what they started with.
    pub earned: u32,
    /// Money for buildings, battalions and upgrades that they went through with.
    pub spent: u32,
    /// Battalions and heroes that they trained.
    pub trained: u32,
    /// Enemy soldiers who fell to them.
    pub killed: u32,
    /// Soldiers of theirs who fell, to anyone.
    pub fallen: u32,
    /// Buildings that they finished.
    pub built: u32,
    /// Enemy buildings that they brought down.
    pub razed: u32,
    /// Buildings of theirs that fell. Those that they sold don't count.
    pub lost: u32,
}

impl Player {
    pub fn tally(&self) -> &Tally {
        &self.tally
    }
}

fn keeps_alive(building: &Building) -> bool {
    building.stats().keeps_alive
}

impl Sim {
    /// What came of the match, once it is over. There have to be two players or more.
    pub fn ending(&self) -> Option<Ending> {
        let mut left = self.players.keys().filter(|id| !self.is_out(**id));
        if self.players.len() < 2 {
            return None;
        }
        match (left.next(), left.next()) {
            (Some(winner), None) => Some(Ending::Won(*winner)),
            (None, _) => Some(Ending::Draw),
            _ => None,
        }
    }

    /// Whether a player has lost, or given up.
    pub fn is_out(&self, player: PlayerId) -> bool {
        let beaten = self.players.get(&player).is_some_and(|p| p.beaten);
        beaten || self.surrendered.contains(&player)
    }

    /// Finds those who have lost the last building that kept them in the match. Someone
    /// who never had one can't lose that way.
    pub(crate) fn find_beaten(&mut self) {
        for (id, player) in &mut self.players {
            let mut own = self.buildings.iter().filter(|b| b.owner == *id);
            if own.any(keeps_alive) {
                player.settled = true;
            } else if player.settled {
                player.beaten = true;
            }
        }
    }

    /// Adds to what a player did.
    pub(crate) fn count(&mut self, player: PlayerId, add: impl FnOnce(&mut Tally)) {
        if let Some(player) = self.players.get_mut(&player) {
            add(&mut player.tally);
        }
    }

    /// Gives money back that a player spent on something they stopped.
    pub(crate) fn refund(&mut self, player: PlayerId, amount: u32) {
        self.grant(player, amount);
        self.count(player, |tally| {
            tally.spent = tally.spent.saturating_sub(amount)
        });
    }

    /// Gives a player money that they earned.
    pub(crate) fn reward(&mut self, player: PlayerId, amount: u32) {
        self.grant(player, amount);
        self.count(player, |tally| tally.earned += amount);
    }
}
