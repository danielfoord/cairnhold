//! How a match between two players begins.

use crate::{Faction, Fx, PlayerId, Sim, Vec2};

/// Where the players' fortresses go: metres east and north, and quarter turns.
const STARTS: [(i32, i32, u8); 2] = [(146, 30, 2), (124, 138, 0)];

/// Outposts and lairs around the valley, as many on the way of each player.
const NEUTRALS: [(&str, i32, i32, u8); 5] = [
    ("toll_post", 50, 48, 1),
    ("toll_post", 50, 134, 1),
    ("reaver_camp", 40, 90, 1),
    ("reaver_camp", 160, 102, 3),
    ("reaver_camp", 172, 70, 3),
];

pub(crate) fn starts() -> impl Iterator<Item = Vec2> {
    STARTS
        .into_iter()
        .map(|(east, north, _)| Vec2::from_ints(east, north))
}

impl Sim {
    /// A match in the river valley. Players 0 and 1 have a fortress each, with the first
    /// two kinds of battalions in front of it.
    pub fn skirmish(seed: u64, factions: [Faction; 2]) -> Self {
        let mut sim = Self::new(seed);
        for (player, faction) in (0..).map(PlayerId).zip(factions) {
            sim.settle(player, faction);
        }
        sim.add_neutrals();
        for player in [PlayerId(0), PlayerId(1)] {
            sim.add_first_battalions(player);
        }
        sim
    }

    /// Adds a player with a fortress at their start. There are two.
    pub fn settle(&mut self, player: PlayerId, faction: Faction) {
        self.join(player, faction);
        let Some(&(east, north, turns)) = STARTS.get(usize::from(player.0)) else {
            return;
        };
        let kinds = self.data.buildings.iter();
        let mut fortress = kinds.filter(|(_, b)| b.haven && b.faction == faction);
        let Some(kind) = fortress.next().map(|(kind, _)| kind.clone()) else {
            return;
        };
        self.found_near(player, &kind, Vec2::from_ints(east, north), turns);
    }

    /// Adds what belongs to nobody. The players there are by then know about it.
    pub fn add_neutrals(&mut self) {
        for (kind, east, north, turns) in NEUTRALS {
            let near = Vec2::from_ints(east, north);
            self.found_near(PlayerId::NOBODY, kind, near, turns);
        }
        self.show_neutrals();
    }

    fn found_near(&mut self, player: PlayerId, kind: &str, near: Vec2, turns: u8) {
        if let Some(site) = self.nearest_site(player, kind, near, turns) {
            // The place was just looked for, so it can't be refused.
            let _ = self.found(player, kind, site);
        }
    }

    fn add_first_battalions(&mut self, player: PlayerId) {
        let faction = self.player(player).map(|player| player.faction);
        let common = self.data.battalions.values();
        let common = common.filter(|b| Some(b.faction) == faction && b.hero.is_none());
        let common = common.filter(|b| !b.grounded && b.trample.is_none());
        let of = |shoots: bool| {
            let kinds = common.clone().filter(|b| b.ranged.is_some() == shoots);
            kinds.min_by_key(|b| b.cost).cloned()
        };
        let first = [of(false), of(true)];
        let home = self.buildings.iter().find(|b| b.owner == player);
        let Some((at, facing)) = home.map(|b| (b.position(), b.site.facing())) else {
            return;
        };
        for (stats, side) in first.into_iter().flatten().zip([-1, 1]) {
            let across = Vec2::new(facing.y, -facing.x) * Fx::from_int(8 * side);
            let post = at + facing * Fx::from_int(20) + across;
            self.spawn(player, &stats, post, facing);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_players_start_with_the_same() {
        let factions = [Faction::Valemark, Faction::HollowCourt];
        for factions in [factions, [factions[1], factions[0]], [factions[0]; 2]] {
            let sim = Sim::skirmish(0, factions);
            for (id, faction) in (0..).map(PlayerId).zip(factions) {
                assert_eq!(sim.player(id).unwrap().faction, faction);
                let own = sim.buildings().iter().filter(|b| b.owner() == id);
                let own: Vec<_> = own.collect();
                assert!(own.len() == 1 && own[0].stats().haven);
                let own = sim.battalions().iter().filter(|b| b.owner() == id);
                assert_eq!(own.count(), 2);
            }
            let free = sim.buildings().iter();
            let free = free.filter(|b| b.owner() == PlayerId::NOBODY).count();
            assert_eq!(free, NEUTRALS.len());
        }
    }
}
