//! How a match between two players begins.

use crate::{Faction, PlayerId, Sim, Vec2};

/// Where the players' fortresses go: metres east and north, and quarter turns.
const STARTS: [(i32, i32, u8); 2] = [(296, 60, 2), (80, 252, 0)];

/// Outposts and lairs around the valley, as many on the way of each player.
/// None is nearer to a start than the nearest of the source's map for two.
const NEUTRALS: [(&str, i32, i32, u8); 6] = [
    ("toll_post", 300, 250, 3),
    ("toll_post", 76, 62, 1),
    ("reaver_camp", 312, 196, 3),
    ("reaver_camp", 64, 116, 1),
    ("reaver_camp", 120, 70, 0),
    ("reaver_camp", 256, 242, 2),
];

pub(crate) fn starts() -> impl Iterator<Item = Vec2> {
    STARTS
        .into_iter()
        .map(|(east, north, _)| Vec2::from_ints(east, north))
}

impl Sim {
    /// A match in the river valley. Players 0 and 1 have a fortress each and no
    /// battalions, as in the source, where there are only builders besides.
    pub fn skirmish(seed: u64, factions: [Faction; 2]) -> Self {
        let mut sim = Self::new(seed);
        for (player, faction) in (0..).map(PlayerId).zip(factions) {
            sim.settle(player, faction);
        }
        sim.add_neutrals();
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cell, Fx, Ground, Map};

    /// The source's map for two, Fords of Isen II, is 375 m by 313 m. Its starts are 287 m
    /// apart, and the nearest lair is 134 m from one.
    #[test]
    fn the_valley_is_as_roomy_as_the_source() {
        let sim = Sim::skirmish(0, [Faction::Valemark, Faction::HollowCourt]);
        assert_eq!(sim.map().size(), Vec2::from_ints(376, 312));
        let starts: Vec<Vec2> = starts().collect();
        let apart = (starts[0] - starts[1]).length().to_f32();
        assert!((285.0..292.0).contains(&apart), "{apart} m");
        for start in starts {
            let lairs = sim.buildings().iter().filter(|b| b.stats().lair.is_some());
            let near = lairs.map(|b| (b.position() - start).length()).min();
            assert!(near.unwrap() >= Fx::from_int(130), "a lair at {near:?}");
        }
    }

    #[test]
    fn both_starts_have_the_same_open_land() {
        for seed in 0..4 {
            let map = Map::river_valley(seed);
            let (wide, deep) = (map.width(), map.height());
            let cells: Vec<Cell> = (0..deep)
                .flat_map(|y| (0..wide).map(move |x| Cell::new(x, y)))
                .collect();
            let same = cells.iter().filter(|cell| {
                let other = Cell::new(wide - 1 - cell.x, deep - 1 - cell.y);
                map.ground(**cell) == map.ground(other)
            });
            let percent = same.count() * 100 / cells.len();
            assert!(percent >= 99, "seed {seed}: {percent}%");
            for start in starts() {
                let near = |c: &&Cell| (c.center() - start).length() < Fx::from_int(50);
                let mut near = cells.iter().filter(near);
                assert!(near.all(|c| map.ground(*c) == Ground::Grass), "seed {seed}");
            }
        }
    }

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
                assert_eq!(own.count(), 0);
            }
            let free = sim.buildings().iter();
            let free = free.filter(|b| b.owner() == PlayerId::NOBODY).count();
            assert_eq!(free, NEUTRALS.len());
        }
    }
}
