//! How a match between two players begins.

use crate::{Faction, Map, Place, PlayerId, Sim, Vec2};

impl Sim {
    /// A match in the river valley. Players 0 and 1 have a fortress and two
    /// builders each, as in the source.
    pub fn skirmish(seed: u64, factions: [Faction; 2]) -> Self {
        Self::skirmish_in(Place::Valley, seed, factions)
    }

    /// The same in a place of one's choice.
    pub fn skirmish_in(place: Place, seed: u64, factions: [Faction; 2]) -> Self {
        Self::skirmish_on(Map::of(place, seed), seed, factions)
    }

    /// The same on a map that is there already, so that the seed only decides the rest.
    pub fn skirmish_on(map: Map, seed: u64, factions: [Faction; 2]) -> Self {
        let mut sim = Self::on_map(seed, map);
        for (player, faction) in (0..).map(PlayerId).zip(factions) {
            sim.settle(player, faction);
        }
        sim.add_neutrals();
        sim
    }

    /// Adds a player with a fortress and builders at their start. There are two.
    pub fn settle(&mut self, player: PlayerId, faction: Faction) {
        self.join(player, faction);
        let Some(&(east, north, turns)) = self.map.place().fortresses().get(usize::from(player.0))
        else {
            return;
        };
        let kinds = self.data.buildings.iter();
        let mut fortress = kinds.filter(|(_, b)| b.haven && b.faction == faction);
        let Some(kind) = fortress.next().map(|(kind, _)| kind.clone()) else {
            return;
        };
        self.found_near(player, &kind, Vec2::from_ints(east, north), turns);
        self.bring_builders(player, faction);
    }

    /// Adds the builders that a player's fortress starts with.
    fn bring_builders(&mut self, player: PlayerId, faction: Faction) {
        let mut own = self.buildings.iter().filter(|b| b.owner == player);
        let mut kinds = self.data.battalions.values();
        let kind = kinds.find(|stats| stats.builds && stats.faction == faction);
        let (Some(fortress), Some(kind)) = (own.next(), kind.cloned()) else {
            return;
        };
        let (middle, facing) = (fortress.position(), fortress.site.facing());
        for (right, ahead) in fortress.stats.builders.clone() {
            let at = middle + facing.right() * right + facing * ahead;
            self.spawn(player, &kind, at, facing);
        }
    }

    /// Adds what belongs to nobody. The players there are by then know about it.
    pub fn add_neutrals(&mut self) {
        for (kind, east, north, turns) in self.map.place().neutrals() {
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
        let starts: Vec<Vec2> = Place::Valley.starts().collect();
        let apart = (starts[0] - starts[1]).length().to_f32();
        assert!((285.0..292.0).contains(&apart), "{apart} m");
        for start in starts {
            let lairs = sim.buildings().iter().filter(|b| b.stats().lair.is_some());
            let near = lairs.map(|b| (b.position() - start).length()).min();
            assert!(near.unwrap() >= Fx::from_int(130), "a lair at {near:?}");
        }
    }

    /// The source's map in the mountains for two, Withered Heath, is 400 m by 550 m. Its
    /// starts are 398 m apart. The nearest lairs are 105 and 109 m from one, and the nearest
    /// outposts 116 and 117 m.
    #[test]
    fn the_highland_is_as_roomy_as_the_source() {
        let factions = [Faction::Valemark, Faction::HollowCourt];
        let sim = Sim::skirmish_in(Place::Highland, 0, factions);
        assert_eq!(sim.map().size(), Vec2::from_ints(400, 550));
        let starts: Vec<Vec2> = Place::Highland.starts().collect();
        let apart = (starts[0] - starts[1]).length().to_f32();
        assert!((393.0..403.0).contains(&apart), "{apart} m");
        for start in starts {
            let nearest = |is_lair: bool| {
                let all = sim.buildings().iter().filter(|b| {
                    b.owner() == PlayerId::NOBODY && b.stats().lair.is_some() == is_lair
                });
                let near = all.map(|b| (b.position() - start).length()).min();
                near.unwrap().to_f32()
            };
            let (lair, outpost) = (nearest(true), nearest(false));
            assert!((100.0..114.0).contains(&lair), "a lair at {lair} m");
            assert!(
                (111.0..122.0).contains(&outpost),
                "an outpost at {outpost} m"
            );
        }
    }

    #[test]
    fn both_starts_have_the_same_open_land() {
        let maps = (0..4).flat_map(|seed| Place::ALL.map(|place| (place, seed)));
        for (place, seed) in maps {
            let map = Map::of(place, seed);
            let (wide, deep) = (map.width(), map.height());
            let cells: Vec<Cell> = (0..deep)
                .flat_map(|y| (0..wide).map(move |x| Cell::new(x, y)))
                .collect();
            let same = cells.iter().filter(|cell| {
                let other = Cell::new(wide - 1 - cell.x, deep - 1 - cell.y);
                map.ground(**cell) == map.ground(other)
            });
            let percent = same.count() * 100 / cells.len();
            assert!(percent >= 99, "{place:?} {seed}: {percent}%");
            for start in place.starts() {
                let near = |c: &&Cell| (c.center() - start).length() < Fx::from_int(50);
                let mut near = cells.iter().filter(near);
                assert!(
                    near.all(|c| map.ground(*c) == Ground::Grass),
                    "{place:?} {seed}"
                );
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
                assert!(
                    own.clone()
                        .all(|b| b.is_builder() && b.stats().faction == faction)
                );
                assert_eq!(own.count(), 2);
            }
            let free = sim.buildings().iter();
            let free = free.filter(|b| b.owner() == PlayerId::NOBODY).count();
            assert_eq!(free, Place::Valley.neutrals().len());
        }
    }
}
