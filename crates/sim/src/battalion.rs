//! Battalions: the units a player commands, made of soldiers in formation.

use std::sync::Arc;

use crate::path::{FlowField, line_is_clear};
use crate::{BattalionStats, Fx, Map, PlayerId, TICKS_PER_SECOND, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BattalionId(pub u32);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Soldier {
    pub position: Vec2,
}

/// Where a battalion has been told to go.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Destination {
    pub at: Vec2,
    /// Direction to face on arrival. Without one, it keeps facing the way it walked.
    pub facing: Option<Vec2>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Battalion {
    pub(crate) id: BattalionId,
    pub(crate) owner: PlayerId,
    pub(crate) stats: BattalionStats,
    /// The middle of the formation, which the soldiers follow.
    pub(crate) position: Vec2,
    /// Length one.
    pub(crate) facing: Vec2,
    pub(crate) destination: Option<Destination>,
    /// The way to the last order's goal, shared by all battalions in that order.
    pub(crate) route: Option<Arc<FlowField>>,
    /// A soldier's place in this list is their slot in the formation.
    pub(crate) soldiers: Vec<Soldier>,
}

impl Battalion {
    pub(crate) fn new(
        id: BattalionId,
        owner: PlayerId,
        stats: BattalionStats,
        position: Vec2,
        facing: Vec2,
    ) -> Self {
        let mut battalion = Self {
            id,
            owner,
            position,
            facing: direction_or_north(facing),
            destination: None,
            route: None,
            soldiers: Vec::new(),
            stats,
        };
        let count = battalion.stats.soldiers;
        battalion.soldiers = (0..count)
            .map(|slot| Soldier {
                position: battalion.slot_of(slot, count),
            })
            .collect();
        battalion
    }

    pub fn id(&self) -> BattalionId {
        self.id
    }

    pub fn owner(&self) -> PlayerId {
        self.owner
    }

    pub fn stats(&self) -> &BattalionStats {
        &self.stats
    }

    pub fn position(&self) -> Vec2 {
        self.position
    }

    pub fn facing(&self) -> Vec2 {
        self.facing
    }

    pub fn destination(&self) -> Option<Destination> {
        self.destination
    }

    pub fn soldiers(&self) -> &[Soldier] {
        &self.soldiers
    }

    /// Where the soldier in a slot should stand.
    pub fn slot(&self, slot: usize) -> Vec2 {
        self.slot_of(slot as u32, self.soldiers.len() as u32)
    }

    /// Slots fill from the front rank back, each rank from left to right. A rank
    /// that isn't full stands in the middle.
    fn slot_of(&self, slot: u32, count: u32) -> Vec2 {
        let files = self.stats.files;
        let (rank, file) = ((slot / files) as i32, (slot % files) as i32);
        let ranks = count.div_ceil(files) as i32;
        let in_rank = (count - rank as u32 * files).min(files) as i32;
        // Distances from the middle, in half spaces.
        let right = Fx::ratio(2 * file - (in_rank - 1), 2) * self.stats.spacing;
        let forward = Fx::ratio(ranks - 1 - 2 * rank, 2) * self.stats.spacing;
        self.position + self.facing.right() * right + self.facing * forward
    }

    /// Takes a soldier out. Someone from the last rank steps into the gap.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "soldiers can't die until combat exists")
    )]
    pub(crate) fn remove_soldier(&mut self, slot: usize) {
        if slot < self.soldiers.len() {
            self.soldiers.swap_remove(slot);
        }
    }

    pub(crate) fn order(&mut self, destination: Destination, route: Arc<FlowField>) {
        self.destination = Some(destination);
        self.route = Some(route);
    }

    /// Moves the formation, then each soldier towards their slot.
    pub(crate) fn step(&mut self, map: &Map) {
        let stride = self.stats.speed / Fx::from_int(TICKS_PER_SECOND as i32);
        if let Some(destination) = self.destination {
            // Straight there once it's in view, and along the route until then.
            let next = if line_is_clear(map, self.position, destination.at) {
                destination.at
            } else {
                self.route
                    .as_ref()
                    .and_then(|route| route.waypoint(map, self.position))
                    // The end of the route is as close as it can get.
                    .unwrap_or(self.position)
            };
            let way = next - self.position;
            if next == destination.at && way.length() <= stride || way == Vec2::ZERO {
                self.position = next;
                if let Some(facing) = destination.facing {
                    self.facing = direction_or_north(facing);
                }
                self.destination = None;
            } else {
                self.facing = way.normalized();
                self.position += way.clamped(stride);
            }
        }
        // A little faster than the formation, so that stragglers catch up.
        let hurry = stride * Fx::ratio(5, 4);
        for slot in 0..self.soldiers.len() {
            let way = self.slot(slot) - self.soldiers[slot].position;
            self.soldiers[slot].position += way.clamped(hurry);
        }
    }
}

fn direction_or_north(direction: Vec2) -> Vec2 {
    let direction = direction.normalized();
    if direction == Vec2::ZERO {
        Vec2::from_ints(0, 1)
    } else {
        direction
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cell, Faction};

    fn battalion(soldiers: u32, files: u32) -> Battalion {
        let stats = BattalionStats {
            name: "Test".into(),
            faction: Faction::Valemark,
            soldiers,
            files,
            spacing: Fx::from_int(2),
            speed: Fx::from_int(4),
        };
        let (at, north) = (Vec2::from_ints(50, 50), Vec2::from_ints(0, 1));
        Battalion::new(BattalionId(0), PlayerId(0), stats, at, north)
    }

    fn slots(battalion: &Battalion) -> Vec<Vec2> {
        (0..battalion.soldiers.len())
            .map(|slot| battalion.slot(slot))
            .collect()
    }

    #[test]
    fn slots_fill_from_the_front_left() {
        let slots = slots(&battalion(4, 2));
        let expected = [(49, 51), (51, 51), (49, 49), (51, 49)];
        assert_eq!(slots, expected.map(|(x, y)| Vec2::from_ints(x, y)));
    }

    #[test]
    fn a_short_last_rank_stands_in_the_middle() {
        assert_eq!(battalion(4, 3).slot(3), Vec2::from_ints(50, 49));
    }

    #[test]
    fn slots_turn_with_the_formation() {
        let mut battalion = battalion(4, 2);
        battalion.facing = Vec2::from_ints(1, 0);
        // Facing east, the front left slot is to the north-east.
        assert_eq!(battalion.slot(0), Vec2::from_ints(51, 51));
        assert_eq!(battalion.slot(1), Vec2::from_ints(51, 49));
    }

    #[test]
    fn a_soldier_from_the_last_rank_fills_a_gap() {
        let map = Map::from_drawing(&["."; 40].map(|row| row.repeat(40)));
        let mut battalion = battalion(6, 3);
        let last = battalion.soldiers[5].clone();
        battalion.remove_soldier(0);
        assert_eq!(battalion.soldiers.len(), 5);
        assert_eq!(battalion.soldiers[0], last);
        for _ in 0..200 {
            battalion.step(&map);
        }
        for (slot, soldier) in slots(&battalion).iter().zip(&battalion.soldiers) {
            assert_eq!(*slot, soldier.position);
        }
    }

    #[test]
    fn arrives_in_formation_facing_the_right_way() {
        let map = Map::from_drawing(&["."; 40].map(|row| row.repeat(40)));
        let mut battalion = battalion(6, 3);
        let west = Vec2::from_ints(-1, 0);
        let destination = Destination {
            at: Vec2::from_ints(70, 60),
            facing: Some(west),
        };
        let goal = Cell::containing(destination.at);
        battalion.order(destination, Arc::new(FlowField::new(&map, goal)));
        for _ in 0..400 {
            battalion.step(&map);
        }
        assert_eq!(battalion.destination, None);
        assert_eq!(battalion.position, Vec2::from_ints(70, 60));
        assert_eq!(battalion.facing, west);
        for (slot, soldier) in slots(&battalion).iter().zip(&battalion.soldiers) {
            assert_eq!(*slot, soldier.position);
        }
    }
}
