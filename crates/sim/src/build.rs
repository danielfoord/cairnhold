//! Builders: who put buildings up, and mend them.
//!
//! The numbers and most rules are those of the source. How one goes about it follows the
//! engine that the source is made with: see docs/balance.md.

use crate::fight::route;
use crate::{
    Battalion, BattalionId, Building, BuildingId, Cell, Destination, Fx, PlayerId, Sim, Site,
    TICKS_PER_SECOND, Vec2,
};

/// Metres from a building within which one works on it.
const AT_WORK: Fx = Fx::from_int(2);
/// Ticks without anything to do after which one looks for something to repair.
const BORED: u32 = 5 * TICKS_PER_SECOND;
/// Metres within which they look.
const LOOKS: Fx = Fx::from_int(15);
/// The part of its full health that a building gets back each second from a builder.
pub(crate) const REPAIRS: Fx = Fx::ratio(2, 100);
/// Ticks between looks for a new way to a building.
const NEW_ROUTE: u64 = 20;

impl Battalion {
    pub fn is_builder(&self) -> bool {
        self.stats.builds
    }

    /// The building that a builder puts up or repairs, or is on the way to.
    pub fn works_on(&self) -> Option<BuildingId> {
        self.work
    }

    /// Whether it is a builder with nothing to do.
    pub fn is_idle_builder(&self) -> bool {
        self.stats.builds && self.work.is_none() && self.destination.is_none()
    }

    fn works_at(&self, building: &Building) -> bool {
        self.work == Some(building.id)
            && (building.nearest_point(self.position) - self.position).length() <= AT_WORK
    }

    /// Moves everyone without regard for the ground.
    fn step_aside(&mut self, way: Vec2) {
        self.position += way;
        self.post = self.position;
        for soldier in &mut self.soldiers {
            soldier.position = self.position;
        }
    }
}

impl Building {
    /// The middles of the cells around it, where a builder can stand.
    fn beside(&self) -> impl Iterator<Item = Vec2> + use<> {
        let (east, north) = self.site.extent(self.stats.size);
        let Cell { x, y } = self.site.corner;
        let sides = (0..north).flat_map(move |j| [(-1, j), (east, j)]);
        let ends = (0..east).flat_map(move |i| [(i, -1), (i, north)]);
        sides
            .chain(ends)
            .map(move |(i, j)| Cell::new(x + i, y + j).center())
    }

    /// Whether only a builder can put it up and mend it. Walls and what belongs to them
    /// need none, and what is nobody's comes back by itself.
    pub fn needs_builder(&self) -> bool {
        !self.stats.is_barrier() && !self.is_free()
    }
}

impl Sim {
    /// Whether a builder can go to work on a building of their player's: one that isn't
    /// finished or is damaged, and that nobody else works on.
    pub fn can_work(&self, builder: BattalionId, building: BuildingId) -> bool {
        let (Some(builder), Some(building)) = (self.battalion(builder), self.building(building))
        else {
            return false;
        };
        let has_work = !building.is_finished() && building.needs_builder() || building.is_damaged();
        let taken = |b: &Battalion| {
            // Others may go to a damaged one until somebody has begun.
            let begun = !building.is_finished() || b.works_at(building);
            b.id != builder.id && b.work == Some(building.id) && begun
        };
        builder.stats.builds
            && builder.owner == building.owner
            && has_work
            && !building.sold
            && !self.battalions.iter().any(taken)
    }

    /// Sends the nearest free one of some builders to put a building up, if it may stand
    /// there and the player can pay for it.
    pub(crate) fn order_building(
        &mut self,
        player: PlayerId,
        builders: &[BattalionId],
        kind: &str,
        site: Site,
    ) {
        let Some(stats) = self.data.buildings.get(kind) else {
            return;
        };
        if stats.is_barrier() {
            self.buy_building(player, kind, site);
            return;
        }
        let middle = site.middle(stats.size);
        let own = self.battalions.iter().filter(|b| b.owner == player);
        let own = own.filter(|b| b.stats.builds && builders.contains(&b.id));
        // One who is free, if there is one.
        let nearest = own.min_by_key(|b| {
            let far = (b.position - middle).length();
            (b.work.is_some(), far, b.id)
        });
        let Some(builder) = nearest.map(|b| b.id) else {
            return;
        };
        if let Some(building) = self.buy_building(player, kind, site) {
            self.go_to_work(builder, building);
        }
    }

    /// Sends the nearest of some builders to finish or repair a building.
    pub(crate) fn order_work(
        &mut self,
        player: PlayerId,
        builders: &[BattalionId],
        id: BuildingId,
    ) {
        let Some(building) = self.building(id) else {
            return;
        };
        let far = |b: &Battalion| (building.nearest_point(b.position) - b.position).length();
        let own = self.battalions.iter().filter(|b| b.owner == player);
        let own = own.filter(|b| builders.contains(&b.id) && self.can_work(b.id, id));
        if let Some(builder) = own.min_by_key(|b| (far(b), b.id)).map(|b| b.id) {
            self.go_to_work(builder, id);
        }
    }

    fn go_to_work(&mut self, builder: BattalionId, building: BuildingId) {
        if let Ok(index) = self.battalions.binary_search_by_key(&builder, |b| b.id) {
            let builder = &mut self.battalions[index];
            builder.stop();
            builder.march = None;
            builder.work = Some(building);
            builder.idle = 0;
        }
    }

    /// Has builders walk to their buildings and work on them, one on each.
    pub(crate) fn work(&mut self) {
        for index in 0..self.battalions.len() {
            if !self.battalions[index].stats.builds {
                continue;
            }
            self.battalions[index].at_work = None;
            if self.leave_site(index) {
                continue;
            }
            let builder = &self.battalions[index];
            let Some(id) = builder.work else {
                self.find_repairs(index);
                continue;
            };
            let from = builder.position;
            if !self.can_work(builder.id, id) {
                let builder = &mut self.battalions[index];
                builder.stop();
                builder.work = None;
                builder.post = from;
                continue;
            }
            let Ok(place) = self.buildings.binary_search_by_key(&id, |b| b.id) else {
                continue;
            };
            let way = self.buildings[place].nearest_point(from) - from;
            if way.length() <= AT_WORK {
                let builder = &mut self.battalions[index];
                builder.stop();
                builder.hold(way);
                builder.post = from;
                builder.at_work = Some(way);
                self.work_on(place);
                continue;
            }
            if builder.destination.is_some() && !self.tick.is_multiple_of(NEW_ROUTE) {
                continue;
            }
            let map = self.map.for_battalion(builder);
            let beside = self.buildings[place].beside();
            let free = beside.filter(|&at| map.connects(from, at));
            let nearest = free.min_by_key(|&at| ((at - from).length(), at.x, at.y));
            // Without a way there, as near as they can get.
            let at = nearest.unwrap_or_else(|| map.nearest_open_point(from + way, from));
            let builder = &mut self.battalions[index];
            builder.destination = Some(Destination { at, facing: None });
            builder.route = route(map, from, at);
        }
    }

    /// A tick of a builder's work.
    fn work_on(&mut self, index: usize) {
        let building = &mut self.buildings[index];
        if building.is_finished() {
            let full = building.full_health();
            let each = full * REPAIRS / Fx::from_int(TICKS_PER_SECOND as i32);
            building.health = (building.health + each).min(full);
        } else {
            self.raise_one(index);
        }
    }

    /// Takes a builder a step out of a building that was put where they stand. Answers
    /// whether they were in one.
    fn leave_site(&mut self, index: usize) -> bool {
        let builder = &self.battalions[index];
        let at = builder.position;
        if !self.map.is_built_on(Cell::containing(at)) {
            return false;
        }
        let covers = |b: &&Building| !b.stats.is_barrier() && b.covers(at);
        let Some(building) = self.buildings.iter().find(covers) else {
            return false;
        };
        let out = building.way_out(at);
        let out = self.map.for_battalion(builder).nearest_open_point(out, out);
        let step = (out - at).clamped(builder.stride());
        let builder = &mut self.battalions[index];
        builder.step_aside(step);
        builder.route = None;
        true
    }

    /// Sends a builder who has had nothing to do for a while to repair the nearest
    /// building that needs it.
    fn find_repairs(&mut self, index: usize) {
        let builder = &mut self.battalions[index];
        if builder.destination.is_some() {
            builder.idle = 0;
            return;
        }
        builder.idle += 1;
        if builder.idle <= BORED {
            return;
        }
        builder.idle = 0;
        let builder = &self.battalions[index];
        let far = |b: &Building| (b.position() - builder.position).length();
        let damaged = self.buildings.iter().filter(|b| b.is_damaged());
        let near = damaged.filter(|b| far(b) <= LOOKS && self.can_work(builder.id, b.id));
        if let Some(building) = near.min_by_key(|b| (far(b), b.id)).map(|b| b.id) {
            self.go_to_work(builder.id, building);
        }
    }
}
