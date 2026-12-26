//! Buildings under attack: damage, repair, ranks, and what happens when they fall.

use serde::Deserialize;

use crate::fight::route;
use crate::{
    Attack, Battalion, BattalionId, Building, BuildingId, Destination, Fx, PlayerId, Sim, Vec2,
};

/// Metres from a building at which a battalion stops, and its soldiers go for it.
const AT_THE_WALL: Fx = Fx::from_int(4);
/// Metres from a building within which soldiers of such a battalion go for it.
const STORM: Fx = Fx::from_int(12);
/// The part of its health that a building starts with.
const FOUNDATIONS: Fx = Fx::ratio(1, 10);
/// The part of its price that it costs to repair a building from nothing.
const REPAIR_PRICE: Fx = Fx::HALF;
/// Ticks between looks for a new way to a building.
const NEW_ROUTE: u64 = 20;

/// What a building gets for its use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildingRank {
    /// Money that it must have earned, or spent on training.
    pub experience: u32,
    /// Health added.
    #[serde(default)]
    pub health: u32,
    /// How fast it trains, in percent.
    #[serde(default = "same")]
    pub speed: u32,
    /// What it earns, in percent.
    #[serde(default = "same")]
    pub income: u32,
    /// Command points added.
    #[serde(default)]
    pub command_points: u32,
}

fn same() -> u32 {
    100
}

impl Building {
    pub fn health(&self) -> Fx {
        self.health
    }

    /// Health without any damage, once it is finished.
    pub fn full_health(&self) -> Fx {
        let ranks = &self.stats.ranks[..self.rank()];
        let added: u32 = ranks.iter().map(|rank| rank.health).sum();
        self.stats.health + Fx::from_int(added as i32)
    }

    /// How many command points it adds, once it is finished.
    pub(crate) fn gives_points(&self) -> u32 {
        let ranks = &self.stats.ranks[..self.rank()];
        let added: u32 = ranks.iter().map(|rank| rank.command_points).sum();
        self.stats.command_points + added
    }

    /// 0 until it has earned one.
    pub fn rank(&self) -> usize {
        let reached = |rank: &BuildingRank| rank.experience <= self.experience;
        self.stats.ranks.partition_point(reached)
    }

    fn gives(&self) -> Option<&BuildingRank> {
        self.stats.ranks[..self.rank()].last()
    }

    /// How fast it trains, in percent.
    pub(crate) fn speed(&self) -> u32 {
        self.gives().map_or(100, |rank| rank.speed)
    }

    /// What its land yields, in percent.
    pub(crate) fn yields(&self) -> u32 {
        self.gives().map_or(100, |rank| rank.income)
    }

    /// Adds to its experience. A new rank brings its extra health with it.
    pub(crate) fn learn(&mut self, experience: u32) {
        let before = self.full_health();
        self.experience += experience;
        self.health += self.full_health() - before;
    }

    pub fn is_repairing(&self) -> bool {
        self.repairing
    }

    pub fn is_damaged(&self) -> bool {
        self.is_finished() && self.health < self.full_health()
    }

    pub(crate) fn starting_health(full: Fx) -> Fx {
        full * FOUNDATIONS
    }

    /// Goes up by one tick.
    pub(crate) fn grow(&mut self) {
        self.built += 1;
        let rest = self.stats.health * (Fx::ONE - FOUNDATIONS);
        let grown = self.health + rest / Fx::from_int(self.stats.build_ticks().max(1) as i32);
        // What is left over from rounding comes at the end.
        self.health = grown.min(self.stats.health);
        if self.is_finished() && self.unhurt {
            self.health = self.stats.health;
        }
    }
}

impl Battalion {
    /// The building that it was told to attack.
    pub fn besieged(&self) -> Option<BuildingId> {
        self.siege
    }

    /// Whether its soldiers may leave their slots for a building.
    fn storms(&self) -> bool {
        !self.routed
            && self.target.is_none()
            && self.destination.is_none()
            && self.stats.ranged.is_none()
            && !self.stats.crewed
    }
}

impl Sim {
    /// Sends battalions that are told to attack a building there.
    pub(crate) fn besiege(&mut self) {
        for index in 0..self.battalions.len() {
            let battalion = &self.battalions[index];
            let Some(id) = battalion.siege else { continue };
            // Enemies come first.
            if battalion.routed || battalion.target.is_some() {
                continue;
            }
            let (from, owner) = (battalion.position, battalion.owner);
            let building = self
                .building(id)
                .filter(|b| b.owner != owner && !b.is_free());
            let wall = building.map(|building| building.nearest_point(from));
            let map = self.map.for_battalion(battalion);
            let battalion = &mut self.battalions[index];
            let Some(wall) = wall else {
                battalion.siege = None;
                battalion.stop();
                battalion.march = None;
                battalion.post = from;
                continue;
            };
            let way = wall - from;
            let near = match battalion.stats.ranged {
                Some(_) => battalion.shoots_from(&self.map),
                // A little less than its reach.
                None if battalion.stats.crewed => battalion.stats.reach * Fx::ratio(9, 10),
                None => AT_THE_WALL,
            };
            let too_near = battalion.stats.ranged.map_or(Fx::ZERO, |r| r.min_range);
            battalion.march = None;
            if way.length() < too_near {
                // Back, until it can shoot. If there's no room, it waits.
                let back = too_near + Fx::from_int(3) - way.length();
                let away = map.nearest_open_point(from - way.normalized() * back, from);
                battalion.destination = Some(Destination {
                    at: away,
                    facing: Some(way),
                });
                battalion.route = route(map, from, away);
                continue;
            }
            if way.length() <= near {
                battalion.hold(way);
                battalion.post = from;
                continue;
            }
            let at = map.nearest_open_point(wall, from);
            battalion.destination = Some(Destination { at, facing: None });
            if battalion.route.is_none() || self.tick.is_multiple_of(NEW_ROUTE) {
                battalion.route = route(map, from, at);
            }
        }
    }

    /// The nearest point of a building for each soldier who goes for one, in the
    /// order of battalions and slots.
    pub(crate) fn find_walls(&self) -> Vec<Option<(BuildingId, Vec2)>> {
        let mut walls = Vec::new();
        for battalion in &self.battalions {
            let building = battalion
                .siege
                .filter(|_| battalion.storms())
                .and_then(|id| self.building(id));
            walls.extend(battalion.soldiers.iter().map(|soldier| {
                let point = building?.nearest_point(soldier.position);
                let near = (point - soldier.position).length() <= STORM;
                near.then_some((building?.id, point))
            }));
        }
        walls
    }

    /// Takes health from a building. It falls at the end of the tick if none is left.
    pub fn hurt_building(&mut self, id: BuildingId, attack: Attack) {
        let Ok(index) = self.buildings.binary_search_by_key(&id, |b| b.id) else {
            return;
        };
        let building = &mut self.buildings[index];
        if building.is_free() {
            return;
        }
        building.health -= self.damage.dealt(attack, building.stats.armour);
        building.unhurt = false;
    }

    /// Takes away buildings without health, and opens the ground under them.
    pub(crate) fn remove_fallen(&mut self) {
        let mut fallen: Vec<BuildingId> = self
            .buildings
            .iter()
            .filter(|building| building.health <= Fx::ZERO)
            .map(|building| building.id)
            .collect();
        self.spare_outposts(&mut fallen);
        if fallen.is_empty() {
            return;
        }
        let treasures = self.treasures(&fallen);
        let gone = self.buildings.iter().filter(|b| fallen.contains(&b.id));
        let (mut cells, mut rubble) = (Vec::new(), Vec::new());
        for building in gone {
            let under: Vec<_> = building.site.cells(building.stats.size).collect();
            if building.stats.wall || building.stats.gate {
                rubble.extend(&under);
            }
            cells.extend(under);
        }
        let gone = cells;
        self.fall(&gone);
        self.map.clear(&gone);
        self.map.leave_rubble(&rubble);
        self.buildings.retain(|b| !fallen.contains(&b.id));
        self.havens
            .retain(|haven| haven.building.is_none_or(|id| !fallen.contains(&id)));
        self.share_land();
        self.find_new_routes();
        for treasure in treasures {
            self.leave_chests(treasure);
        }
    }

    /// Starts repairing a building, or stops.
    pub(crate) fn toggle_repair(&mut self, player: PlayerId, id: BuildingId) {
        if let Some(building) = self.own_building(player, id) {
            building.repairing = !building.repairing && building.is_damaged();
        }
    }

    /// Continues repairs. A building is whole again in at most the time it took to
    /// build, for at most half its price.
    pub(crate) fn repair(&mut self) {
        for building in &mut self.buildings {
            if !building.repairing {
                continue;
            }
            let Some(player) = self.players.get_mut(&building.owner) else {
                continue;
            };
            let ticks = Fx::from_int(building.stats.build_ticks().max(1) as i32);
            let price = Fx::from_int(building.stats.cost as i32) * REPAIR_PRICE;
            building.owed += price / ticks;
            let due = building.owed.floor() as u32;
            if due > player.money {
                // Out of money.
                building.owed = Fx::ZERO;
                building.repairing = false;
                continue;
            }
            player.money -= due;
            building.owed -= Fx::from_int(due as i32);
            let full = building.full_health();
            building.health = (building.health + full / ticks).min(full);
            building.repairing = building.health < full;
        }
    }

    pub(crate) fn attack_building(
        &mut self,
        player: PlayerId,
        ids: &[BattalionId],
        building: BuildingId,
    ) {
        let known = self.view(player).building(building);
        if known.is_none_or(|b| b.owner == player || b.is_free()) {
            return;
        }
        for battalion in self.chosen(player, ids) {
            battalion.stop();
            battalion.march = None;
            battalion.siege = Some(building);
        }
    }
}
