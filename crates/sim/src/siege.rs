//! Buildings under attack: damage, repair, ranks, and what happens when they fall.

use serde::Deserialize;

use crate::build::REPAIRS;
use crate::fight::route;
use crate::{
    Attack, Battalion, BattalionId, Building, BuildingId, Destination, Fx, PlayerId, Sim,
    TICKS_PER_SECOND, Vec2,
};

/// Metres from a building at which a battalion stops, and its soldiers go for it.
const AT_THE_WALL: Fx = Fx::from_int(4);
/// Metres from a building within which soldiers of such a battalion go for it.
const STORM: Fx = Fx::from_int(12);
/// The part of its price that a player gets for selling a building, in percent.
const SOLD: u32 = 50;
/// The part of its full health that a building gets back each second by itself, once
/// nothing has harmed it for a while.
const HEALS: Fx = Fx::ratio(3, 1000);
/// Ticks without harm after which it heals.
const HEALS_AFTER: u32 = 3 * TICKS_PER_SECOND;
/// Ticks between looks for a new way to a building.
const NEW_ROUTE: u64 = 20;

/// What a building gets for its use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildingRank {
    /// Money that it must have earned, for one that comes by itself.
    #[serde(default)]
    pub experience: u32,
    /// What it costs, for one that is bought.
    #[serde(default)]
    pub cost: u32,
    /// Seconds that a bought one takes.
    #[serde(default)]
    pub time: Fx,
    /// What an enemy learns by bringing it down.
    pub award: u32,
    /// Health added.
    #[serde(default)]
    pub health: u32,
    /// How fast it trains, in percent.
    #[serde(default = "same")]
    pub speed: u32,
    /// What it earns, in percent.
    #[serde(default = "same")]
    pub income: u32,
    /// The part of the damage that it takes, in percent.
    #[serde(default = "same")]
    pub taken: u32,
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
        self.rank
    }

    fn gives(&self) -> Option<&BuildingRank> {
        self.stats.ranks[..self.rank()].last()
    }

    /// What an enemy learns by bringing it down.
    fn award(&self) -> u32 {
        self.gives().map_or(self.stats.award, |rank| rank.award)
    }

    /// How fast it trains, in percent.
    pub(crate) fn speed(&self) -> u32 {
        self.gives().map_or(100, |rank| rank.speed)
    }

    /// What its land yields, in percent.
    pub(crate) fn yields(&self) -> u32 {
        self.gives().map_or(100, |rank| rank.income)
    }

    /// The rank that it would have next.
    pub fn next_rank(&self) -> Option<&BuildingRank> {
        self.stats.ranks.get(self.rank)
    }

    /// Whether it has the level that something it trains or researches needs. If not,
    /// that level. A building starts at level 1.
    pub fn lacks_level(&self, thing: &str) -> Option<usize> {
        let level = self.stats.needs.get(thing).copied()?;
        (level > self.rank + 1).then_some(level)
    }

    /// Adds to its experience, which may be enough for a rank that isn't bought.
    pub(crate) fn learn(&mut self, experience: u32) {
        self.experience += experience;
        while let Some(next) = self.next_rank()
            && next.cost == 0
            && next.experience <= self.experience
        {
            self.rise();
        }
    }

    /// Gives it its next rank. That brings its extra health with it.
    pub(crate) fn rise(&mut self) {
        let before = self.full_health();
        self.rank += 1;
        self.health += self.full_health() - before;
    }

    pub fn is_repairing(&self) -> bool {
        self.repairing
    }

    pub fn is_damaged(&self) -> bool {
        self.is_finished() && self.health < self.full_health()
    }

    /// What a building has when it is started.
    pub(crate) const STARTING_HEALTH: Fx = Fx::ONE;

    /// Goes up by one tick.
    pub(crate) fn grow(&mut self) {
        self.built += 1;
        let ticks = Fx::from_int(self.stats.build_ticks().max(1) as i32);
        let grown = self.health + self.stats.health / ticks;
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
            if battalion.route.is_none() || battalion.is_turn(self.tick, NEW_ROUTE) {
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
        let taken = building.gives().map_or(100, |rank| rank.taken);
        let dealt = self.damage.dealt(attack, building.stats.armour);
        building.health -= dealt * Fx::ratio(taken as i32, 100);
        building.unhurt = false;
        building.calm = 0;
    }

    /// The same by a battalion, which learns from it if the building falls.
    pub(crate) fn batter(&mut self, id: BuildingId, attack: Attack, by: BattalionId) {
        self.hurt_building(id, attack);
        if let Ok(index) = self.buildings.binary_search_by_key(&id, |b| b.id) {
            self.buildings[index].struck_by = Some(by);
        }
    }

    /// Those who brought buildings down learn from it.
    fn teach_besiegers(&mut self, fallen: &[BuildingId]) {
        let gone = self
            .buildings
            .iter()
            .filter(|b| fallen.contains(&b.id) && !b.sold);
        let lessons: Vec<_> = gone
            .filter_map(|b| Some((b.struck_by?, b.owner, b.award(), b.stats.bounty)))
            .collect();
        for (by, owner, award, bounty) in lessons {
            self.teach(by, owner, Fx::from_int(award as i32), bounty);
            let besieger = self.battalion(by).map(|b| b.owner).filter(|b| *b != owner);
            if let Some(besieger) = besieger {
                self.count(besieger, |tally| tally.razed += 1);
            }
        }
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
        self.teach_besiegers(&fallen);
        for building in self.buildings.iter().filter(|b| fallen.contains(&b.id)) {
            let owner = self.players.get_mut(&building.owner);
            if let Some(owner) = owner.filter(|_| !building.sold) {
                owner.tally.lost += 1;
            }
        }
        let treasures = self.treasures(&fallen);
        let gone = self.buildings.iter().filter(|b| fallen.contains(&b.id));
        let (mut cells, mut rubble) = (Vec::new(), Vec::new());
        for building in gone {
            let under: Vec<_> = building.site.cells(building.stats.size).collect();
            if (building.stats.wall || building.stats.gate) && !building.sold {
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

    /// Has a piece of a wall start repairing itself, or stop. Other buildings need a
    /// builder.
    pub(crate) fn toggle_repair(&mut self, player: PlayerId, id: BuildingId) {
        let building = self.own_building(player, id);
        if let Some(building) = building.filter(|b| !b.needs_builder()) {
            building.repairing = !building.repairing && building.is_damaged();
        }
    }

    /// What a player would get for selling a building, if they can. One that isn't
    /// finished gives all of its price back.
    pub fn sale_price(&self, player: PlayerId, id: BuildingId) -> Option<u32> {
        let building = self.building(id).filter(|b| b.owner == player)?;
        let cost = building.stats.cost;
        let part = if building.is_finished() { SOLD } else { 100 };
        (cost > 0).then_some(cost * part / 100)
    }

    /// Takes a building away at the end of the tick, for part of its price.
    pub(crate) fn sell(&mut self, player: PlayerId, id: BuildingId) {
        let Some(price) = self.sale_price(player, id) else {
            return;
        };
        let Some(building) = self.own_building(player, id) else {
            return;
        };
        if building.sold {
            return;
        }
        building.sold = true;
        building.health = Fx::ZERO;
        if building.is_finished() {
            self.reward(player, price);
        } else {
            self.refund(player, price);
        }
    }

    /// Continues repairs, and heals buildings that are left alone.
    pub(crate) fn repair(&mut self) {
        let second = Fx::from_int(TICKS_PER_SECOND as i32);
        for building in &mut self.buildings {
            building.calm = building.calm.saturating_add(1);
            let full = building.full_health();
            if !building.is_finished() || building.sold || building.is_free() {
                continue;
            }
            let mut each = Fx::ZERO;
            if building.calm > HEALS_AFTER {
                each += full * HEALS / second;
            }
            if building.repairing {
                each += full * REPAIRS / second;
            }
            building.health = (building.health + each).min(full);
            building.repairing &= building.health < full;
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
        for battalion in self.fighters(player, ids) {
            battalion.stop();
            battalion.march = None;
            battalion.siege = Some(building);
        }
    }
}
