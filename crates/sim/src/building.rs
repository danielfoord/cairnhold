//! Buildings: where they may stand, and how they go up.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::economy::{Claim, Income};
use crate::path::FlowField;
use crate::siege::BuildingRank;
use crate::sight::Visibility;
use crate::training::{Rally, Training};
use crate::upgrades::Study;
use crate::{
    Armour, Battalion, BattalionId, CELL_SIZE, Cell, Faction, Fx, Ground, Hold, Lair, Map, Outpost,
    PlayerId, Sim, TICKS_PER_SECOND, Vec2,
};

/// Metres that the ground under a building may rise or fall.
const SLOPE: Fx = Fx::ONE;
/// Metres from the edge of the map within which nobody can build.
const EDGE: i32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BuildingId(pub u32);

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildingStats {
    pub name: String,
    pub faction: Faction,
    pub cost: u32,
    /// Seconds.
    pub build_time: Fx,
    pub health: Fx,
    pub armour: Armour,
    /// Cells across the front, and from front to back.
    pub size: (i32, i32),
    /// Metres around its middle where it claims land.
    #[serde(default = "small_claim")]
    pub claims: Fx,
    /// Metres.
    #[serde(default = "short_sight")]
    pub sight: Fx,
    #[serde(default)]
    pub income: Option<Income>,
    /// The battalions it trains, by their names in the data.
    #[serde(default)]
    pub trains: Vec<String>,
    /// The upgrades that can be researched in it, by their names in the data.
    #[serde(default)]
    pub researches: Vec<String>,
    /// Where a player's builders stand at the start of a match, in metres to the right
    /// of its middle and in front of it.
    #[serde(default)]
    pub builders: Vec<(Fx, Fx)>,
    /// What it gets for its use, from the first rank up.
    #[serde(default)]
    pub ranks: Vec<BuildingRank>,
    /// The level that some of what it trains and researches needs, by their names in the
    /// data. It starts at level 1, and each rank is one more.
    #[serde(default)]
    pub needs: BTreeMap<String, usize>,
    /// What an enemy learns by bringing it down, before it has a rank.
    #[serde(default)]
    pub award: u32,
    /// What a player with a tithe gets for bringing it down.
    #[serde(default)]
    pub bounty: u32,
    /// What it adds to its owner's limit.
    #[serde(default)]
    pub command_points: u32,
    /// Whether battalions get replacements near it.
    #[serde(default)]
    pub haven: bool,
    /// Whether it is a piece of a wall. Walls are placed in rows, and may cut ground
    /// off. They claim no land.
    #[serde(default)]
    pub wall: bool,
    /// Whether its owner's soldiers can go through it, from front to back. It takes
    /// the place of its owner's walls.
    #[serde(default)]
    pub gate: bool,
    /// Whether soldiers get onto a wall by it. Its back is to the wall.
    #[serde(default)]
    pub stairs: bool,
    /// Whether its owner stays in the match for as long as one stands.
    #[serde(default)]
    pub keeps_alive: bool,
    /// Whether only a hero can raise it. It keeps nobody from building near it.
    #[serde(default)]
    pub raised: bool,
    /// The help that it gives, like a leader.
    #[serde(default)]
    pub leads: Option<Leads>,
    /// Whether it changes hands, and how.
    #[serde(default)]
    pub outpost: Option<Outpost>,
    /// Whether guards keep a treasure in it.
    #[serde(default)]
    pub lair: Option<Lair>,
}

/// A building's help for its owner's battalions, in percent as a hero's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Leads {
    /// Metres.
    pub range: Fx,
    pub damage: u32,
    pub taken: u32,
    pub learning: u32,
}

fn short_sight() -> Fx {
    Fx::from_int(16)
}

fn small_claim() -> Fx {
    Fx::from_int(5)
}

/// A place for a building.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Site {
    /// The south-west cell.
    pub corner: Cell,
    /// Quarter turns to the left. The front faces south without any.
    pub turns: u8,
}

/// Why a building can't stand somewhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NotYours,
    OffMap,
    BadGround,
    TooSteep,
    Occupied,
    SoldiersInTheWay,
    BlocksTheWay,
    TooExpensive,
    OutOfSight,
    NoWayThrough,
    NoWall,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Building {
    pub(crate) id: BuildingId,
    pub(crate) owner: PlayerId,
    pub(crate) kind: String,
    pub(crate) stats: BuildingStats,
    pub(crate) site: Site,
    /// Ticks that it has been going up.
    pub(crate) built: u32,
    pub(crate) claim: Claim,
    /// What it earns of its income, in percent. Less if its owner has many farms.
    pub(crate) share: u32,
    /// Ticks since it last paid.
    pub(crate) earned_for: u32,
    pub(crate) queue: Vec<Training>,
    pub(crate) rally: Option<Rally>,
    pub(crate) study: Option<Study>,
    pub(crate) health: Fx,
    /// Whether nothing has hit it yet.
    pub(crate) unhurt: bool,
    pub(crate) experience: u32,
    pub(crate) rank: usize,
    /// The last battalion that harmed it.
    pub(crate) struck_by: Option<BattalionId>,
    pub(crate) repairing: bool,
    /// Ticks since it was last harmed.
    pub(crate) calm: u32,
    /// Whether its owner has just sold it.
    pub(crate) sold: bool,
    /// For gates: whether the owner wants it shut.
    pub(crate) locked: bool,
    /// For gates: whether its owner's soldiers can pass. For walls and stairs:
    /// whether soldiers can stand on them.
    pub(crate) open: bool,
    /// For outposts: who is taking it.
    pub(crate) hold: Option<Hold>,
    /// For lairs: its guards, and the ticks until one is replaced.
    pub(crate) guards: Option<BattalionId>,
    pub(crate) guard_in: u32,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotYours => "Your side can't build this",
            Self::OffMap => "Outside the map",
            Self::BadGround => "Needs open grass",
            Self::TooSteep => "Too steep",
            Self::Occupied => "Another building is in the way",
            Self::SoldiersInTheWay => "Soldiers are in the way",
            Self::BlocksTheWay => "Would block the only way through",
            Self::TooExpensive => "Not enough money",
            Self::OutOfSight => "Out of sight",
            Self::NoWall => "Needs a wall behind it",
            Self::NoWayThrough => "Needs a straight wall, with both sides free",
        })
    }
}

impl BuildingStats {
    /// Walls and what belongs to them, which may close ground off.
    pub fn is_barrier(&self) -> bool {
        self.wall || self.gate || self.stairs
    }

    pub(crate) fn check(&self) -> Result<(), (&'static str, &'static str)> {
        let sides = 1..=12;
        let rules = [
            (!self.name.is_empty(), "name", "must not be empty"),
            (self.build_time > Fx::ZERO, "build_time", "must be above 0"),
            (self.health > Fx::ZERO, "health", "must be above 0"),
            (
                self.ranks.is_sorted_by_key(|rank| rank.experience),
                "ranks",
                "must be in order of experience",
            ),
            (
                !self.stairs || self.size.1 == 2,
                "stairs",
                "must have a size of 2 from front to back",
            ),
            (
                !self.wall || self.size == (1, 1),
                "wall",
                "must have a size of 1 by 1",
            ),
            (
                self.sight >= Fx::ONE && self.sight <= Fx::from_int(100),
                "sight",
                "must be from 1 to 100",
            ),
            (
                self.claims >= Fx::ONE && self.claims <= Fx::from_int(60),
                "claims",
                "must be from 1 to 60",
            ),
            (
                self.outpost.is_none_or(|outpost| outpost.check()),
                "outpost",
                "must have a range and seconds above 0",
            ),
            (
                self.lair.as_ref().is_none_or(Lair::check),
                "lair",
                "must replace guards after more than 0 seconds and have at most 8 chests",
            ),
            (
                self.income.is_none_or(|income| income.ticks() > 0),
                "income.every",
                "must be above 0",
            ),
            (
                sides.contains(&self.size.0) && sides.contains(&self.size.1),
                "size",
                "must be from 1 to 12 cells each way",
            ),
        ];
        match rules.into_iter().find(|(ok, ..)| !ok) {
            Some((_, field, rule)) => Err((field, rule)),
            None => Ok(()),
        }
    }

    pub(crate) fn build_ticks(&self) -> u32 {
        (self.build_time * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32
    }
}

impl Site {
    /// The site whose middle is as near as possible to a point.
    pub fn around(point: Vec2, size: (i32, i32), turns: u8) -> Self {
        let (east, north) = turned(size, turns);
        let half = |cells: i32| Fx::ratio(cells * CELL_SIZE, 2);
        let to_nearest = Fx::ratio(CELL_SIZE, 2);
        let corner = Vec2::new(
            point.x - half(east) + to_nearest,
            point.y - half(north) + to_nearest,
        );
        Self {
            corner: Cell::containing(corner),
            turns: turns % 4,
        }
    }

    /// Cells it covers to the east and to the north.
    pub fn extent(&self, size: (i32, i32)) -> (i32, i32) {
        turned(size, self.turns)
    }

    pub fn cells(&self, size: (i32, i32)) -> impl Iterator<Item = Cell> + use<> {
        let (east, north) = self.extent(size);
        let corner = self.corner;
        (0..north).flat_map(move |y| (0..east).map(move |x| Cell::new(corner.x + x, corner.y + y)))
    }

    pub fn middle(&self, size: (i32, i32)) -> Vec2 {
        let (east, north) = self.extent(size);
        let along = |corner: i32, cells: i32| Fx::ratio((2 * corner + cells) * CELL_SIZE, 2);
        Vec2::new(along(self.corner.x, east), along(self.corner.y, north))
    }

    /// The way the front faces.
    pub fn facing(&self) -> Vec2 {
        match self.turns % 4 {
            0 => Vec2::from_ints(0, -1),
            1 => Vec2::from_ints(1, 0),
            2 => Vec2::from_ints(0, 1),
            _ => Vec2::from_ints(-1, 0),
        }
    }

    /// Just outside the middle of the front.
    pub fn door(&self, size: (i32, i32)) -> Vec2 {
        let out = Fx::from_int(size.1 + 1) * Fx::ratio(CELL_SIZE, 2);
        self.middle(size) + self.facing() * out
    }

    /// Metres from a point to the nearest edge, or zero inside.
    pub(crate) fn distance(&self, size: (i32, i32), point: Vec2) -> Fx {
        let (east, north) = self.extent(size);
        let outside = |at: Fx, corner: i32, cells: i32| {
            let low = Fx::from_int(corner * CELL_SIZE);
            let high = Fx::from_int((corner + cells) * CELL_SIZE);
            (low - at).max(at - high).max(Fx::ZERO)
        };
        Vec2::new(
            outside(point.x, self.corner.x, east),
            outside(point.y, self.corner.y, north),
        )
        .length()
    }
}

fn turned((across, deep): (i32, i32), turns: u8) -> (i32, i32) {
    if turns.is_multiple_of(2) {
        (across, deep)
    } else {
        (deep, across)
    }
}

impl Building {
    pub fn id(&self) -> BuildingId {
        self.id
    }

    pub fn owner(&self) -> PlayerId {
        self.owner
    }

    /// Its name in the data.
    pub fn kind(&self) -> &str {
        &self.kind
    }

    pub fn stats(&self) -> &BuildingStats {
        &self.stats
    }

    pub fn site(&self) -> Site {
        self.site
    }

    pub fn position(&self) -> Vec2 {
        self.site.middle(self.stats.size)
    }

    /// The point of its edge nearest to one outside.
    pub(crate) fn nearest_point(&self, point: Vec2) -> Vec2 {
        let (east, north) = self.site.extent(self.stats.size);
        let near = |at: Fx, corner: i32, cells: i32| {
            let side = |cell: i32| Fx::from_int(cell * CELL_SIZE);
            at.clamp(side(corner), side(corner + cells))
        };
        Vec2::new(
            near(point.x, self.site.corner.x, east),
            near(point.y, self.site.corner.y, north),
        )
    }

    /// The nearest point beside it to one inside, a metre from the edge.
    pub(crate) fn way_out(&self, point: Vec2) -> Vec2 {
        let (east, north) = self.site.extent(self.stats.size);
        let side = |cell: i32| Fx::from_int(cell * CELL_SIZE);
        let Cell { x, y } = self.site.corner;
        let ways = [
            Vec2::new(side(x) - Fx::ONE, point.y),
            Vec2::new(side(x + east) + Fx::ONE, point.y),
            Vec2::new(point.x, side(y) - Fx::ONE),
            Vec2::new(point.x, side(y + north) + Fx::ONE),
        ];
        let nearest = ways.into_iter().min_by_key(|way| (*way - point).length());
        nearest.unwrap_or(point)
    }

    /// Whether a point is inside it.
    pub fn covers(&self, point: Vec2) -> bool {
        self.site.distance(self.stats.size, point) == Fx::ZERO
    }

    /// From 0 when it is started to 1 when it is finished.
    pub fn progress(&self) -> Fx {
        let whole = self.stats.build_ticks().max(1);
        Fx::ratio(self.built.min(whole) as i32, whole as i32)
    }

    pub fn is_finished(&self) -> bool {
        self.built >= self.stats.build_ticks()
    }
}

/// Whether the ground itself can carry a building.
fn ground_allows(map: &Map, size: (i32, i32), site: Site) -> Result<(), Refusal> {
    if site.cells(size).any(|cell| !map.contains(cell)) {
        return Err(Refusal::OffMap);
    }
    if site
        .cells(size)
        .any(|cell| map.ground(cell) != Ground::Grass)
    {
        return Err(Refusal::BadGround);
    }
    let (east, north) = site.extent(size);
    let heights = (0..=north).flat_map(|y| {
        (0..=east).map(move |x| map.corner_height(site.corner.x + x, site.corner.y + y))
    });
    let first = map.corner_height(site.corner.x, site.corner.y);
    let (low, high) = heights.fold((first, first), |(low, high), height| {
        (low.min(height), high.max(height))
    });
    if high - low > SLOPE {
        return Err(Refusal::TooSteep);
    }
    Ok(())
}

fn is_near_edge(map: &Map, size: (i32, i32), site: Site) -> bool {
    let (width, height) = (map.width() * CELL_SIZE, map.height() * CELL_SIZE);
    site.cells(size).any(|cell| {
        let (west, south) = (cell.x * CELL_SIZE, cell.y * CELL_SIZE);
        let (east, north) = (width - west - CELL_SIZE, height - south - CELL_SIZE);
        west.min(south).min(east).min(north) < EDGE
    })
}

impl Sim {
    /// Whether a player may put a building there now, and if not, why.
    pub fn can_build(&self, player: PlayerId, kind: &str, site: Site) -> Result<(), Refusal> {
        self.may_stand(player, kind, site)?;
        let cost = self.data.buildings.get(kind).map_or(0, |stats| stats.cost);
        if cost > self.money(player) {
            return Err(Refusal::TooExpensive);
        }
        Ok(())
    }

    /// The same, whatever it costs.
    pub(crate) fn may_stand(
        &self,
        player: PlayerId,
        kind: &str,
        site: Site,
    ) -> Result<(), Refusal> {
        if self.data.buildings.get(kind).is_some_and(|b| b.raised) {
            return Err(Refusal::NotYours);
        }
        let stands = self.can_stand(player, kind, site);
        if stands == Err(Refusal::NotYours) {
            return stands;
        }
        // Before the other reasons, as they could tell what is hidden there.
        let size = self
            .data
            .buildings
            .get(kind)
            .map_or((1, 1), |stats| stats.size);
        let view = self.view(player);
        let mut cells = site.cells(size).filter(|&cell| self.map.contains(cell));
        if cells.any(|cell| view.visibility(cell) != Visibility::Visible) {
            return Err(Refusal::OutOfSight);
        }
        stands
    }

    /// The same, whether the player sees the place or not.
    pub(crate) fn can_stand(
        &self,
        player: PlayerId,
        kind: &str,
        site: Site,
    ) -> Result<(), Refusal> {
        let own = match self.players.get(&player) {
            Some(own) => Some(own.faction),
            None => (player == PlayerId::NOBODY).then_some(Faction::Neutral),
        };
        let stats = self.data.buildings.get(kind);
        let (Some(own), Some(stats)) = (own, stats) else {
            return Err(Refusal::NotYours);
        };
        if own != stats.faction {
            return Err(Refusal::NotYours);
        }
        let size = stats.size;
        ground_allows(&self.map, size, site)?;
        // Walls may reach the edge, or they could never close anything off.
        if !stats.is_barrier() && is_near_edge(&self.map, size, site) {
            return Err(Refusal::OffMap);
        }
        let replaced = self.replaced(player, stats, site);
        let is_free = |cell| !self.map.is_built_on(cell) || replaced.contains(&cell);
        if !site.cells(size).all(is_free) {
            return Err(Refusal::Occupied);
        }
        if stats.gate && !self.has_room(size, site) {
            return Err(Refusal::NoWayThrough);
        }
        if stats.stairs && !self.leads_up(player, size, site) {
            return Err(Refusal::NoWall);
        }
        let inside = |point: Vec2| site.distance(size, point) == Fx::ZERO;
        let stands_there = |b: &Battalion| {
            // The player's builders get out of the way.
            let leaves = b.stats.builds && b.owner == player && !stats.is_barrier();
            !leaves && (inside(b.position) || b.soldiers.iter().any(|s| inside(s.position)))
        };
        if self.battalions.iter().any(stands_there) {
            return Err(Refusal::SoldiersInTheWay);
        }
        let cells: Vec<Cell> = site.cells(size).collect();
        if !stats.is_barrier() && self.map.would_split(&cells) {
            return Err(Refusal::BlocksTheWay);
        }
        Ok(())
    }

    /// The nearest place to a point where a player may put a building now, if they
    /// have the money.
    pub fn nearest_site(
        &self,
        player: PlayerId,
        kind: &str,
        point: Vec2,
        turns: u8,
    ) -> Option<Site> {
        let size = self.data.buildings.get(kind)?.size;
        let wanted = Site::around(point, size, turns).corner;
        let far = |cell: &Cell| {
            let (x, y) = (cell.x - wanted.x, cell.y - wanted.y);
            x * x + y * y
        };
        let (width, height) = (self.map.width(), self.map.height());
        let mut corners: Vec<Cell> = (0..height)
            .flat_map(|y| (0..width).map(move |x| Cell::new(x, y)))
            .collect();
        corners.sort_by_key(far);
        corners
            .into_iter()
            .map(|corner| Site { corner, turns })
            .find(|&site| self.can_stand(player, kind, site).is_ok())
    }

    /// Starts a building that a player pays for, if it may stand there.
    pub(crate) fn buy_building(
        &mut self,
        player: PlayerId,
        kind: &str,
        site: Site,
    ) -> Option<BuildingId> {
        self.can_build(player, kind, site).ok()?;
        let id = self.build(player, kind, site)?;
        let cost = self.building(id)?.stats.cost;
        self.pay(player, cost);
        Some(id)
    }

    fn build(&mut self, player: PlayerId, kind: &str, site: Site) -> Option<BuildingId> {
        let id = self.add_building(player, kind, site)?;
        self.ground_changed();
        Some(id)
    }

    /// Call this once after adding buildings.
    pub(crate) fn ground_changed(&mut self) {
        self.map.find_regions();
        self.share_land();
        self.find_new_routes();
    }

    /// Call `ground_changed` afterwards.
    pub(crate) fn add_building(
        &mut self,
        player: PlayerId,
        kind: &str,
        site: Site,
    ) -> Option<BuildingId> {
        let stats = self.data.buildings.get(kind)?.clone();
        let id = BuildingId(self.next_building);
        self.next_building += 1;
        self.replace_walls(player, &stats, site);
        let cells: Vec<Cell> = site.cells(stats.size).collect();
        self.map.build_on(&cells);
        self.buildings.push(Building {
            id,
            owner: player,
            kind: kind.into(),
            stats,
            site,
            built: 0,
            claim: Claim::default(),
            share: 100,
            earned_for: 0,
            queue: Vec::new(),
            rally: None,
            study: None,
            health: Building::STARTING_HEALTH,
            unhurt: true,
            experience: 0,
            rank: 0,
            struck_by: None,
            repairing: false,
            calm: 0,
            sold: false,
            locked: false,
            open: false,
            hold: None,
            guards: None,
            guard_in: 0,
        });
        Some(id)
    }

    /// Adds a finished building for free. For setting up a match, not for use during one.
    pub fn found(
        &mut self,
        player: PlayerId,
        kind: &str,
        site: Site,
    ) -> Result<BuildingId, Refusal> {
        self.can_stand(player, kind, site)?;
        let id = self.build(player, kind, site).ok_or(Refusal::NotYours)?;
        self.complete(id);
        self.mind_gates();
        self.open_tops();
        self.look();
        Ok(id)
    }

    pub(crate) fn complete(&mut self, id: BuildingId) {
        if let Ok(index) = self.buildings.binary_search_by_key(&id, |b| b.id) {
            let building = &mut self.buildings[index];
            building.built = building.stats.build_ticks();
            building.health = building.stats.health;
            self.finish(index);
        }
    }

    /// Continues the buildings that go up without a builder.
    pub(crate) fn raise(&mut self) {
        for index in 0..self.buildings.len() {
            let building = &self.buildings[index];
            if !building.is_finished() && !building.needs_builder() {
                self.raise_one(index);
            }
        }
    }

    /// Continues a building by one tick.
    pub(crate) fn raise_one(&mut self, index: usize) {
        self.buildings[index].grow();
        if self.buildings[index].is_finished() {
            self.finish(index);
            let owner = self.buildings[index].owner;
            self.count(owner, |tally| tally.built += 1);
        }
    }

    fn finish(&mut self, index: usize) {
        let building = &self.buildings[index];
        if building.stats.haven {
            let door = building.site.door(building.stats.size);
            let (id, owner) = (building.id, building.owner);
            self.add_haven(owner, door);
            if let Some(haven) = self.havens.last_mut() {
                haven.building = Some(id);
            }
        }
    }

    /// Sends battalions the best way over the ground as it is now.
    pub(crate) fn find_new_routes(&mut self) {
        let changed = self.map.take_changed();
        let map = &self.map;
        let mut fields: BTreeMap<_, Arc<FlowField>> = BTreeMap::new();
        for battalion in &mut self.battalions {
            let from = battalion.position;
            let who = (battalion.owner, battalion.stats.grounded);
            let map = map.for_battalion(battalion);
            let mut renew = |route: &mut Option<Arc<FlowField>>, at: Vec2| {
                let goal = Cell::containing(at);
                let field = fields.entry((who, goal)).or_insert_with(|| {
                    let old = route.as_ref().filter(|old| old.goal() == goal);
                    Arc::new(match old {
                        Some(old) => old.updated(map, &changed),
                        None => FlowField::new(map, goal),
                    })
                });
                *route = Some(field.clone());
            };
            battalion.post = map.nearest_open_point(battalion.post, from);
            if let Some(to) = &mut battalion.destination {
                to.at = map.nearest_open_point(to.at, from);
                renew(&mut battalion.route, to.at);
            } else {
                battalion.route = None;
            }
            if let Some(march) = &mut battalion.march {
                march.to.at = map.nearest_open_point(march.to.at, from);
                renew(&mut march.route, march.to.at);
            }
        }
    }

    pub fn buildings(&self) -> &[Building] {
        &self.buildings
    }

    pub fn building(&self, id: BuildingId) -> Option<&Building> {
        let index = self.buildings.binary_search_by_key(&id, |b| b.id).ok()?;
        self.buildings.get(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (i32, i32) = (5, 3);

    #[test]
    fn a_site_turns_around_its_middle() {
        let point = Vec2::from_ints(41, 41);
        for turns in 0..4 {
            let site = Site::around(point, SIZE, turns);
            assert_eq!(site.cells(SIZE).count(), 15);
            let off = site.middle(SIZE) - point;
            assert!(off.length() <= Fx::ratio(3, 2), "{off:?} off");
            // The door is outside, on the side that the front faces.
            let door = site.door(SIZE);
            assert!(site.cells(SIZE).all(|cell| cell != Cell::containing(door)));
            assert_eq!(site.distance(SIZE, door), Fx::ONE);
        }
        assert_eq!(Site::around(point, SIZE, 1).extent(SIZE), (3, 5));
    }

    #[test]
    fn distance_is_zero_inside_and_grows_outside() {
        let site = Site {
            corner: Cell::new(5, 5),
            turns: 0,
        };
        assert_eq!(site.distance(SIZE, Vec2::from_ints(12, 12)), Fx::ZERO);
        assert_eq!(
            site.distance(SIZE, Vec2::from_ints(24, 12)),
            Fx::from_int(4)
        );
        assert_eq!(site.distance(SIZE, Vec2::from_ints(7, 20)).floor(), 5);
    }
}
