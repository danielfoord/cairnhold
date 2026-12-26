//! What each player sees, and the view of the match that goes no further.

use std::collections::BTreeMap;

use crate::{
    Armour, Battalion, BattalionId, Building, BuildingId, CELL_SIZE, CannotTrain, CannotUpgrade,
    CannotUse, Cell, Chest, Claim, CommandPoints, DamageType, Faction, Forecast, Fx, GameData, Map,
    Player, PlayerId, PowerEffect, Projectile, Refusal, Sim, Site, Vec2,
};

/// Ticks between looks around.
const LOOK_EVERY: u64 = 5;

/// How much a player knows of a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Visibility {
    /// Never seen.
    Hidden,
    /// Seen before, but not now.
    Explored,
    Visible,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Sight {
    cells: Vec<Visibility>,
    /// Whether they see everything, always.
    all: bool,
    /// Others' buildings, as they were when last seen.
    remembered: BTreeMap<BuildingId, Building>,
}

impl Sight {
    pub(crate) fn nothing(map: &Map) -> Self {
        Self {
            cells: vec![Visibility::Hidden; (map.width() * map.height()) as usize],
            all: false,
            remembered: BTreeMap::new(),
        }
    }

    fn of(&self, map: &Map, cell: Cell) -> Visibility {
        if self.all {
            Visibility::Visible
        } else if map.contains(cell) {
            self.cells[(cell.y * map.width() + cell.x) as usize]
        } else {
            Visibility::Hidden
        }
    }

    fn covers(&self, map: &Map, building: &Building) -> bool {
        let mut cells = building.site.cells(building.stats.size);
        cells.any(|cell| self.of(map, cell) == Visibility::Visible)
    }

    /// Hills and trees don't block it.
    fn see_around(&mut self, map: &Map, from: Vec2, range: Fx) {
        let (middle, range) = (Cell::containing(from), range.floor());
        let cells = range / CELL_SIZE;
        for y in -cells..=cells {
            for x in -cells..=cells {
                let cell = Cell::new(middle.x + x, middle.y + y);
                let near = (x * x + y * y) * CELL_SIZE * CELL_SIZE <= range * range;
                if near && map.contains(cell) {
                    self.cells[(cell.y * map.width() + cell.x) as usize] = Visibility::Visible;
                }
            }
        }
    }
}

/// Whether a player sees a place now. Those who didn't join, as in tests, see
/// everything.
pub(crate) fn sees(
    players: &BTreeMap<PlayerId, Player>,
    map: &Map,
    player: PlayerId,
    at: Vec2,
) -> bool {
    players
        .get(&player)
        .is_none_or(|player| player.sight.of(map, Cell::containing(at)) == Visibility::Visible)
}

/// The match as one player may see it: their own side, whatever is in sight, and
/// buildings that they remember.
#[derive(Clone, Copy)]
pub struct View<'a> {
    sim: &'a Sim,
    player: PlayerId,
}

impl<'a> View<'a> {
    /// Whose view it is.
    pub fn player(&self) -> PlayerId {
        self.player
    }

    pub fn faction(&self) -> Option<Faction> {
        Some(self.sim.player(self.player)?.faction)
    }

    pub fn tick(&self) -> u64 {
        self.sim.tick
    }

    /// The ground. Players know it from the start, but not what was built on it.
    pub fn map(&self) -> &'a Map {
        &self.sim.map
    }

    pub fn data(&self) -> &'a GameData {
        &self.sim.data
    }

    pub fn river(&self) -> Forecast {
        self.sim.river()
    }

    pub fn money(&self) -> u32 {
        self.sim.money(self.player)
    }

    pub fn command_points(&self) -> CommandPoints {
        self.sim.command_points(self.player)
    }

    pub fn can_build(&self, kind: &str, site: Site) -> Result<(), Refusal> {
        self.sim.can_build(self.player, kind, site)
    }

    /// The land that a new building would get, as far as the player knows.
    pub fn would_claim(&self, kind: &str, site: Site) -> Option<Claim> {
        self.sim.claim_among(self.buildings(), kind, site)
    }

    pub fn can_train(&self, building: BuildingId, kind: &str) -> Result<(), CannotTrain> {
        self.sim.can_train(self.player, building, kind)
    }

    /// What the player would pay for a battalion now.
    pub fn price(&self, kind: &str) -> Option<u32> {
        self.sim.price(self.player, kind)
    }

    pub fn can_choose(&self, power: &str) -> Result<(), CannotUse> {
        self.sim.can_choose(self.player, power)
    }

    pub fn can_use(&self, power: &str, at: Vec2) -> Result<(), CannotUse> {
        self.sim.can_use(self.player, power, at)
    }

    /// The percentage of a type of damage that gets through an armour.
    pub fn gets_through(&self, kind: DamageType, armour: Armour) -> u32 {
        self.sim.damage.percent(kind, armour).unwrap_or(100)
    }

    pub fn can_upgrade(&self, battalion: BattalionId, upgrade: &str) -> Result<(), CannotUpgrade> {
        self.sim.can_upgrade(self.player, battalion, upgrade)
    }

    /// Where fortresses can be at the start. Everyone knows the map.
    pub fn starts(&self) -> impl Iterator<Item = Vec2> + use<> {
        self.sim.map.place().starts()
    }

    /// Whether the player has researched an upgrade.
    pub fn knows(&self, upgrade: &str) -> bool {
        self.sim.knows(self.player, upgrade)
    }

    fn sight(&self) -> Option<&'a Sight> {
        Some(&self.sim.players.get(&self.player)?.sight)
    }

    fn sees(&self, at: Vec2) -> bool {
        sees(&self.sim.players, &self.sim.map, self.player, at)
    }

    pub fn visibility(&self, cell: Cell) -> Visibility {
        self.sight()
            .map_or(Visibility::Visible, |sight| sight.of(&self.sim.map, cell))
    }

    fn shows(&self, battalion: &Battalion) -> bool {
        battalion.owner == self.player || battalion.soldiers.iter().any(|s| self.sees(s.position))
    }

    pub fn battalions(&self) -> impl Iterator<Item = &'a Battalion> + use<'a> {
        let view = *self;
        let all = view.sim.battalions.iter();
        all.filter(move |battalion| view.shows(battalion))
    }

    pub fn battalion(&self, id: BattalionId) -> Option<&'a Battalion> {
        self.sim.battalion(id).filter(|b| self.shows(b))
    }

    fn shows_building(&self, building: &Building) -> bool {
        building.owner == self.player
            || self
                .sight()
                .is_none_or(|sight| sight.covers(&self.sim.map, building))
    }

    /// Those in sight as they are, and others as they were when last seen.
    pub fn buildings(&self) -> impl Iterator<Item = &'a Building> + use<'a> {
        let view = *self;
        let seen = view.sim.buildings.iter();
        let seen = seen.filter(move |building| view.shows_building(building));
        let remembered = view.sight().into_iter();
        let remembered = remembered.flat_map(|sight| sight.remembered.values());
        seen.chain(remembered.filter(move |building| {
            // Its place isn't in sight, or the building would be known to be gone.
            !view.shows_building(building)
        }))
    }

    pub fn building(&self, id: BuildingId) -> Option<&'a Building> {
        self.sim
            .building(id)
            .filter(|building| self.shows_building(building))
            .or_else(|| self.sight()?.remembered.get(&id))
    }

    /// Chests in sight.
    pub fn chests(&self) -> impl Iterator<Item = &'a Chest> + use<'a> {
        let view = *self;
        let all = view.sim.chests.iter();
        all.filter(move |chest| view.sees(chest.at))
    }

    /// Shots from or at places in sight.
    pub fn projectiles(&self) -> impl Iterator<Item = &'a Projectile> + use<'a> {
        let view = *self;
        let all = view.sim.projectiles.iter();
        all.filter(move |shot| {
            shot.owner == view.player || view.sees(shot.from) || view.sees(shot.to)
        })
    }
}

impl Sim {
    pub fn view(&self, player: PlayerId) -> View<'_> {
        View { sim: self, player }
    }

    /// Shows a player the whole map for the rest of the match. For setting up a
    /// match, not for use during one.
    pub fn reveal_map(&mut self, player: PlayerId) {
        if let Some(player) = self.players.get_mut(&player) {
            player.sight.all = true;
        }
    }

    pub(crate) fn keep_looking(&mut self) {
        if self.tick % LOOK_EVERY == 1 {
            self.look();
        }
    }

    /// Lets all players know what belongs to nobody, as they know the map.
    pub(crate) fn show_neutrals(&mut self) {
        for player in self.players.values_mut() {
            for building in &self.buildings {
                if building.owner == PlayerId::NOBODY {
                    let copy = building.clone();
                    player.sight.remembered.insert(building.id, copy);
                }
            }
        }
    }

    /// Updates what everyone sees and remembers.
    pub(crate) fn look(&mut self) {
        let map = &self.map;
        for (&id, player) in &mut self.players {
            let sight = &mut player.sight;
            for cell in &mut sight.cells {
                if *cell == Visibility::Visible {
                    *cell = Visibility::Explored;
                }
            }
            for battalion in self.battalions.iter().filter(|b| b.owner == id) {
                let range = battalion.stats.sight * map.sight_from(battalion.position);
                sight.see_around(map, battalion.position, range);
            }
            for building in self.buildings.iter().filter(|b| b.owner == id) {
                let middle = building.site.middle(building.stats.size);
                sight.see_around(map, middle, building.stats.sight);
            }
            for zone in self.zones.iter().filter(|zone| zone.owner == id) {
                let power = self.data.powers.get(&zone.power);
                if power.is_some_and(|p| matches!(p.does, PowerEffect::Reveal { .. })) {
                    sight.see_around(map, zone.at, zone.range);
                }
            }
            let mut remembered = std::mem::take(&mut sight.remembered);
            // Those that are gone from a place in sight.
            remembered.retain(|_, building| !sight.covers(map, building));
            for building in self.buildings.iter().filter(|b| b.owner != id) {
                if sight.covers(map, building) {
                    remembered.insert(building.id, building.clone());
                }
            }
            sight.remembered = remembered;
        }
    }
}
