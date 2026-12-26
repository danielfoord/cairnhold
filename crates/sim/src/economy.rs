//! Money: what players have, and what their buildings earn from the land.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::{
    Building, BuildingStats, Cell, Fx, Ground, Map, PlayerId, Sim, Site, TICKS_PER_SECOND,
};

/// What a building earns if all the land it wants is free.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Income {
    pub amount: u32,
    /// Seconds between payments.
    pub every: Fx,
}

impl Income {
    pub(crate) fn ticks(&self) -> u32 {
        (self.every * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32
    }
}

/// How much of the land that a building wants it gets, in cells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Claim {
    pub got: u32,
    pub wanted: u32,
}

impl Claim {
    pub fn percent(&self) -> u32 {
        self.got * 100 / self.wanted.max(1)
    }

    /// This share of an amount.
    pub fn of(&self, amount: u32) -> u32 {
        amount * self.got / self.wanted.max(1)
    }
}

/// The cells whose middles are within a building's reach, on the map or not.
fn wanted(stats: &BuildingStats, site: Site) -> impl Iterator<Item = Cell> + use<> {
    let (middle, reach) = (site.middle(stats.size), stats.claims);
    let (low, high) = (
        Cell::containing(middle - crate::Vec2::new(reach, reach)),
        Cell::containing(middle + crate::Vec2::new(reach, reach)),
    );
    (low.y..=high.y)
        .flat_map(move |y| (low.x..=high.x).map(move |x| Cell::new(x, y)))
        .filter(move |cell| (cell.center() - middle).length() <= reach)
}

/// Land already claimed, one for each cell of the map.
struct Claimed(Vec<bool>);

impl Claimed {
    fn by<'a>(map: &Map, buildings: impl Iterator<Item = &'a Building>) -> Self {
        let mut claimed = Self(vec![false; (map.width() * map.height()) as usize]);
        for building in buildings {
            claimed.claim(map, &building.stats, building.site);
        }
        claimed
    }

    /// Takes what is still free for a building. The river and rocks give nothing.
    fn claim(&mut self, map: &Map, stats: &BuildingStats, site: Site) -> Claim {
        let mut claim = Claim::default();
        for cell in wanted(stats, site).filter(|_| !stats.is_barrier()) {
            claim.wanted += 1;
            let barren = matches!(map.ground(cell), Ground::Rock | Ground::Water);
            if barren || !map.contains(cell) {
                continue;
            }
            let taken = &mut self.0[(cell.y * map.width() + cell.x) as usize];
            if !*taken {
                *taken = true;
                claim.got += 1;
            }
        }
        claim
    }
}

impl Building {
    /// The land it has. Older buildings choose first.
    pub fn claim(&self) -> Claim {
        self.claim
    }

    /// Whether it lives off the land.
    fn is_farm(&self) -> bool {
        self.stats.income.is_some() && !self.stats.haven && self.stats.outpost.is_none()
    }

    /// What it earns each time, once it is finished.
    pub fn earns(&self) -> u32 {
        let income = self.stats.income.map_or(0, |income| income.amount);
        if !self.is_farm() {
            // Whatever the land is like.
            return income;
        }
        self.claim.of(income * self.yields() * self.share) / 10_000
    }
}

impl Sim {
    /// The land that a new building would get at a site.
    pub fn would_claim(&self, kind: &str, site: Site) -> Option<Claim> {
        self.claim_among(self.buildings.iter(), kind, site)
    }

    /// The same, if these were all the buildings there are.
    pub(crate) fn claim_among<'a>(
        &self,
        buildings: impl Iterator<Item = &'a Building>,
        kind: &str,
        site: Site,
    ) -> Option<Claim> {
        let stats = self.data.buildings.get(kind)?;
        let mut claimed = Claimed::by(&self.map, buildings);
        Some(claimed.claim(&self.map, stats, site))
    }

    /// Shares the land out again, after buildings have come or gone.
    pub(crate) fn share_land(&mut self) {
        let mut claimed = Claimed::by(&self.map, std::iter::empty());
        for building in &mut self.buildings {
            building.claim = claimed.claim(&self.map, &building.stats, building.site);
        }
    }

    /// What each farm of a player would earn with one more, in percent.
    pub fn share_with_another(&self, player: PlayerId) -> u32 {
        let own = |b: &&Building| b.owner == player && b.is_farm() && b.is_finished();
        self.share_of(self.buildings.iter().filter(own).count() + 1)
    }

    fn share_of(&self, farms: usize) -> u32 {
        let shares = &self.data.rules.farms;
        shares[farms.clamp(1, shares.len()) - 1]
    }

    /// Lowers what farms earn for players who have many.
    fn share_trade(&mut self) {
        let mut farms: BTreeMap<PlayerId, usize> = BTreeMap::new();
        for farm in self.buildings.iter().filter(|b| b.is_farm()) {
            if farm.is_finished() {
                *farms.entry(farm.owner).or_default() += 1;
            }
        }
        let shares: BTreeMap<PlayerId, u32> = farms
            .into_iter()
            .map(|(owner, count)| (owner, self.share_of(count)))
            .collect();
        for building in &mut self.buildings {
            building.share = shares.get(&building.owner).copied().unwrap_or(100);
        }
    }

    pub(crate) fn earn(&mut self) {
        self.share_trade();
        for building in &mut self.buildings {
            let Some(income) = building.stats.income else {
                continue;
            };
            if !building.is_finished() {
                continue;
            }
            building.earned_for += 1;
            if building.earned_for >= income.ticks() {
                building.earned_for = 0;
                let earned = building.earns();
                building.learn(earned);
                if let Some(player) = self.players.get_mut(&building.owner) {
                    player.money += earned;
                    player.tally.earned += earned;
                }
            }
        }
    }

    /// Gives a player money. For setting up a match, not for use during one.
    pub fn grant(&mut self, player: PlayerId, amount: u32) {
        if let Some(player) = self.players.get_mut(&player) {
            player.money += amount;
        }
    }

    /// What a player has, or nothing if they aren't in the match.
    pub fn money(&self, player: PlayerId) -> u32 {
        self.player(player).map_or(0, |player| player.money)
    }
}
