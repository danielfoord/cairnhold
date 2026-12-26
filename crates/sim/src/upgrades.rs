//! Upgrades: researched once in a workshop, then bought for each battalion.

use serde::Deserialize;

use crate::{
    Against, Armour, Attack, Battalion, BattalionId, Building, BuildingId, DamageType, Faction, Fx,
    PlayerId, Poison, Sim, TICKS_PER_SECOND,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Upgrade {
    pub name: String,
    pub faction: Faction,
    pub research_cost: u32,
    /// Seconds.
    pub research_time: Fx,
    /// For each battalion.
    pub cost: u32,
    /// Seconds until a battalion has it.
    pub time: Fx,
}

/// What an upgrade does for a kind of battalion.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gain {
    /// The new damage of their blows.
    #[serde(default)]
    pub attack: Option<Fx>,
    /// Who takes more or less of those.
    #[serde(default)]
    pub against: Against,
    /// Damage by fire, on top of what their shots do.
    #[serde(default)]
    pub fire: Option<Fx>,
    #[serde(default)]
    pub armour: Option<Armour>,
    /// What their blows leave in those they hit.
    #[serde(default)]
    pub poison: Option<Poison>,
}

/// Research that is going on in a building.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Study {
    /// The upgrade's name in the data. None if the building itself is getting better.
    pub upgrade: Option<String>,
    /// So far, in hundredths of a tick.
    done: u32,
    /// How much it takes, in the same.
    ticks: u32,
}

/// An upgrade that a battalion has paid for and doesn't have yet.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Fitting {
    upgrade: String,
    ticks_left: u32,
}

/// Why something can't be researched, or bought for a battalion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CannotUpgrade {
    /// Not by this player, in this building, or for this kind of battalion.
    NotHere,
    /// It is known, bought or on its way.
    Already,
    Busy,
    /// The building must have this level first.
    NeedsLevel(usize),
    NotResearched,
    TooExpensive,
}

impl std::fmt::Display for CannotUpgrade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NeedsLevel(level) => return write!(f, "Needs level {level}"),
            Self::NotHere => "Not possible here",
            Self::Already => "Already done",
            Self::Busy => "Busy with other work",
            Self::NotResearched => "Not researched yet",
            Self::TooExpensive => "Not enough money",
        })
    }
}

fn ticks(seconds: Fx) -> u32 {
    (seconds * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32
}

impl Upgrade {
    pub(crate) fn check(&self) -> Result<(), (&'static str, &'static str)> {
        if self.name.is_empty() {
            Err(("name", "must not be empty"))
        } else if self.research_time <= Fx::ZERO || self.time <= Fx::ZERO {
            Err(("time", "must be above 0"))
        } else {
            Ok(())
        }
    }
}

impl Study {
    /// From 0 to 1.
    pub fn progress(&self) -> Fx {
        Fx::ratio(self.done as i32, self.ticks.max(1) as i32)
    }
}

impl Building {
    pub fn study(&self) -> Option<&Study> {
        self.study.as_ref()
    }
}

impl Battalion {
    /// The upgrades it has, by their names in the data.
    pub fn upgrades(&self) -> impl Iterator<Item = &str> {
        self.upgrades.iter().map(String::as_str)
    }

    /// The upgrades that are paid for and on their way.
    pub fn awaited(&self) -> impl Iterator<Item = &str> {
        self.fittings.iter().map(|fitting| fitting.upgrade.as_str())
    }

    fn gains(&self) -> impl Iterator<Item = &Gain> {
        let upgrades = self.upgrades.iter();
        upgrades.filter_map(|upgrade| self.stats.upgrades.get(upgrade))
    }

    pub fn has_better_weapons(&self) -> bool {
        self.gains()
            .any(|gain| gain.attack.is_some() || gain.fire.is_some())
    }

    pub fn has_better_armour(&self) -> bool {
        self.gains().any(|gain| gain.armour.is_some())
    }

    fn receive(&mut self, upgrade: &str) {
        let Some(gain) = self.stats.upgrades.get(upgrade).cloned() else {
            return;
        };
        if let Some(damage) = gain.attack {
            self.stats.attack.damage = damage + self.ranks_damage();
            // Poisoned blades are different ones, which do the same to everybody.
            if self.stats.poison.is_none() || self.venomous.is_some() {
                self.stats.against = gain.against;
            }
        }
        if let Some(poison) = gain.poison {
            self.stats.poison = Some(poison);
            self.stats.against = gain.against;
        }
        if let Some(armour) = gain.armour {
            self.stats.armour = armour;
        }
        if let Some(damage) = gain.fire {
            let kind = DamageType::Flame;
            let bows = [&mut self.stats.ranged, &mut self.stats.stowed];
            for bow in bows.into_iter().flatten() {
                bow.fire = Some(Attack { damage, kind });
            }
        }
        self.upgrades.insert(upgrade.into());
    }
}

impl Sim {
    /// Whether a player can research something in a building, and if not, why.
    pub fn can_research(
        &self,
        player: PlayerId,
        building: BuildingId,
        upgrade: &str,
    ) -> Result<(), CannotUpgrade> {
        let building = self
            .building(building)
            .filter(|b| b.owner == player && b.is_finished())
            .filter(|b| b.stats.researches.iter().any(|known| known == upgrade));
        let (Some(building), Some(stats)) = (building, self.data.upgrades.get(upgrade)) else {
            return Err(CannotUpgrade::NotHere);
        };
        let mut studies = self
            .buildings
            .iter()
            .filter(|b| b.owner == player)
            .filter_map(|b| b.study.as_ref());
        if self.knows(player, upgrade)
            || studies.any(|study| study.upgrade.as_deref() == Some(upgrade))
        {
            return Err(CannotUpgrade::Already);
        }
        if let Some(level) = building.lacks_level(upgrade) {
            return Err(CannotUpgrade::NeedsLevel(level));
        }
        if building.study.is_some() {
            return Err(CannotUpgrade::Busy);
        }
        if stats.research_cost > self.money(player) {
            return Err(CannotUpgrade::TooExpensive);
        }
        Ok(())
    }

    /// Whether a player can buy a building's next level, and if not, why.
    pub fn can_improve(&self, player: PlayerId, building: BuildingId) -> Result<(), CannotUpgrade> {
        let building = self
            .building(building)
            .filter(|b| b.owner == player && b.is_finished());
        let Some(building) = building else {
            return Err(CannotUpgrade::NotHere);
        };
        let Some(next) = building.next_rank().filter(|next| next.cost > 0) else {
            return Err(CannotUpgrade::NotHere);
        };
        if building.study.is_some() {
            return Err(CannotUpgrade::Busy);
        }
        if next.cost > self.money(player) {
            return Err(CannotUpgrade::TooExpensive);
        }
        Ok(())
    }

    /// Pays for a building's next level and starts on it.
    pub(crate) fn improve_building(&mut self, player: PlayerId, building: BuildingId) {
        if self.can_improve(player, building).is_err() {
            return;
        }
        let next = self.building(building).and_then(|b| b.next_rank().copied());
        let Some(next) = next else { return };
        self.pay(player, next.cost);
        if let Some(building) = self.own_building(player, building) {
            building.study = Some(Study {
                upgrade: None,
                done: 0,
                ticks: 100 * ticks(next.time),
            });
        }
    }

    /// Whether a player has researched an upgrade.
    pub fn knows(&self, player: PlayerId, upgrade: &str) -> bool {
        self.players
            .get(&player)
            .is_some_and(|player| player.researched.contains(upgrade))
    }

    pub(crate) fn research(&mut self, player: PlayerId, building: BuildingId, upgrade: &str) {
        if self.can_research(player, building, upgrade).is_err() {
            return;
        }
        let Some(stats) = self.data.upgrades.get(upgrade) else {
            return;
        };
        let (cost, time) = (stats.research_cost, stats.research_time);
        self.pay(player, cost);
        if let Some(building) = self.own_building(player, building) {
            building.study = Some(Study {
                upgrade: Some(upgrade.into()),
                done: 0,
                ticks: 100 * ticks(time),
            });
        }
    }

    /// Stops research, or work on a level, and gives all its money back.
    pub(crate) fn cancel_research(&mut self, player: PlayerId, building: BuildingId) {
        let Some(building) = self.own_building(player, building) else {
            return;
        };
        let level = building.next_rank().map(|next| next.cost);
        let cost = match building.study.take().map(|study| study.upgrade) {
            Some(Some(upgrade)) => self.data.upgrades.get(&upgrade).map(|u| u.research_cost),
            Some(None) => level,
            None => None,
        };
        if let Some(cost) = cost {
            self.refund(player, cost);
        }
    }

    pub(crate) fn pay(&mut self, player: PlayerId, cost: u32) {
        if let Some(player) = self.players.get_mut(&player) {
            player.money -= cost;
            player.tally.spent += cost;
        }
    }

    /// Continues research, and the work on battalions' new gear.
    pub(crate) fn improve(&mut self) {
        for building in &mut self.buildings {
            let speed = building.speed();
            let Some(study) = &mut building.study else {
                continue;
            };
            study.done = (study.done + speed).min(study.ticks);
            if study.done < study.ticks {
                continue;
            }
            let upgrade = study.upgrade.clone();
            building.study = None;
            let Some(upgrade) = upgrade else {
                building.rise();
                continue;
            };
            if let Some(player) = self.players.get_mut(&building.owner) {
                player.researched.insert(upgrade);
            }
        }
        for battalion in &mut self.battalions {
            let Some(first) = battalion.fittings.first_mut() else {
                continue;
            };
            first.ticks_left -= 1;
            if first.ticks_left == 0 {
                let upgrade = battalion.fittings.remove(0).upgrade;
                battalion.receive(&upgrade);
            }
        }
    }

    /// Whether a player can buy an upgrade for a battalion, and if not, why.
    pub fn can_upgrade(
        &self,
        player: PlayerId,
        battalion: BattalionId,
        upgrade: &str,
    ) -> Result<(), CannotUpgrade> {
        let battalion = self
            .battalion(battalion)
            .filter(|b| b.owner == player && b.stats.upgrades.contains_key(upgrade));
        let (Some(battalion), Some(stats)) = (battalion, self.data.upgrades.get(upgrade)) else {
            return Err(CannotUpgrade::NotHere);
        };
        let mut all = battalion.upgrades().chain(battalion.awaited());
        if all.any(|known| known == upgrade) {
            return Err(CannotUpgrade::Already);
        }
        if !self.knows(player, upgrade) {
            return Err(CannotUpgrade::NotResearched);
        }
        if stats.cost > self.money(player) {
            return Err(CannotUpgrade::TooExpensive);
        }
        Ok(())
    }

    /// Buys an upgrade for as many of the battalions as the player can pay for.
    pub(crate) fn upgrade(&mut self, player: PlayerId, ids: &[BattalionId], upgrade: &str) {
        let Some(stats) = self.data.upgrades.get(upgrade) else {
            return;
        };
        let (cost, ticks_left) = (stats.cost, ticks(stats.time));
        for &id in ids {
            if self.can_upgrade(player, id, upgrade).is_err() {
                continue;
            }
            self.pay(player, cost);
            if let Ok(index) = self.battalions.binary_search_by_key(&id, |b| b.id) {
                self.battalions[index].fittings.push(Fitting {
                    upgrade: upgrade.into(),
                    ticks_left,
                });
            }
        }
    }

    /// Gives a battalion every upgrade there is for it. For setting up a match, not
    /// for use during one.
    pub fn fit_out(&mut self, id: BattalionId) {
        if let Ok(index) = self.battalions.binary_search_by_key(&id, |b| b.id) {
            let battalion = &mut self.battalions[index];
            let all: Vec<String> = battalion.stats.upgrades.keys().cloned().collect();
            for upgrade in all {
                battalion.receive(&upgrade);
            }
        }
    }
}
