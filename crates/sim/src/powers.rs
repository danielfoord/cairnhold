//! Powers of a whole side, chosen for the points that fighting earns.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::hero::{Led, ticks};
use crate::{
    Attack, BattalionId, BuildingId, Cell, DamageType, DataError, Faction, Fx, PlayerId, Sim,
    TICKS_PER_SECOND, Vec2, Visibility,
};

/// Seconds of warning that every strike must give.
const LEAST_WARNING: Fx = Fx::from_int(3);

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Power {
    pub name: String,
    pub faction: Faction,
    /// In points.
    pub cost: u32,
    /// Powers of which the player must have one first. None if empty.
    #[serde(default)]
    pub needs: Vec<String>,
    /// Seconds between uses. 0 for one that always works.
    #[serde(default)]
    pub reload: Fx,
    /// Metres around the place where it is used.
    #[serde(default)]
    pub range: Fx,
    pub does: PowerEffect,
    /// What the other side can do about it. The game shows it.
    pub answer: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PowerEffect {
    /// Gives the player's soldiers this part of their full health back.
    Heal { percent: u32 },
    /// Gives the player's buildings so much health back.
    Mend { health: Fx },
    /// Helps the player's battalions while they are there, like a leader.
    Bless {
        damage: u32,
        taken: u32,
        learning: u32,
        seconds: Fx,
    },
    /// Shows the player a place.
    Reveal { seconds: Fx },
    /// Pays the player this part of the bounty on what falls to them.
    Tithe { percent: u32 },
    /// Harms whoever is there after a warning. Someone gets the damage of each ring that
    /// they are in.
    Strike {
        warning: Fx,
        rings: Vec<Ring>,
        kind: DamageType,
        /// The percentage that soldiers take of what buildings do.
        #[serde(default = "all")]
        on_soldiers: u32,
        /// The same for fortresses.
        #[serde(default = "all")]
        on_fortresses: u32,
        /// Whether it harms the player's own side too.
        friends: bool,
    },
    /// Brings battalions for some seconds.
    Summon {
        kind: String,
        count: u32,
        seconds: Fx,
    },
}

fn all() -> u32 {
    100
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ring {
    pub range: Fx,
    pub damage: Fx,
}

/// A power at work somewhere: a strike on its way, or something that lasts.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Zone {
    pub owner: PlayerId,
    /// By its name in the data.
    pub power: String,
    pub at: Vec2,
    pub range: Fx,
    /// The ticks on which it began and ends. A strike lands at the end.
    pub since: u64,
    pub until: u64,
    /// Whether it is a strike. Everyone sees its mark.
    pub strikes: bool,
}

/// Why a player can't choose or use a power now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CannotUse {
    NotYours,
    Already,
    NeedsAnother,
    TooFewPoints,
    /// It always works.
    AlwaysOn,
    NotReady,
    OutOfSight,
}

impl std::fmt::Display for CannotUse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotYours => "Not one of yours",
            Self::Already => "You have it",
            Self::NeedsAnother => "Needs one from the row above",
            Self::TooFewPoints => "Not enough points",
            Self::AlwaysOn => "Always works",
            Self::NotReady => "Not ready yet",
            Self::OutOfSight => "You can't see there",
        })
    }
}

impl std::error::Error for CannotUse {}

/// The powers of all factions, by name.
pub(crate) fn parse(file: &str, text: &str) -> Result<BTreeMap<String, Power>, DataError> {
    let error = |problem: String| DataError {
        file: file.into(),
        problem,
    };
    let powers: BTreeMap<String, Power> = ron::from_str(text).map_err(|e| error(e.to_string()))?;
    for (id, power) in &powers {
        let passive = matches!(power.does, PowerEffect::Tithe { .. });
        let strikes = match &power.does {
            PowerEffect::Strike { warning, rings, .. } => {
                *warning >= LEAST_WARNING
                    && !rings.is_empty()
                    && rings.iter().all(|ring| ring.range <= power.range)
            }
            _ => true,
        };
        let own = |need: &String| {
            // A cheaper one, so that none needs itself in the end.
            let need = powers.get(need);
            need.is_some_and(|need| need.faction == power.faction && need.cost <= power.cost)
        };
        let rules = [
            (!power.name.is_empty(), "name must not be empty"),
            (power.cost > 0, "cost must be above 0"),
            (!power.answer.is_empty(), "answer must not be empty"),
            (
                passive == (power.reload == Fx::ZERO) && passive == (power.range == Fx::ZERO),
                "must have a reload and a range if the player uses it, and only then",
            ),
            (
                strikes,
                "must warn for 3 seconds or more, and have rings within its range",
            ),
            (
                power.needs.iter().all(own),
                "needs must be powers of its faction that cost no more",
            ),
        ];
        if let Some((_, rule)) = rules.into_iter().find(|(is_right, _)| !is_right) {
            return Err(error(format!("{id}: {rule}")));
        }
    }
    // Whoever has points can get to each.
    let mut open: BTreeSet<&String> = BTreeSet::new();
    loop {
        let is_open = |power: &Power| {
            power.needs.is_empty() || power.needs.iter().any(|need| open.contains(need))
        };
        let now = powers.iter().filter(|(_, power)| is_open(power));
        let now: BTreeSet<&String> = now.map(|(id, _)| id).collect();
        if now.len() == open.len() {
            break;
        }
        open = now;
    }
    if let Some(id) = powers.keys().find(|id| !open.contains(id)) {
        return Err(error(format!("{id}: nobody can get to it")));
    }
    Ok(powers)
}

impl Sim {
    /// The points that a player can spend.
    pub fn points(&self, player: PlayerId) -> u32 {
        self.players.get(&player).map_or(0, |player| player.points)
    }

    /// Gives a player points. For setting up a match.
    pub fn grant_points(&mut self, player: PlayerId, points: u32) {
        if let Some(player) = self.players.get_mut(&player) {
            player.points += points;
        }
    }

    /// How far a player is on the way to the next point, from 0 to 1.
    pub fn next_point(&self, player: PlayerId) -> Fx {
        let each = Fx::from_int(self.data.rules.point_every as i32);
        self.players
            .get(&player)
            .map_or(Fx::ZERO, |player| player.battle / each)
    }

    pub fn has_power(&self, player: PlayerId, power: &str) -> bool {
        let player = self.players.get(&player);
        player.is_some_and(|player| player.powers.contains_key(power))
    }

    /// Seconds until a player can use a power again.
    pub fn power_ready_in(&self, player: PlayerId, power: &str) -> Fx {
        let player = self.players.get(&player);
        let left = player.and_then(|player| player.powers.get(power));
        Fx::ratio(
            left.copied().unwrap_or_default() as i32,
            TICKS_PER_SECOND as i32,
        )
    }

    /// What is at work now, in the order it began.
    pub fn zones(&self) -> &[Zone] {
        &self.zones
    }

    pub fn can_choose(&self, player: PlayerId, power: &str) -> Result<(), CannotUse> {
        let own = self.players.get(&player).ok_or(CannotUse::NotYours)?;
        let stats = self.data.powers.get(power);
        let stats = stats.filter(|stats| stats.faction == own.faction);
        let stats = stats.ok_or(CannotUse::NotYours)?;
        if own.powers.contains_key(power) {
            Err(CannotUse::Already)
        } else if !stats.needs.is_empty()
            && !stats.needs.iter().any(|need| own.powers.contains_key(need))
        {
            Err(CannotUse::NeedsAnother)
        } else if stats.cost > own.points {
            Err(CannotUse::TooFewPoints)
        } else {
            Ok(())
        }
    }

    pub(crate) fn choose_power(&mut self, player: PlayerId, power: &str) {
        if self.can_choose(player, power).is_err() {
            return;
        }
        let cost = self.data.powers.get(power).map_or(0, |stats| stats.cost);
        if let Some(player) = self.players.get_mut(&player) {
            player.points -= cost;
            player.powers.insert(power.into(), 0);
        }
    }

    pub fn can_use(&self, player: PlayerId, power: &str, at: Vec2) -> Result<(), CannotUse> {
        let own = self.players.get(&player).ok_or(CannotUse::NotYours)?;
        let left = own.powers.get(power).ok_or(CannotUse::NotYours)?;
        let stats = self.data.powers.get(power).ok_or(CannotUse::NotYours)?;
        let cell = Cell::containing(at);
        // Seeing is what this one is for.
        let blind = matches!(stats.does, PowerEffect::Reveal { .. });
        let seen = self.view(player).visibility(cell) == Visibility::Visible;
        if stats.reload == Fx::ZERO {
            Err(CannotUse::AlwaysOn)
        } else if *left > 0 {
            Err(CannotUse::NotReady)
        } else if !self.map.contains(cell) || !(seen || blind) {
            Err(CannotUse::OutOfSight)
        } else {
            Ok(())
        }
    }

    pub(crate) fn use_power(&mut self, player: PlayerId, name: &str, at: Vec2) {
        if self.can_use(player, name, at).is_err() {
            return;
        }
        let Some(power) = self.data.powers.get(name).cloned() else {
            return;
        };
        if let Some(own) = self.players.get_mut(&player) {
            own.powers.insert(name.into(), ticks(power.reload));
        }
        let near = |point: Vec2| (point - at).length() <= power.range;
        let part = |percent: u32| Fx::ratio(percent as i32, 100);
        let lasts = match &power.does {
            PowerEffect::Heal { percent } => {
                for battalion in self.battalions.iter_mut().filter(|b| b.owner == player) {
                    let full = battalion.stats.health;
                    for soldier in &mut battalion.soldiers {
                        if near(soldier.position) {
                            let healed = soldier.health + full * part(*percent);
                            soldier.health = healed.min(full);
                        }
                    }
                }
                None
            }
            PowerEffect::Mend { health } => {
                let own = self.buildings.iter_mut().filter(|b| b.owner == player);
                for building in own.filter(|b| b.is_finished()) {
                    if building.site.distance(building.stats.size, at) <= power.range {
                        let full = building.full_health();
                        building.health = (building.health + *health).min(full);
                    }
                }
                None
            }
            PowerEffect::Summon {
                kind,
                count,
                seconds,
            } => {
                self.call(player, kind, *count, at, *seconds);
                None
            }
            PowerEffect::Bless { seconds, .. } | PowerEffect::Reveal { seconds } => Some(*seconds),
            PowerEffect::Strike { warning, .. } => Some(*warning),
            PowerEffect::Tithe { .. } => None,
        };
        if let Some(seconds) = lasts {
            self.zones.push(Zone {
                owner: player,
                power: name.into(),
                at,
                range: power.range,
                since: self.tick,
                until: self.tick + u64::from(ticks(seconds)),
                strikes: matches!(power.does, PowerEffect::Strike { .. }),
            });
        }
    }

    /// Lets powers recharge, and strikes whose time has come land.
    pub(crate) fn run_powers(&mut self) {
        for player in self.players.values_mut() {
            for left in player.powers.values_mut() {
                *left = left.saturating_sub(1);
            }
        }
        let tick = self.tick;
        let (over, zones) = std::mem::take(&mut self.zones)
            .into_iter()
            .partition(|zone: &Zone| zone.until <= tick);
        self.zones = zones;
        let over: Vec<Zone> = over;
        for zone in over.iter().filter(|zone| zone.strikes) {
            self.strike_zone(zone);
        }
    }

    fn strike_zone(&mut self, zone: &Zone) {
        let does = self.data.powers.get(&zone.power).map(|p| p.does.clone());
        let Some(PowerEffect::Strike {
            rings,
            kind,
            friends,
            on_soldiers,
            on_fortresses,
            ..
        }) = does
        else {
            return;
        };
        let damage = |distance: Fx| {
            let within = rings.iter().filter(|ring| distance <= ring.range);
            within.fold(Fx::ZERO, |sum, ring| sum + ring.damage)
        };
        let hits = |owner: PlayerId| friends || owner != zone.owner;
        let mut soldiers: Vec<(BattalionId, usize, Fx)> = Vec::new();
        for battalion in self.battalions.iter().filter(|b| hits(b.owner)) {
            for (slot, soldier) in battalion.soldiers.iter().enumerate() {
                let damage = damage((soldier.position - zone.at).length());
                let damage = damage * Fx::ratio(on_soldiers as i32, 100);
                soldiers.push((battalion.id, slot, damage));
            }
        }
        let buildings = self.buildings.iter().filter(|b| hits(b.owner));
        let buildings: Vec<(BuildingId, Fx)> = buildings
            .map(|b| {
                let part = if b.stats.haven { on_fortresses } else { 100 };
                let damage = damage(b.site.distance(b.stats.size, zone.at));
                (b.id, damage * Fx::ratio(part as i32, 100))
            })
            .collect();
        for (id, slot, damage) in soldiers.into_iter().filter(|hit| hit.2 > Fx::ZERO) {
            self.hurt(id, slot, Attack { damage, kind });
        }
        for (id, damage) in buildings.into_iter().filter(|hit| hit.1 > Fx::ZERO) {
            self.hurt_building(id, Attack { damage, kind });
        }
    }

    /// Brings battalions that are gone after some seconds. They count for nothing in the
    /// player's army.
    pub(crate) fn call(&mut self, player: PlayerId, kind: &str, count: u32, at: Vec2, seconds: Fx) {
        let Some(mut stats) = self.data.battalions.get(kind).cloned() else {
            return;
        };
        stats.command_points = 0;
        for place in 0..count as i32 {
            let aside = Fx::ratio((2 * place - (count as i32 - 1)) * 9, 2);
            let beside = at + Vec2::new(aside, Fx::ZERO);
            self.spawn(player, &stats, beside, Vec2::from_ints(0, 1));
            if let Some(called) = self.battalions.last_mut() {
                called.fades = Some(ticks(seconds));
                // As theirs, they learn nothing and nobody learns from them.
                called.stats.levels.clear();
                called.stats.bounty = 0;
            }
        }
    }

    /// Counts experience towards a player's points.
    pub(crate) fn earn_points(&mut self, player: PlayerId, experience: Fx) {
        let each = Fx::from_int(self.data.rules.point_every as i32);
        if let Some(player) = self.players.get_mut(&player) {
            player.battle += experience;
            while player.battle >= each {
                player.battle -= each;
                player.points += 1;
            }
        }
    }

    /// Pays a player for what fell to them, if a power of theirs does so.
    pub(crate) fn pay_bounty(&mut self, player: PlayerId, bounty: u32) {
        let Some(player) = self.players.get_mut(&player) else {
            return;
        };
        let powers = player.powers.keys();
        let percent: u32 = powers
            .filter_map(|power| match self.data.powers.get(power)?.does {
                PowerEffect::Tithe { percent } => Some(percent),
                _ => None,
            })
            .sum();
        player.money += bounty * percent / 100;
        player.tally.earned += bounty * percent / 100;
    }

    /// The help that places give, with whose they are and how far it reaches.
    pub(crate) fn blessings(&self) -> impl Iterator<Item = (PlayerId, Vec2, Fx, Led)> {
        self.zones.iter().filter_map(|zone| {
            let PowerEffect::Bless {
                damage,
                taken,
                learning,
                ..
            } = self.data.powers.get(&zone.power)?.does
            else {
                return None;
            };
            let gives = Led {
                damage,
                taken,
                learning,
                steady: false,
            };
            Some((zone.owner, zone.at, zone.range, gives))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = include_str!("../../../data/powers.ron");

    #[test]
    fn mistakes_in_powers_are_named() {
        for (from, to, problem) in [
            ("warning: 4.0", "warning: 1.0", "arrow_rain: must warn"),
            ("cost: 25", "cost: 0", "broken_weir: cost"),
            (
                "needs: [\"arrow_rain\"]",
                "needs: [\"burr_storm\"]",
                "ford_riders: needs must be",
            ),
            (
                "needs: [\"rallying_bells\", \"masons_oath\"]",
                "needs: [\"arrow_rain\"]",
                "arrow_rain: nobody can get to it",
            ),
            (
                "answer: \"They are gone",
                "answer: \"\", // \"They are gone",
                "ford_riders: answer",
            ),
        ] {
            assert!(TEXT.contains(from), "{from}");
            let text = TEXT.replacen(from, to, 1);
            let error = parse("test.ron", &text).unwrap_err().to_string();
            assert!(error.contains(problem), "{error}");
        }
    }
}
