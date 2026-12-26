//! Heroes: levels, what they unlock, and coming back after a fall.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::veterans::Rank;
use crate::{
    Attack, Battalion, BattalionId, Cell, DamageType, Fx, Ground, PlayerId, Sim, TICKS_PER_SECOND,
    Vec2,
};

/// Ticks without harm after which a hero's wounds begin to heal.
const REST: u32 = 15 * TICKS_PER_SECOND;
/// Health that heals each second.
const HEALING: Fx = Fx::from_int(30);

/// What makes a battalion of one a hero. A player can have only one of each.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeroStats {
    /// What it takes to bring them back once they have fallen, by their level.
    pub returns: Vec<Return>,
    /// The first is where they start.
    pub levels: Vec<Level>,
    #[serde(default)]
    pub abilities: Vec<Ability>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Return {
    /// The first level that it is for.
    pub level: u32,
    /// In percent of the price.
    pub cost: u32,
    pub seconds: Fx,
}

/// Damage and health are in percent of the hero's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Level {
    pub experience: Fx,
    pub damage: u32,
    pub health: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ability {
    pub name: String,
    /// The first level that has it.
    pub level: u32,
    /// Seconds between uses, for one that the player uses.
    #[serde(default)]
    pub reload: Fx,
    /// The building or battalion that it brings, by its name in the data.
    #[serde(default)]
    pub raises: String,
    pub does: Effect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Effect {
    /// Helps other battalions on the hero's side for as long as they are near. In
    /// percent: the damage they do, the damage they take, and how fast they learn.
    /// Two leaders help no more than one.
    Lead {
        range: Fx,
        damage: u32,
        taken: u32,
        learning: u32,
        /// Whether those who were told to hold lose no morale.
        #[serde(default)]
        steady: bool,
    },
    /// Makes enemies nearby cower for some seconds, and for longer in the river.
    /// Heroes, engines and giants don't.
    Horn {
        range: Fx,
        seconds: Fx,
        in_river: Fx,
    },
    /// Gives experience to the player's battalions nearby.
    Drill { range: Fx, experience: Fx },
    /// Raises a building as near as it can stand, at most this far away.
    Raise { reach: Fx },
    /// Adds to the hero's damage for each soldier who has fallen nearby, on any side.
    /// In percent, and at most so much.
    Feed { range: Fx, each: u32, most: u32 },
    /// Hurts each soldier of the nearest enemy battalion, and holds them for some
    /// seconds. Heroes, engines and giants are hurt but not held.
    Grasp { range: Fx, damage: Fx, seconds: Fx },
    /// Calls battalions for some seconds: one for each so many soldiers who have
    /// fallen nearby. They can't be called again.
    Call {
        range: Fx,
        each: u32,
        most: u32,
        seconds: Fx,
    },
}

impl Effect {
    /// Whether the player uses it, or it always works.
    pub fn is_used(&self) -> bool {
        !matches!(self, Self::Lead { .. } | Self::Feed { .. })
    }
}

/// The help that a battalion gets from a leader, in percent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Led {
    pub damage: u32,
    pub taken: u32,
    pub learning: u32,
    pub steady: bool,
}

impl HeroStats {
    pub(crate) fn check(&self) -> Result<(), (&'static str, &'static str)> {
        let rising = self.levels.windows(2).all(|pair| {
            pair[0].experience < pair[1].experience
                && pair[0].damage <= pair[1].damage
                && pair[0].health <= pair[1].health
        });
        let last = self.levels.len() as u32;
        let first = self.levels.first();
        let rules = [
            (
                first.is_some_and(|l| l.experience == Fx::ZERO && l.health > 0),
                "hero.levels",
                "must start at no experience, with some health",
            ),
            (rising, "hero.levels", "must rise"),
            (
                self.returns.first().is_some_and(|r| r.level == 1)
                    && self.returns.iter().all(|r| r.seconds > Fx::ZERO),
                "hero.returns",
                "must start at level 1 and take some time",
            ),
            (
                self.returns
                    .windows(2)
                    .all(|pair| pair[0].level < pair[1].level && pair[0].cost <= pair[1].cost),
                "hero.returns",
                "must go up in level, and not down in cost",
            ),
            (
                self.abilities.iter().all(|a| (1..=last).contains(&a.level)),
                "hero.abilities",
                "must be at levels that there are",
            ),
            (
                self.abilities
                    .iter()
                    .all(|a| a.does.is_used() == (a.reload > Fx::ZERO)),
                "hero.abilities",
                "must have a reload if the player uses them, and only then",
            ),
        ];
        match rules.into_iter().find(|(is_right, ..)| !is_right) {
            Some((_, field, rule)) => Err((field, rule)),
            None => Ok(()),
        }
    }

    /// From 1.
    pub fn level(&self, experience: Fx) -> u32 {
        let reached = self.levels.partition_point(|l| l.experience <= experience);
        reached.max(1) as u32
    }

    fn way_back(&self, experience: Fx) -> Return {
        let level = self.level(experience);
        let reached = self.returns.partition_point(|r| r.level <= level);
        self.returns[reached.max(1) - 1]
    }
}

pub(crate) fn ticks(seconds: Fx) -> u32 {
    (seconds * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32
}

impl Battalion {
    pub fn is_hero(&self) -> bool {
        self.stats.hero.is_some()
    }

    /// A hero's level, from 1.
    pub fn level(&self) -> Option<u32> {
        let hero = self.stats.hero.as_ref()?;
        Some(hero.level(self.experience))
    }

    /// How far a hero is on the way to the next level, from 0 to 1. 1 at the last.
    pub fn learned(&self) -> Option<Fx> {
        let hero = self.stats.hero.as_ref()?;
        let level = hero.level(self.experience) as usize;
        let Some(next) = hero.levels.get(level) else {
            return Some(Fx::ONE);
        };
        let from = hero.levels[level - 1].experience;
        Some((self.experience - from) / (next.experience - from))
    }

    /// What a hero can do at their level.
    pub fn abilities(&self) -> impl Iterator<Item = &Ability> {
        let level = self.level().unwrap_or_default();
        let all = self.stats.hero.iter().flat_map(|hero| &hero.abilities);
        all.filter(move |ability| ability.level <= level)
    }

    /// The help that it gets from a leader nearby.
    pub fn led(&self) -> Option<Led> {
        self.led
    }

    /// What the fallen nearby add to a hero's damage, in percent.
    pub fn fed(&self) -> u32 {
        self.fed
    }

    /// Seconds until it is gone, if it was called for a while.
    pub fn fades_in(&self) -> Option<Fx> {
        let left = self.fades? as i32;
        Some(Fx::ratio(left, TICKS_PER_SECOND as i32))
    }

    /// Seconds until a hero can use an ability again.
    pub fn ready_in(&self, ability: &str) -> Fx {
        let ticks = self.reloads.get(ability).copied().unwrap_or_default();
        Fx::ratio(ticks as i32, TICKS_PER_SECOND as i32)
    }

    /// Gives a hero what belongs to their level. Health grows by as much as full health.
    pub(crate) fn level_up(&mut self) {
        let (Some(hero), Some(level)) = (&self.stats.hero, self.level()) else {
            return;
        };
        let rank = level as usize - 1;
        if rank <= self.rank {
            return;
        }
        let now = hero.levels[rank];
        let full = self.own_health * Fx::ratio(now.health as i32, 100);
        for soldier in &mut self.soldiers {
            soldier.health += full - self.stats.health;
        }
        self.stats.health = full;
        self.rank = rank;
        self.gives = Some(Rank {
            experience: now.experience,
            damage: now.damage,
            taken: 100,
            morale: 100,
        });
    }
}

impl Sim {
    /// What a player would pay for a battalion now: less or more than its price for a
    /// hero who has fallen, by their level.
    pub fn price(&self, player: PlayerId, kind: &str) -> Option<u32> {
        let stats = self.data.battalions.get(kind)?;
        let back = self.fallen(player, kind).zip(stats.hero.as_ref());
        Some(back.map_or(stats.cost, |(experience, hero)| {
            stats.cost * hero.way_back(experience).cost / 100
        }))
    }

    /// The experience of a player's hero who has fallen and isn't back.
    pub fn fallen(&self, player: PlayerId, kind: &str) -> Option<Fx> {
        self.players.get(&player)?.fallen.get(kind).copied()
    }

    /// Seconds until a battalion ordered now is ready.
    pub(crate) fn train_time(&self, player: PlayerId, kind: &str) -> Option<Fx> {
        let stats = self.data.battalions.get(kind)?;
        let back = self.fallen(player, kind).zip(stats.hero.as_ref());
        Some(back.map_or(stats.train_time, |(experience, hero)| {
            hero.way_back(experience).seconds
        }))
    }

    /// Whether a player's hero is on the field or on their way there.
    pub fn has_hero(&self, player: PlayerId, kind: &str) -> bool {
        let Some(stats) = self.data.battalions.get(kind) else {
            return false;
        };
        let is_here = |b: &Battalion| b.owner == player && b.stats.name == stats.name;
        let mut own = self.buildings.iter().filter(|b| b.owner == player);
        stats.hero.is_some()
            && (self.battalions.iter().any(is_here)
                || own.any(|b| b.queue.iter().any(|training| training.kind == kind)))
    }

    /// Remembers heroes who fell in this tick, before they are removed.
    pub(crate) fn remember_heroes(&mut self) {
        let fell = |b: &&Battalion| b.is_hero() && b.soldiers.is_empty();
        for hero in self.battalions.iter().filter(fell) {
            let mut all = self.data.battalions.iter();
            let kind = all.find(|(_, stats)| stats.name == hero.stats.name);
            if let (Some((kind, _)), Some(player)) = (kind, self.players.get_mut(&hero.owner)) {
                player.fallen.insert(kind.clone(), hero.experience);
            }
        }
    }

    /// Gives a hero who is back what they had learned.
    pub(crate) fn recall(&mut self, player: PlayerId, kind: &str) {
        let player = self.players.get_mut(&player);
        let learned = player.and_then(|player| player.fallen.remove(kind));
        if let (Some(learned), Some(hero)) = (learned, self.battalions.last_mut()) {
            hero.experience = learned;
            hero.level_up();
        }
    }

    /// Heals heroes who are left alone.
    pub(crate) fn mend(&mut self) {
        for hero in self.battalions.iter_mut().filter(|b| b.is_hero()) {
            if hero.calm > REST {
                let each = HEALING / Fx::from_int(TICKS_PER_SECOND as i32);
                for soldier in &mut hero.soldiers {
                    soldier.health = (soldier.health + each).min(hero.stats.health);
                }
            }
        }
    }

    /// Has a hero use an ability, if they have it and it is ready.
    pub(crate) fn use_ability(&mut self, player: PlayerId, hero: BattalionId, name: &str) {
        let hero = self.battalions.iter_mut().find(|b| b.id == hero);
        let Some(hero) = hero.filter(|b| b.owner == player && !b.reloads.contains_key(name)) else {
            return;
        };
        let ability = hero.abilities().find(|ability| ability.name == name);
        let Some(ability) = ability.filter(|ability| ability.does.is_used()).cloned() else {
            return;
        };
        let at = hero.position;
        let id = hero.id;
        match ability.does {
            Effect::Lead { .. } | Effect::Feed { .. } => return,
            Effect::Horn {
                range,
                seconds,
                in_river,
            } => {
                let enemies = self.battalions.iter_mut().filter(|b| b.owner != player);
                for enemy in enemies.filter(|b| !b.is_hero() && !b.stats.grounded) {
                    for soldier in &mut enemy.soldiers {
                        let ground = self.map.ground(Cell::containing(soldier.position));
                        let is_in = matches!(ground, Ground::Ford | Ground::Water);
                        let time = ticks(if is_in { in_river } else { seconds });
                        if (soldier.position - at).length() <= range {
                            soldier.down = soldier.down.max(time);
                        }
                    }
                }
            }
            Effect::Drill { range, experience } => {
                let own = self.battalions.iter_mut().filter(|b| b.owner == player);
                for battalion in own.filter(|b| !b.is_hero() && !b.stats.crewed) {
                    if (battalion.position - at).length() <= range {
                        battalion.experience += experience;
                    }
                }
            }
            Effect::Raise { reach } => {
                let site = self.nearest_site(player, &ability.raises, at, 0);
                let size = self.data.buildings.get(&ability.raises).map(|b| b.size);
                let near = site.zip(size).filter(|(site, size)| {
                    // From its nearest edge.
                    site.distance(*size, at) <= reach
                });
                let raised = near.map(|(site, _)| self.found(player, &ability.raises, site));
                if !matches!(raised, Some(Ok(_))) {
                    return;
                }
            }
            Effect::Grasp {
                range,
                damage,
                seconds,
            } => {
                let enemies = self.battalions.iter().filter(|b| b.owner != player);
                let near = enemies
                    .map(|enemy| ((enemy.position - at).length(), enemy.id))
                    .filter(|(distance, _)| *distance <= range);
                let Some((_, enemy)) = near.min() else {
                    return;
                };
                let kind = DamageType::Blade;
                let count = self.battalion(enemy).map_or(0, |b| b.soldiers.len());
                for slot in 0..count {
                    self.hurt_from(enemy, slot, Attack { damage, kind }, Fx::ONE, Some(id));
                }
                let enemy = self.battalions.iter_mut().find(|b| b.id == enemy);
                if let Some(enemy) = enemy.filter(|b| !b.is_hero() && !b.stats.grounded) {
                    for soldier in &mut enemy.soldiers {
                        soldier.down = soldier.down.max(ticks(seconds));
                    }
                }
            }
            Effect::Call {
                range,
                each,
                most,
                seconds,
            } => {
                let count = (self.fallen_near(at, range) / each.max(1)).min(most);
                if count == 0 {
                    return;
                }
                self.take_graves(at, range, count * each);
                let beside = at + Vec2::from_ints(0, 6);
                self.call(player, &ability.raises, count, beside, seconds);
            }
        }
        if let Some(hero) = self.battalions.iter_mut().find(|b| b.id == id) {
            hero.reloads.insert(ability.name, ticks(ability.reload));
        }
    }

    /// How many soldiers have fallen near a point, on any side.
    pub fn fallen_near(&self, point: Vec2, range: Fx) -> u32 {
        let near = |cell: &Cell| (cell.center() - point).length() <= range;
        let all = self.graves.iter().filter(|(cell, _)| near(cell));
        all.map(|(_, count)| count).sum()
    }

    fn take_graves(&mut self, point: Vec2, range: Fx, mut count: u32) {
        for (cell, fallen) in &mut self.graves {
            if (cell.center() - point).length() <= range {
                let taken = count.min(*fallen);
                *fallen -= taken;
                count -= taken;
            }
        }
        self.graves.retain(|_, fallen| *fallen > 0);
    }

    /// Finds out, once a second, what the fallen give to each hero who feeds on them.
    pub(crate) fn feed(&mut self) {
        if !self.tick.is_multiple_of(u64::from(TICKS_PER_SECOND)) {
            return;
        }
        for index in 0..self.battalions.len() {
            let hero = &self.battalions[index];
            let fed = hero.abilities().find_map(|ability| match ability.does {
                Effect::Feed { range, each, most } => {
                    Some((self.fallen_near(hero.position, range) * each).min(most))
                }
                _ => None,
            });
            self.battalions[index].fed = fed.unwrap_or_default();
        }
    }

    /// Takes away battalions that were called for a while.
    pub(crate) fn fade(&mut self) {
        for battalion in &mut self.battalions {
            battalion.fades = battalion.fades.map(|left| left.saturating_sub(1));
        }
        self.battalions.retain(|b| b.fades != Some(0));
    }

    pub(crate) fn reload_abilities(&mut self) {
        for battalion in &mut self.battalions {
            battalion.dry();
            battalion.reloads.retain(|_, left| {
                *left -= 1;
                *left > 0
            });
        }
    }

    /// Finds out who is near a leader.
    pub(crate) fn lead(&mut self) {
        let mut leaders: BTreeMap<PlayerId, Vec<(Vec2, Fx, Led)>> = BTreeMap::new();
        for hero in &self.battalions {
            for ability in hero.abilities() {
                let Effect::Lead {
                    range,
                    damage,
                    taken,
                    learning,
                    steady,
                } = ability.does
                else {
                    continue;
                };
                let gives = Led {
                    damage,
                    taken,
                    learning,
                    steady,
                };
                let own = leaders.entry(hero.owner).or_default();
                own.push((hero.position, range, gives));
            }
        }
        for building in self.buildings.iter().filter(|b| b.is_finished()) {
            if let Some(leads) = building.stats.leads {
                let middle = building.site.middle(building.stats.size);
                let gives = Led {
                    damage: leads.damage,
                    taken: leads.taken,
                    learning: leads.learning,
                    steady: false,
                };
                let own = leaders.entry(building.owner).or_default();
                own.push((middle, leads.range, gives));
            }
        }
        for (owner, at, range, gives) in self.blessings() {
            let own = leaders.entry(owner).or_default();
            own.push((at, range, gives));
        }
        for battalion in &mut self.battalions {
            let near = leaders.get(&battalion.owner).into_iter().flatten();
            let mut near =
                near.filter(|(at, range, _)| (*at - battalion.position).length() <= *range);
            battalion.led = near
                .next()
                .filter(|_| !battalion.is_hero())
                .map(|(_, _, gives)| *gives);
        }
    }
}
