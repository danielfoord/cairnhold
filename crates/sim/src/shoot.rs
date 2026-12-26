//! Shooting: volleys, and the projectiles in the air.

use crate::{
    Attack, Battalion, BattalionId, Building, BuildingId, Faction, Fx, PlayerId, Poison, Ranged,
    Rng, Sim, TICKS_PER_SECOND, Vec2,
};

/// Something in the air. It hits the one it was shot at, if they still live.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Projectile {
    /// Unique in the match.
    pub id: u32,
    pub owner: PlayerId,
    pub(crate) by: BattalionId,
    pub faction: Faction,
    pub from: Vec2,
    pub to: Vec2,
    /// The ticks on which it was shot and lands.
    pub shot: u64,
    pub lands: u64,
    pub(crate) attack: Attack,
    pub(crate) fire: Option<Attack>,
    pub(crate) poison: Option<Poison>,
    pub(crate) at: Mark,
    pub(crate) splash: Fx,
    pub(crate) on_walls: Fx,
}

impl Projectile {
    /// Whether it is a rock, and not an arrow or the like.
    pub fn is_rock(&self) -> bool {
        self.splash > Fx::ZERO
    }

    /// Whether it is on fire.
    pub fn burns(&self) -> bool {
        self.fire.is_some()
    }

    /// Whether it is poisoned.
    pub fn is_poisoned(&self) -> bool {
        self.poison.is_some()
    }

    fn attacks(&self) -> impl Iterator<Item = Attack> {
        [self.attack].into_iter().chain(self.fire)
    }
}

/// What something was shot at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Mark {
    Soldier(u32),
    Building(BuildingId),
    /// A rock, which harms all enemies around where it lands.
    Ground,
}

impl Sim {
    /// Archers whose target is in range shoot, unless an enemy is upon them.
    pub(crate) fn shoot(&mut self) {
        let mut shots = Vec::new();
        for index in 0..self.battalions.len() {
            let battalion = &self.battalions[index];
            let Some(ranged) = battalion.stats.ranged else {
                continue;
            };
            let target = battalion.target.and_then(|id| self.battalion(id));
            // On the march there's no time to aim.
            let is_busy = battalion.volley.as_ref().is_some_and(|v| v.begun.is_some());
            if battalion.destination.is_some() || battalion.routed || is_busy {
                continue;
            }
            let building = battalion.siege.and_then(|id| self.building(id)).cloned();
            let marks: Vec<(Mark, Vec2)> = target.map_or(Vec::new(), |target| {
                let soldiers = target.soldiers.iter();
                soldiers
                    .map(|s| (Mark::Soldier(s.id), s.position))
                    .collect()
            });
            if marks.is_empty() && building.is_none() {
                continue;
            }
            let (wait, owner) = (ticks(ranged.every), battalion.owner);
            let (faction, by) = (battalion.stats.faction, battalion.id);
            if battalion.stats.crewed {
                let marks: Vec<Vec2> = marks.into_iter().map(|(_, at)| at).collect();
                shots.extend(self.launch(index, ranged, &marks, building.as_ref()));
                continue;
            }
            for soldier in &mut self.battalions[index].soldiers {
                if soldier.foe.is_some() {
                    continue;
                }
                let (at, mark) = match &building {
                    Some(building) if marks.is_empty() => {
                        let point = building.nearest_point(soldier.position);
                        (Mark::Building(building.id), point)
                    }
                    _ => marks[self.rng.below(marks.len() as u32) as usize],
                };
                let is_rock = ranged.splash > Fx::ZERO;
                let way = mark - soldier.position;
                let distance = way.length();
                let range = ranged.range * self.map.range_from(soldier.position);
                if distance < ranged.min_range || distance > range {
                    continue;
                }
                soldier.foe = Some(way);
                if soldier.ready_in > 0 {
                    continue;
                }
                soldier.struck = true;
                let more = self.map.damage_from(soldier.position);
                soldier.ready_in = wait + self.rng.below(12);
                shots.push(Projectile {
                    id: self.next_projectile,
                    owner,
                    by,
                    faction,
                    from: soldier.position,
                    to: if is_rock && !matches!(at, Mark::Building(_)) {
                        scatter(&mut self.rng, mark)
                    } else {
                        mark
                    },
                    shot: self.tick,
                    lands: self.tick + u64::from(ticks(distance / ranged.speed)).max(1),
                    attack: ranged.attack.times(more),
                    fire: ranged.fire.map(|fire| fire.times(more)),
                    poison: None,
                    at: if is_rock { Mark::Ground } else { at },
                    splash: ranged.splash,
                    on_walls: ranged.on_walls,
                });
                self.next_projectile += 1;
            }
        }
        self.projectiles.extend(shots);
    }

    /// The shot of an engine, if it is ready.
    fn launch(
        &mut self,
        index: usize,
        ranged: Ranged,
        marks: &[Vec2],
        building: Option<&Building>,
    ) -> Option<Projectile> {
        let battalion = &self.battalions[index];
        if battalion.reload.0 > 0 {
            return None;
        }
        let from = battalion.position;
        let (owner, by, faction) = (battalion.owner, battalion.id, battalion.stats.faction);
        let wait = battalion.with_crew(ticks(ranged.every));
        let to = match building {
            Some(building) if marks.is_empty() => building.nearest_point(from),
            _ => {
                let mark = marks[self.rng.below(marks.len() as u32) as usize];
                scatter(&mut self.rng, mark)
            }
        };
        let distance = (to - from).length();
        if distance < ranged.min_range || distance > ranged.range {
            return None;
        }
        self.battalions[index].reload = (wait, wait);
        let id = self.next_projectile;
        self.next_projectile += 1;
        Some(Projectile {
            id,
            owner,
            by,
            faction,
            from,
            to,
            shot: self.tick,
            lands: self.tick + u64::from(ticks(distance / ranged.speed)).max(1),
            attack: ranged.attack,
            fire: ranged.fire,
            poison: None,
            at: Mark::Ground,
            splash: ranged.splash,
            on_walls: ranged.on_walls,
        })
    }

    /// Rams strike the building they were told to, once they touch it.
    pub(crate) fn ram(&mut self) {
        let mut blows = Vec::new();
        for index in 0..self.battalions.len() {
            let battalion = &self.battalions[index];
            if !battalion.stats.crewed {
                continue;
            }
            let ready = battalion.reload.0 == 0;
            let building = battalion.siege.and_then(|id| self.building(id));
            let touches = building.is_some_and(|building| {
                let way = building.nearest_point(battalion.position) - battalion.position;
                way.length() <= battalion.stats.reach
            });
            let battalion = &mut self.battalions[index];
            battalion.reload.0 = battalion.reload.0.saturating_sub(1);
            let stands = battalion.destination.is_none() && battalion.stats.ranged.is_none();
            if let Some(id) = battalion.siege.filter(|_| ready && touches && stands) {
                let wait = battalion.with_crew(ticks(battalion.stats.attack_every));
                battalion.reload = (wait, wait);
                blows.push((id, battalion.stats.attack, battalion.id));
            }
        }
        for (building, attack, by) in blows {
            self.batter(building, attack, by);
        }
    }

    /// A rock harms enemies and their buildings, less the farther they are from it.
    fn crash(&mut self, rock: &Projectile) {
        // At the edge, this much is left.
        let within = |distance: Fx, range: Fx| {
            (distance <= range).then(|| Fx::ONE - distance / range * Fx::HALF)
        };
        let share = |distance: Fx| within(distance, rock.splash);
        let buildings: Vec<(BuildingId, Fx)> = self
            .buildings
            .iter()
            .filter(|b| b.owner != rock.owner)
            .filter_map(|b| {
                let more = if b.stats.is_barrier() {
                    rock.on_walls
                } else {
                    Fx::ZERO
                };
                let distance = b.site.distance(b.stats.size, rock.to);
                Some((b.id, within(distance, rock.splash.max(more))?))
            })
            .collect();
        for (id, share) in buildings {
            for attack in rock.attacks() {
                self.batter(id, attack.times(share), rock.by);
            }
        }
        let mut hits = Vec::new();
        for battalion in self.battalions.iter_mut().filter(|b| b.owner != rock.owner) {
            for (slot, soldier) in battalion.soldiers.iter_mut().enumerate() {
                let distance = (soldier.position - rock.to).length();
                if let Some(share) = share(distance) {
                    hits.push((battalion.id, slot, share));
                }
                if distance <= KNOCKED {
                    soldier.down = crate::charge::DOWN;
                }
            }
        }
        for (id, slot, share) in hits {
            let fire = rock.fire.map(|fire| fire.times(ON_SOLDIERS));
            for attack in [rock.attack].into_iter().chain(fire) {
                self.hurt_from(id, slot, attack.times(share), Fx::ONE, Some(rock.by));
            }
        }
    }

    /// Projectiles whose time has come hit the one they were shot at.
    pub(crate) fn land(&mut self) {
        let (landed, flying) = std::mem::take(&mut self.projectiles)
            .into_iter()
            .partition(|projectile| projectile.lands <= self.tick);
        self.projectiles = flying;
        let landed: Vec<Projectile> = landed;
        for projectile in landed {
            let at = match projectile.at {
                Mark::Soldier(at) => at,
                Mark::Ground => {
                    self.crash(&projectile);
                    continue;
                }
                Mark::Building(building) => {
                    for attack in projectile.attacks() {
                        self.batter(building, attack, projectile.by);
                    }
                    continue;
                }
            };
            let hit = self.battalions.iter().find_map(|battalion| {
                let mut soldiers = battalion.soldiers.iter();
                let slot = soldiers.position(|soldier| soldier.id == at)?;
                let from = projectile.from - projectile.to;
                let is_behind = battalion.is_behind(battalion.facing, from);
                let side = if is_behind {
                    battalion.behind(0)
                } else {
                    Fx::ONE
                };
                Some((battalion.id, slot, side))
            });
            if let Some((id, slot, side)) = hit {
                let fire = projectile.fire.map(|fire| fire.times(ON_SOLDIERS));
                for attack in [projectile.attack].into_iter().chain(fire) {
                    self.hurt_from(id, slot, attack, side, Some(projectile.by));
                }
                if let Some(poison) = projectile.poison {
                    self.poison(id, slot, poison, projectile.by);
                }
            }
        }
    }

    pub fn projectiles(&self) -> &[Projectile] {
        &self.projectiles
    }
}

/// Rocks miss soldiers by up to this many metres each way.
const SCATTER: i32 = 4;
/// The part of the damage of flames that soldiers take.
const ON_SOLDIERS: Fx = Fx::ratio(1, 4);
/// Metres within which a rock knocks soldiers down.
const KNOCKED: Fx = Fx::from_int(2);

fn scatter(rng: &mut Rng, at: Vec2) -> Vec2 {
    let mut aside = || Fx::ratio(rng.below(2 * SCATTER as u32 * 16 + 1) as i32, 16);
    let most = Fx::from_int(SCATTER);
    Vec2::new(at.x + aside() - most, at.y + aside() - most)
}

impl Battalion {
    /// Whether they carry both blades and a bow.
    pub fn can_swap(&self) -> bool {
        self.stats.stowed.is_some() || self.has_bow_out()
    }

    /// Whether they could take up blades instead of the bow they are using.
    pub fn has_bow_out(&self) -> bool {
        self.swapped
    }

    pub(crate) fn swap_weapons(&mut self) {
        if self.can_swap() {
            std::mem::swap(&mut self.stats.ranged, &mut self.stats.stowed);
            self.swapped = !self.swapped;
        }
    }

    /// How long something takes with the hands that an engine has left.
    fn with_crew(&self, ticks: u32) -> u32 {
        ticks * self.stats.soldiers / (self.soldiers.len() as u32).max(1)
    }
}

fn ticks(seconds: Fx) -> u32 {
    (seconds * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32
}
