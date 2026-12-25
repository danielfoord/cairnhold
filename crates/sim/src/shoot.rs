//! Shooting: volleys, and the projectiles in the air.

use crate::{
    Attack, BattalionId, BuildingId, Faction, Fx, PlayerId, Sim, TICKS_PER_SECOND, Vec2, fight,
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
    pub(crate) at: Mark,
}

impl Projectile {
    /// Whether it is on fire.
    pub fn burns(&self) -> bool {
        self.fire.is_some()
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
            if battalion.destination.is_some() || battalion.routed {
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
                    to: mark,
                    shot: self.tick,
                    lands: self.tick + u64::from(ticks(distance / ranged.speed)).max(1),
                    attack: ranged.attack.times(more),
                    fire: ranged.fire.map(|fire| fire.times(more)),
                    at,
                });
                self.next_projectile += 1;
            }
        }
        self.projectiles.extend(shots);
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
                Mark::Building(building) => {
                    for attack in projectile.attacks() {
                        self.hurt_building(building, attack);
                    }
                    continue;
                }
            };
            let hit = self.battalions.iter().find_map(|battalion| {
                let mut soldiers = battalion.soldiers.iter();
                let slot = soldiers.position(|soldier| soldier.id == at)?;
                Some((battalion.id, slot, battalion.facing))
            });
            if let Some((id, slot, facing)) = hit {
                let side = fight::side(facing, projectile.from - projectile.to);
                for attack in projectile.attacks() {
                    self.hurt_from(id, slot, attack, side, Some(projectile.by));
                }
            }
        }
    }

    pub fn projectiles(&self) -> &[Projectile] {
        &self.projectiles
    }
}

fn ticks(seconds: Fx) -> u32 {
    (seconds * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32
}
