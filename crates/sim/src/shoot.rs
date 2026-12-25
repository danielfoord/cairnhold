//! Shooting: volleys, and the projectiles in the air.

use crate::{Attack, BattalionId, Faction, Fx, PlayerId, Sim, TICKS_PER_SECOND, Vec2, fight};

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
    /// The soldier it was shot at.
    pub(crate) at: u32,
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
            let Some(target) = target.filter(|_| battalion.destination.is_none()) else {
                continue;
            };
            let marks: Vec<(u32, Vec2)> =
                target.soldiers.iter().map(|s| (s.id, s.position)).collect();
            let (wait, owner) = (ticks(ranged.every), battalion.owner);
            let (faction, by) = (battalion.stats.faction, battalion.id);
            for soldier in &mut self.battalions[index].soldiers {
                if soldier.foe.is_some() {
                    continue;
                }
                let (at, mark) = marks[self.rng.below(marks.len() as u32) as usize];
                let way = mark - soldier.position;
                let distance = way.length();
                if distance < ranged.min_range || distance > ranged.range {
                    continue;
                }
                soldier.foe = Some(way);
                if soldier.ready_in > 0 {
                    continue;
                }
                soldier.struck = true;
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
                    attack: ranged.attack,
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
            let hit = self.battalions.iter().find_map(|battalion| {
                let mut soldiers = battalion.soldiers.iter();
                let slot = soldiers.position(|soldier| soldier.id == projectile.at)?;
                Some((battalion.id, slot, battalion.facing))
            });
            if let Some((id, slot, facing)) = hit {
                let side = fight::side(facing, projectile.from - projectile.to);
                self.hurt_from(id, slot, projectile.attack, side, Some(projectile.by));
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
