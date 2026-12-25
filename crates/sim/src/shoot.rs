//! Shooting: volleys, and the projectiles in the air.

use crate::{Attack, BattalionId, Faction, Fx, PlayerId, Sim, TICKS_PER_SECOND, Vec2, fight};

/// Metres from where a projectile lands within which it hits someone.
const HIT: Fx = Fx::ratio(6, 10);

/// Something in the air. It lands where its target stood when it was shot, so
/// a target that keeps moving may be missed.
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
            let marks: Vec<Vec2> = target.soldiers.iter().map(|s| s.position).collect();
            let (wait, owner) = (ticks(ranged.every), battalion.owner);
            let (faction, by) = (battalion.stats.faction, battalion.id);
            for soldier in &mut self.battalions[index].soldiers {
                if soldier.foe.is_some() {
                    continue;
                }
                let mark = marks[self.rng.below(marks.len() as u32) as usize];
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
                // Farther shots scatter more.
                let scatter = distance * ranged.spread / Fx::from_int(100);
                let mut off = || scatter * Fx::ratio(self.rng.below(201) as i32 - 100, 100);
                shots.push(Projectile {
                    id: self.next_projectile,
                    owner,
                    by,
                    faction,
                    from: soldier.position,
                    to: mark + Vec2::new(off(), off()),
                    shot: self.tick,
                    lands: self.tick + u64::from(ticks(distance / ranged.speed)).max(1),
                    attack: ranged.attack,
                });
                self.next_projectile += 1;
            }
        }
        self.projectiles.extend(shots);
    }

    /// Projectiles whose time has come hit whoever stands there, if anyone does.
    pub(crate) fn land(&mut self) {
        let (landed, flying) = std::mem::take(&mut self.projectiles)
            .into_iter()
            .partition(|projectile| projectile.lands <= self.tick);
        self.projectiles = flying;
        let landed: Vec<Projectile> = landed;
        for projectile in landed {
            let hit = self
                .battalions
                .iter()
                .filter(|battalion| battalion.owner != projectile.owner)
                .flat_map(|b| b.soldiers.iter().enumerate().map(move |s| (b, s)))
                .map(|(b, (slot, s))| ((s.position - projectile.to).length(), b.id, slot, b.facing))
                .filter(|&(distance, ..)| distance <= HIT)
                .min_by_key(|&(distance, id, slot, _)| (distance, id, slot));
            if let Some((_, id, slot, facing)) = hit {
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
