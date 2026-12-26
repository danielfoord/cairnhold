//! Volleys of poison, which archers shoot at an enemy that their player picks.

use crate::battalion::Aimed;
use crate::hero::ticks;
use crate::shoot::{Mark, Projectile};
use crate::{Battalion, BattalionId, Fx, PlayerId, Sim, Vec2};

/// The name of the time until a battalion can shoot poison again.
const VOLLEY: &str = "volley";
/// Ticks by which some are later than others.
const LATER: u32 = 5;

impl Battalion {
    /// Whether they can shoot poison now. None if they never can.
    pub fn can_shoot_poison(&self) -> Option<bool> {
        self.stats.volley?;
        Some(!self.reloads.contains_key(VOLLEY) && self.volley.is_none())
    }
}

impl Sim {
    pub(crate) fn order_poison(
        &mut self,
        player: PlayerId,
        battalions: &[BattalionId],
        target: BattalionId,
    ) {
        let seen = self.view(player).battalion(target);
        if seen.is_none_or(|enemy| enemy.owner == player) {
            return;
        }
        for battalion in self.fighters(player, battalions) {
            if battalion.can_shoot_poison() == Some(true) {
                battalion.attack(target);
                battalion.volley = Some(Aimed {
                    at: target,
                    begun: None,
                });
            }
        }
    }

    /// Has those who were told to shoot poison do so once they are near enough.
    pub(crate) fn aim_poison(&mut self) {
        for index in 0..self.battalions.len() {
            let battalion = &self.battalions[index];
            let (Some(aimed), Some(stats)) = (&battalion.volley, battalion.stats.volley) else {
                continue;
            };
            let target = self.battalion(aimed.at);
            // Another order, or nobody left to shoot at.
            let is_off = battalion.target != Some(aimed.at) || battalion.routed;
            let Some(target) = target.filter(|_| !is_off) else {
                self.battalions[index].volley = None;
                continue;
            };
            let Some((_, ends)) = &aimed.begun else {
                if (target.position - battalion.position).length() <= stats.range {
                    self.begin_volley(index);
                }
                continue;
            };
            if self.tick >= *ends {
                let battalion = &mut self.battalions[index];
                battalion.volley = None;
                battalion.stop();
                battalion.told = false;
                battalion.post = battalion.position;
                continue;
            }
            let marks: Vec<(u32, Vec2)> = target
                .soldiers
                .iter()
                .map(|soldier| (soldier.id, soldier.position))
                .collect();
            self.let_fly(index, &marks);
        }
    }

    fn begin_volley(&mut self, index: usize) {
        let battalion = &mut self.battalions[index];
        let Some(stats) = battalion.stats.volley else {
            return;
        };
        let aim = self.tick + u64::from(ticks(stats.aim));
        let soldiers = battalion.soldiers.iter();
        let shots = soldiers.map(|s| (s.id, aim + u64::from(self.rng.below(LATER))));
        let begun = Some((shots.collect(), self.tick + u64::from(ticks(stats.lasts))));
        if let Some(aimed) = &mut battalion.volley {
            aimed.begun = begun;
        }
        battalion.reloads.insert(VOLLEY.into(), ticks(stats.reload));
    }

    /// The shots that are due. Those with an enemy upon them have no time for theirs.
    fn let_fly(&mut self, index: usize, marks: &[(u32, Vec2)]) {
        let battalion = &mut self.battalions[index];
        let (Some(stats), Some(ranged)) = (battalion.stats.volley, battalion.stats.ranged) else {
            return;
        };
        let Some(Aimed {
            begun: Some((shots, _)),
            ..
        }) = &mut battalion.volley
        else {
            return;
        };
        let due: Vec<u32> = shots
            .extract_if(.., |(_, tick)| *tick <= self.tick)
            .map(|(soldier, _)| soldier)
            .collect();
        let (owner, by, faction) = (battalion.owner, battalion.id, battalion.stats.faction);
        for soldier in &mut battalion.soldiers {
            if !due.contains(&soldier.id) || soldier.foe.is_some() || soldier.is_down() {
                continue;
            }
            let (mark, to) = marks[self.rng.below(marks.len() as u32) as usize];
            let from = soldier.position;
            let distance = (to - from).length();
            soldier.ready_in = ticks(ranged.every);
            self.projectiles.push(Projectile {
                id: self.next_projectile,
                owner,
                by,
                faction,
                from,
                to,
                shot: self.tick,
                lands: self.tick + u64::from(ticks(distance / ranged.speed)).max(1),
                attack: ranged.attack.times(self.map.damage_from(from)),
                // Not of burning ones.
                fire: None,
                poison: Some(stats.poison),
                at: Mark::Soldier(mark),
                splash: Fx::ZERO,
                on_walls: Fx::ZERO,
            });
            self.next_projectile += 1;
        }
    }
}
