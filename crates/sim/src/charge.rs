//! Charges: riders at speed run down those on foot, unless they meet set pikes.

use crate::steering::Crowd;
use crate::{Attack, Battalion, BattalionId, Fx, Sim, Vec2};

/// Metres at which a charging rider runs someone down.
const TRAMPLE: Fx = Fx::ratio(12, 10);
/// The least momentum, from 0 to 1, for a charge.
pub(crate) const CHARGING: Fx = Fx::HALF;
/// Momentum that each one run down costs.
const COST: Fx = Fx::ratio(15, 100);
/// Ticks before someone who was run down can strike.
pub(crate) const DOWN: u32 = 20;

impl Battalion {
    /// Whether most of its riders have the speed for a charge.
    pub(crate) fn is_charging(&self) -> bool {
        self.stats.trample.is_some() && !self.routed && {
            let fast = self.soldiers.iter().filter(|s| s.momentum >= CHARGING);
            fast.count() * 2 > self.soldiers.len()
        }
    }

    /// Whether it stands with its pikes set.
    fn is_braced(&self) -> bool {
        self.stats.braces && !self.routed && self.destination.is_none()
    }
}

impl Sim {
    /// Runs down everyone in the way of a charge, or stops it on set pikes.
    pub(crate) fn trample(&mut self) {
        if !self.battalions.iter().any(Battalion::is_charging) {
            return;
        }
        let mut places = Vec::new();
        let mut positions = Vec::new();
        for (index, battalion) in self.battalions.iter().enumerate() {
            for (slot, soldier) in battalion.soldiers.iter().enumerate() {
                places.push((index, slot));
                positions.push(soldier.position);
            }
        }
        // Everything is decided from how things stood before anyone was hit.
        let mut hits: Vec<((usize, usize), Attack, Fx, BattalionId)> = Vec::new();
        let mut spent: Vec<((usize, usize), Fx)> = Vec::new();
        let crowd = Crowd::new(&self.map, &positions);
        for (rider, &(index, slot)) in places.iter().enumerate() {
            let riders = &self.battalions[index];
            let Some(trample) = riders.stats.trample.filter(|_| !riders.routed) else {
                continue;
            };
            let momentum = riders.soldiers[slot].momentum;
            if momentum < CHARGING {
                continue;
            }
            let from = positions[rider];
            let mut left = momentum;
            for other in crowd.near(from, Fx::from_int(3)) {
                let (theirs, victim) = places[other];
                let foot = &self.battalions[theirs];
                let stands = foot.stats.trample.is_some() || foot.stats.builds;
                if foot.owner == riders.owner || stands {
                    continue;
                }
                let way = from - positions[other];
                if self.map.is_on_wall(from) != self.map.is_on_wall(positions[other]) {
                    continue;
                }
                let distance = way.length();
                let behind = foot.is_behind(foot.facing, way);
                let set = foot.is_braced() && !behind;
                if set && distance <= foot.stats.reach {
                    let (damage, kind) = (foot.stats.revenge * momentum, foot.stats.attack.kind);
                    hits.push(((index, slot), Attack { damage, kind }, Fx::ONE, foot.id));
                    left = Fx::ZERO;
                    break;
                }
                let fresh = foot.soldiers[victim].down == 0;
                if !set && fresh && distance <= TRAMPLE && left >= CHARGING {
                    // Those run down hit back, each as well as they can.
                    let (revenge, kind) = (foot.stats.revenge * left, foot.stats.attack.kind);
                    if revenge > Fx::ZERO {
                        let attack = Attack {
                            damage: revenge,
                            kind,
                        };
                        hits.push(((index, slot), attack, Fx::ONE, foot.id));
                    }
                    let damage = trample.damage * left;
                    let attack = Attack { damage, ..trample };
                    let side = if behind {
                        foot.behind(riders.stats.trample_behind)
                    } else {
                        Fx::ONE
                    };
                    hits.push(((theirs, victim), attack, side, riders.id));
                    left -= COST;
                }
            }
            if left != momentum {
                spent.push(((index, slot), left));
            }
        }
        for ((index, slot), left) in spent {
            self.battalions[index].soldiers[slot].momentum = left;
        }
        for ((index, slot), attack, side, by) in hits {
            let battalion = &mut self.battalions[index];
            let id = battalion.id;
            if battalion.stats.trample.is_none() {
                battalion.soldiers[slot].down = DOWN;
            }
            self.hurt_from(id, slot, attack, side, Some(by));
        }
    }
}

/// Momentum after a tick in which a rider moved this far.
pub(crate) fn momentum(before: Fx, moved: Vec2, stride: Fx) -> Fx {
    // A second and a half to build up, and much less to lose.
    if moved.length() >= stride * Fx::ratio(7, 10) {
        (before + Fx::ratio(1, 30)).min(Fx::ONE)
    } else {
        (before - Fx::ratio(1, 8)).max(Fx::ZERO)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn momentum_takes_a_run_up() {
        let stride = Fx::from_int(1);
        let mut now = Fx::ZERO;
        let mut ticks = 0;
        while now < CHARGING {
            now = momentum(now, Vec2::from_ints(1, 0), stride);
            ticks += 1;
        }
        assert!((14..=18).contains(&ticks), "{ticks} ticks");
        for _ in 0..8 {
            now = momentum(now, Vec2::ZERO, stride);
        }
        assert_eq!(now, Fx::ZERO);
    }
}
