//! Weak soldiers fight harder while there are many of them.

use crate::{Battalion, Fx, PlayerId, Sim, Swarm, TICKS_PER_SECOND, Vec2};

impl Battalion {
    /// What it gains from the swarm it is in, if it is in one.
    pub fn swarming(&self) -> Option<Swarm> {
        self.stats.swarm.filter(|_| self.swarms)
    }

    /// Metres that it walks in a second.
    pub(crate) fn pace(&self) -> Fx {
        let speed = self.swarming().map_or(100, |swarm| swarm.speed);
        self.stats.speed * Fx::ratio(speed as i32, 100)
    }
}

impl Sim {
    /// Finds out once a second who is in a swarm: those with enough soldiers around
    /// them, and those of the same kind who are near these.
    pub(crate) fn swarm(&mut self) {
        if !self.tick.is_multiple_of(u64::from(TICKS_PER_SECOND)) {
            return;
        }
        let able = || self.battalions.iter().filter(|b| b.stats.swarm.is_some());
        let mut swarms: Vec<(PlayerId, Vec2, Fx)> = Vec::new();
        for battalion in able() {
            let Some(swarm) = battalion.stats.swarm else {
                continue;
            };
            let is_near = |at: Vec2| (at - battalion.position).length() <= swarm.range;
            let own = able().filter(|b| b.owner == battalion.owner);
            let near = own.flat_map(|b| &b.soldiers);
            let near = near.filter(|soldier| is_near(soldier.position)).count();
            if near >= swarm.count as usize {
                swarms.push((battalion.owner, battalion.position, swarm.range));
            }
        }
        for battalion in &mut self.battalions {
            let is_near = |&(owner, at, range): &(PlayerId, Vec2, Fx)| {
                owner == battalion.owner && (at - battalion.position).length() <= range
            };
            battalion.swarms = battalion.stats.swarm.is_some() && swarms.iter().any(is_near);
        }
    }
}
