//! Fighting hand to hand: who fights whom, and what each blow does.

use std::sync::Arc;

use crate::path::{FlowField, line_is_clear};
use crate::steering::Crowd;
use crate::{Attack, Battalion, BattalionId, Cell, Fx, Map, Sim, TICKS_PER_SECOND, Vec2};

/// Metres within which a soldier goes for an enemy.
const ENGAGE: Fx = Fx::from_int(4);
/// Metres within which a battalion with nothing to do goes for an enemy battalion.
const NOTICE: Fx = Fx::from_int(18);
/// Ticks between looks for a new way to a battalion that has moved.
const NEW_ROUTE: u64 = 20;

/// Where a soldier is in the list of battalions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub battalion: usize,
    pub slot: usize,
}

/// An enemy that a soldier is going for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Foe {
    pub place: Place,
    pub position: Vec2,
}

/// The nearest enemy of each soldier, in the order of battalions and slots.
pub(crate) fn find_foes(map: &Map, battalions: &[Battalion]) -> Vec<Option<Foe>> {
    let mut places = Vec::new();
    let mut positions = Vec::new();
    for (battalion, b) in battalions.iter().enumerate() {
        for (slot, soldier) in b.soldiers.iter().enumerate() {
            places.push(Place { battalion, slot });
            positions.push(soldier.position);
        }
    }
    let crowd = Crowd::new(map, &positions);
    let find = |i: usize| {
        let owner = battalions[places[i].battalion].owner;
        let from = positions[i];
        let nearest = crowd
            .near(from, ENGAGE)
            .filter(|&other| battalions[places[other].battalion].owner != owner)
            .map(|other| ((positions[other] - from).length(), other))
            .filter(|&(distance, _)| distance <= ENGAGE)
            // At the same distance, the first in the list.
            .min()?;
        let position = positions[nearest.1];
        line_is_clear(map, from, position).then_some(Foe {
            place: places[nearest.1],
            position,
        })
    };
    (0..places.len()).map(find).collect()
}

/// How much more a blow does from this side of a battalion.
pub(crate) fn side(facing: Vec2, towards_attacker: Vec2) -> Fx {
    let ahead = facing.dot(towards_attacker.normalized());
    if ahead > Fx::HALF {
        Fx::ONE
    } else if ahead > -Fx::HALF {
        Fx::ratio(5, 4)
    } else {
        Fx::ratio(3, 2)
    }
}

impl Sim {
    /// Turns battalions that are after an enemy towards it.
    pub(crate) fn chase(&mut self) {
        let seen: Vec<(BattalionId, _, Vec2)> = self
            .battalions
            .iter()
            .map(|b| (b.id, b.owner, b.position))
            .collect();
        for battalion in &mut self.battalions {
            // Told to go somewhere: no stopping for a fight.
            if battalion.target.is_none() && battalion.destination.is_some() {
                continue;
            }
            let find = |id| seen.iter().find(|(other, ..)| *other == id);
            let mut target = battalion.target.and_then(find);
            if target.is_none() {
                battalion.stop();
                let notice = battalion
                    .stats
                    .ranged
                    .map_or(NOTICE, |r| r.range.max(NOTICE));
                target = seen
                    .iter()
                    .filter(|(_, owner, _)| *owner != battalion.owner)
                    .map(|enemy| ((enemy.2 - battalion.position).length(), enemy))
                    .filter(|&(distance, _)| distance <= notice)
                    .min_by_key(|&(distance, enemy)| (distance, enemy.0))
                    .map(|(_, enemy)| enemy);
            }
            let Some(&(id, _, at)) = target else { continue };
            battalion.target = Some(id);
            if battalion.fighting * 3 >= battalion.soldiers.len() {
                // Enough are fighting: hold the line.
                battalion.destination = None;
                continue;
            }
            let way = at - battalion.position;
            // A little nearer than the range, so the last rank reaches too.
            let near_enough = |r: crate::Ranged| way.length() <= r.range * Fx::ratio(9, 10);
            if battalion.stats.ranged.is_some_and(near_enough) {
                battalion.hold(way);
                continue;
            }
            battalion.destination = Some(crate::Destination { at, facing: None });
            let due = battalion.route.is_none() || self.tick.is_multiple_of(NEW_ROUTE);
            if due && !line_is_clear(&self.map, battalion.position, at) {
                let goal = Cell::containing(at);
                battalion.route = Some(Arc::new(FlowField::new(&self.map, goal)));
            }
        }
    }

    /// Everyone who has an enemy in reach and is ready strikes.
    pub(crate) fn strike(&mut self, foes: &[Option<Foe>]) {
        let mut blows: Vec<(Place, Attack)> = Vec::new();
        let sides: Vec<(Vec2, Vec<Vec2>)> = self
            .battalions
            .iter()
            .map(|b| (b.facing, b.soldiers.iter().map(|s| s.position).collect()))
            .collect();
        let mut foes = foes.iter();
        for battalion in &mut self.battalions {
            battalion.fighting = 0;
            let stats = &battalion.stats;
            let wait = (stats.attack_every * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32;
            for soldier in &mut battalion.soldiers {
                soldier.ready_in = soldier.ready_in.saturating_sub(1);
                soldier.foe = None;
                soldier.struck = false;
                let Some(foe) = foes.next().copied().flatten() else {
                    continue;
                };
                battalion.fighting += 1;
                let (facing, positions) = &sides[foe.place.battalion];
                let away = soldier.position - positions[foe.place.slot];
                soldier.foe = Some(Vec2::ZERO - away);
                if soldier.ready_in > 0 || away.length() > stats.reach {
                    continue;
                }
                soldier.struck = true;
                // Not quite regular, so a line doesn't strike as one.
                soldier.ready_in = wait + self.rng.below(5);
                let damage = stats.attack.damage * side(*facing, away);
                let kind = stats.attack.kind;
                blows.push((foe.place, Attack { damage, kind }));
            }
        }
        for (place, attack) in blows {
            let id = self.battalions[place.battalion].id;
            self.hurt(id, place.slot, attack);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flanks_and_rear_take_more() {
        let north = Vec2::from_ints(0, 1);
        for (from, expected) in [
            ((0, 3), Fx::ONE),
            ((1, 3), Fx::ONE),
            ((3, 0), Fx::ratio(5, 4)),
            ((-3, 1), Fx::ratio(5, 4)),
            ((0, -3), Fx::ratio(3, 2)),
            ((1, -3), Fx::ratio(3, 2)),
        ] {
            let from = Vec2::from_ints(from.0, from.1);
            assert_eq!(side(north, from), expected, "from {from:?}");
        }
    }
}
