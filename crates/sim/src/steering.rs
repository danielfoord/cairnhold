//! How each soldier walks: towards their slot, around obstacles, without
//! standing on anyone.

use crate::charge::{CHARGING, momentum};
use crate::fight::Foe;
use crate::path::line_is_clear;
use crate::tops::Lineup;
use crate::{Battalion, BuildingId, CELL_SIZE, Cell, Fx, Map, Passage, Vec2};

/// Metres that soldiers try to keep between them.
const ELBOW_ROOM: Fx = Fx::ratio(7, 10);

/// Metres from the slot at which a crowded soldier stops insisting on it.
const CLOSE_ENOUGH: Fx = Fx::ratio(3, 2);

/// Moves every soldier by one tick.
///
/// `foes` has the enemy that each is going for, and `walls` the point of a building.
pub(crate) fn step(
    map: &Map,
    battalions: &mut [Battalion],
    foes: &[Option<Foe>],
    walls: &[Option<(BuildingId, Vec2)>],
) {
    let positions: Vec<Vec2> = battalions
        .iter()
        .flat_map(|battalion| battalion.soldiers.iter().map(|soldier| soldier.position))
        .collect();
    let crowd = Crowd::new(map, &positions);
    // Everyone reacts to where the others stood before this tick, so the order
    // in which they are handled makes no difference.
    let mut index = 0;
    for battalion in battalions {
        let passage = map.for_player(battalion.owner);
        let lineup = Lineup::of(passage, battalion);
        // A little faster than the formation, so that stragglers catch up.
        let hurry = battalion.stride() * Fx::ratio(5, 4);
        for slot in 0..battalion.soldiers.len() {
            let from = positions[index];
            // Those who are down stay there, and a charge doesn't stop for one enemy.
            if battalion.soldiers[slot].down > 0 {
                index += 1;
                continue;
            }
            let charging = battalion.soldiers[slot].momentum >= CHARGING;
            let foe = foes[index].filter(|_| battalion.may_fight() && !charging);
            let mut way = match (foe, walls[index]) {
                (Some(foe), _) => approach(foe.position - from, battalion.stats.reach),
                (None, Some((_, wall))) => approach(wall - from, battalion.stats.reach),
                (None, None) => {
                    let along = lineup.as_ref();
                    let along = along.and_then(|lineup| lineup.target(passage, slot, from));
                    along.unwrap_or_else(|| {
                        // Up to the battalion's middle if it is on a wall. There each
                        // finds their place.
                        let place = if lineup.is_some() {
                            battalion.position
                        } else {
                            place(passage, battalion, slot)
                        };
                        target(passage, battalion, place, from)
                    }) - from
                }
            };
            let mut push = crowd.push(index).clamped(battalion.stride());
            if charging {
                push = push * Fx::ratio(1, 4);
            }
            if foe.is_none()
                && walls[index].is_none()
                && push != Vec2::ZERO
                && way.length() < CLOSE_ENOUGH
            {
                // Near the slot, having room matters more than standing exactly on it.
                way = way * Fx::ratio(1, 10);
            }
            // Those left on a wall without a way to the others climb down.
            let climbs = map.is_on_wall(from) && !passage.connects(from, battalion.position);
            let to = slide(passage, from, way.clamped(hurry) + push, climbs);
            let stride = battalion.stride();
            let rides = battalion.stats.trample.is_some();
            let soldier = &mut battalion.soldiers[slot];
            soldier.position = to;
            if rides {
                soldier.momentum = momentum(soldier.momentum, to - from, stride);
            }
            index += 1;
        }
    }
}

/// Where a soldier's slot is on this ground. If there's no room, the formation
/// narrows towards its middle.
pub(crate) fn place(map: Passage, battalion: &Battalion, slot: usize) -> Vec2 {
    let middle = battalion.position;
    let offset = battalion.slot(slot) - middle;
    let right = battalion.facing.right();
    let sideways = right * offset.dot(right);
    [Fx::ONE, Fx::HALF, Fx::ratio(1, 4), Fx::ZERO]
        .into_iter()
        .map(|share| middle + offset - sideways * (Fx::ONE - share))
        .find(|&place| line_is_clear(map, middle, place))
        .unwrap_or(middle)
}

/// The way to walk to an enemy, stopping where blows land.
fn approach(way: Vec2, reach: Fx) -> Vec2 {
    let left = way.length() - reach * Fx::ratio(4, 5);
    if left > Fx::ZERO {
        way.normalized() * left
    } else {
        Vec2::ZERO
    }
}

/// The next point for a soldier to walk to.
fn target(map: Passage, battalion: &Battalion, place: Vec2, from: Vec2) -> Vec2 {
    if line_is_clear(map, from, place) {
        return place;
    }
    // Out of sight of the slot, so go the way the battalion went.
    battalion
        .route
        .as_ref()
        .and_then(|route| route.waypoint(map, from))
        .unwrap_or(place)
}

/// Takes a step, or as much of it as doesn't leave open ground. Nobody steps off a
/// wall, unless they have to climb down.
fn slide(map: Passage, from: Vec2, step: Vec2, climbs: bool) -> Vec2 {
    let here = Cell::containing(from);
    [
        step,
        Vec2::new(step.x, Fx::ZERO),
        Vec2::new(Fx::ZERO, step.y),
    ]
    .into_iter()
    .map(|step| from + step)
    .find(|&to| {
        let to = Cell::containing(to);
        map.passable(to) && (climbs || map.is_level(here, to))
    })
    .unwrap_or(from)
}

/// Finds who is near whom, by map cell.
pub(crate) struct Crowd<'a> {
    map: &'a Map,
    positions: &'a [Vec2],
    /// The first soldier in each cell, and the next in the same cell as each soldier.
    first: Vec<Option<u32>>,
    next: Vec<Option<u32>>,
}

impl<'a> Crowd<'a> {
    pub(crate) fn new(map: &'a Map, positions: &'a [Vec2]) -> Self {
        let mut first = vec![None; (map.width() * map.height()) as usize];
        let mut next = vec![None; positions.len()];
        for (i, &position) in positions.iter().enumerate() {
            let cell = Cell::containing(position);
            if map.contains(cell) {
                let first = &mut first[(cell.y * map.width() + cell.x) as usize];
                next[i] = first.replace(i as u32);
            }
        }
        Self {
            map,
            positions,
            first,
            next,
        }
    }

    /// Everyone in the cells within a distance, and so everyone within it.
    pub(crate) fn near(&self, from: Vec2, distance: Fx) -> impl Iterator<Item = usize> + '_ {
        let middle = Cell::containing(from);
        let cells = (distance / Fx::from_int(CELL_SIZE)).floor() + 1;
        (-cells..=cells)
            .flat_map(move |y| (-cells..=cells).map(move |x| (x, y)))
            .map(move |(x, y)| Cell::new(middle.x + x, middle.y + y))
            .filter(|&cell| self.map.contains(cell))
            .flat_map(|cell| {
                let first = self.first[(cell.y * self.map.width() + cell.x) as usize];
                std::iter::successors(first, |&i| self.next[i as usize])
            })
            .map(|i| i as usize)
    }

    /// How far, and which way, a soldier is pushed by those standing too close.
    fn push(&self, index: usize) -> Vec2 {
        let from = self.positions[index];
        let mut push = Vec2::ZERO;
        for i in self.near(from, ELBOW_ROOM) {
            if i == index {
                continue;
            }
            let apart = from - self.positions[i];
            let distance = apart.length();
            if distance >= ELBOW_ROOM {
                continue;
            }
            let away = if distance == Fx::ZERO {
                // On the same spot: one goes east, the other west.
                Vec2::from_ints(if index < i { -1 } else { 1 }, 0)
            } else {
                apart.normalized()
            };
            // Each of the two gives way by half.
            push += away * ((ELBOW_ROOM - distance) * Fx::HALF);
        }
        push
    }
}
