//! Fighting hand to hand: who fights whom, and what each blow does.

use std::sync::Arc;

use crate::battalion::{March, Poisoned};
use crate::hero::ticks;
use crate::path::{FlowField, line_is_clear};
use crate::sight::sees;
use crate::steering::Crowd;
use crate::{
    Attack, Battalion, BattalionId, BuildingId, Cell, DamageType, Destination, Fx, Map, Passage,
    PlayerId, Poison, Sim, Stance, TICKS_PER_SECOND, Vec2,
};

/// Metres within which a soldier goes for an enemy, and archers no longer shoot.
pub const ENGAGE: Fx = Fx::from_int(4);
/// Metres from its post within which a defending battalion goes for an enemy one.
const NOTICE: Fx = Fx::from_int(18);
/// The same, for one that pursues.
const PURSUE: Fx = Fx::from_int(40);
/// Metres farther than it noticed an enemy at which a defender lets it go.
const GIVE_UP: Fx = Fx::from_int(8);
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
    let way = map.for_fighters();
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
        line_is_clear(way, from, position).then_some(Foe {
            place: places[nearest.1],
            position,
        })
    };
    (0..places.len()).map(find).collect()
}

/// The cosine of the angle from the front at which a narrow back begins: 135 degrees.
const BACK: Fx = Fx::ratio(-7071, 10_000);

impl Battalion {
    /// Whether something comes at it from behind.
    pub(crate) fn is_behind(&self, facing: Vec2, towards_attacker: Vec2) -> bool {
        let back = if self.stats.wide_back { Fx::ZERO } else { BACK };
        facing.dot(towards_attacker.normalized()) < back
    }

    /// How much more it takes from behind, with what the weapon does more there in percent.
    pub(crate) fn behind(&self, weapon: u32) -> Fx {
        let part = |more: u32| Fx::ratio(100 + more as i32, 100);
        part(weapon) * part(self.stats.armour.from_behind())
    }
}

/// What a battalion knows of another.
struct Seen {
    id: BattalionId,
    owner: PlayerId,
    at: Vec2,
    rides: bool,
}

/// A way around obstacles, if there are any.
pub(crate) fn route(map: Passage, from: Vec2, to: Vec2) -> Option<Arc<FlowField>> {
    (!line_is_clear(map, from, to)).then(|| Arc::new(FlowField::new(map, Cell::containing(to))))
}

impl Battalion {
    /// A little less than the range, so that the last rank reaches too. Zero for
    /// those who don't shoot.
    pub(crate) fn shooting_distance(&self) -> Fx {
        self.stats
            .ranged
            .map_or(Fx::ZERO, |ranged| ranged.range * Fx::ratio(9, 10))
    }

    /// The nearest enemy that its stance lets it go after.
    fn notices<'a>(&self, seen: &'a [Seen], in_sight: impl Fn(&Seen) -> bool) -> Option<&'a Seen> {
        let shooting = self.shooting_distance();
        let (center, notice) = match self.stance {
            Stance::Hold => (self.position, shooting),
            Stance::Defend => (self.post, NOTICE.max(shooting)),
            Stance::Pursue => (self.position, PURSUE.max(shooting)),
        };
        seen.iter()
            .filter(|enemy| enemy.owner != self.owner)
            .filter(|enemy| (enemy.at - center).length() <= notice)
            .filter(|enemy| in_sight(enemy))
            .min_by_key(|enemy| ((enemy.at - self.position).length(), enemy.id))
    }

    /// Whether an enemy that it chose itself is still worth going after.
    fn minds(&self, enemy: Vec2) -> bool {
        let shooting = self.shooting_distance();
        match self.stance {
            Stance::Hold => (enemy - self.position).length() <= shooting,
            Stance::Defend => (enemy - self.post).length() <= NOTICE.max(shooting) + GIVE_UP,
            Stance::Pursue => true,
        }
    }

    /// After a fight: on with an attack-move, or back to its post.
    fn stand_down(&mut self, map: Passage) {
        self.stop();
        if let Some(march) = self.march.take() {
            self.resume(March {
                route: route(map, self.position, march.to.at).or(march.route),
                ..march
            });
        } else if self.stance == Stance::Defend && !self.told {
            self.resume(March {
                to: Destination {
                    at: self.post,
                    facing: Some(self.facing),
                },
                route: route(map, self.position, self.post),
            });
        }
    }

    /// Its post is wherever it is, except on the way back to it.
    fn keep_post(&mut self) {
        if self.destination.is_none() {
            self.march = None;
        }
        if self
            .march
            .as_ref()
            .is_none_or(|march| march.to.at != self.post)
        {
            self.post = self.position;
        }
    }
}

impl Sim {
    /// Finds enemies for battalions that may go after one, and sends them there.
    pub(crate) fn chase(&mut self) {
        let seen: Vec<Seen> = self
            .battalions
            .iter()
            .map(|b| Seen {
                id: b.id,
                owner: b.owner,
                at: b.position,
                // With bows out they won't charge, and must be caught.
                rides: b.stats.trample.is_some() && b.stats.ranged.is_none(),
            })
            .collect();
        let (map, tick, players) = (&self.map, self.tick, &self.players);
        for battalion in &mut self.battalions {
            // Builders don't fight, rams are only for buildings, and other engines go on with
            // one they were told to attack.
            let is_busy = battalion.stats.ranged.is_none() || battalion.siege.is_some();
            if battalion.stats.builds || battalion.stats.crewed && is_busy {
                battalion.target = None;
                continue;
            }
            if battalion.routed {
                continue;
            }
            // Told to go somewhere without stopping for a fight.
            if battalion.target.is_none()
                && battalion.destination.is_some()
                && battalion.march.is_none()
            {
                battalion.post = battalion.position;
                continue;
            }
            let owner = battalion.owner;
            let way = map.for_battalion(battalion);
            let in_sight = |enemy: &Seen| sees(players, map, owner, enemy.at);
            // Not those behind a wall, unless it can shoot them from here.
            let (from, shooting) = (battalion.position, battalion.shoots_from(map));
            // Nor does it come down from a wall, unless it is told to pursue.
            let stays = map.is_on_wall(from) && battalion.stance != Stance::Pursue;
            let too_near = match battalion.stats.ranged {
                Some(ranged) if battalion.stats.crewed => ranged.min_range,
                _ => Fx::ZERO,
            };
            let in_reach = |enemy: &Seen| {
                if (enemy.at - from).length() < too_near {
                    return false;
                }
                (enemy.at - from).length() <= shooting
                    || way.connects(from, enemy.at) && (!stays || map.is_on_wall(enemy.at))
            };
            let had_target = battalion.target.is_some();
            let mut target = battalion
                .target
                .and_then(|id| seen.iter().find(|enemy| enemy.id == id))
                .filter(|enemy| in_sight(enemy))
                .filter(|enemy| battalion.told || battalion.minds(enemy.at) && in_reach(enemy));
            if target.is_none() {
                if had_target {
                    battalion.stand_down(way);
                }
                battalion.keep_post();
                target = battalion.notices(&seen, |enemy| in_sight(enemy) && in_reach(enemy));
                battalion.told = false;
            }
            let Some(&Seen { id, at, rides, .. }) = target else {
                continue;
            };
            battalion.target = Some(id);
            if battalion.volley.as_ref().is_some_and(|v| v.begun.is_some()) {
                battalion.hold(at - from);
                continue;
            }
            if battalion.fighting * 3 >= battalion.soldiers.len() && !battalion.is_charging() {
                // Enough are fighting: hold the line.
                battalion.destination = None;
                continue;
            }
            let toward = at - from;
            if battalion.stats.braces && rides && !battalion.told {
                // Better to let riders come than to be caught on the move.
                battalion.hold(toward);
                continue;
            }
            let least = battalion.stats.ranged.map_or(Fx::ZERO, |r| r.min_range);
            let can_wait = battalion.stats.crewed || toward.length() >= least;
            if battalion.stats.ranged.is_some() && toward.length() <= shooting && can_wait {
                battalion.hold(toward);
                continue;
            }
            let at = way.nearest_open_point(at, from);
            battalion.destination = Some(Destination { at, facing: None });
            if battalion.route.is_none() || battalion.is_turn(tick, NEW_ROUTE) {
                battalion.route = route(way, battalion.position, at);
            }
        }
    }

    /// Everyone who has an enemy in reach and is ready strikes.
    pub(crate) fn strike(&mut self, foes: &[Option<Foe>], walls: &[Option<(BuildingId, Vec2)>]) {
        let mut knocks: Vec<(BuildingId, Attack, BattalionId)> = Vec::new();
        let mut blows: Vec<(Place, Attack, Vec2, Vec2, BattalionId)> = Vec::new();
        let sides: Vec<(Vec2, Vec<Vec2>)> = self
            .battalions
            .iter()
            .map(|b| (b.facing, b.soldiers.iter().map(|s| s.position).collect()))
            .collect();
        let mut foes = foes.iter();
        let mut walls = walls.iter();
        for battalion in &mut self.battalions {
            battalion.fighting = 0;
            let stats = &battalion.stats;
            let wait = (stats.attack_every * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32;
            for soldier in &mut battalion.soldiers {
                soldier.ready_in = soldier.ready_in.saturating_sub(1);
                soldier.foe = None;
                soldier.struck = false;
                let foe = foes.next().copied().flatten();
                let wall = walls.next().copied().flatten();
                if soldier.down > 0 {
                    soldier.down -= 1;
                    continue;
                }
                if stats.builds {
                    // The blows of a hammer.
                    soldier.foe = battalion.at_work;
                    if soldier.foe.is_some() && soldier.ready_in == 0 {
                        soldier.struck = true;
                        soldier.ready_in = wait;
                    }
                    continue;
                }
                let Some(foe) = foe.filter(|_| !battalion.routed && !stats.crewed) else {
                    if let Some((building, point)) = wall {
                        let way = point - soldier.position;
                        soldier.foe = Some(way);
                        if soldier.ready_in == 0 && way.length() <= stats.reach {
                            soldier.struck = true;
                            soldier.ready_in = wait + self.rng.below(5);
                            let part = Fx::ratio(stats.against.buildings as i32, 100);
                            knocks.push((building, stats.attack.times(part), battalion.id));
                        }
                    }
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
                let attack = stats.attack.times(self.map.damage_from(soldier.position));
                blows.push((foe.place, attack, *facing, away, battalion.id));
            }
        }
        for (place, attack, facing, away, by) in blows {
            let struck = &self.battalions[place.battalion];
            let id = struck.id;
            let by_stats = self.battalion(by).map(|b| &b.stats);
            let against = by_stats.map(|stats| stats.against).unwrap_or_default();
            let part = against.part(&struck.stats);
            let side = if struck.is_behind(facing, away) {
                struck.behind(by_stats.map_or(0, |stats| stats.from_behind))
            } else {
                Fx::ONE
            };
            self.hurt_from(id, place.slot, attack.times(part), side, Some(by));
            if let Some(poison) = self.battalion(by).and_then(|b| b.stats.poison) {
                self.poison(id, place.slot, poison, by);
            }
        }
        for (building, attack, by) in knocks {
            self.batter(building, attack, by);
        }
    }
}

/// The name of the time until a battalion can poison its blades again.
const VENOM: &str = "venom";

impl Battalion {
    /// Whether they can put poison on their blades now. None if they never can.
    pub fn can_poison(&self) -> Option<bool> {
        self.stats.venom?;
        Some(!self.reloads.contains_key(VENOM))
    }

    pub(crate) fn poison_blades(&mut self) {
        let (Some(venom), Some(true)) = (self.stats.venom, self.can_poison()) else {
            return;
        };
        let mut poison = venom.poison;
        if self.has_better_weapons() {
            poison.seconds = venom.longer;
        }
        self.venomous = Some((ticks(venom.lasts), self.stats.reach));
        self.stats.poison = Some(poison);
        self.stats.reach = venom.reach;
        self.reloads.insert(VENOM.into(), ticks(venom.reload));
    }

    /// The poison on their blades wears off.
    pub(crate) fn dry(&mut self) {
        let Some((left, reach)) = &mut self.venomous else {
            return;
        };
        *left -= 1;
        if *left == 0 {
            self.stats.reach = *reach;
            self.stats.poison = None;
            self.venomous = None;
        }
    }
}

impl Sim {
    /// Leaves poison in someone whom a battalion hit, and in those of their side who
    /// stand near enough.
    pub(crate) fn poison(&mut self, id: BattalionId, slot: usize, poison: Poison, by: BattalionId) {
        let poisoned = Some(Poisoned {
            damage: poison.damage,
            ticks_left: ticks(poison.seconds),
            by,
        });
        let Ok(index) = self.battalions.binary_search_by_key(&id, |b| b.id) else {
            return;
        };
        let hit = &mut self.battalions[index];
        let owner = hit.owner;
        let Some(soldier) = hit.soldiers.get_mut(slot) else {
            return;
        };
        soldier.poisoned = poisoned;
        let at = soldier.position;
        if poison.spread == Fx::ZERO {
            return;
        }
        for battalion in self.battalions.iter_mut().filter(|b| b.owner == owner) {
            for soldier in &mut battalion.soldiers {
                if (soldier.position - at).length() <= poison.spread {
                    soldier.poisoned = poisoned;
                }
            }
        }
    }

    /// Poison takes health once a second.
    pub(crate) fn sicken(&mut self) {
        let mut harm = Vec::new();
        for battalion in &mut self.battalions {
            for (slot, soldier) in battalion.soldiers.iter_mut().enumerate() {
                let Some(poisoned) = &mut soldier.poisoned else {
                    continue;
                };
                poisoned.ticks_left -= 1;
                if poisoned.ticks_left.is_multiple_of(TICKS_PER_SECOND) {
                    harm.push((battalion.id, slot, *poisoned));
                }
                if poisoned.ticks_left == 0 {
                    soldier.poisoned = None;
                }
            }
        }
        for (id, slot, poisoned) in harm {
            let (damage, kind) = (poisoned.damage, DamageType::Poison);
            self.hurt_from(
                id,
                slot,
                Attack { damage, kind },
                Fx::ONE,
                Some(poisoned.by),
            );
        }
    }
}
