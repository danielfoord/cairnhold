//! Morale: battalions break and run before they are all dead, and may rally. Only in
//! matches with this rule.

use std::sync::Arc;

use crate::path::FlowField;
use crate::{Battalion, Cell, Destination, Fx, PlayerId, Sim, Stance, TICKS_PER_SECOND, Vec2};

/// What it costs to lose a whole battalion, spread over its soldiers. More than
/// most have, so they break before the end.
const LOSSES: Fx = Fx::from_int(150);
/// What being hit from the side or behind costs, for each time the damage that
/// kills a whole battalion and for each part that the side adds to a blow.
const SURPRISE: Fx = Fx::from_int(200);
/// Ticks without harm before morale comes back.
pub(crate) const CALM: u32 = 5 * TICKS_PER_SECOND;
/// Morale regained in a second.
const REGAIN: Fx = Fx::from_int(5);
/// The part of its full morale at which a routed battalion rallies.
const RALLY: Fx = Fx::ratio(2, 5);
/// Metres within which enemies keep a routed battalion running.
const FEAR: Fx = Fx::from_int(35);
/// Metres that it looks ahead for somewhere to run.
const FLIGHT: Fx = Fx::from_int(30);
/// Ticks between looks for a better way to run.
const NEW_WAY: u64 = 20;

impl Battalion {
    /// From 0 to what its stats say.
    pub fn morale(&self) -> Fx {
        self.morale
    }

    /// Whether it is running away. It takes no orders until it rallies.
    pub fn is_routed(&self) -> bool {
        self.routed
    }

    /// Harm done to one of its soldiers. `side` is what the direction of the blow
    /// multiplies its damage by.
    pub(crate) fn shaken(&mut self, dealt: Fx, side: Fx) {
        self.calm = 0;
        let part = dealt / (self.stats.health * Fx::from_int(self.stats.soldiers as i32));
        self.shock += SURPRISE * part * (side - Fx::ONE);
    }

    pub(crate) fn mourn(&mut self, dead: usize) {
        let part = Fx::ratio(dead as i32, self.stats.soldiers as i32);
        self.shock += LOSSES * part;
    }
}

impl Sim {
    /// Settles what the tick did to everyone's morale.
    pub(crate) fn feel(&mut self) {
        if !self.house_rules.morale {
            for battalion in &mut self.battalions {
                battalion.shock = Fx::ZERO;
                battalion.calm += 1;
            }
            return;
        }
        let leaders: Vec<(PlayerId, Vec2, Fx)> = self
            .battalions
            .iter()
            .filter(|b| !b.routed)
            .filter_map(|b| Some((b.owner, b.position, b.stats.inspires?)))
            .collect();
        let standing: Vec<(PlayerId, Vec2)> = self
            .battalions
            .iter()
            .filter(|b| !b.routed)
            .map(|b| (b.owner, b.position))
            .collect();
        for battalion in &mut self.battalions {
            // An engine is worked until nobody is left, and builders just work.
            if battalion.stats.crewed || battalion.stats.builds {
                continue;
            }
            let at = battalion.position;
            let inspired = leaders.iter().any(|&(owner, leader, radius)| {
                owner == battalion.owner && (leader - at).length() <= radius
            });
            let full = battalion.full_morale();
            let shock = std::mem::take(&mut battalion.shock);
            let shock = if inspired { shock * Fx::HALF } else { shock };
            let steady = battalion.led.is_some_and(|led| led.steady);
            let holds = steady && battalion.stance == Stance::Hold;
            let shock = if holds { Fx::ZERO } else { shock };
            battalion.morale = (battalion.morale - shock).max(Fx::ZERO);
            battalion.calm += 1;

            let afraid = battalion.routed
                && standing.iter().any(|&(owner, enemy)| {
                    owner != battalion.owner && (enemy - at).length() <= FEAR
                });
            if battalion.calm > CALM && !afraid {
                let regain = REGAIN / Fx::from_int(TICKS_PER_SECOND as i32);
                let regain = if inspired { regain + regain } else { regain };
                battalion.morale = (battalion.morale + regain).min(full);
            }
            if !battalion.routed && battalion.morale == Fx::ZERO {
                battalion.stop();
                battalion.march = None;
                battalion.siege = None;
                battalion.told = false;
                battalion.routed = true;
            } else if battalion.routed && battalion.morale >= full * RALLY {
                battalion.stop();
                battalion.post = battalion.position;
                battalion.routed = false;
            }
        }
    }

    /// Sends routed battalions away from their enemies.
    pub(crate) fn flee(&mut self) {
        let standing: Vec<(PlayerId, Vec2)> = self
            .battalions
            .iter()
            .filter(|b| !b.routed)
            .map(|b| (b.owner, b.position))
            .collect();
        for battalion in &mut self.battalions {
            let due = battalion.destination.is_none() || battalion.is_turn(self.tick, NEW_WAY);
            if !battalion.routed || !due {
                continue;
            }
            let at = battalion.position;
            // Away from all of them, and most of all from the nearest.
            let mut away = Vec2::ZERO;
            for &(owner, enemy) in &standing {
                let way = at - enemy;
                let distance = way.length().max(Fx::ONE);
                if owner != battalion.owner && distance <= FEAR {
                    away += way.normalized() * (FEAR / distance);
                }
            }
            if away == Vec2::ZERO {
                battalion.stop();
                continue;
            }
            let size = self.map.size();
            let to = at + away.normalized() * FLIGHT;
            let edge = Fx::from_int(2);
            let to = Vec2::new(
                to.x.clamp(edge, size.x - edge),
                to.y.clamp(edge, size.y - edge),
            );
            let map = self.map.for_battalion(battalion);
            let to = map.nearest_open_point(to, at);
            battalion.route = Some(Arc::new(FlowField::new(map, Cell::containing(to))));
            battalion.destination = Some(Destination {
                at: to,
                facing: None,
            });
        }
    }
}
