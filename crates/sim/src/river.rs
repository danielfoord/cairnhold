//! The river floods and freezes, which shuts and opens ways across it. Only in matches
//! with this rule.

use serde::Deserialize;

use crate::tops::{DAZED, FALL};
use crate::{Cell, Fx, Ground, Sim, TICKS_PER_SECOND};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum River {
    /// One can wade through the fords.
    #[default]
    Calm,
    /// Nobody can cross.
    Flood,
    /// One can walk on it anywhere.
    Ice,
}

/// How long each state of the river lasts, in seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cycle {
    pub calm: u32,
    pub flood: u32,
    pub ice: u32,
    /// How long before a change it counts as near.
    pub warning: u32,
}

/// What the river does now and next. All players know it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forecast {
    pub now: River,
    pub next: River,
    /// Ticks until the change.
    pub left: u32,
    /// From 0 to 1 over the last seconds before the change.
    pub nearness: Fx,
}

impl Cycle {
    pub(crate) fn is_valid(&self) -> bool {
        self.warning > 0
            && [self.calm, self.flood, self.ice]
                .iter()
                .all(|t| *t > self.warning)
    }

    /// The river at a tick. It depends on nothing else.
    pub fn at(&self, tick: u64) -> Forecast {
        let states = [
            (River::Calm, self.calm),
            (River::Flood, self.flood),
            (River::Calm, self.calm),
            (River::Ice, self.ice),
        ];
        let ticks = |seconds: u32| u64::from(seconds * TICKS_PER_SECOND);
        let whole: u64 = states.iter().map(|(_, seconds)| ticks(*seconds)).sum();
        let mut since = tick % whole.max(1);
        let mut index = 0;
        while index < 3 && since >= ticks(states[index].1) {
            since -= ticks(states[index].1);
            index += 1;
        }
        let left = (ticks(states[index].1) - since) as u32;
        let warning = (self.warning * TICKS_PER_SECOND) as i32;
        Forecast {
            now: states[index].0,
            next: states[(index + 1) % 4].0,
            left,
            nearness: Fx::ONE - Fx::ratio((left as i32).min(warning), warning),
        }
    }
}

impl Sim {
    pub fn river(&self) -> Forecast {
        if !self.house_rules.floods {
            return Forecast {
                now: River::Calm,
                next: River::Calm,
                left: u32::MAX,
                nearness: Fx::ZERO,
            };
        }
        self.data.rules.river.at(self.tick)
    }

    /// Whether there is a river that ever changes.
    pub fn floods(&self) -> bool {
        self.house_rules.floods && self.map.has_river()
    }

    /// Changes the river when it is time, and what that does to those in it:
    ///
    /// - When the ice breaks, soldiers over deep water are lost. Those at a ford or on
    ///   land are not harmed.
    /// - When the flood comes, soldiers in a ford lose half of a soldier's full health.
    ///   They are washed onto the nearest land and are down for a moment.
    pub(crate) fn turn_river(&mut self) {
        let (before, now) = (self.map.river(), self.river().now);
        if before == now {
            return;
        }
        self.map.set_river(now);
        let map = &self.map;
        for battalion in &mut self.battalions {
            let cost = battalion.stats.health * FALL;
            for soldier in &mut battalion.soldiers {
                let cell = Cell::containing(soldier.position);
                if map.passable(cell) {
                    continue;
                }
                match (before, map.ground(cell)) {
                    (River::Ice, Ground::Water) => soldier.health = Fx::ZERO,
                    (_, Ground::Ford) => {
                        soldier.health -= cost;
                        soldier.down = DAZED;
                        // As they stood to each other, so that no two are in one place.
                        let within = soldier.position - cell.center();
                        let shore = Cell::containing(map.nearest_open_point(soldier.position));
                        soldier.position = shore.center() + within;
                    }
                    _ => {}
                }
            }
        }
        self.remove_dead();
        for battalion in &mut self.battalions {
            if !self.map.passable(Cell::containing(battalion.position)) {
                let with = battalion.soldiers[0].position;
                battalion.position = self.map.nearest_open_point(with);
            }
        }
        self.find_new_routes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CYCLE: Cycle = Cycle {
        calm: 10,
        flood: 5,
        ice: 6,
        warning: 4,
    };

    #[test]
    fn the_river_floods_and_freezes_in_turn() {
        let mut changes = Vec::new();
        let mut last = CYCLE.at(0);
        for tick in 1..=31 * 20 {
            let forecast = CYCLE.at(tick);
            if forecast.now != last.now {
                assert_eq!((forecast.now, last.left), (last.next, 1), "as forecast");
                changes.push((tick / 20, forecast.now));
            } else {
                assert_eq!(forecast.left + 1, last.left);
            }
            last = forecast;
        }
        let expected = [
            (10, River::Flood),
            (15, River::Calm),
            (25, River::Ice),
            (31, River::Calm),
        ];
        assert_eq!(changes, expected);
    }

    #[test]
    fn a_change_is_near_during_the_warning() {
        let near = |second: u64| CYCLE.at(second * 20).nearness;
        assert_eq!((near(0), near(6)), (Fx::ZERO, Fx::ZERO));
        assert_eq!(near(8), Fx::HALF);
        assert!(near(9) > Fx::HALF);
    }
}
