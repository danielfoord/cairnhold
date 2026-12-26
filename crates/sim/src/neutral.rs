//! What belongs to nobody at first: outposts that players take from each other, and
//! lairs whose guards keep a treasure.

use serde::Deserialize;

use crate::{Building, BuildingId, Fx, PlayerId, Sim, Soldier, TICKS_PER_SECOND, Vec2};

/// Metres from a chest at which a soldier picks it up.
const PICK_UP: Fx = Fx::from_int(2);
/// Metres from the middle of a lair to the chests it leaves.
const SPREAD: i32 = 6;
/// Where they lie, in tenths of that.
const PLACES: [(i32, i32); 8] = [
    (7, 7),
    (-7, -7),
    (7, -7),
    (-7, 7),
    (10, 0),
    (-10, 0),
    (0, 10),
    (0, -10),
];

impl PlayerId {
    /// The owner of lairs, their guards, and outposts that nobody has taken.
    pub const NOBODY: Self = Self(u8::MAX);
}

/// How an outpost is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outpost {
    /// Metres from its edge at which battalions count.
    pub range: Fx,
    /// Seconds that one side must be there without another.
    pub seconds: Fx,
}

/// Who keeps a lair, and what they keep.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lair {
    /// A battalion, by its name in the data.
    pub guards: String,
    /// Seconds until a fallen guard is replaced.
    pub replace: Fx,
    pub chests: u32,
    /// Money in each chest.
    pub worth: u32,
}

/// Someone who is taking an outpost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hold {
    pub by: PlayerId,
    pub(crate) ticks: u32,
}

/// Money on the ground, for whoever gets there first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Chest {
    pub id: u32,
    pub at: Vec2,
    pub worth: u32,
}

fn ticks(seconds: Fx) -> u32 {
    (seconds * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32
}

impl Outpost {
    pub(crate) fn check(&self) -> bool {
        self.range > Fx::ZERO && ticks(self.seconds) > 0
    }
}

impl Lair {
    pub(crate) fn check(&self) -> bool {
        ticks(self.replace) > 0 && self.chests as usize <= PLACES.len()
    }
}

impl Building {
    /// Who is taking it, and how far they are from 0 to 1.
    pub fn taken_by(&self) -> Option<(PlayerId, Fx)> {
        let (hold, outpost) = (self.hold?, self.stats.outpost?);
        let whole = ticks(outpost.seconds).max(1);
        let part = Fx::ratio(hold.ticks.min(whole) as i32, whole as i32);
        Some((hold.by, part))
    }

    /// Whether it is an outpost that nobody has. Those can't be attacked, only taken.
    pub fn is_free(&self) -> bool {
        self.stats.outpost.is_some() && self.owner == PlayerId::NOBODY
    }

    /// Makes a fallen outpost nobody's. It goes up again by itself.
    fn start_again(&mut self) {
        self.owner = PlayerId::NOBODY;
        self.built = 0;
        self.health = Self::STARTING_HEALTH;
        self.unhurt = true;
        self.repairing = false;
        self.earned_for = 0;
        self.hold = None;
    }
}

impl Sim {
    pub fn chests(&self) -> &[Chest] {
        &self.chests
    }

    /// Counts how long players have been alone at outposts, and hands them over.
    pub(crate) fn take_outposts(&mut self) {
        for building in &mut self.buildings {
            let Some(outpost) = building.stats.outpost.filter(|_| building.is_finished()) else {
                continue;
            };
            // Engines and builders can't take one, nor can those who run away.
            let near = self.battalions.iter().filter(|b| {
                let distance = building.site.distance(building.stats.size, b.position);
                !b.routed && !b.stats.crewed && !b.stats.builds && distance <= outpost.range
            });
            let mut there: Vec<PlayerId> = near.map(|b| b.owner).collect();
            there.sort_unstable();
            there.dedup();
            building.hold = match there[..] {
                [by] if by != building.owner && by != PlayerId::NOBODY => {
                    let before = building.hold.filter(|hold| hold.by == by);
                    let ticks = before.map_or(0, |hold| hold.ticks) + 1;
                    Some(Hold { by, ticks })
                }
                // While they fight for it, nobody gets nearer.
                [_, _, ..] if !there.contains(&building.owner) => building.hold,
                _ => None,
            };
            if let Some(hold) = building.hold
                && hold.ticks >= ticks(outpost.seconds)
            {
                building.owner = hold.by;
                building.hold = None;
                building.repairing = false;
                building.earned_for = 0;
            }
        }
    }

    /// Replaces guards who have fallen, one at a time.
    pub(crate) fn guard_lairs(&mut self) {
        for index in 0..self.buildings.len() {
            let building = &self.buildings[index];
            let Some(lair) = &building.stats.lair else {
                continue;
            };
            let Some(stats) = self.data.battalions.get(&lair.guards).cloned() else {
                continue;
            };
            let wait = ticks(lair.replace);
            let (door, facing) = (
                building.site.door(building.stats.size),
                building.site.facing(),
            );
            let guards = building.guards.filter(|&id| self.battalion(id).is_some());
            let first = building.guards.is_none();
            let there = guards.and_then(|id| self.battalion(id));
            if there.is_some_and(|b| b.soldiers.len() >= stats.soldiers as usize) {
                self.buildings[index].guard_in = wait;
                continue;
            }
            let left = building.guard_in.saturating_sub(1);
            self.buildings[index].guard_in = left;
            if left > 0 && !first {
                continue;
            }
            self.buildings[index].guard_in = wait;
            let Some(place) = guards.and_then(|id| self.place_of(id)) else {
                let post = door + facing * Fx::from_int(3);
                let id = self.spawn(PlayerId::NOBODY, &stats, post, facing);
                self.buildings[index].guards = Some(id);
                if !first && let Some(place) = self.place_of(id) {
                    self.battalions[place].soldiers.truncate(1);
                }
                continue;
            };
            let at = self.map.nearest_open_point(door);
            let soldier = Soldier::new(self.next_soldier, at, stats.health);
            self.next_soldier += 1;
            self.battalions[place].soldiers.push(soldier);
        }
    }

    fn place_of(&self, id: crate::BattalionId) -> Option<usize> {
        self.battalions.binary_search_by_key(&id, |b| b.id).ok()
    }

    /// Puts outposts among the fallen buildings back up, and takes them off the list.
    pub(crate) fn spare_outposts(&mut self, fallen: &mut Vec<BuildingId>) {
        for building in &mut self.buildings {
            if building.stats.outpost.is_some() && fallen.contains(&building.id) {
                building.start_again();
                fallen.retain(|&id| id != building.id);
            }
        }
    }

    /// The treasures of lairs among the fallen buildings: where, how many, and what
    /// each is worth.
    pub(crate) fn treasures(&self, fallen: &[BuildingId]) -> Vec<(Vec2, u32, u32)> {
        let gone = self.buildings.iter().filter(|b| fallen.contains(&b.id));
        gone.filter_map(|b| {
            let lair = b.stats.lair.as_ref()?;
            Some((b.site.middle(b.stats.size), lair.chests, lair.worth))
        })
        .collect()
    }

    /// Leaves chests where a lair was.
    pub(crate) fn leave_chests(&mut self, (middle, count, worth): (Vec2, u32, u32)) {
        for &(x, y) in PLACES.iter().take(count as usize) {
            let out = |tenths: i32| Fx::ratio(tenths * SPREAD, 10);
            let at = middle + Vec2::new(out(x), out(y));
            let at = self.map.nearest_open_point(at);
            let id = self.next_chest;
            self.next_chest += 1;
            self.chests.push(Chest { id, at, worth });
        }
    }

    /// Gives chests to players whose soldiers reach them.
    pub(crate) fn pick_up(&mut self) {
        let (battalions, players) = (&self.battalions, &mut self.players);
        self.chests.retain(|chest| {
            let finder = battalions.iter().find(|b| {
                let reaches = |s: &Soldier| (s.position - chest.at).length() <= PICK_UP;
                players.contains_key(&b.owner) && b.soldiers.iter().any(reaches)
            });
            let player = finder.and_then(|b| players.get_mut(&b.owner));
            match player {
                Some(player) => {
                    player.money += chest.worth;
                    player.tally.earned += chest.worth;
                    false
                }
                None => true,
            }
        });
    }
}
