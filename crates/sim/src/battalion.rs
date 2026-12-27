//! Battalions: the units a player commands, made of soldiers in formation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::path::{FlowField, line_is_clear};
use crate::upgrades::Fitting;
use crate::{BattalionStats, BuildingId, Fx, Led, Passage, PlayerId, TICKS_PER_SECOND, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BattalionId(pub u32);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Soldier {
    /// Unique in the match. Their slot can change, but this doesn't.
    pub id: u32,
    pub position: Vec2,
    pub health: Fx,
    /// The way to the enemy they are fighting.
    pub foe: Option<Vec2>,
    /// Ticks until they can strike again.
    pub(crate) ready_in: u32,
    pub(crate) struck: bool,
    /// Of a rider, from 0 to 1.
    pub(crate) momentum: Fx,
    /// Ticks until they are up again after being run down.
    pub(crate) down: u32,
    pub(crate) poisoned: Option<Poisoned>,
}

/// Poison at work in a soldier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Poisoned {
    /// Health it takes each second, before armour.
    pub damage: Fx,
    pub ticks_left: u32,
    pub by: BattalionId,
}

/// Poisoned shots at an enemy.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Aimed {
    pub at: BattalionId,
    /// Once they are near enough: the soldiers who still have to shoot, with the tick on
    /// which they do, and the tick on which all are done.
    pub begun: Option<(Vec<(u32, u64)>, u64)>,
}

/// How a battalion reacts to enemies when it has no orders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stance {
    /// Stays where it is, and fights only what comes to it.
    Hold,
    /// Meets enemies that come near, then goes back to its post.
    #[default]
    Defend,
    /// Goes after enemies from farther away, and doesn't give up.
    Pursue,
}

/// Where a battalion has been told to go.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Destination {
    pub at: Vec2,
    /// Direction to face on arrival. Without one, it keeps facing the way it walked.
    pub facing: Option<Vec2>,
}

/// A way to somewhere that fights may interrupt.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct March {
    pub to: Destination,
    pub route: Option<Arc<FlowField>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Battalion {
    pub(crate) id: BattalionId,
    pub(crate) owner: PlayerId,
    pub(crate) stats: BattalionStats,
    /// The middle of the formation, which the soldiers follow.
    pub(crate) position: Vec2,
    /// Length one.
    pub(crate) facing: Vec2,
    /// The direction it is turning to face. Length one.
    heading: Vec2,
    pub(crate) destination: Option<Destination>,
    /// The enemy it is after.
    pub(crate) target: Option<BattalionId>,
    /// Whether it was told to go after that enemy, and so doesn't give up.
    pub(crate) told: bool,
    /// Whether they have put their blades away and use their bows.
    pub(crate) swapped: bool,
    /// While there is poison on their blades, the ticks left and their own reach.
    pub(crate) venomous: Option<(u32, Fx)>,
    /// Poisoned shots that it was told to take.
    pub(crate) volley: Option<Aimed>,
    pub(crate) stance: Stance,
    /// Whether it is in a swarm that makes it stronger.
    pub(crate) swarms: bool,
    /// Where it returns to after defending itself.
    pub(crate) post: Vec2,
    /// Where to go on to after a fight, for an attack-move.
    pub(crate) march: Option<March>,
    /// By their names in the data.
    pub(crate) upgrades: BTreeSet<String>,
    /// Upgrades on their way. The first is being worked on.
    pub(crate) fittings: Vec<Fitting>,
    /// The enemy building that it was told to attack.
    pub(crate) siege: Option<BuildingId>,
    /// For builders: what they were told to put up or repair, the way to it while they
    /// are at it, and the ticks that they have had nothing to do.
    pub(crate) work: Option<BuildingId>,
    pub(crate) at_work: Option<Vec2>,
    pub(crate) idle: u32,
    pub(crate) morale: Fx,
    /// Morale lost in this tick, until it is settled.
    pub(crate) shock: Fx,
    /// Ticks since anyone was hurt.
    pub(crate) calm: u32,
    pub(crate) routed: bool,
    pub(crate) experience: Fx,
    pub(crate) rank: usize,
    pub(crate) led: Option<Led>,
    /// What the fallen nearby add to the damage it does, in percent.
    pub(crate) fed: u32,
    /// Ticks until it is gone, if it was called for a while.
    pub(crate) fades: Option<u32>,
    /// Ticks until each ability that a hero used can be used again.
    pub(crate) reloads: BTreeMap<String, u32>,
    /// Ticks until the next replacement.
    pub(crate) replace_in: u32,
    /// How many of its soldiers had an enemy near them in the last tick.
    pub(crate) fighting: usize,
    /// The way to the last order's goal, shared by all battalions in that order.
    pub(crate) route: Option<Arc<FlowField>>,
    /// For engines: ticks until it can strike or shoot again, and how many it waits in
    /// all.
    pub(crate) reload: (u32, u32),
    /// A soldier's place in this list is their slot in the formation.
    pub(crate) soldiers: Vec<Soldier>,
}

impl Soldier {
    pub(crate) fn new(id: u32, position: Vec2, health: Fx) -> Self {
        Self {
            id,
            position,
            health,
            foe: None,
            ready_in: 0,
            struck: false,
            momentum: Fx::ZERO,
            down: 0,
            poisoned: None,
        }
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_some()
    }

    /// Whether they were knocked down or cower. They do nothing until they are up.
    pub fn is_down(&self) -> bool {
        self.down > 0
    }

    /// Whether they struck a blow in the last tick.
    pub fn just_struck(&self) -> bool {
        self.struck
    }

    /// Ticks until they can strike again. With an enemy in reach, they do so then.
    pub fn ready_in(&self) -> u32 {
        self.ready_in
    }
}

impl Battalion {
    pub(crate) fn new(
        id: BattalionId,
        owner: PlayerId,
        stats: BattalionStats,
        position: Vec2,
        facing: Vec2,
        first_soldier: u32,
    ) -> Self {
        let mut battalion = Self {
            id,
            owner,
            position,
            facing: direction_or_north(facing),
            heading: direction_or_north(facing),
            destination: None,
            target: None,
            told: false,
            swapped: false,
            venomous: None,
            volley: None,
            stance: Stance::default(),
            post: position,
            march: None,
            siege: None,
            work: None,
            at_work: None,
            idle: 0,
            upgrades: BTreeSet::new(),
            fittings: Vec::new(),
            morale: stats.morale,
            shock: Fx::ZERO,
            calm: 0,
            routed: false,
            experience: Fx::ZERO,
            rank: 0,
            led: None,
            swarms: false,
            fed: 0,
            fades: None,
            reloads: BTreeMap::new(),
            replace_in: 0,
            fighting: 0,
            route: None,
            reload: (0, 0),
            soldiers: Vec::new(),
            stats,
        };
        let count = battalion.stats.soldiers;
        battalion.soldiers = (0..count)
            .map(|slot| {
                let position = battalion.slot_of(slot, count);
                Soldier::new(first_soldier + slot, position, battalion.stats.health)
            })
            .collect();
        battalion
    }

    pub fn id(&self) -> BattalionId {
        self.id
    }

    pub fn owner(&self) -> PlayerId {
        self.owner
    }

    pub fn stats(&self) -> &BattalionStats {
        &self.stats
    }

    pub fn position(&self) -> Vec2 {
        self.position
    }

    pub fn facing(&self) -> Vec2 {
        self.facing
    }

    pub fn destination(&self) -> Option<Destination> {
        self.destination
    }

    pub fn soldiers(&self) -> &[Soldier] {
        &self.soldiers
    }

    /// Where the soldier in a slot should stand.
    pub fn slot(&self, slot: usize) -> Vec2 {
        self.slot_of(slot as u32, self.soldiers.len() as u32)
    }

    /// Slots fill from the front rank back, each rank from left to right. A rank
    /// that isn't full stands in the middle.
    fn slot_of(&self, slot: u32, count: u32) -> Vec2 {
        let files = self.stats.files;
        let (rank, file) = ((slot / files) as i32, (slot % files) as i32);
        let ranks = count.div_ceil(files) as i32;
        let in_rank = (count - rank as u32 * files).min(files) as i32;
        // Distances from the middle, in half spaces.
        let right = Fx::ratio(2 * file - (in_rank - 1), 2) * self.stats.spacing;
        let forward = Fx::ratio(ranks - 1 - 2 * rank, 2) * self.stats.spacing;
        self.position + self.facing.right() * right + self.facing * forward
    }

    /// Takes a soldier out. Someone from the last rank steps into the gap.
    fn remove_soldier(&mut self, slot: usize) {
        if slot < self.soldiers.len() {
            self.soldiers.swap_remove(slot);
        }
    }

    pub(crate) fn remove_dead(&mut self) {
        // From the back, so whoever fills a gap is known to be alive.
        for slot in (0..self.soldiers.len()).rev() {
            if self.soldiers[slot].health <= Fx::ZERO {
                self.remove_soldier(slot);
            }
        }
    }

    pub(crate) fn order(&mut self, destination: Destination, route: Arc<FlowField>) {
        self.siege = None;
        self.work = None;
        self.destination = Some(destination);
        self.route = Some(route);
        self.target = None;
        self.march = None;
    }

    /// Makes the move it was just told to do one that stops for enemies.
    pub(crate) fn engage_on_the_way(&mut self) {
        self.march = self.destination.map(|to| March {
            to,
            route: self.route.clone(),
        });
    }

    /// Goes on, or back to, where it was heading before a fight.
    pub(crate) fn resume(&mut self, march: March) {
        self.target = None;
        self.destination = Some(march.to);
        self.route = march.route.clone();
        self.march = Some(march);
    }

    /// Whether any of its soldiers has an enemy near them.
    pub fn fighting(&self) -> bool {
        self.fighting > 0
    }

    pub fn stance(&self) -> Stance {
        self.stance
    }

    pub(crate) fn attack(&mut self, target: BattalionId) {
        self.volley = None;
        self.siege = None;
        self.stop();
        self.target = Some(target);
        self.told = true;
        self.march = None;
    }

    /// Drops an attack.
    pub(crate) fn stop(&mut self) {
        self.destination = None;
        self.target = None;
        self.route = None;
    }

    /// Stands still and turns this way.
    pub(crate) fn hold(&mut self, facing: Vec2) {
        self.destination = None;
        if facing != Vec2::ZERO {
            self.heading = facing.normalized();
        }
    }

    pub fn target(&self) -> Option<BattalionId> {
        self.target
    }

    /// For engines: how much of the time since the last blow or shot has passed, from
    /// 0 to 1.
    pub fn readiness(&self) -> Fx {
        let (left, all) = self.reload;
        Fx::ONE - Fx::ratio(left as i32, all.max(1) as i32)
    }

    /// Whether its soldiers may leave their slots to fight.
    pub(crate) fn may_fight(&self) -> bool {
        !self.stats.crewed
            && !self.stats.builds
            && !self.routed
            && (self.target.is_some() || self.destination.is_none())
    }

    /// Metres walked in a tick.
    pub(crate) fn stride(&self) -> Fx {
        let stride = self.pace() / Fx::from_int(TICKS_PER_SECOND as i32);
        if self.routed {
            stride * Fx::ratio(6, 5)
        } else {
            stride
        }
    }

    /// Whether it is this battalion's turn for something that each does once in `every`
    /// ticks. They take turns, because all of them at once would hold up the game.
    pub(crate) fn is_turn(&self, tick: u64, every: u64) -> bool {
        (tick + u64::from(self.id.0)).is_multiple_of(every)
    }

    /// Moves the formation. The soldiers follow it separately.
    pub(crate) fn step(&mut self, map: Passage) {
        self.turn();
        let Some(destination) = self.destination else {
            return;
        };
        // Straight there once it's in view, and along the route until then.
        // Without stairs, they climb down where they are.
        let next =
            if line_is_clear(map, self.position, destination.at) || map.is_cut_off(self.position) {
                destination.at
            } else {
                self.route
                    .as_ref()
                    .and_then(|route| route.waypoint(map, self.position))
                    // The end of the route is as close as it can get.
                    .unwrap_or(self.position)
            };
        let way = next - self.position;
        let stride = if self.is_charging() {
            self.stride()
        } else if self.target.is_some() && self.fighting > 0 {
            // Press on, but let the first ranks fight.
            self.stride() * Fx::ratio(3, 10)
        } else if self.is_strung_out() {
            self.stride() * Fx::ratio(2, 5)
        } else {
            self.stride()
        };
        if next == destination.at && way.length() <= stride || way == Vec2::ZERO {
            self.position = next;
            self.heading = destination.facing.map_or(self.heading, direction_or_north);
            self.destination = None;
        } else {
            self.heading = way.normalized();
            self.position += way.clamped(stride);
        }
    }

    /// Whether the soldiers are, on average, far from their slots.
    fn is_strung_out(&self) -> bool {
        let limit = Fx::from_int(3 * self.soldiers.len() as i32);
        let total = (0..self.soldiers.len()).fold(Fx::ZERO, |total, slot| {
            total + (self.slot(slot) - self.soldiers[slot].position).length()
        });
        total > limit
    }

    fn turn(&mut self) {
        let ahead = self.facing.dot(self.heading);
        if ahead < Fx::ratio(-7, 10) {
            // Everyone turns on the spot, which makes the last rank the first.
            self.facing = Vec2::ZERO - self.facing;
            self.soldiers.reverse();
        } else if ahead > Fx::ratio(995, 1000) {
            self.facing = self.heading;
        } else {
            self.facing = (self.facing + self.heading * Fx::ratio(1, 5)).normalized();
        }
    }
}

fn direction_or_north(direction: Vec2) -> Vec2 {
    let direction = direction.normalized();
    if direction == Vec2::ZERO {
        Vec2::from_ints(0, 1)
    } else {
        direction
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Armour, Attack, Cell, DamageType, Faction, Map, steering};

    fn play(map: &Map, battalion: &mut Battalion, ticks: u32) {
        for _ in 0..ticks {
            battalion.step(map.for_player(battalion.owner));
            let foes = vec![None; battalion.soldiers.len()];
            steering::step(
                map,
                std::slice::from_mut(battalion),
                &foes,
                &vec![None; foes.len()],
            );
        }
    }

    fn battalion(soldiers: u32, files: u32) -> Battalion {
        let stats = BattalionStats {
            ranks: String::new(),
            levels: Vec::new(),
            bounty: 0,
            name: "Test".into(),
            faction: Faction::Valemark,
            cost: 100,
            train_time: Fx::from_int(20),
            command_points: 60,
            soldiers,
            files,
            spacing: Fx::from_int(2),
            speed: Fx::from_int(4),
            sight: Fx::from_int(40),
            health: Fx::from_int(10),
            armour: Armour::Soldier,
            attack: Attack {
                damage: Fx::from_int(5),
                kind: DamageType::Blade,
            },
            reach: Fx::ratio(3, 2),
            attack_every: Fx::ONE,
            poison: None,
            venom: None,
            volley: None,
            from_behind: 0,
            trample_behind: 0,
            wide_back: false,
            swarm: None,
            ranged: None,
            stowed: None,
            against: Default::default(),
            morale: Fx::from_int(100),
            inspires: None,
            trample: None,
            braces: false,
            revenge: Fx::ZERO,
            crewed: false,
            grounded: false,
            builds: false,
            hero: None,
            upgrades: Default::default(),
        };
        let (at, north) = (Vec2::from_ints(50, 50), Vec2::from_ints(0, 1));
        Battalion::new(BattalionId(0), PlayerId(0), stats, at, north, 0)
    }

    fn slots(battalion: &Battalion) -> Vec<Vec2> {
        (0..battalion.soldiers.len())
            .map(|slot| battalion.slot(slot))
            .collect()
    }

    #[test]
    fn battalions_take_turns() {
        let battalions: Vec<_> = (0..40)
            .map(|id| {
                let mut battalion = battalion(1, 1);
                battalion.id = BattalionId(id);
                battalion
            })
            .collect();
        let turns = |tick| battalions.iter().filter(move |b| b.is_turn(tick, 20));
        // Two in each tick, and everyone once in 20.
        assert!((100..120).all(|tick| turns(tick).count() == 2));
        let mut had: Vec<_> = (100..120).flat_map(turns).map(|b| b.id).collect();
        had.sort();
        assert!(had.iter().copied().eq((0..40).map(BattalionId)));
    }

    #[test]
    fn slots_fill_from_the_front_left() {
        let slots = slots(&battalion(4, 2));
        let expected = [(49, 51), (51, 51), (49, 49), (51, 49)];
        assert_eq!(slots, expected.map(|(x, y)| Vec2::from_ints(x, y)));
    }

    #[test]
    fn a_short_last_rank_stands_in_the_middle() {
        assert_eq!(battalion(4, 3).slot(3), Vec2::from_ints(50, 49));
    }

    #[test]
    fn slots_turn_with_the_formation() {
        let mut battalion = battalion(4, 2);
        battalion.facing = Vec2::from_ints(1, 0);
        // Facing east, the front left slot is to the north-east.
        assert_eq!(battalion.slot(0), Vec2::from_ints(51, 51));
        assert_eq!(battalion.slot(1), Vec2::from_ints(51, 49));
    }

    #[test]
    fn a_soldier_from_the_last_rank_fills_a_gap() {
        let map = Map::from_drawing(&["."; 40].map(|row| row.repeat(40)));
        let mut battalion = battalion(6, 3);
        let last = battalion.soldiers[5].clone();
        battalion.remove_soldier(0);
        assert_eq!(battalion.soldiers.len(), 5);
        assert_eq!(battalion.soldiers[0], last);
        play(&map, &mut battalion, 200);
        for (slot, soldier) in slots(&battalion).iter().zip(&battalion.soldiers) {
            assert_eq!(*slot, soldier.position);
        }
    }

    #[test]
    fn the_dead_leave_and_the_living_keep_their_health() {
        let mut battalion = battalion(6, 3);
        for (slot, health) in [(0, 0), (1, 4), (4, -3), (5, 0)] {
            battalion.soldiers[slot].health = Fx::from_int(health);
        }
        battalion.remove_dead();
        let mut left: Vec<_> = battalion
            .soldiers
            .iter()
            .map(|s| (s.id, s.health))
            .collect();
        left.sort();
        let ten = Fx::from_int(10);
        assert_eq!(left, [(1, Fx::from_int(4)), (2, ten), (3, ten)]);
    }

    #[test]
    fn turning_back_makes_the_last_rank_the_first() {
        let map = Map::from_drawing(&vec![".".repeat(60); 60]);
        let mut battalion = battalion(6, 3);
        let before = battalion.soldiers.clone();
        battalion.heading = Vec2::from_ints(0, -1);
        play(&map, &mut battalion, 1);
        assert_eq!(battalion.facing, battalion.heading);
        // Nobody has to walk anywhere.
        let mut after = battalion.soldiers.clone();
        after.reverse();
        assert_eq!(after, before);
    }

    #[test]
    fn arrives_in_formation_facing_the_right_way() {
        let map = Map::from_drawing(&["."; 40].map(|row| row.repeat(40)));
        let mut battalion = battalion(6, 3);
        let west = Vec2::from_ints(-1, 0);
        let destination = Destination {
            at: Vec2::from_ints(70, 60),
            facing: Some(west),
        };
        let goal = Cell::containing(destination.at);
        battalion.order(
            destination,
            Arc::new(FlowField::new(map.for_player(PlayerId(0)), goal)),
        );
        play(&map, &mut battalion, 400);
        assert_eq!(battalion.destination, None);
        assert_eq!(battalion.position, Vec2::from_ints(70, 60));
        assert_eq!(battalion.facing, west);
        for (slot, soldier) in slots(&battalion).iter().zip(&battalion.soldiers) {
            assert_eq!(*slot, soldier.position);
        }
    }
}
