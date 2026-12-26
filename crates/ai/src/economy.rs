//! What to build, train and research, and in what order.

use cairnhold_sim::{
    BattalionStats, Building, BuildingStats, Command, Destination, Fx, Rally, TICKS_PER_SECOND,
    View,
};

use crate::{Ai, sites};

/// Ticks until it looks for a place again after finding none.
const LOOK_AGAIN: u64 = 15 * TICKS_PER_SECOND as u64;
/// Metres in front of the fortress where new battalions gather.
const MUSTER: Fx = Fx::from_int(24);

/// Battalions side by side where they gather, and metres from one to the next.
const ROW: i32 = 5;
const ROOM: Fx = Fx::from_int(14);

/// Something to have so many of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Goal {
    /// Buildings that earn from the land.
    Farms(usize),
    /// Kinds of buildings that train battalions, from the cheapest.
    Halls(usize),
    /// Battalions, with those in training.
    Army(usize),
    /// Upgrades that are researched.
    Research(usize),
}

/// The first one that isn't reached yet gets the money. Those after it only get some
/// if it is waiting for something else.
const PLAN: [Goal; 18] = [
    Goal::Farms(2),
    Goal::Halls(1),
    Goal::Army(3),
    Goal::Farms(4),
    Goal::Halls(2),
    Goal::Army(5),
    Goal::Farms(6),
    Goal::Army(7),
    Goal::Halls(3),
    Goal::Farms(8),
    Goal::Halls(4),
    Goal::Army(10),
    Goal::Research(1),
    Goal::Farms(10),
    Goal::Research(2),
    Goal::Army(16),
    Goal::Research(3),
    Goal::Farms(16),
];

/// What came of trying to reach a goal.
enum Step {
    Done,
    /// It needs this much more money than there is.
    Saving,
    /// It waits for something else, or can't be done.
    Waiting,
}

/// What the player owns, for one round of decisions.
pub(crate) struct Household<'a> {
    pub view: View<'a>,
    pub own: Vec<&'a Building>,
    /// The fortress, or whatever is left.
    pub home: &'a Building,
    /// What is left of the player's money.
    pub purse: u32,
}

/// Those who fight for the player and are paid for with money.
fn is_common(stats: &BattalionStats) -> bool {
    stats.hero.is_none() && !stats.crewed && !stats.grounded
}

impl<'a> Household<'a> {
    pub(crate) fn of(view: View<'a>) -> Option<Self> {
        let me = view.player();
        let own: Vec<_> = view.buildings().filter(|b| b.owner() == me).collect();
        let fortress = own.iter().find(|b| b.stats().haven && b.is_finished());
        let home = *fortress.or(own.first())?;
        let purse = view.money();
        Some(Self {
            view,
            own,
            home,
            purse,
        })
    }

    /// The kinds of buildings that the player's side has, from the cheapest.
    fn kinds(
        &self,
        wanted: impl Fn(&BuildingStats) -> bool,
    ) -> Vec<(&'a String, &'a BuildingStats)> {
        let all = self.view.data().buildings.iter();
        let faction = self.view.faction();
        let mut kinds: Vec<_> = all
            .filter(|(_, stats)| Some(stats.faction) == faction && !stats.raised && wanted(stats))
            .collect();
        kinds.sort_by_key(|(id, stats)| (stats.cost, *id));
        kinds
    }

    fn count(&self, kind: &str) -> usize {
        self.own.iter().filter(|b| b.kind() == kind).count()
    }

    /// The player's battalions of a kind, with those in training.
    fn fielded(&self, kind: &str) -> usize {
        let me = self.view.player();
        let queued = self.own.iter().flat_map(|b| b.queue());
        let queued = queued.filter(|training| training.kind == kind).count();
        let all = self.view.battalions();
        let name = self
            .view
            .data()
            .battalions
            .get(kind)
            .map(|stats| &stats.name);
        let there = all.filter(|b| b.owner() == me && Some(&b.stats().name) == name);
        queued + there.count()
    }
}

impl Ai {
    pub(crate) fn run_economy(&mut self, view: View, orders: &mut Vec<Command>) {
        let Some(mut house) = Household::of(view) else {
            return;
        };
        for goal in PLAN {
            let step = match goal {
                Goal::Farms(count) => self.farm(&mut house, count, orders),
                Goal::Halls(count) => self.open_hall(&mut house, count, orders),
                Goal::Army(count) => train(&mut house, count, orders),
                Goal::Research(count) => research(&mut house, count, orders),
            };
            if matches!(step, Step::Saving) {
                break;
            }
        }
        mend(&house, orders);
        muster(&house, orders);
    }

    fn farm(&mut self, house: &mut Household, count: usize, orders: &mut Vec<Command>) -> Step {
        let farms = house.kinds(|stats| stats.income.is_some());
        let Some(&(kind, stats)) = farms.first() else {
            return Step::Waiting;
        };
        if house.count(kind) >= count {
            return Step::Done;
        }
        self.build(house, kind, stats, orders)
    }

    fn open_hall(
        &mut self,
        house: &mut Household,
        count: usize,
        orders: &mut Vec<Command>,
    ) -> Step {
        let halls = house.kinds(|stats| !stats.trains.is_empty() && !stats.haven);
        let missing = halls.iter().take(count);
        let missing = missing.filter(|(kind, _)| house.count(kind) == 0);
        match missing.copied().next() {
            Some((kind, stats)) => self.build(house, kind, stats, orders),
            None => Step::Done,
        }
    }

    fn build(
        &mut self,
        house: &mut Household,
        kind: &str,
        stats: &BuildingStats,
        orders: &mut Vec<Command>,
    ) -> Step {
        let now = house.view.tick();
        if self.no_place.get(kind).is_some_and(|&again| now < again) {
            return Step::Waiting;
        }
        if stats.cost > house.purse {
            return Step::Saving;
        }
        // One place at a time, or two could be planned on the same ground.
        let planned = |order: &Command| matches!(order, Command::Build { .. });
        if orders.iter().any(planned) {
            return Step::Waiting;
        }
        let Some(site) = sites::find(house, kind, stats) else {
            self.no_place.insert(kind.into(), now + LOOK_AGAIN);
            return Step::Waiting;
        };
        house.purse -= stats.cost;
        let kind = kind.into();
        orders.push(Command::Build { kind, site });
        Step::Waiting
    }
}

/// Trains whatever kind the army has fewest of, where nobody is in training.
fn train(house: &mut Household, count: usize, orders: &mut Vec<Command>) -> Step {
    let me = house.view.player();
    let data = house.view.data();
    let there = house.view.battalions();
    let there = there.filter(|b| b.owner() == me && is_common(b.stats()));
    let queued = house.own.iter().flat_map(|b| b.queue());
    let queued = queued.filter(|t| data.battalions.get(&t.kind).is_some_and(is_common));
    let mut size = there.count() + queued.count();
    let mut busy = Vec::new();
    while size < count {
        let idle = house.own.iter().filter(|b| b.is_finished());
        let idle = idle.filter(|b| b.queue().is_empty() && !busy.contains(&b.id()));
        let choices = idle.flat_map(|b| b.stats().trains.iter().map(move |kind| (b.id(), kind)));
        let choices = choices.filter_map(|(building, kind)| {
            let stats = data.battalions.get(kind).filter(|stats| is_common(stats))?;
            Some((house.fielded(kind), stats.cost, kind, building, stats))
        });
        let choice =
            choices.min_by_key(|&(there, cost, kind, building, _)| (there, cost, kind, building));
        let Some((_, cost, kind, building, stats)) = choice else {
            return Step::Waiting;
        };
        if !house.view.command_points().fits(stats.command_points) {
            // More farms make room.
            return Step::Waiting;
        }
        if cost > house.purse {
            return Step::Saving;
        }
        house.purse -= cost;
        busy.push(building);
        size += 1;
        let kind = kind.clone();
        orders.push(Command::Train { building, kind });
    }
    Step::Done
}

/// Researches from the cheapest on.
fn research(house: &mut Household, count: usize, orders: &mut Vec<Command>) -> Step {
    let view = house.view;
    let own = house.own.iter();
    let mut all: Vec<_> = own
        .flat_map(|b| {
            b.stats()
                .researches
                .iter()
                .map(move |upgrade| (*b, upgrade))
        })
        .collect();
    all.sort_by_key(|&(building, upgrade)| (upgrade, building.id()));
    all.dedup_by_key(|&mut (_, upgrade)| upgrade);
    let known = all
        .iter()
        .filter(|(_, upgrade)| view.knows(upgrade))
        .count();
    if known >= count {
        return Step::Done;
    }
    let next = all.iter().find(|(building, upgrade)| {
        !view.knows(upgrade) && building.is_finished() && building.study().is_none()
    });
    let Some(&(building, upgrade)) = next else {
        return Step::Waiting;
    };
    let price = view.data().upgrades.get(upgrade).map(|u| u.research_cost);
    let Some(price) = price else {
        return Step::Waiting;
    };
    if price > house.purse {
        return Step::Saving;
    }
    house.purse -= price;
    let (building, upgrade) = (building.id(), upgrade.clone());
    orders.push(Command::Research { building, upgrade });
    Step::Waiting
}

/// Repairs what is damaged and that nobody is tearing down now.
fn mend(house: &Household, orders: &mut Vec<Command>) {
    let me = house.view.player();
    let enemies: Vec<_> = house
        .view
        .battalions()
        .filter(|b| b.owner() != me)
        .collect();
    for building in &house.own {
        let near = |at: cairnhold_sim::Vec2| (at - building.position()).length() < Fx::from_int(25);
        let quiet = !enemies.iter().any(|enemy| near(enemy.position()));
        let half = building.health() + building.health() < building.full_health();
        if building.is_finished() && half && quiet && !building.is_repairing() {
            let building = building.id();
            orders.push(Command::Repair { building });
        }
    }
}

/// Has battalions without orders stand in rows in front of the fortress.
fn muster(house: &Household, orders: &mut Vec<Command>) {
    let me = house.view.player();
    let home = house.home;
    let facing = home.site().facing();
    let front = home.position() + facing * MUSTER;
    for building in &house.own {
        let trains = !building.stats().trains.is_empty() && building.is_finished();
        if trains && building.rally().is_none() {
            let (building, rally) = (building.id(), Rally::To(front));
            orders.push(Command::SetRally { building, rally });
        }
    }
    let own = house.view.battalions().filter(|b| b.owner() == me);
    for (index, battalion) in own.enumerate() {
        // From the middle outwards: 0, 1, -1, 2, -2.
        let (row, place) = (index as i32 / ROW, index as i32 % ROW);
        let side = (place + 1) / 2 * if place % 2 == 0 { -1 } else { 1 };
        let across = facing.right() * (ROOM * Fx::from_int(side));
        let wanted = front + across + facing * (ROOM * Fx::from_int(row));
        let at = house.view.map().nearest_open_point(wanted);
        let is_idle = battalion.destination().is_none() && battalion.target().is_none();
        if is_idle && (battalion.position() - at).length() > ROOM * Fx::HALF {
            let to = Destination {
                at,
                facing: Some(facing),
            };
            let battalions = vec![battalion.id()];
            orders.push(Command::Move { battalions, to });
        }
    }
}
