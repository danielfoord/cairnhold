//! What to build, train and research, and in what order.

use cairnhold_sim::{
    BattalionStats, Building, BuildingStats, Command, Fx, Rally, TICKS_PER_SECOND, View,
};

use crate::{Ai, army::MUSTER, sites};

/// Ticks until it looks for a place again after finding none.
const LOOK_AGAIN: u64 = 15 * TICKS_PER_SECOND as u64;

/// Money that it keeps when it buys upgrades for battalions.
const SPARE: u32 = 400;

/// Something to have so many of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Goal {
    /// Buildings that earn from the land.
    Farms(usize),
    /// Kinds of buildings that train battalions, from the cheapest.
    Halls(usize),
    /// Battalions, with those in training.
    Army(usize),
    /// Rams, engines and giants, for walls and fortresses.
    Engines(usize),
    /// Upgrades that are researched.
    Research(usize),
}

/// The first one that isn't reached yet gets the money. Those after it only get some
/// if it is waiting for something else.
const PLAN: [Goal; 20] = [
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
    Goal::Engines(1),
    Goal::Army(10),
    Goal::Research(1),
    Goal::Farms(10),
    Goal::Research(2),
    Goal::Engines(2),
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

fn is_engine(stats: &BattalionStats) -> bool {
    stats.hero.is_none() && !is_common(stats)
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
                Goal::Army(count) => train(&mut house, count, is_common, orders),
                Goal::Engines(count) => train(&mut house, count, is_engine, orders),
                Goal::Research(count) => research(&mut house, count, orders),
            };
            if matches!(step, Step::Saving) {
                break;
            }
        }
        equip(&mut house, orders);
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
            None => {
                // One that can't train anybody yet is no use.
                let locked = house.own.iter().copied().find(|b| {
                    let trains = &b.stats().trains;
                    let mut kinds = halls.iter().take(count);
                    kinds.any(|(kind, _)| *kind == b.kind())
                        && b.is_finished()
                        && trains.iter().all(|kind| b.lacks_level(kind).is_some())
                });
                locked.map_or(Step::Done, |hall| raise(house, hall, orders))
            }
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

/// Buys a building's next level.
fn raise(house: &mut Household, building: &Building, orders: &mut Vec<Command>) -> Step {
    let Some(next) = building.next_rank().filter(|next| next.cost > 0) else {
        return Step::Waiting;
    };
    if building.study().is_some() {
        return Step::Waiting;
    }
    if next.cost > house.purse {
        return Step::Saving;
    }
    house.purse -= next.cost;
    let building = building.id();
    orders.push(Command::Improve { building });
    Step::Waiting
}

/// Trains whatever kind the army has fewest of, where nobody is in training.
fn train(
    house: &mut Household,
    count: usize,
    wanted: fn(&BattalionStats) -> bool,
    orders: &mut Vec<Command>,
) -> Step {
    let me = house.view.player();
    let data = house.view.data();
    let there = house.view.battalions();
    let there = there.filter(|b| b.owner() == me && wanted(b.stats()));
    let queued = house.own.iter().flat_map(|b| b.queue());
    let queued = queued.filter(|t| data.battalions.get(&t.kind).is_some_and(wanted));
    let mut size = there.count() + queued.count();
    let mut busy = Vec::new();
    while size < count {
        let idle = house.own.iter().filter(|b| b.is_finished());
        let idle = idle.filter(|b| b.queue().is_empty() && !busy.contains(&b.id()));
        let choices = idle.flat_map(|b| b.stats().trains.iter().map(move |kind| (b.id(), kind)));
        let choices = choices.filter_map(|(building, kind)| {
            let stats = data.battalions.get(kind).filter(|stats| wanted(stats))?;
            let hall = house.view.building(building)?;
            if hall.lacks_level(kind).is_some() {
                return None;
            }
            Some((house.fielded(kind), stats.cost, kind, building, stats))
        });
        let choice =
            choices.min_by_key(|&(there, cost, kind, building, _)| (there, cost, kind, building));
        let Some((_, cost, kind, building, stats)) = choice else {
            // If no hall can train any yet, one has to get better first.
            let fits = |kind: &&String| data.battalions.get(*kind).is_some_and(wanted);
            let halls = house.own.iter().copied().filter(|b| b.is_finished());
            let halls: Vec<_> = halls
                .filter(|b| b.stats().trains.iter().any(|kind| fits(&kind)))
                .collect();
            let locked = |b: &&Building| {
                let mut kinds = b.stats().trains.iter().filter(fits);
                kinds.all(|kind| b.lacks_level(kind).is_some())
            };
            return match halls.first() {
                Some(hall) if halls.iter().all(locked) => raise(house, hall, orders),
                _ => Step::Waiting,
            };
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
    if building.lacks_level(upgrade).is_some() {
        return raise(house, building, orders);
    }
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

/// Buys what is researched for battalions near home, with money that isn't needed.
fn equip(house: &mut Household, orders: &mut Vec<Command>) {
    let view = house.view;
    let me = view.player();
    let own = view
        .battalions()
        .filter(|b| b.owner() == me && !b.is_routed());
    for battalion in own {
        for upgrade in battalion.stats().upgrades.keys() {
            let price = view.data().upgrades.get(upgrade).map_or(0, |u| u.cost);
            if house.purse >= price + SPARE && view.can_upgrade(battalion.id(), upgrade).is_ok() {
                house.purse -= price;
                let (battalions, upgrade) = (vec![battalion.id()], upgrade.clone());
                orders.push(Command::Upgrade {
                    battalions,
                    upgrade,
                });
            }
        }
    }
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

/// Has new battalions go to where the army gathers.
fn muster(house: &Household, orders: &mut Vec<Command>) {
    let home = house.home;
    let front = home.position() + home.site().facing() * MUSTER;
    for building in &house.own {
        let trains = !building.stats().trains.is_empty() && building.is_finished();
        if trains && building.rally().is_none() {
            let (building, rally) = (building.id(), Rally::To(front));
            orders.push(Command::SetRally { building, rally });
        }
    }
}
