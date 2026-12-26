//! What to build, train and research, and in what order.

use cairnhold_sim::{
    Battalion, BattalionId, BattalionStats, Building, BuildingStats, CannotTrain, Command, Fx,
    Rally, TICKS_PER_SECOND, Vec2, View,
};

use crate::{Ai, Sighting, army::MUSTER, sites};

/// Ticks until it looks for a place again after finding none.
const LOOK_AGAIN: u64 = 15 * TICKS_PER_SECOND as u64;

/// What a battalion usually costs.
const USUAL: u32 = 300;
/// Money that shows that its halls can't spend what it earns.
const RICH: u32 = 1200;
/// Halls of a kind that it has at most.
const ALIKE: usize = 3;
/// Money that it keeps when it buys upgrades for battalions.
const SPARE: u32 = 400;

/// How much more it wants of those who swarm hand to hand than of others.
const MANY: i64 = 3;

/// Something to have so many of. In a plan, the first one that isn't reached yet gets
/// the money. Those after it only get some if it is waiting for something else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Goal {
    /// Those who put buildings up. Any that fall are replaced.
    Builders(usize),
    /// Buildings that earn from the land.
    Farms(usize),
    /// Kinds of buildings that train battalions, from the cheapest.
    Halls(usize),
    /// Halls that train those who swarm, for a side that has such soldiers. They are
    /// cheap, but one hall takes long to train enough of them.
    Dens(usize),
    /// Battalions worth so many of the usual price, with those in training. Cheap ones
    /// take more.
    Army(usize),
    /// Rams, engines and giants, for walls and fortresses.
    Engines(usize),
    /// The side's hero, again and again.
    Hero,
    /// Upgrades that are researched.
    Research(usize),
}

/// What came of trying to reach a goal.
enum Step {
    Done,
    /// It needs this much more money than there is.
    Saving,
    /// It placed a building. The rest of the plan has its turn in the next round, when
    /// it is clear what this goal still needs.
    Placed,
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
    /// Builders with nothing to do.
    idle: Vec<&'a Battalion>,
    /// Whether money is put aside for a building that waits for a builder.
    saves: bool,
}

/// Those who fight for the player and are paid for with money.
fn is_common(stats: &BattalionStats) -> bool {
    stats.hero.is_none() && !stats.crewed && !stats.grounded && !stats.builds
}

fn swarms(stats: &BattalionStats) -> bool {
    stats.swarm.is_some() && stats.ranged.is_none()
}

fn is_engine(stats: &BattalionStats) -> bool {
    stats.hero.is_none() && !stats.builds && !is_common(stats)
}

impl<'a> Household<'a> {
    pub(crate) fn of(view: View<'a>) -> Option<Self> {
        let me = view.player();
        let own: Vec<_> = view.buildings().filter(|b| b.owner() == me).collect();
        let fortress = own.iter().find(|b| b.stats().haven && b.is_finished());
        let home = *fortress.or(own.first())?;
        let purse = view.money();
        let idle = view.battalions().filter(|b| b.owner() == me);
        let idle = idle.filter(|b| b.is_idle_builder()).collect();
        Some(Self {
            view,
            own,
            home,
            purse,
            idle,
            saves: false,
        })
    }

    /// Takes the idle builder who is nearest to a place.
    fn call_builder(&mut self, at: Vec2) -> Option<BattalionId> {
        let far = |b: &Battalion| ((b.position() - at).length(), b.id());
        let nearest = (0..self.idle.len()).min_by_key(|&i| far(self.idle[i]))?;
        Some(self.idle.remove(nearest).id())
    }

    /// Whether no enemy is near a building.
    fn is_quiet(&self, building: &Building) -> bool {
        let me = self.view.player();
        let mut enemies = self.view.battalions().filter(|b| b.owner() != me);
        let near = |at: Vec2| (at - building.position()).length() < Fx::from_int(25);
        !enemies.any(|enemy| near(enemy.position()))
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

    /// The kinds of halls that train those who swarm.
    fn dens(&self) -> Vec<(&'a String, &'a BuildingStats)> {
        let data = self.view.data();
        let trains = |kind: &String| data.battalions.get(kind).is_some_and(|b| b.swarm.is_some());
        self.kinds(|stats| !stats.haven && stats.trains.iter().any(trains))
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
        let habits = self.skill.habits();
        go_on(&mut house, orders);
        let plan = if house.dens().is_empty() {
            habits.plan
        } else {
            habits.swarm_plan
        };
        for &goal in plan {
            let step = match goal {
                Goal::Builders(count) => train_builders(&mut house, count, orders),
                Goal::Farms(count) => self.farm(&mut house, count, orders),
                Goal::Halls(count) => self.open_hall(&mut house, count, orders),
                Goal::Dens(count) => self.open_dens(&mut house, count, orders),
                Goal::Army(count) => {
                    let worth = count as u32 * USUAL;
                    self.train(&mut house, worth, |stats| stats.cost, is_common, orders)
                }
                Goal::Engines(count) => {
                    self.train(&mut house, count as u32, |_| 1, is_engine, orders)
                }
                Goal::Hero => call_hero(&mut house, orders),
                Goal::Research(count) => self.research(&mut house, count, orders),
            };
            if matches!(step, Step::Saving | Step::Placed) {
                break;
            }
        }
        if habits.expands && house.purse >= RICH {
            self.open_another_hall(&mut house, orders);
        }
        if habits.equips {
            equip(&mut house, orders);
        }
        mend(&mut house, orders);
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

    fn open_dens(
        &mut self,
        house: &mut Household,
        count: usize,
        orders: &mut Vec<Command>,
    ) -> Step {
        match house.dens().first() {
            Some(&(kind, stats)) if house.count(kind) < count => {
                self.build(house, kind, stats, orders)
            }
            _ => Step::Done,
        }
    }

    /// Finds out so many things, first those for which a workshop needs no higher level.
    fn research(&mut self, house: &mut Household, count: usize, orders: &mut Vec<Command>) -> Step {
        let view = house.view;
        let workshops = house.kinds(|stats| !stats.researches.is_empty());
        let mut all: Vec<_> = workshops
            .iter()
            .flat_map(|&(kind, stats)| {
                let upgrades = stats.researches.iter();
                upgrades.map(move |upgrade| {
                    let level = stats.needs.get(upgrade).copied().unwrap_or(1);
                    (level, upgrade, kind, stats)
                })
            })
            .collect();
        all.sort_by_key(|&(level, upgrade, ..)| (level, upgrade));
        let known = all.iter().filter(|(_, upgrade, ..)| view.knows(upgrade));
        // Not every side has as much to find out.
        if known.count() >= count.min(all.len()) {
            return Step::Done;
        }
        let under_way = |upgrade: &String| {
            let mut studies = house.own.iter().filter_map(|b| b.study());
            studies.any(|study| study.upgrade.as_ref() == Some(upgrade))
        };
        let next = all
            .iter()
            .find(|(_, upgrade, ..)| !view.knows(upgrade) && !under_way(upgrade));
        let Some(&(_, upgrade, kind, stats)) = next else {
            return Step::Waiting;
        };
        if house.count(kind) == 0 {
            return self.build(house, kind, stats, orders);
        }
        let free = |b: &&Building| b.kind() == kind && b.is_finished() && b.study().is_none();
        let Some(building) = house.own.iter().copied().find(free) else {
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

    /// One more of the kind of hall that it has fewest of.
    fn open_another_hall(&mut self, house: &mut Household, orders: &mut Vec<Command>) {
        let halls = house.kinds(|stats| !stats.trains.is_empty() && !stats.haven);
        let fewest = halls.iter().min_by_key(|(kind, _)| house.count(kind));
        if let Some(&(kind, stats)) = fewest
            && house.count(kind) < ALIKE
        {
            self.build(house, kind, stats, orders);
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
        if house.idle.is_empty() {
            // Keep the money for when one is free, and do something else in the meantime.
            if !house.saves {
                house.purse -= stats.cost;
                house.saves = true;
            }
            return Step::Waiting;
        }
        let Some(site) = sites::find(house, kind, stats) else {
            self.no_place.insert(kind.into(), now + LOOK_AGAIN);
            return Step::Waiting;
        };
        let Some(builder) = house.call_builder(site.middle(stats.size)) else {
            return Step::Waiting;
        };
        house.purse -= stats.cost;
        orders.push(Command::Build {
            builders: vec![builder],
            kind: kind.into(),
            site,
        });
        Step::Placed
    }

    /// Trains whatever kind the army has least of, where nobody is in training. A
    /// player who counters has more of what is good against the enemies they have seen.
    fn train(
        &self,
        house: &mut Household,
        most: u32,
        worth: fn(&BattalionStats) -> u32,
        wanted: fn(&BattalionStats) -> bool,
        orders: &mut Vec<Command>,
    ) -> Step {
        let me = house.view.player();
        let data = house.view.data();
        let there = house.view.battalions();
        let there = there.filter(|b| b.owner() == me && wanted(b.stats()));
        let queued = house.own.iter().flat_map(|b| b.queue());
        let queued = queued.filter_map(|t| data.battalions.get(&t.kind));
        let queued = queued.filter(|stats| wanted(stats));
        let mut size: u32 = there.map(|b| b.stats()).chain(queued).map(worth).sum();
        let mut busy = Vec::new();
        while size < most {
            let idle = house.own.iter().filter(|b| b.is_finished());
            let idle = idle.filter(|b| b.queue().is_empty() && !busy.contains(&b.id()));
            let choices =
                idle.flat_map(|b| b.stats().trains.iter().map(move |kind| (b.id(), kind)));
            let choices = choices.filter_map(|(building, kind)| {
                let stats = data.battalions.get(kind).filter(|stats| wanted(stats))?;
                let hall = house.view.building(building)?;
                if hall.lacks_level(kind).is_some() {
                    return None;
                }
                // Good players count money instead of battalions, so cheap kinds are many.
                let each = if self.skill.habits().counters {
                    i64::from(stats.cost)
                } else {
                    100
                };
                let worth = (house.fielded(kind) as i64 + 1) * each;
                let share = worth * 10_000 / self.merit(house.view, stats);
                Some((share, stats.cost, kind, building, stats))
            });
            let choice = choices
                .min_by_key(|&(share, cost, kind, building, _)| (share, cost, kind, building));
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
            size += worth(stats);
            let kind = kind.clone();
            orders.push(Command::Train { building, kind });
        }
        Step::Done
    }

    /// How good a kind is against the enemies that the player has seen, for its price.
    /// 100 if there is no telling.
    fn merit(&self, view: View, stats: &BattalionStats) -> i64 {
        let all: i64 = self.seen.values().map(|enemy| enemy.strength).sum();
        if !self.skill.habits().counters || all == 0 {
            return 100;
        }
        let attack = stats.ranged.map_or(stats.attack, |ranged| ranged.attack);
        // The damage that gets through either way, in percent.
        let average = |percent: &dyn Fn(&Sighting) -> u32| {
            let sum = |enemy: &Sighting| i64::from(percent(enemy)) * enemy.strength;
            (self.seen.values().map(sum).sum::<i64>() / all).max(10)
        };
        let dealt = average(&|enemy| view.gets_through(attack.kind, enemy.armour));
        let taken = average(&|enemy| view.gets_through(enemy.kind, stats.armour));
        // Never so one-sided that the enemy could answer it with a single kind.
        let merit = (dealt * 100 / taken).clamp(40, 250);
        merit * if swarms(stats) { MANY } else { 1 }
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

/// Trains the side's hero, or brings them back.
fn call_hero(house: &mut Household, orders: &mut Vec<Command>) -> Step {
    let view = house.view;
    let own = house.own.iter().filter(|b| b.is_finished());
    let all = own.flat_map(|b| b.stats().trains.iter().map(move |kind| (kind, b.id())));
    let is_hero = |kind: &String| {
        let stats = view.data().battalions.get(kind);
        stats.is_some_and(|stats| stats.hero.is_some())
    };
    let Some((kind, building)) = all.filter(|(kind, _)| is_hero(kind)).min() else {
        return Step::Waiting;
    };
    match view.can_train(building, kind) {
        Ok(()) => {
            house.purse = house.purse.saturating_sub(view.price(kind).unwrap_or(0));
            let kind = kind.clone();
            orders.push(Command::Train { building, kind });
            Step::Waiting
        }
        Err(CannotTrain::TooExpensive) => Step::Saving,
        Err(CannotTrain::HeroIsHere) => Step::Done,
        Err(_) => Step::Waiting,
    }
}

/// Buys what is researched for battalions, with money that isn't needed.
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

/// Trains builders until there are so many.
fn train_builders(house: &mut Household, count: usize, orders: &mut Vec<Command>) -> Step {
    let (me, data) = (house.view.player(), house.view.data());
    let there = house.view.battalions();
    let there = there.filter(|b| b.owner() == me && b.is_builder()).count();
    let builds = |kind: &String| data.battalions.get(kind).is_some_and(|stats| stats.builds);
    let queued = house.own.iter().flat_map(|b| b.queue());
    let queued = queued.filter(|training| builds(&training.kind)).count();
    if there + queued >= count {
        return Step::Done;
    }
    let mut halls = house.own.iter().filter(|b| b.is_finished());
    let found = halls.find_map(|b| {
        let kind = b.stats().trains.iter().find(|kind| builds(kind))?;
        Some((b.id(), kind))
    });
    let Some((building, kind)) = found else {
        return Step::Waiting;
    };
    let cost = data.battalions.get(kind).map_or(0, |stats| stats.cost);
    if cost > house.purse {
        return Step::Saving;
    }
    house.purse -= cost;
    let kind = kind.clone();
    orders.push(Command::Train { building, kind });
    Step::Done
}

/// Sends a builder to what isn't finished and has lost its own.
fn go_on(house: &mut Household, orders: &mut Vec<Command>) {
    let left: Vec<_> = house
        .own
        .iter()
        .copied()
        .filter(|b| !b.is_finished())
        .collect();
    for building in left {
        send_builder(house, building, orders);
    }
}

/// Sends an idle builder to a building where nobody is at work, unless an enemy is near.
fn send_builder(house: &mut Household, building: &Building, orders: &mut Vec<Command>) {
    let id = building.id();
    let has_one = house.view.battalions().any(|b| b.works_on() == Some(id));
    if has_one || !building.needs_builder() || !house.is_quiet(building) {
        return;
    }
    if let Some(builder) = house.call_builder(building.position()) {
        orders.push(Command::Work {
            builders: vec![builder],
            building: id,
        });
    }
}

/// Repairs what is damaged and that nobody is tearing down now.
fn mend(house: &mut Household, orders: &mut Vec<Command>) {
    let half = |b: &&Building| b.health() + b.health() < b.full_health();
    let own = house.own.iter().copied();
    let damaged: Vec<_> = own.filter(|b| b.is_finished()).filter(half).collect();
    for building in damaged {
        send_builder(house, building, orders);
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
