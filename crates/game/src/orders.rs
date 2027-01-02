//! What the selection can do, as orders on up to twelve buttons: what builders put up, what
//! a building trains and researches, how battalions react to enemies, what they can buy
//! and what heroes can do. How the buttons look is in `training`.

use cairnhold_sim::{
    Ability, Battalion, BattalionId, BattalionStats, Building, CannotTrain, CannotUpgrade, Effect,
    Faction, Fx, Gain, GameData, Sim, Stance,
};

use crate::{
    hud::about_building,
    keys::Deed,
    selection::{PLAYER, Selection},
    training::{Action, selected},
};

/// How many there is room for.
pub const MOST: usize = 12;

#[derive(Clone, Debug, PartialEq)]
pub struct Order {
    /// Nothing if it always works by itself, or isn't there yet.
    pub does: Option<Action>,
    /// The name of its picture.
    pub icon: String,
    pub name: String,
    pub about: String,
    pub price: Price,
    pub key: Option<Deed>,
    pub state: State,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Price {
    Free,
    Costs(u32),
    Pays(u32),
}

#[derive(Clone, Debug, PartialEq)]
pub enum State {
    Ready,
    /// This is how it is now.
    On,
    /// Can be used again after this time, of so much in all. In seconds.
    Waits {
        left: u32,
        of: u32,
    },
    /// Comes with a level.
    Locked(usize),
    /// Costs so much more than the player has.
    TooExpensive(u32),
    /// Something else is in the way.
    Blocked(String),
}

impl State {
    /// What to say about it.
    pub fn words(&self) -> String {
        match self {
            Self::Ready => String::new(),
            Self::On => "On now".into(),
            Self::Waits { left, .. } => format!("Ready in {left} s"),
            Self::Locked(level) => format!("From level {level}"),
            Self::TooExpensive(more) => format!("You need {more} more"),
            Self::Blocked(reason) => reason.clone(),
        }
    }
}

/// The name of the picture for something with this name.
pub fn icon_of(name: &str) -> String {
    name.to_lowercase().replace(' ', "_")
}

/// What the selection can do now. `placing` is the kind of building that is being placed.
pub fn orders(sim: &Sim, selection: &Selection, placing: Option<&str>) -> Vec<Order> {
    if let Some(building) = selected(sim, selection) {
        of_building(sim, building)
    } else if placing.is_some() || !selection.builders(sim).is_empty() {
        of_builders(sim, placing)
    } else {
        of_battalions(sim, selection)
    }
}

fn affordable(sim: &Sim, cost: u32) -> State {
    match cost.checked_sub(sim.money(PLAYER)) {
        None | Some(0) => State::Ready,
        Some(more) => State::TooExpensive(more),
    }
}

fn training_state(sim: &Sim, answer: Result<(), CannotTrain>, cost: u32) -> State {
    match answer {
        Ok(()) => State::Ready,
        Err(CannotTrain::NeedsLevel(level)) => State::Locked(level),
        Err(CannotTrain::TooExpensive) => affordable(sim, cost),
        Err(reason) => State::Blocked(reason.to_string()),
    }
}

fn upgrade_state(sim: &Sim, answer: Result<(), CannotUpgrade>, cost: u32) -> State {
    match answer {
        Ok(()) => State::Ready,
        Err(CannotUpgrade::NeedsLevel(level)) => State::Locked(level),
        Err(CannotUpgrade::TooExpensive) => affordable(sim, cost),
        Err(reason) => State::Blocked(reason.to_string()),
    }
}

/// What the player's builders can put up, cheapest first.
fn of_builders(sim: &Sim, placing: Option<&str>) -> Vec<Order> {
    let faction = sim.player(PLAYER).map(|player| player.faction);
    let kinds = sim.data().buildings.iter();
    let mut own: Vec<_> = kinds
        .filter(|(_, stats)| Some(stats.faction) == faction && !stats.raised)
        .collect();
    // Walls and what belongs to them come last.
    own.sort_by_key(|(_, stats)| {
        let for_walls = stats.wall || stats.gate || stats.stairs;
        (for_walls, stats.cost, &stats.name)
    });
    own.into_iter()
        .map(|(kind, stats)| Order {
            does: Some(Action::Build(kind.clone())),
            icon: kind.clone(),
            name: stats.name.clone(),
            about: about_building(sim.data(), stats),
            price: Price::Costs(stats.cost),
            key: None,
            state: if placing == Some(kind) {
                State::On
            } else {
                affordable(sim, stats.cost)
            },
        })
        .collect()
}

fn of_building(sim: &Sim, building: &Building) -> Vec<Order> {
    let id = building.id();
    let data = sim.data();
    let mut orders = Vec::new();
    if building.is_finished() {
        for (kind, cost) in heroes(sim, building) {
            let Some(stats) = data.battalions.get(&kind) else {
                continue;
            };
            let returns = sim.fallen(PLAYER, &kind).is_some();
            orders.push(Order {
                does: Some(Action::Train(id, kind.clone())),
                icon: kind.clone(),
                name: if returns {
                    format!("Bring back {}", stats.name)
                } else {
                    stats.name.clone()
                },
                about: about_hero(stats),
                price: Price::Costs(cost),
                key: None,
                state: training_state(sim, sim.can_train(PLAYER, id, &kind), cost),
            });
        }
        for kind in &building.stats().trains {
            let stats = data.battalions.get(kind);
            let Some(stats) = stats.filter(|stats| stats.hero.is_none()) else {
                continue;
            };
            orders.push(Order {
                does: Some(Action::Train(id, kind.clone())),
                icon: kind.clone(),
                name: stats.name.clone(),
                about: about_battalion(stats),
                price: Price::Costs(stats.cost),
                key: None,
                state: training_state(sim, sim.can_train(PLAYER, id, kind), stats.cost),
            });
        }
        for upgrade in unknown(sim, building) {
            let Some(stats) = data.upgrades.get(&upgrade) else {
                continue;
            };
            let answer = sim.can_research(PLAYER, id, &upgrade);
            orders.push(Order {
                does: Some(Action::Research(id, upgrade.clone())),
                icon: upgrade.clone(),
                name: format!("Research {}", stats.name),
                about: about_upgrade(data, &upgrade),
                price: Price::Costs(stats.research_cost),
                key: None,
                state: upgrade_state(sim, answer, stats.research_cost),
            });
        }
        let next = building.next_rank().filter(|next| next.cost > 0);
        if let Some(next) = next.filter(|_| building.study().is_none()) {
            orders.push(Order {
                does: Some(Action::Improve(id)),
                icon: "level".into(),
                name: format!("Raise to level {}", building.rank() + 2),
                about: about_level(sim, building),
                price: Price::Costs(next.cost),
                key: None,
                state: upgrade_state(sim, sim.can_improve(PLAYER, id), next.cost),
            });
        }
        if building.stats().gate {
            let locked = building.is_locked();
            orders.push(Order {
                does: Some(Action::Gate(id)),
                icon: "lock".into(),
                name: if locked { "Unlock" } else { "Lock" }.into(),
                about: "While it is locked, it opens for nobody.".into(),
                price: Price::Free,
                key: None,
                state: if locked { State::On } else { State::Ready },
            });
        }
    }
    if building.is_damaged() && !building.needs_builder() {
        let repairing = building.is_repairing();
        orders.push(Order {
            does: Some(Action::Repair(id)),
            icon: "repair".into(),
            name: if repairing { "Stop repairs" } else { "Repair" }.into(),
            about: String::new(),
            price: Price::Free,
            key: None,
            state: if repairing { State::On } else { State::Ready },
        });
    }
    if let Some(price) = sim.sale_price(PLAYER, id) {
        let (name, about) = if building.is_finished() {
            let about = "It is gone at once, with all that is in training.";
            ("Sell", about)
        } else {
            ("Cancel", "You get all of its price back.")
        };
        orders.push(Order {
            does: Some(Action::Sell(id)),
            icon: "sell".into(),
            name: name.into(),
            about: about.into(),
            price: Price::Pays(price),
            key: None,
            state: State::Ready,
        });
    }
    orders
}

const STANCES: [(Deed, Stance, &str); 3] = [
    (
        Deed::Hold,
        Stance::Hold,
        "They stay, and fight what comes to them.",
    ),
    (
        Deed::Defend,
        Stance::Defend,
        "They meet enemies nearby, then go back.",
    ),
    (
        Deed::Pursue,
        Stance::Pursue,
        "They go after enemies and don't give up.",
    ),
];

fn of_battalions(sim: &Sim, selection: &Selection) -> Vec<Order> {
    let chosen = || {
        let chosen = selection.battalions().iter();
        chosen.filter_map(|&id| sim.battalion(id))
    };
    let mut stances = chosen().filter(|b| !b.is_builder()).map(|b| b.stance());
    let Some(first) = stances.next() else {
        return Vec::new();
    };
    let all_same = stances.all(|stance| stance == first);
    let faction = sim.player(PLAYER).map(|player| player.faction);
    let own_look = if faction == Some(Faction::HollowCourt) {
        "_court"
    } else {
        ""
    };
    let mut orders = Vec::new();
    for (key, stance, about) in STANCES {
        orders.push(Order {
            does: Some(Action::Stance(stance)),
            icon: icon_of(&format!("{stance:?}{own_look}")),
            name: format!("{stance:?}"),
            about: about.into(),
            price: Price::Free,
            key: Some(key),
            state: if all_same && stance == first {
                State::On
            } else {
                State::Ready
            },
        });
    }
    // Alone, a hero shows everything there is to learn. In an army, only what to use.
    let alone = selection.battalions().len() == 1;
    for hero in chosen().filter(|hero| hero.owner() == PLAYER) {
        let all = hero.stats().hero.iter().flat_map(|hero| &hero.abilities);
        let shown = all.filter(|ability| alone || ability.does.is_used());
        orders.extend(shown.filter_map(|ability| {
            let order = of_ability(sim, hero, ability);
            (alone || !matches!(order.state, State::Locked(_))).then_some(order)
        }));
    }
    if let Some(bows) = chosen().find(|b| b.can_swap()).map(Battalion::has_bow_out) {
        orders.push(Order {
            does: Some(Action::Swap),
            icon: if bows { "blades" } else { "bows" }.into(),
            name: if bows {
                "Take up blades"
            } else {
                "Take up bows"
            }
            .into(),
            about: "Bows reach far, but blades do much more.".into(),
            price: Price::Free,
            key: Some(Deed::SwapWeapons),
            state: State::Ready,
        });
    }
    let poisons: [(fn(&Battalion) -> Option<bool>, _, _, _, _); 2] = [
        (
            Battalion::can_poison,
            Action::Poison,
            "poison_blades",
            "Poison blades",
            "For 20 seconds their blows go on hurting. Once a minute.",
        ),
        (
            Battalion::can_shoot_poison,
            Action::Volley,
            "poison_volley",
            "Poison arrows",
            "Then click an enemy: one volley that goes on hurting. Every 45 seconds.",
        ),
    ];
    for (can, action, icon, name, about) in poisons {
        // Whether any of those who can do it can do it now.
        let ready = chosen().filter_map(can).reduce(|a, b| a || b);
        let Some(ready) = ready else { continue };
        orders.push(Order {
            does: Some(action),
            icon: icon.into(),
            name: name.into(),
            about: about.into(),
            price: Price::Free,
            key: None,
            state: if ready {
                State::Ready
            } else {
                State::Blocked("Not ready again yet".into())
            },
        });
    }
    for (upgrade, stats) in &sim.data().upgrades {
        let wanting = selection.battalions().iter();
        let wanting = wanting.filter(|&&id| wants(sim, id, upgrade)).count();
        if wanting == 0 {
            continue;
        }
        let cost = stats.cost * wanting as u32;
        orders.push(Order {
            does: Some(Action::Upgrade(upgrade.clone())),
            icon: upgrade.clone(),
            name: match wanting {
                1 => stats.name.clone(),
                many => format!("{} for {many}", stats.name),
            },
            about: about_upgrade(sim.data(), upgrade),
            price: Price::Costs(cost),
            key: None,
            state: affordable(sim, cost),
        });
    }
    fit(orders)
}

/// Leaves out what there is no room for.
fn fit(mut orders: Vec<Order>) -> Vec<Order> {
    if orders.len() > MOST {
        // Only with every kind of battalion at once. This one has a key.
        orders.retain(|order| order.does != Some(Action::Swap));
    }
    orders
}

fn of_ability(sim: &Sim, hero: &Battalion, ability: &Ability) -> Order {
    let seconds = |time: Fx| time.to_f32().ceil() as u32;
    let learned = hero.level().is_some_and(|level| level >= ability.level);
    let left = seconds(hero.ready_in(&ability.name));
    let used = ability.does.is_used();
    let state = if !learned {
        State::Locked(ability.level as usize)
    } else if !used {
        State::On
    } else if left > 0 {
        State::Waits {
            left,
            of: seconds(ability.reload),
        }
    } else if let Effect::Call { range, each, .. } = ability.does
        && let fallen = sim.fallen_near(hero.position(), range)
        && fallen < each
    {
        State::Blocked(format!("Only {fallen} of {each} fell near here"))
    } else {
        State::Ready
    };
    Order {
        does: (learned && used).then(|| Action::Ability(hero.id(), ability.name.clone())),
        icon: icon_of(&ability.name),
        name: ability.name.clone(),
        about: about_ability(ability),
        price: Price::Free,
        key: None,
        state,
    }
}

/// Whether a battalion could have an upgrade if the player had the money.
fn wants(sim: &Sim, battalion: BattalionId, upgrade: &str) -> bool {
    matches!(
        sim.can_upgrade(PLAYER, battalion, upgrade),
        Ok(()) | Err(CannotUpgrade::TooExpensive)
    )
}

/// The heroes who aren't with the player yet and can come to a building, with what they
/// cost now.
fn heroes(sim: &Sim, building: &Building) -> Vec<(String, u32)> {
    let kinds = building.stats().trains.iter();
    kinds
        .filter(|kind| {
            let stats = sim.data().battalions.get(*kind);
            stats.is_some_and(|stats| stats.hero.is_some()) && !sim.has_hero(PLAYER, kind)
        })
        .filter_map(|kind| Some((kind.clone(), sim.price(PLAYER, kind)?)))
        .collect()
}

/// What can still be researched in a building.
fn unknown(sim: &Sim, building: &Building) -> Vec<String> {
    let all = building.stats().researches.iter();
    all.filter(|upgrade| {
        let answer = sim.can_research(PLAYER, building.id(), upgrade);
        !matches!(answer, Err(CannotUpgrade::Already | CannotUpgrade::NotHere))
    })
    .cloned()
    .collect()
}

fn about_ability(ability: &Ability) -> String {
    let what = match ability.does {
        Effect::Horn {
            range,
            seconds,
            in_river,
        } => format!(
            "Enemies within {} m cower for {} s, or {} s in the river.",
            range.to_f32(),
            seconds.to_f32(),
            in_river.to_f32()
        ),
        Effect::Drill { range, experience } => format!(
            "Gives {} experience to each battalion within {} m.",
            experience.to_f32(),
            range.to_f32()
        ),
        Effect::Lead { range, .. } => format!("Helps battalions within {} m.", range.to_f32()),
        Effect::Raise { .. } => "Raises a barrow, which helps battalions near it.".into(),
        Effect::Feed { range, .. } => {
            format!("Stronger where many fell within {} m.", range.to_f32())
        }
        Effect::Grasp {
            range,
            damage,
            seconds,
        } => format!(
            "Hurts the nearest battalion within {} m by {} each and holds it for {} s.",
            range.to_f32(),
            damage.to_f32(),
            seconds.to_f32()
        ),
        Effect::Call {
            range,
            each,
            most,
            seconds,
        } => format!(
            "For each {each} who fell within {} m, a battalion rises for {} s. At most {most}.",
            range.to_f32(),
            seconds.to_f32()
        ),
    };
    format!("{what} Ready again after {} s.", ability.reload.to_f32())
}

fn about_hero(stats: &BattalionStats) -> String {
    let abilities = stats.hero.iter().flat_map(|hero| &hero.abilities);
    let abilities: Vec<String> = abilities
        .map(|ability| format!("{} at level {}", ability.name, ability.level))
        .collect();
    format!(
        "A hero, for {} of the army limit. {}. If they fall, they can come back here.",
        stats.command_points,
        abilities.join(", ")
    )
}

fn about_battalion(stats: &BattalionStats) -> String {
    let time = stats.train_time.to_f32();
    if stats.builds {
        return format!("In {time} s. They put buildings up and repair them, and don't fight.");
    }
    let who = if stats.crewed { "crew" } else { "soldiers" };
    let who = if stats.soldiers == 1 { "giant" } else { who };
    let mut about = format!(
        "{} {who} in {time} s, for {} of the army limit",
        stats.soldiers, stats.command_points
    );
    if let Some(ranged) = &stats.ranged {
        about += &format!(". They shoot {} m", ranged.range.to_f32());
        if ranged.min_range.to_f32() > 0.0 {
            about += &format!(", but no nearer than {} m", ranged.min_range.to_f32());
        }
    } else if stats.crewed {
        about += ". They break buildings that they touch";
    }
    if stats.trample.is_some() {
        about += ". They ride down soldiers on foot";
    }
    if stats.braces {
        about += ". They stop riders";
    }
    about + "."
}

/// What an upgrade does, and for whom.
fn about_upgrade(data: &GameData, upgrade: &str) -> String {
    let having = data.battalions.values();
    let having = having.filter_map(|stats| Some((stats, stats.upgrades.get(upgrade)?)));
    let (mut names, mut does) = (Vec::new(), "");
    for (stats, gain) in having {
        names.push(stats.name.as_str());
        does = match gain {
            Gain {
                armour: Some(_), ..
            } => "Better armour",
            Gain { fire: Some(_), .. } => "Burning shots",
            Gain {
                poison: Some(_), ..
            } => "Poisoned blows",
            _ => "Stronger blows",
        };
    }
    format!("{does} for {}.", names.join(", "))
}

/// What the next level of a building brings.
fn about_level(sim: &Sim, building: &Building) -> String {
    let Some(next) = building.next_rank() else {
        return String::new();
    };
    let level = building.rank() + 2;
    let mut brings = vec![format!("{} more health", next.health)];
    let speed = building.rank().checked_sub(1);
    let speed = speed.map_or(100, |rank| building.stats().ranks[rank].speed);
    if next.speed > speed {
        brings.push(format!("works at {}% of its first speed", next.speed));
    }
    let data = sim.data();
    let opened = building.stats().needs.iter();
    for (thing, _) in opened.filter(|(_, needs)| **needs == level) {
        let battalion = data.battalions.get(thing).map(|b| &b.name);
        let upgrade = data.upgrades.get(thing).map(|u| &u.name);
        brings.extend(battalion.or(upgrade).map(|name| format!("opens {name}")));
    }
    format!(
        "Level {level}: {}. Takes {} s.",
        brings.join(", "),
        next.time.to_f32()
    )
}

#[cfg(test)]
mod tests {
    use cairnhold_sim::{BuildingId, Command, Place, PlayerId, TICKS_PER_SECOND};

    use super::*;

    /// A match in which the player has this side.
    fn playing(side: Faction) -> Sim {
        let other = match side {
            Faction::Valemark => Faction::HollowCourt,
            _ => Faction::Valemark,
        };
        Sim::skirmish_in(Place::Valley, 0, [side, other])
    }

    fn own_fortress(sim: &Sim) -> &Building {
        let mut own = sim.buildings().iter().filter(|b| b.owner() == PLAYER);
        own.next().unwrap()
    }

    fn put(sim: &mut Sim, kind: &str) -> BattalionId {
        let stats = sim.data().battalions[kind].clone();
        let at = own_fortress(sim).position();
        let at = sim.map().nearest_open_point(at);
        sim.spawn(PLAYER, &stats, at, cairnhold_sim::Vec2::from_ints(0, 1))
    }

    fn build(sim: &mut Sim, kind: &str) -> BuildingId {
        sim.grant(PLAYER, 5000);
        let near = own_fortress(sim).position();
        let site = sim.nearest_site(PLAYER, kind, near, 0).unwrap();
        sim.found(PLAYER, kind, site).unwrap()
    }

    fn named<'a>(orders: &'a [Order], name: &str) -> Option<&'a Order> {
        orders.iter().find(|order| order.name == name)
    }

    /// All kinds of battalions on a side.
    fn kinds(sim: &Sim, side: Faction) -> Vec<String> {
        let all = sim.data().battalions.iter();
        all.filter(|(_, stats)| stats.faction == side)
            .map(|(kind, _)| kind.clone())
            .collect()
    }

    #[test]
    fn no_selection_has_more_orders_than_buttons() {
        for side in [Faction::Valemark, Faction::HollowCourt] {
            let mut sim = playing(side);
            let mut army = Vec::new();
            for kind in kinds(&sim, side) {
                let mut stats = sim.data().battalions[&kind].clone();
                // Heroes who have learned everything.
                let abilities = stats.hero.iter_mut().flat_map(|hero| &mut hero.abilities);
                abilities.for_each(|ability| ability.level = 1);
                let at = sim.map().nearest_open_point(own_fortress(&sim).position());
                let north = cairnhold_sim::Vec2::from_ints(0, 1);
                army.push(sim.spawn(PLAYER, &stats, at, north));
            }
            let count = |ids: &[BattalionId]| {
                let selection = Selection::of(ids.iter().copied());
                let mut all = orders(&sim, &selection, None);
                // Nothing is researched yet. Later there is one more for each upgrade.
                let upgrades = sim.data().upgrades.iter();
                let wanted = upgrades.filter(|(upgrade, _)| {
                    let mut chosen = ids.iter().filter_map(|&id| sim.battalion(id));
                    chosen.any(|b| b.stats().upgrades.contains_key(*upgrade))
                });
                let first = all.first().cloned();
                all.extend(wanted.filter_map(|(upgrade, _)| {
                    Some(Order {
                        does: Some(Action::Upgrade(upgrade.clone())),
                        ..first.clone()?
                    })
                }));
                fit(all).len()
            };
            assert!(count(&army) <= MOST, "{side:?}: {}", count(&army));
            for &one in &army {
                assert!(count(&[one]) <= MOST);
            }
            let kinds: Vec<String> = sim
                .data()
                .buildings
                .iter()
                .filter(|(_, stats)| stats.faction == side && !stats.wall && !stats.gate)
                .filter(|(_, stats)| !stats.stairs && !stats.raised)
                .map(|(kind, _)| kind.clone())
                .collect();
            for kind in kinds {
                let mut sim = playing(side);
                let id = build(&mut sim, &kind);
                let orders = orders(&sim, &Selection::of_building(id), None);
                assert!(!orders.is_empty() && orders.len() <= MOST, "{kind}");
            }
        }
    }

    #[test]
    fn builders_can_put_up_everything_on_their_side() {
        for (side, builder) in [
            (Faction::Valemark, "fordwright"),
            (Faction::HollowCourt, "rootwright"),
        ] {
            let mut sim = playing(side);
            let id = put(&mut sim, builder);
            let orders = orders(&sim, &Selection::of([id]), Some("millstead"));
            let own = sim.data().buildings.values();
            let own = own.filter(|stats| stats.faction == side && !stats.raised);
            assert_eq!(orders.len(), own.count());
            for order in &orders {
                let Some(Action::Build(kind)) = &order.does else {
                    panic!("{order:?}");
                };
                let stats = &sim.data().buildings[kind];
                assert_eq!(order.price, Price::Costs(stats.cost));
                assert_eq!(order.state == State::On, kind == "millstead");
            }
        }
    }

    #[test]
    fn says_how_much_money_is_missing() {
        let mut sim = playing(Faction::Valemark);
        let hall = build(&mut sim, "muster_hall");
        let train = |sim: &Sim| {
            let orders = orders(sim, &Selection::of_building(hall), None);
            named(&orders, "Bridgeward").unwrap().clone()
        };
        assert_eq!(train(&sim).state, State::Ready);
        assert_eq!(train(&sim).price, {
            let stats = &sim.data().battalions["bridgeward"];
            Price::Costs(stats.cost)
        });
        let state = affordable(&sim, sim.money(PLAYER) + 40);
        assert_eq!(state, State::TooExpensive(40));
        assert_eq!(state.words(), "You need 40 more");
        assert_eq!(affordable(&sim, sim.money(PLAYER)), State::Ready);
    }

    #[test]
    fn researched_upgrades_are_offered_to_those_who_lack_them() {
        let mut sim = crate::first_match();
        let mill = build(&mut sim, "hammer_mill");
        let all: Vec<_> = sim.battalions().iter().map(|b| b.id()).collect();
        let army = Selection::of(all.clone());
        let upgrades = |sim: &Sim| -> Vec<(String, Price)> {
            let orders = orders(sim, &army, None).into_iter();
            orders
                .filter(|order| matches!(order.does, Some(Action::Upgrade(_))))
                .map(|order| (order.name, order.price))
                .collect()
        };
        assert_eq!(upgrades(&sim), []);
        // Plates need the second level.
        let of_mill = |sim: &Sim| orders(sim, &Selection::of_building(mill), None);
        let plate = |sim: &Sim| named(&of_mill(sim), "Research Ford Plate").cloned();
        assert_eq!(plate(&sim).unwrap().state, State::Locked(2));
        sim.order(PLAYER, Command::Improve { building: mill });
        for _ in 0..620 {
            sim.step();
        }
        for upgrade in ["ford_plate", "river_steel"] {
            let (building, upgrade) = (mill, upgrade.into());
            sim.order(PLAYER, Command::Research { building, upgrade });
            for _ in 0..620 {
                sim.step();
            }
        }
        assert_eq!(plate(&sim), None, "known");
        let cost = |upgrade: &str| sim.data().upgrades[upgrade].cost;
        let (plates, steel) = (cost("ford_plate"), cost("river_steel"));
        // Plates for both, steel only for the swordsmen.
        let both = ("Ford Plate for 2".into(), Price::Costs(plates * 2));
        let one = ("River Steel".into(), Price::Costs(steel));
        assert_eq!(upgrades(&sim), [both, one.clone()]);
        let (battalions, upgrade) = (all, "ford_plate".into());
        sim.order(
            PLAYER,
            Command::Upgrade {
                battalions,
                upgrade,
            },
        );
        sim.step();
        assert_eq!(upgrades(&sim), [one]);
    }

    #[test]
    fn a_hero_alone_shows_what_is_still_to_learn() {
        let mut sim = playing(Faction::Valemark);
        let hero = put(&mut sim, "aldric_fenn");
        let soldiers = put(&mut sim, "bridgeward");
        let drill = |ids: &[BattalionId]| {
            let selection = Selection::of(ids.iter().copied());
            named(&orders(&sim, &selection, None), "Drill").cloned()
        };
        let alone = drill(&[hero]).unwrap();
        let level = sim.data().battalions["aldric_fenn"].hero.as_ref().unwrap();
        let level = level.abilities.iter().find(|a| a.name == "Drill").unwrap();
        assert_eq!(alone.state, State::Locked(level.level as usize));
        assert_eq!(alone.does, None);
        assert_eq!(drill(&[hero, soldiers]), None);
    }

    #[test]
    fn an_ability_waits_after_its_use() {
        let mut sim = playing(Faction::Valemark);
        let mut stats = sim.data().battalions["aldric_fenn"].clone();
        let abilities = stats.hero.iter_mut().flat_map(|hero| &mut hero.abilities);
        abilities.for_each(|ability| ability.level = 1);
        let at = sim.map().nearest_open_point(own_fortress(&sim).position());
        let hero = sim.spawn(PLAYER, &stats, at, cairnhold_sim::Vec2::from_ints(0, 1));
        let horn = |sim: &Sim| {
            let orders = orders(sim, &Selection::of([hero]), None);
            named(&orders, "River Horn").unwrap().clone()
        };
        assert_eq!(horn(&sim).state, State::Ready);
        let ability = "River Horn".into();
        sim.order(PLAYER, Command::UseAbility { hero, ability });
        for _ in 0..TICKS_PER_SECOND {
            sim.step();
        }
        let State::Waits { left, of } = horn(&sim).state else {
            panic!("{:?}", horn(&sim).state);
        };
        assert!(left < of && left + 3 > of, "{left} of {of}");
    }

    #[test]
    fn the_enemy_gets_no_orders() {
        let sim = crate::first_match();
        let theirs = sim.buildings().iter().find(|b| b.owner() == PlayerId(1));
        let selection = Selection::of_building(theirs.unwrap().id());
        assert_eq!(orders(&sim, &selection, None), []);
        assert_eq!(orders(&sim, &Selection::default(), None), []);
    }

    #[test]
    fn says_what_battalions_and_upgrades_are_for() {
        let data = GameData::builtin().unwrap();
        let about = about_battalion(&data.battalions["bridgeward"]);
        assert_eq!(about.split(" in ").next(), Some("15 soldiers"));
        assert!(about_battalion(&data.battalions["weirbow"]).contains("shoot"));
        assert!(about_upgrade(&data, "pitch_arrows").starts_with("Burning shots for "));
        for upgrade in data.upgrades.keys() {
            let about = about_upgrade(&data, upgrade);
            assert!(!about.ends_with("for ."), "{upgrade}");
        }
    }
}
