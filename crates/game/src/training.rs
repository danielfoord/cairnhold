//! What the selection can do: what a building trains and researches, and where they
//! go; for battalions, how they react to enemies and the upgrades to buy.

use bevy::{light::NotShadowCaster, prelude::*, ui_widgets::Activate};
use cairnhold_sim::{
    Ability, Battalion, BattalionId, BattalionStats, Building, BuildingId, CannotUpgrade, Command,
    Effect, Gain, GameData, Map, Rally, Sim, Stance,
};

use crate::{
    Match,
    builder::Builder,
    buildings::{GOLD, WARNING, height_of},
    hud::{About, GAP, RIGHT, panel, study_name, tip_line},
    look::{FAINT, Skin, TEXT, button_look, button_of, label},
    menu::Menu,
    models,
    powers::{Aim, Aiming},
    selection::{MarkLook, PLAYER, Selection},
    terrain::drawn_height,
};

pub struct TrainingPlugin;

#[derive(Component)]
struct Panel;

/// What a button in the panel does.
#[derive(Component, Clone, Debug, PartialEq)]
pub enum Action {
    Train(BuildingId, String),
    Cancel(BuildingId, usize),
    Repair(BuildingId),
    Sell(BuildingId),
    /// Locks a gate, or unlocks it.
    Gate(BuildingId),
    Research(BuildingId, String),
    StopResearch(BuildingId),
    /// Buys its next level.
    Improve(BuildingId),
    /// For all selected battalions that can have it.
    Upgrade(String),
    Stance(Stance),
    /// Change between blades and bows.
    Swap,
    Poison,
    /// Has the next click pick an enemy to shoot poison at.
    Volley,
    /// Of a hero, by its name.
    Ability(BattalionId, String),
}

/// Why something can't be bought.
#[derive(Component)]
struct Obstacle;

/// The line around the selected building.
#[derive(Component)]
struct Outline;

#[derive(Component)]
struct Flag;

/// What the panel shows. It is made again when this changes.
#[derive(Clone, PartialEq)]
enum Shown {
    Building(BuildingState),
    Battalions {
        /// If they all have the same.
        stance: Option<Stance>,
        /// For those who carry both, whether the first has a bow in hand.
        bows: Option<bool>,
        /// For those with poison for their blades, whether anyone can use it now.
        poison: Option<bool>,
        /// The same for those who can shoot poison.
        volley: Option<bool>,
        offers: Vec<Offer>,
        /// What the selected heroes can use.
        abilities: Vec<(BattalionId, Ability)>,
    },
}

/// An upgrade that some of the selected battalions can have.
#[derive(Clone, Debug, PartialEq)]
struct Offer {
    upgrade: String,
    battalions: usize,
}

#[derive(Clone, PartialEq)]
struct BuildingState {
    building: BuildingId,
    finished: bool,
    damaged: bool,
    repairing: bool,
    locked: bool,
    /// The heroes that can come here, and what they cost.
    heroes: Vec<(String, u32)>,
    /// What can still be researched here.
    unknown: Vec<String>,
    /// How many levels it has gained, and whether it is working on something.
    rank: usize,
    busy: bool,
}

impl Plugin for TrainingPlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(act)
            .add_systems(Startup, setup.run_if(resource_exists::<Menu>))
            .add_systems(
                Update,
                (
                    (show_panel, write_panel).chain(),
                    show_outline.run_if(resource_exists::<MarkLook>),
                    show_flag,
                )
                    .run_if(resource_exists::<Menu>),
            );
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Panel,
        panel(Node {
            position_type: PositionType::Absolute,
            bottom: px(GAP),
            right: px(GAP),
            width: px(RIGHT),
            ..default()
        }),
        Visibility::Hidden,
    ));
    commands.spawn((
        Flag,
        Mesh3d(meshes.add(models::rally_flag())),
        MeshMaterial3d(materials.add(StandardMaterial {
            cull_mode: None,
            perceptual_roughness: 0.9,
            ..default()
        })),
        Visibility::Hidden,
    ));
}

/// The player's selected building, if it still stands.
pub fn selected<'a>(sim: &'a Sim, selection: &Selection) -> Option<&'a Building> {
    let building = sim.building(selection.building()?)?;
    (building.owner() == PLAYER).then_some(building)
}

fn show_panel(
    mut commands: Commands,
    current: Res<Match>,
    selection: Res<Selection>,
    panel: Single<(Entity, &mut Visibility), With<Panel>>,
    mut shown: Local<Option<Shown>>,
) {
    let sim = &current.0;
    let building = selected(sim, &selection);
    let stances: Vec<Stance> = selection
        .battalions()
        .iter()
        .filter_map(|&id| sim.battalion(id))
        .filter(|battalion| !battalion.is_builder())
        .map(|battalion| battalion.stance())
        .collect();
    let next = building.map(|building| {
        Shown::Building(BuildingState {
            building: building.id(),
            finished: building.is_finished(),
            damaged: building.is_damaged(),
            repairing: building.is_repairing(),
            locked: building.is_locked(),
            heroes: heroes(sim, building),
            unknown: unknown(sim, building),
            rank: building.rank(),
            busy: building.study().is_some(),
        })
    });
    let next = next.or_else(|| {
        let first = *stances.first()?;
        Some(Shown::Battalions {
            stance: stances.iter().all(|&s| s == first).then_some(first),
            bows: bows(sim, &selection),
            poison: any_ready(sim, &selection, Battalion::can_poison),
            volley: any_ready(sim, &selection, Battalion::can_shoot_poison),
            offers: offers(sim, &selection),
            abilities: abilities(sim, &selection),
        })
    });
    if *shown == next {
        return;
    }
    let (panel, mut visibility) = panel.into_inner();
    commands.entity(panel).despawn_children();
    *visibility = match next {
        Some(_) => Visibility::Inherited,
        None => Visibility::Hidden,
    };
    *shown = next;
    if let Some(Shown::Battalions {
        stance,
        bows,
        poison,
        volley,
        offers,
        abilities,
    }) = &*shown
    {
        commands.entity(panel).with_children(|panel| {
            battalion_buttons(
                panel,
                sim,
                (*stance, *bows),
                (*poison, *volley),
                offers,
                abilities,
            );
        });
    }
    let Some(building) = building.filter(|_| matches!(*shown, Some(Shown::Building(_)))) else {
        return;
    };
    let name = |kind: &str| {
        let stats = sim.data().battalions.get(kind);
        stats.map_or(String::new(), |stats| stats.name.clone())
    };
    commands.entity(panel).with_children(|panel| {
        panel.spawn(label("Orders", 16.0, TEXT));
        if building.is_finished() {
            for (kind, cost) in heroes(sim, building) {
                let action = Action::Train(building.id(), kind.clone());
                let about = sim.data().battalions.get(&kind).map(about_hero);
                let text = match sim.fallen(PLAYER, &kind) {
                    Some(_) => "Bring back",
                    None => "Call to battle",
                };
                panel.spawn(label(&name(&kind), 13.0, GOLD));
                offer_button(panel, action, text, cost, about.unwrap_or_default());
            }
            for kind in &building.stats().trains {
                let stats = sim.data().battalions.get(kind);
                let Some(stats) = stats.filter(|stats| stats.hero.is_none()) else {
                    continue;
                };
                let action = Action::Train(building.id(), kind.clone());
                let text = format!("Train {}", stats.name);
                offer_button(panel, action, &text, stats.cost, about_battalion(stats));
            }
            for upgrade in unknown(sim, building) {
                let Some(stats) = sim.data().upgrades.get(&upgrade) else {
                    continue;
                };
                let action = Action::Research(building.id(), upgrade.clone());
                let text = format!("Research {}", stats.name);
                let about = about_upgrade(sim.data(), &upgrade);
                offer_button(panel, action, &text, stats.research_cost, about);
            }
            let next = building.next_rank().filter(|next| next.cost > 0);
            if let Some(next) = next.filter(|_| building.study().is_none()) {
                let action = Action::Improve(building.id());
                let text = format!("Raise to level {}", building.rank() + 2);
                offer_button(panel, action, &text, next.cost, about_level(sim, building));
            }
        }
        if building.is_finished() && building.stats().gate {
            let text = if building.is_locked() {
                "Unlock the gate"
            } else {
                "Lock the gate"
            };
            panel.spawn((
                Action::Gate(building.id()),
                button_look(percent(100), JustifyContent::Center),
                children![label(text, 14.0, TEXT)],
            ));
        }
        if building.is_damaged() && !building.needs_builder() {
            let text = if building.is_repairing() {
                "Stop repairs"
            } else {
                "Repair"
            };
            panel.spawn((
                Action::Repair(building.id()),
                button_look(percent(100), JustifyContent::Center),
                children![label(text, 14.0, TEXT)],
            ));
        }
        if let Some(price) = sim.sale_price(PLAYER, building.id()) {
            let (text, about) = if building.is_finished() {
                let about = "It is gone at once, with all that is in training.";
                (format!("Sell for {price}"), about)
            } else {
                (
                    format!("Cancel, {price} back"),
                    "You get all of its price back.",
                )
            };
            panel.spawn((
                Action::Sell(building.id()),
                About(about.into()),
                button_look(percent(100), JustifyContent::Center),
                children![label(&text, 14.0, FAINT)],
            ));
        }
        if building.needs_builder() && (!building.is_finished() || building.is_damaged()) {
            panel.spawn(tip_line(
                "Select a builder, then right click it to work on it.",
            ));
        } else if building.is_finished() && !building.stats().trains.is_empty() {
            panel.spawn(tip_line("Right click the ground to set where they go."));
        } else {
            panel.spawn(tip_line(""));
        }
    });
}

fn battalion_buttons(
    panel: &mut ChildSpawnerCommands,
    sim: &Sim,
    (current, bows): (Option<Stance>, Option<bool>),
    (poison, volley): (Option<bool>, Option<bool>),
    offers: &[Offer],
    abilities: &[(BattalionId, Ability)],
) {
    panel.spawn(label("Orders", 16.0, TEXT));
    let row = Node {
        column_gap: px(5),
        ..default()
    };
    panel.spawn(row).with_children(|row| {
        for (key, stance, about) in STANCES {
            let (skin, color) = if current == Some(stance) {
                (Skin::Chosen, GOLD)
            } else {
                (Skin::Stone, TEXT)
            };
            row.spawn((
                Action::Stance(stance),
                About(format!("{about} Key: {key}.")),
                button_of(
                    skin,
                    Node {
                        flex_grow: 1.0,
                        height: px(28),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        ..default()
                    },
                ),
                children![label(&format!("{stance:?}"), 13.0, color)],
            ));
        }
    });
    if let Some(ready) = poison {
        let (text, color) = if ready {
            ("Poison blades", TEXT)
        } else {
            ("Poison blades (soon)", WARNING)
        };
        panel.spawn((
            Action::Poison,
            About("For 20 seconds their blows go on hurting. Once a minute.".into()),
            button_look(percent(100), JustifyContent::Center),
            children![label(text, 14.0, color)],
        ));
    }
    if let Some(ready) = volley {
        let (text, color) = if ready {
            ("Poison arrows", TEXT)
        } else {
            ("Poison arrows (soon)", WARNING)
        };
        panel.spawn((
            Action::Volley,
            About("Then click an enemy: one volley that goes on hurting. Every 45 seconds.".into()),
            button_look(percent(100), JustifyContent::Center),
            children![label(text, 14.0, color)],
        ));
    }
    if let Some(bows) = bows {
        let text = if bows {
            "Take up blades"
        } else {
            "Take up bows"
        };
        panel.spawn((
            Action::Swap,
            About("Bows reach far, but blades do much more. Key: V.".into()),
            button_look(percent(100), JustifyContent::Center),
            children![label(text, 14.0, TEXT)],
        ));
    }
    for (hero, ability) in abilities {
        let action = Action::Ability(*hero, ability.name.clone());
        panel.spawn((
            action.clone(),
            About(about_ability(ability)),
            button_look(percent(100), JustifyContent::Center),
            children![label(&ability.name, 14.0, GOLD)],
        ));
        panel.spawn((Obstacle, action, label("", 12.0, WARNING)));
    }
    for offer in offers {
        let Some(stats) = sim.data().upgrades.get(&offer.upgrade) else {
            continue;
        };
        let text = match offer.battalions {
            1 => stats.name.clone(),
            many => format!("{} for {many}", stats.name),
        };
        let cost = stats.cost * offer.battalions as u32;
        let about = about_upgrade(sim.data(), &offer.upgrade);
        let action = Action::Upgrade(offer.upgrade.clone());
        offer_button(panel, action, &text, cost, about);
    }
    let tip = "Right click to move or attack. With Alt they fight whoever they meet.";
    panel.spawn(tip_line(tip));
}

/// Whether any of the chosen who can do something can do it now.
fn any_ready(
    sim: &Sim,
    selection: &Selection,
    can: fn(&Battalion) -> Option<bool>,
) -> Option<bool> {
    let chosen = selection.battalions().iter();
    let ready = chosen.filter_map(|&id| can(sim.battalion(id)?));
    ready.reduce(|a, b| a || b)
}

/// Whether the first of the chosen who carry blades and bows has the bow in hand.
fn bows(sim: &Sim, selection: &Selection) -> Option<bool> {
    let chosen = selection.battalions().iter();
    let mut both = chosen
        .filter_map(|&id| sim.battalion(id))
        .filter(|b| b.can_swap());
    both.next().map(|b| b.has_bow_out())
}

const STANCES: [(&str, Stance, &str); 3] = [
    (
        "Z",
        Stance::Hold,
        "They stay, and fight what comes to them.",
    ),
    (
        "X",
        Stance::Defend,
        "They meet enemies nearby, then go back.",
    ),
    (
        "C",
        Stance::Pursue,
        "They go after enemies and don't give up.",
    ),
];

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

/// What the player's selected heroes can use, now or once it is ready.
fn abilities(sim: &Sim, selection: &Selection) -> Vec<(BattalionId, Ability)> {
    let chosen = selection.battalions().iter();
    let heroes = chosen.filter_map(|&id| sim.battalion(id));
    heroes
        .filter(|hero| hero.owner() == PLAYER)
        .flat_map(|hero| hero.abilities().map(|ability| (hero.id(), ability.clone())))
        .filter(|(_, ability)| ability.does.is_used())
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
        "A hero, for {} of the army limit. {}. If they fall, they can come back here",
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
    about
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
    format!("{does} for {}", names.join(", "))
}

/// A button with a price, and a line for why it can't be bought now.
fn offer_button(
    panel: &mut ChildSpawnerCommands,
    action: Action,
    text: &str,
    cost: u32,
    about: String,
) {
    panel.spawn((
        action.clone(),
        About(about),
        button_look(percent(100), JustifyContent::SpaceBetween),
        children![
            label(text, 14.0, TEXT),
            label(&cost.to_string(), 14.0, FAINT)
        ],
    ));
    panel.spawn((Obstacle, action, label("", 12.0, WARNING)));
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

/// Whether a battalion could have an upgrade if the player had the money.
fn wants(sim: &Sim, battalion: BattalionId, upgrade: &str) -> bool {
    matches!(
        sim.can_upgrade(PLAYER, battalion, upgrade),
        Ok(()) | Err(CannotUpgrade::TooExpensive)
    )
}

fn offers(sim: &Sim, selection: &Selection) -> Vec<Offer> {
    let count = |upgrade: &String| {
        let battalions = selection.battalions().iter();
        battalions.filter(|&&id| wants(sim, id, upgrade)).count()
    };
    let upgrades = sim.data().upgrades.keys();
    upgrades
        .map(|upgrade| Offer {
            upgrade: upgrade.clone(),
            battalions: count(upgrade),
        })
        .filter(|offer| offer.battalions > 0)
        .collect()
}

/// Why a button does nothing now. Empty if it works.
fn obstacle(sim: &Sim, action: &Action) -> String {
    let reason = match action {
        Action::Train(id, kind) => sim
            .can_train(PLAYER, *id, kind)
            .err()
            .map(|reason| reason.to_string()),
        Action::Research(id, upgrade) => sim
            .can_research(PLAYER, *id, upgrade)
            .err()
            .map(|reason| reason.to_string()),
        Action::Improve(id) => sim
            .can_improve(PLAYER, *id)
            .err()
            .map(|reason| reason.to_string()),
        Action::Ability(hero, ability) => sim.battalion(*hero).and_then(|hero| {
            let left = hero.ready_in(ability).to_f32().ceil();
            if left > 0.0 {
                return Some(format!("Ready in {left} s"));
            }
            let does = hero.abilities().find(|a| a.name == *ability)?.does;
            match does {
                Effect::Call { range, each, .. } => {
                    let fallen = sim.fallen_near(hero.position(), range);
                    (fallen < each).then(|| format!("Only {fallen} of {each} fell near here"))
                }
                _ => None,
            }
        }),
        Action::Upgrade(upgrade) => {
            let cost = sim
                .data()
                .upgrades
                .get(upgrade)
                .map_or(0, |stats| stats.cost);
            (cost > sim.money(PLAYER)).then(|| CannotUpgrade::TooExpensive.to_string())
        }
        _ => None,
    };
    reason.unwrap_or_default()
}

/// Says what stands in the way of buying things.
fn write_panel(
    current: Res<Match>,
    mut obstacles: Query<(&Action, &mut Text, &mut Node), With<Obstacle>>,
) {
    for (action, mut text, mut node) in &mut obstacles {
        let now = obstacle(&current.0, action);
        if text.0 != now {
            node.display = if now.is_empty() {
                Display::None
            } else {
                Display::Flex
            };
            text.0 = now;
        }
    }
}

pub fn status(sim: &Sim, building: &Building) -> String {
    let percent = |progress: f32| (progress * 100.0).floor();
    if !building.is_finished() {
        let done = percent(building.progress().to_f32());
        let id = Some(building.id());
        let has_builder = sim.battalions().iter().any(|b| b.works_on() == id);
        return if has_builder || !building.needs_builder() {
            format!("Building: {done}%")
        } else {
            format!("Building: {done}%, needs a builder")
        };
    }
    let rank = match building.rank() {
        0 => String::new(),
        rank => format!("  level {}", rank + 1),
    };
    let (health, full) = (building.health().to_f32(), building.full_health().to_f32());
    let mut state = format!("{health:.0}/{full:.0} health{rank}");
    if let Some(study) = building.study() {
        let name = study_name(sim, study);
        let done = percent(study.progress().to_f32());
        state += &format!("\n{name}: {done}%");
    }
    match building.queue() {
        [] => state,
        [first, waiting @ ..] => {
            let done = percent(first.progress().to_f32());
            format!("{state}\nTraining: {done}%, {} waiting", waiting.len())
        }
    }
}

fn act(
    click: On<Activate>,
    actions: Query<&Action>,
    selection: Res<Selection>,
    mut aiming: Option<ResMut<Aiming>>,
    mut current: ResMut<Match>,
) {
    let command = match actions.get(click.entity).cloned() {
        Ok(Action::Train(building, kind)) => Command::Train { building, kind },
        Ok(Action::Cancel(building, place)) => Command::CancelTraining { building, place },
        Ok(Action::Sell(building)) => Command::Sell { building },
        Ok(Action::Repair(building)) => Command::Repair { building },
        Ok(Action::Gate(building)) => Command::ToggleGate { building },
        Ok(Action::Research(building, upgrade)) => Command::Research { building, upgrade },
        Ok(Action::Improve(building)) => Command::Improve { building },
        Ok(Action::StopResearch(building)) => Command::CancelResearch { building },
        Ok(Action::Upgrade(upgrade)) => Command::Upgrade {
            battalions: selection.battalions().iter().copied().collect(),
            upgrade,
        },
        Ok(Action::Stance(stance)) => Command::SetStance {
            battalions: selection.battalions().iter().copied().collect(),
            stance,
        },
        Ok(Action::Poison) => Command::PoisonBlades {
            battalions: selection.battalions().iter().copied().collect(),
        },
        Ok(Action::Volley) => {
            let ready = any_ready(&current.0, &selection, Battalion::can_shoot_poison);
            if let Some(aiming) = aiming.as_mut().filter(|_| ready == Some(true)) {
                aiming.0 = Some(Aim::Poison);
            }
            return;
        }
        Ok(Action::Swap) => Command::SwapWeapons {
            battalions: selection.battalions().iter().copied().collect(),
        },
        Ok(Action::Ability(hero, ability)) => Command::UseAbility { hero, ability },
        Err(_) => return,
    };
    current.0.order(PLAYER, command);
}

/// A line on the ground around a building.
fn outline(map: &Map, building: &Building) -> Mesh {
    let site = building.site();
    let size = site.extent(building.stats().size);
    let side = cairnhold_sim::CELL_SIZE as f32;
    let (west, south) = (site.corner.x as f32 * side, site.corner.y as f32 * side);
    let (east, north) = (west + size.0 as f32 * side, south + size.1 as f32 * side);
    let out = 0.8;
    let corners = [
        Vec2::new(west - out, south - out),
        Vec2::new(east + out, south - out),
        Vec2::new(east + out, north + out),
        Vec2::new(west - out, north + out),
    ];
    let mut f = Builder {
        coarse: true,
        ..default()
    };
    let on_ground = |at: Vec2| Vec3::new(at.x, drawn_height(map, at.x, at.y) + 0.22, -at.y);
    for (i, &from) in corners.iter().enumerate() {
        let to = corners[(i + 1) % 4];
        let steps = from.distance(to).ceil() as i32;
        for step in 0..steps {
            let point = |step: i32| on_ground(from.lerp(to, step as f32 / steps as f32));
            f.limb(point(step), point(step + 1), [0.07, 0.07], Vec3::ONE);
        }
    }
    f.build()
}

fn show_outline(
    mut commands: Commands,
    current: Res<Match>,
    selection: Res<Selection>,
    look: Res<MarkLook>,
    outlines: Query<Entity, With<Outline>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut shown: Local<Option<BuildingId>>,
) {
    let building = selected(&current.0, &selection);
    let id = building.map(|building| building.id());
    if *shown == id {
        return;
    }
    *shown = id;
    for outline in &outlines {
        commands.entity(outline).despawn();
    }
    if let Some(building) = building {
        commands.spawn((
            Outline,
            Mesh3d(meshes.add(outline(current.0.map(), building))),
            MeshMaterial3d(look.selected.clone()),
            NotShadowCaster,
        ));
    }
}

fn show_flag(
    current: Res<Match>,
    selection: Res<Selection>,
    flag: Single<(&mut Transform, &mut Visibility), With<Flag>>,
) {
    let (mut transform, mut visibility) = flag.into_inner();
    let rally = selected(&current.0, &selection).and_then(|building| building.rally());
    let at = match rally {
        Some(Rally::To(at)) => Some(at),
        Some(Rally::Join(battalion)) => current.0.battalion(battalion).map(|b| b.position()),
        None => None,
    };
    visibility.set_if_neq(match at {
        Some(_) => Visibility::Inherited,
        None => Visibility::Hidden,
    });
    if let Some(at) = at {
        let (x, y) = (at.x.to_f32(), at.y.to_f32());
        let height = drawn_height(current.0.map(), x, y);
        transform.set_if_neq(Transform::from_xyz(x, height, -y));
    }
}

/// The nearest building along a line of sight: one of the player's, or one that they
/// can attack.
pub fn building_under(sim: &Sim, ray: Ray3d, ours: bool) -> Option<BuildingId> {
    building_where(sim, ray, |building| {
        (building.owner() == PLAYER) == ours && !building.is_free()
    })
}

/// The nearest building of some sort along a line of sight.
pub fn building_where(
    sim: &Sim,
    ray: Ray3d,
    wanted: impl Fn(&Building) -> bool,
) -> Option<BuildingId> {
    /// Metres above its yard that still count as part of a building.
    const TALL: f32 = 5.0;
    let own: Vec<(&Building, f32)> = sim
        .view(PLAYER)
        .buildings()
        .filter(|building| wanted(building))
        .map(|building| {
            (
                building,
                height_of(sim.map(), building.stats(), building.site()),
            )
        })
        .collect();
    (1..1600).find_map(|step| {
        let at = ray.get_point(step as f32 * 0.25);
        let hit = own.iter().find(|(building, base)| {
            at.y < base + TALL && building.covers(crate::terrain::point(at.x, -at.z))
        });
        hit.map(|(building, _)| building.id())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn down_on(x: f32, z: f32) -> Ray3d {
        // From the south, like the camera.
        let to = Vec3::new(x, 0.0, z);
        let from = to + Vec3::new(0.0, 40.0, 30.0);
        Ray3d::new(from, Dir3::new(to - from).unwrap())
    }

    #[test]
    fn a_click_on_a_building_finds_it() {
        let mut sim = crate::first_match();
        let hidden = sim.clone();
        sim.reveal_map(PLAYER);
        let [ours, theirs] = sim.buildings() else {
            panic!("two fortresses");
        };
        let at = |building: &Building| {
            let at = building.position();
            down_on(at.x.to_f32(), -at.y.to_f32())
        };
        assert_eq!(building_under(&sim, at(ours), true), Some(ours.id()));
        assert_eq!(building_under(&sim, at(theirs), true), None);
        assert_eq!(building_under(&sim, at(theirs), false), Some(theirs.id()));
        assert_eq!(building_under(&hidden, at(theirs), false), None);
        assert_eq!(building_under(&sim, down_on(90.0, -90.0), true), None);
    }

    #[test]
    fn researched_upgrades_are_offered_to_those_who_lack_them() {
        let mut sim = crate::first_match();
        sim.grant(PLAYER, 5000);
        let near = sim.buildings()[0].position();
        let site = sim.nearest_site(PLAYER, "hammer_mill", near, 0).unwrap();
        let building = sim.found(PLAYER, "hammer_mill", site).unwrap();
        let all: Vec<_> = sim.battalions().iter().map(|b| b.id()).collect();
        let selection = Selection::of(all.clone());
        assert_eq!(offers(&sim, &selection), []);
        assert_eq!(unknown(&sim, sim.building(building).unwrap()).len(), 2);
        // Plates need the second level.
        let needs = CannotUpgrade::NeedsLevel(2);
        assert_eq!(sim.can_research(PLAYER, building, "ford_plate"), Err(needs));
        sim.order(PLAYER, Command::Improve { building });
        for _ in 0..620 {
            sim.step();
        }
        for upgrade in ["ford_plate", "river_steel"] {
            let upgrade = upgrade.into();
            sim.order(PLAYER, Command::Research { building, upgrade });
            for _ in 0..620 {
                sim.step();
            }
        }
        let offer = |upgrade: &str, battalions| Offer {
            upgrade: upgrade.into(),
            battalions,
        };
        // Plates for both, steel only for the swordsmen.
        assert_eq!(
            offers(&sim, &selection),
            [offer("ford_plate", 2), offer("river_steel", 1)]
        );
        let upgrade = "ford_plate".into();
        let battalions = all;
        let command = Command::Upgrade {
            battalions,
            upgrade,
        };
        sim.order(PLAYER, command);
        sim.step();
        assert_eq!(offers(&sim, &selection), [offer("river_steel", 1)]);
    }

    /// An app with only the panel's plugin, and the buttons in it.
    fn panel_of(sim: Sim, selection: Selection) -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Image>()
            .init_asset::<Mesh>()
            .init_asset::<StandardMaterial>()
            .init_resource::<ButtonInput<KeyCode>>()
            .insert_resource(crate::settings::Settings::default())
            .insert_resource(selection)
            .insert_resource(Match(sim))
            .add_plugins((
                crate::menu::MenuPlugin {
                    open: false,
                    save: false,
                },
                TrainingPlugin,
            ));
        app.update();
        app
    }

    fn press(app: &mut App, wanted: &Action) {
        let world = app.world_mut();
        let mut buttons = world.query_filtered::<(Entity, &Action), Without<Obstacle>>();
        let found = buttons.iter(world).find(|(_, action)| *action == wanted);
        let entity = found
            .unwrap_or_else(|| panic!("no button for {wanted:?}"))
            .0;
        world.trigger(Activate { entity });
        world.resource_mut::<Match>().0.step();
        app.update();
    }

    #[test]
    fn buttons_give_orders() {
        let mut sim = crate::first_match();
        sim.grant(PLAYER, 5000);
        let own = sim.battalions()[0].id();
        let mut app = panel_of(sim, Selection::of([own]));
        press(&mut app, &Action::Stance(Stance::Hold));
        let sim = &app.world().resource::<Match>().0;
        assert_eq!(sim.battalion(own).unwrap().stance(), Stance::Hold);

        let mut sim = sim.clone();
        let near = sim.buildings()[0].position();
        let site = sim.nearest_site(PLAYER, "muster_hall", near, 0).unwrap();
        let hall = sim.found(PLAYER, "muster_hall", site).unwrap();
        let mut app = panel_of(sim, Selection::of_building(hall));
        press(&mut app, &Action::Train(hall, "bridgeward".into()));
        let sim = &app.world().resource::<Match>().0;
        assert_eq!(sim.building(hall).unwrap().queue().len(), 1);
    }

    #[test]
    fn those_who_can_change_weapons_have_buttons_for_it() {
        let mut sim = crate::first_match();
        let data = GameData::builtin().unwrap();
        let mut put = |kind: &str, east| {
            let at = cairnhold_sim::Vec2::from_ints(east, 60);
            let north = cairnhold_sim::Vec2::from_ints(0, 1);
            sim.spawn(PLAYER, &data.battalions[kind], at, north)
        };
        let (stags, moss) = (put("rootstag", 110), put("mossbound", 130));
        let mut app = panel_of(sim, Selection::of([stags, moss]));
        press(&mut app, &Action::Swap);
        press(&mut app, &Action::Poison);
        let sim = &app.world().resource::<Match>().0;
        assert!(sim.battalion(stags).unwrap().has_bow_out());
        assert_eq!(sim.battalion(moss).unwrap().can_poison(), Some(false));
    }

    #[test]
    fn says_what_battalions_and_upgrades_are_for() {
        let data = GameData::builtin().unwrap();
        assert_eq!(
            about_battalion(&data.battalions["bridgeward"])
                .split(" in ")
                .next(),
            Some("15 soldiers")
        );
        assert!(about_battalion(&data.battalions["weirbow"]).contains("shoot"));
        assert!(about_upgrade(&data, "pitch_arrows").starts_with("Burning shots for "));
        for upgrade in data.upgrades.keys() {
            assert!(
                !about_upgrade(&data, upgrade).ends_with("for "),
                "{upgrade}"
            );
        }
    }

    #[test]
    fn an_army_has_room_to_grow_at_the_start() {
        let mut sim = crate::first_match();
        let points = sim.command_points(PLAYER);
        assert!(points.fits(60), "{points:?}");
        let near = sim.buildings()[0].position();
        let site = sim.nearest_site(PLAYER, "muster_hall", near, 0).unwrap();
        let hall = sim.found(PLAYER, "muster_hall", site).unwrap();
        assert_eq!(
            status(&sim, sim.building(hall).unwrap()),
            "3000/3000 health"
        );
        for kind in ["bridgeward", "bridgeward"] {
            let (building, kind) = (hall, kind.into());
            sim.order(PLAYER, Command::Train { building, kind });
        }
        for _ in 0..100 {
            sim.step();
        }
        let shown = status(&sim, sim.building(hall).unwrap());
        assert_eq!(
            shown, "3000/3000 health\nTraining: 25%, 0 waiting",
            "only one fits"
        );
    }
}
