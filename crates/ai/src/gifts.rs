//! What heroes and powers do, and when.

use cairnhold_sim::{
    Armour, Battalion, Building, Command, DamageType, Effect, Fx, PowerEffect, Vec2,
};

use crate::army::{Field, distance, strength, total};

/// Metres within which a battalion counts as fighting someone.
const FIGHTING: Fx = Fx::from_int(25);
/// Metres at which a battalion is about to strike.
const CLOSE: Fx = Fx::from_int(12);
/// Metres within which riders choose their weapon by who is there.
const IN_REACH: Fx = Fx::from_int(45);
/// The least strength that is worth a strike, or a call for help.
const WORTH: i64 = 500;

/// Has heroes use what they can.
pub(crate) fn use_abilities(field: &Field, orders: &mut Vec<Command>) {
    for hero in field.own.iter().filter(|b| b.is_hero()) {
        let at = hero.position();
        let enemies = |range| field.enemies_near(at, range).count();
        let friends = |range| {
            let near = |b: &&&Battalion| distance(b.position(), at) <= range;
            let own = field.own.iter().filter(near);
            own.filter(|b| !b.is_hero() && !b.stats().crewed).count()
        };
        for ability in hero.abilities() {
            let is_time = match ability.does {
                Effect::Lead { .. } | Effect::Feed { .. } => false,
                Effect::Horn { range, .. } => enemies(range) >= 1,
                Effect::Grasp { range, .. } => enemies(range) >= 1,
                Effect::Drill { range, .. } => friends(range) >= 3,
                Effect::Raise { .. } => friends(FIGHTING) >= 2,
                Effect::Call { .. } => enemies(FIGHTING) >= 1,
            };
            if is_time && hero.ready_in(&ability.name) == Fx::ZERO {
                orders.push(Command::UseAbility {
                    hero: hero.id(),
                    ability: ability.name.clone(),
                });
            }
        }
    }
}

/// Poisons blades for those in a fight, has archers shoot poison at who they fight, and has riders shoot at pikes and strike at all
/// others.
pub(crate) fn use_weapons(field: &Field, orders: &mut Vec<Command>) {
    let (mut poison, mut swap) = (Vec::new(), Vec::new());
    for battalion in field.own.iter().filter(|b| !b.is_routed()) {
        let near = |range| field.enemies_near(battalion.position(), range);
        if battalion.can_poison() == Some(true) && near(CLOSE).next().is_some() {
            poison.push(battalion.id());
        }
        // Against the strongest enemy that they needn't walk to.
        let volley = battalion.stats().volley.map(|volley| volley.range);
        if let Some(range) = volley.filter(|_| battalion.can_shoot_poison() == Some(true))
            && battalion.target().is_some()
            && !battalion.fighting()
        {
            let target = near(range).max_by_key(|b| (strength(b), b.id()));
            if let Some(target) = target.map(Battalion::id) {
                let battalions = vec![battalion.id()];
                orders.push(Command::ShootPoison { battalions, target });
            }
        }
        if battalion.can_swap() {
            let is_pike =
                |b: &&Battalion| matches!(b.stats().armour, Armour::Pikeman | Armour::HeavyPikeman);
            let pikes = total(near(IN_REACH).filter(is_pike));
            let bows = pikes * 2 > total(near(IN_REACH));
            if bows != battalion.has_bow_out() {
                swap.push(battalion.id());
            }
        }
    }
    if !poison.is_empty() {
        orders.push(Command::PoisonBlades { battalions: poison });
    }
    if !swap.is_empty() {
        orders.push(Command::SwapWeapons { battalions: swap });
    }
}

/// Chooses powers as soon as there are points, and uses each where it does most.
/// `search` is where the army would look for the enemy.
pub(crate) fn use_powers(field: &Field, search: Option<Vec2>, orders: &mut Vec<Command>) {
    let view = field.view;
    let all = view.data().powers.iter();
    let open = all
        .clone()
        .filter(|(name, _)| view.can_choose(name).is_ok());
    if let Some((power, _)) = open.min_by_key(|(name, power)| (power.cost, *name)) {
        let power = power.clone();
        orders.push(Command::ChoosePower { power });
    }
    for (name, power) in all {
        let place = match &power.does {
            PowerEffect::Tithe { .. } => None,
            PowerEffect::Heal { .. } => {
                best(own_places(field), 6, |at| hurt(field, at, power.range))
            }
            PowerEffect::Bless { .. } => best(own_places(field), 2, |at| {
                let near = |b: &&&Battalion| distance(b.position(), at) <= power.range;
                let own = field.own.iter().filter(near);
                let fights =
                    |b: &&&Battalion| field.enemies_near(b.position(), FIGHTING).next().is_some();
                own.filter(fights).count() as i64
            }),
            PowerEffect::Mend { .. } => {
                let me = view.player();
                let own: Vec<_> = view.buildings().filter(|b| b.owner() == me).collect();
                let places = own.iter().map(|b| b.position()).collect();
                best(places, 1000, |at| {
                    let near = own
                        .iter()
                        .filter(|b| distance(b.position(), at) <= power.range);
                    near.map(|b| i64::from((b.full_health() - b.health()).floor()))
                        .sum()
                })
            }
            PowerEffect::Reveal { .. } => search.filter(|_| field.targets.is_empty()),
            PowerEffect::Strike { kind, friends, .. } => {
                let siege = *kind == DamageType::Siege;
                best(enemy_places(field, siege), WORTH, |at| {
                    let mut worth = 0;
                    // Those on the move will be somewhere else by then.
                    let still = |b: &&Battalion| b.destination().is_none();
                    worth += total(field.enemies_near(at, power.range).filter(still));
                    if siege {
                        let near = |b: &&&Building| is_near(b, at, power.range);
                        let targets = field.targets.iter().filter(near);
                        worth += targets.map(|b| i64::from(b.stats().cost)).sum::<i64>();
                    }
                    if *friends {
                        let near = |b: &&&Battalion| distance(b.position(), at) <= power.range;
                        let own = field.own.iter().filter(near);
                        worth -= 2 * own.map(|b| strength(b)).sum::<i64>();
                    }
                    worth
                })
            }
            // Next to whoever is fighting the most enemies.
            PowerEffect::Summon { .. } => best(own_places(field), WORTH, |at| {
                total(field.enemies_near(at, FIGHTING))
            }),
        };
        if let Some(at) = place
            && view.can_use(name, at).is_ok()
        {
            let power = name.clone();
            orders.push(Command::UsePower { power, at });
        }
    }
}

fn is_near(building: &Building, at: Vec2, range: Fx) -> bool {
    distance(building.position(), at) <= range
}

fn own_places(field: &Field) -> Vec<Vec2> {
    field.own.iter().map(|b| b.position()).collect()
}

fn enemy_places(field: &Field, with_buildings: bool) -> Vec<Vec2> {
    let battalions = field.enemies.iter().map(|b| b.position());
    let buildings = field.targets.iter().filter(|_| with_buildings);
    battalions.chain(buildings.map(|b| b.position())).collect()
}

/// Soldiers' worth of health that is missing around a place.
fn hurt(field: &Field, at: Vec2, range: Fx) -> i64 {
    let mut missing = Fx::ZERO;
    for battalion in &field.own {
        for soldier in battalion.soldiers() {
            if distance(soldier.position, at) <= range {
                missing += Fx::ONE - soldier.health / battalion.stats().health;
            }
        }
    }
    i64::from(missing.floor())
}

/// The place that is worth the most, if one is worth enough.
fn best(places: Vec<Vec2>, least: i64, worth: impl Fn(Vec2) -> i64) -> Option<Vec2> {
    let places = places.into_iter().map(|at| (worth(at), at.x, at.y));
    let (worth, x, y) = places.max()?;
    (worth >= least).then_some(Vec2 { x, y })
}

/// Whether a hero has less than this part of their health. Left alone, they heal.
pub(crate) fn is_below(hero: &Battalion, percent: i32) -> bool {
    let health = hero.soldiers().first().map_or(Fx::ZERO, |s| s.health);
    health < hero.stats().health * Fx::ratio(percent, 100)
}
