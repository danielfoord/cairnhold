//! Powers, through the public interface.

use cairnhold_sim::{
    Attack, BattalionId, CannotUse, Cell, Command, DamageType, Destination, Faction, Fx, GameData,
    Map, PlayerId, PowerEffect, Sim, Site, Stance, TICKS_PER_SECOND, Vec2, Visibility,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

/// A match where we have some powers.
fn with(faction: Faction, powers: &[&str]) -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(100); 100]));
    let other = match faction {
        Faction::Valemark => Faction::HollowCourt,
        _ => Faction::Valemark,
    };
    sim.join(US, faction);
    sim.join(THEM, other);
    sim.reveal_map(US);
    sim.grant_points(US, 200);
    for power in powers {
        choose(&mut sim, power);
        assert!(sim.has_power(US, power), "{power}");
    }
    sim
}

fn choose(sim: &mut Sim, power: &str) {
    let power = power.into();
    sim.order(US, Command::ChoosePower { power });
    sim.step();
}

fn cast(sim: &mut Sim, power: &str, x: i32, y: i32) {
    let at = Vec2::from_ints(x, y);
    assert_eq!(sim.can_use(US, power, at), Ok(()), "{power}");
    let power = power.into();
    sim.order(US, Command::UsePower { power, at });
    sim.step();
}

/// Battalions that stay where they are.
fn put(sim: &mut Sim, owner: PlayerId, kind: &str, x: i32, y: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    let id = sim.spawn(owner, &stats, Vec2::from_ints(x, y), Vec2::from_ints(0, 1));
    let (battalions, stance) = (vec![id], Stance::Hold);
    sim.order(owner, Command::SetStance { battalions, stance });
    id
}

fn hit(sim: &mut Sim, id: BattalionId, slot: usize, damage: i32) {
    let damage = Fx::from_int(damage);
    let kind = DamageType::Siege;
    sim.hurt(id, slot, Attack { damage, kind });
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn left(sim: &Sim, id: BattalionId) -> usize {
    sim.battalion(id).map_or(0, |b| b.soldiers().len())
}

#[test]
fn each_faction_has_a_tree_of_its_own() {
    let data = GameData::builtin().unwrap();
    for faction in [Faction::Valemark, Faction::HollowCourt] {
        let own = || data.powers.values().filter(|p| p.faction == faction);
        assert_eq!(own().count(), 6, "{faction:?}");
        for cost in [5, 10, 15, 25] {
            assert!(own().any(|p| p.cost == cost), "{faction:?}: {cost}");
        }
        // Everyone can afford a first one.
        let first = own().filter(|p| p.cost <= data.rules.starting_points);
        assert!(first.clone().any(|p| p.needs.is_empty()));
    }
}

#[test]
fn a_power_needs_points_and_one_before_it() {
    let mut sim = with(Faction::Valemark, &[]);
    let can = |sim: &Sim, power| sim.can_choose(US, power);
    assert_eq!(can(&sim, "moss_tide"), Err(CannotUse::NotYours));
    assert_eq!(can(&sim, "masons_oath"), Err(CannotUse::NeedsAnother));
    let points = sim.points(US);
    choose(&mut sim, "masons_oath");
    assert_eq!(sim.points(US), points);
    choose(&mut sim, "clear_springs");
    assert_eq!(sim.points(US), points - 5);
    assert_eq!(can(&sim, "clear_springs"), Err(CannotUse::Already));
    // Either of two opens this one.
    assert_eq!(can(&sim, "arrow_rain"), Err(CannotUse::NeedsAnother));
    choose(&mut sim, "masons_oath");
    assert_eq!(can(&sim, "arrow_rain"), Ok(()));

    let mut poor = Sim::new(0);
    poor.join(US, Faction::Valemark);
    assert_eq!(poor.points(US), 5);
    choose(&mut poor, "clear_springs");
    assert_eq!(can(&poor, "rallying_bells"), Err(CannotUse::TooFewPoints));
}

#[test]
fn fighting_earns_points_and_accidents_do_not() {
    let mut sim = with(Faction::Valemark, &[]);
    let points = sim.points(US);
    let doomed = put(&mut sim, THEM, "mossbound", 60, 60);
    (0..20).for_each(|slot| hit(&mut sim, doomed, slot, 100_000));
    sim.step();
    assert_eq!((sim.points(US), sim.next_point(US)), (points, Fx::ZERO));
    // They destroy two battalions of 20 worth 2 each, one after the other: 80 for 60 a point.
    let mut strong = sim.data().battalions["bridgeward"].clone();
    strong.health = Fx::from_int(20_000);
    let near = Vec2::from_ints(100, 100);
    let ours = sim.spawn(US, &strong, near, Vec2::from_ints(0, 1));
    let mut weak = sim.data().battalions["mossbound"].clone();
    weak.morale = Fx::from_int(10_000);
    for _ in 0..2 {
        let target = sim.spawn(
            THEM,
            &weak,
            Vec2::from_ints(100, 108),
            Vec2::from_ints(0, -1),
        );
        let battalions = vec![ours];
        sim.order(US, Command::Attack { battalions, target });
        wait(&mut sim, 90);
        assert_eq!(left(&sim, target), 0);
    }
    assert_eq!(sim.points(US), points + 1);
    let rest = sim.next_point(US) - Fx::ratio(20, 60);
    assert!(rest.abs() < Fx::ratio(1, 50), "{rest:?}");
}

#[test]
fn a_power_recharges_and_needs_sight() {
    let mut sim = with(Faction::Valemark, &["clear_springs"]);
    cast(&mut sim, "clear_springs", 100, 100);
    let at = Vec2::from_ints(100, 100);
    let can = |sim: &Sim| sim.can_use(US, "clear_springs", at);
    assert_eq!(can(&sim), Err(CannotUse::NotReady));
    wait(&mut sim, 178);
    assert_eq!(can(&sim), Err(CannotUse::NotReady));
    wait(&mut sim, 3);
    assert_eq!(can(&sim), Ok(()));

    let mut dark = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(100); 100]));
    dark.join(US, Faction::Valemark);
    choose(&mut dark, "clear_springs");
    assert_eq!(can(&dark), Err(CannotUse::OutOfSight));
}

#[test]
fn springs_heal_and_masons_mend_only_our_own_and_only_there() {
    let mut sim = with(Faction::Valemark, &["clear_springs", "masons_oath"]);
    // The enemies are within the circle too, but too far away to fight.
    let ids = [
        put(&mut sim, US, "bridgeward", 100, 92),
        put(&mut sim, US, "bridgeward", 160, 100),
        put(&mut sim, THEM, "mossbound", 100, 110),
    ];
    let health = |sim: &Sim, id| sim.battalion(id).unwrap().soldiers()[0].health;
    let full = ids.map(|id| health(&sim, id));
    for id in ids {
        hit(&mut sim, id, 0, 40);
    }
    let hurt = ids.map(|id| health(&sim, id));
    let at = Vec2::from_ints(100, 100);
    let power = "clear_springs".to_string();
    sim.order(US, Command::UsePower { power, at });
    sim.step();
    let now = ids.map(|id| health(&sim, id));
    assert!(now[0] > hurt[0] && now[0] <= full[0]);
    assert!(now[1] <= hurt[1] && now[2] <= hurt[2]);

    sim.grant(US, 10_000);
    let corner = Cell::new(20, 20);
    let farm = sim
        .found(US, "millstead", Site { corner, turns: 0 })
        .unwrap();
    let (kind, damage) = (DamageType::Siege, Fx::from_int(500));
    sim.hurt_building(farm, Attack { damage, kind });
    let before = sim.building(farm).unwrap().health();
    cast(&mut sim, "masons_oath", 44, 44);
    let farm = sim.building(farm).unwrap();
    assert!(farm.health() > before && farm.health() <= farm.full_health());
}

#[test]
fn a_blessed_place_helps_until_it_ends() {
    let mut sim = with(Faction::Valemark, &["rallying_bells"]);
    let near = put(&mut sim, US, "bridgeward", 100, 100);
    let far = put(&mut sim, US, "bridgeward", 120, 100);
    cast(&mut sim, "rallying_bells", 100, 100);
    sim.step();
    let led = |sim: &Sim, id| sim.battalion(id).unwrap().led().map(|led| led.damage);
    assert_eq!((led(&sim, near), led(&sim, far)), (Some(150), None));
    wait(&mut sim, 58);
    assert_eq!(led(&sim, near), Some(150));
    wait(&mut sim, 3);
    assert_eq!(led(&sim, near), None);
}

#[test]
fn a_strike_is_marked_and_misses_those_who_walk_away() {
    let mut sim = with(Faction::Valemark, &["rallying_bells", "arrow_rain"]);
    let [stays, leaves] =
        [(106, 101), (97, 107)].map(|(x, y)| put(&mut sim, THEM, "mossbound", x, y));
    let own = put(&mut sim, US, "bridgeward", 94, 94);
    sim.step();
    cast(&mut sim, "arrow_rain", 100, 100);
    // Everyone can see where it will land.
    let zone = &sim.zones()[0];
    assert!(zone.strikes && zone.until - zone.since == 80);
    let to = Destination {
        at: Vec2::from_ints(130, 130),
        facing: None,
    };
    let battalions = vec![leaves];
    sim.order(THEM, Command::Move { battalions, to });
    let before = left(&sim, own);
    wait(&mut sim, 3);
    assert_eq!(left(&sim, stays), 20, "not yet");
    wait(&mut sim, 2);
    // Some of them stood outside.
    assert!(left(&sim, stays) < 12, "{}", left(&sim, stays));
    assert_eq!(left(&sim, leaves), 20);
    assert_eq!(left(&sim, own), before, "it spares its own side");
    assert!(sim.zones().is_empty());
}

#[test]
fn the_last_powers_break_buildings_less_at_the_edge() {
    let mut sim = with(
        Faction::HollowCourt,
        &["moss_tide", "burr_storm", "stag_herd", "sinkhole"],
    );
    sim.grant(THEM, 10_000);
    let mut farm = |x| {
        let corner = Cell::new(x, 48);
        sim.found(THEM, "millstead", Site { corner, turns: 0 })
            .unwrap()
    };
    // 0, 28 and 40 metres from the middle.
    let [middle, edge, outside] = [48, 64, 70].map(&mut farm);
    cast(&mut sim, "sinkhole", 100, 100);
    wait(&mut sim, 7);
    let lost = |id| {
        let building = sim.building(id);
        building.map_or(Fx::from_int(9_999), |b| b.full_health() - b.health())
    };
    assert!(lost(middle) > lost(edge), "{:?}", lost(edge));
    assert!(lost(edge) > Fx::ZERO);
    assert_eq!(lost(outside), Fx::ZERO);
}

#[test]
fn called_riders_leave_after_two_minutes() {
    let mut sim = with(
        Faction::Valemark,
        &["rallying_bells", "arrow_rain", "ford_riders"],
    );
    cast(&mut sim, "ford_riders", 100, 100);
    let count = |sim: &Sim| sim.battalions().len();
    assert_eq!(count(&sim), 5);
    assert_eq!(sim.command_points(US).used, 0);
    wait(&mut sim, 118);
    assert_eq!(count(&sim), 5);
    wait(&mut sim, 3);
    assert_eq!(count(&sim), 0);
}

#[test]
fn crows_show_a_place_for_a_while() {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(100); 100]));
    sim.join(US, Faction::HollowCourt);
    choose(&mut sim, "crow_eyes");
    let there = Cell::containing(Vec2::from_ints(100, 100));
    let sees = |sim: &Sim| sim.view(US).visibility(there) == Visibility::Visible;
    assert!(!sees(&sim));
    cast(&mut sim, "crow_eyes", 100, 100);
    wait(&mut sim, 1);
    assert!(sees(&sim));
    wait(&mut sim, 31);
    assert!(!sees(&sim));
}

#[test]
fn a_tithe_pays_for_whoever_falls_to_its_owner() {
    let mut sim = with(Faction::HollowCourt, &["crow_eyes", "barrow_tithe"]);
    let at = Vec2::ZERO;
    assert_eq!(
        sim.can_use(US, "barrow_tithe", at),
        Err(CannotUse::AlwaysOn)
    );
    let mut strong = sim.data().battalions["mossbound"].clone();
    strong.health = Fx::from_int(20_000);
    let up = Vec2::from_ints(0, 1);
    let ours = sim.spawn(US, &strong, Vec2::from_ints(100, 100), up);
    let target = put(&mut sim, THEM, "bridgeward", 100, 108);
    // An accident pays nothing.
    let before = sim.money(US);
    hit(&mut sim, target, 0, 100_000);
    sim.step();
    assert_eq!(sim.money(US), before);
    let battalions = vec![ours];
    sim.order(US, Command::Attack { battalions, target });
    wait(&mut sim, 90);
    assert_eq!(left(&sim, target), 0);
    assert_eq!(sim.money(US) - before, 14 * 4);
}

/// What the other side can do, for each kind of power. Tests above show that it works.
#[test]
fn every_power_can_be_answered() {
    for (id, power) in &GameData::builtin().unwrap().powers {
        assert!(!power.answer.is_empty(), "{id}");
        let seconds = Fx::from_int;
        let can_be_answered = match &power.does {
            // There is time to leave, at the pace of the slowest who march.
            PowerEffect::Strike { warning, rings, .. } => {
                let worst = rings.iter().map(|ring| ring.range).min().unwrap();
                *warning >= seconds(3) && worst / *warning <= Fx::from_int(3)
            }
            // They end.
            PowerEffect::Summon { seconds: time, .. }
            | PowerEffect::Bless { seconds: time, .. }
            | PowerEffect::Reveal { seconds: time } => *time > Fx::ZERO && *time <= seconds(300),
            // They bring nothing back that is gone.
            PowerEffect::Heal { percent } => *percent < 100,
            PowerEffect::Mend { .. } | PowerEffect::Tithe { .. } => true,
        };
        assert!(can_be_answered, "{id}");
    }
}
