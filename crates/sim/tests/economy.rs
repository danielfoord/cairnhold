//! Earning and spending, through the public interface.

mod common;

use cairnhold_sim::{Cell, Command, Faction, Map, PlayerId, Refusal, Sim, Site, TICKS_PER_SECOND};
use common::builder;

const US: PlayerId = PlayerId(0);
const STARTING_MONEY: u32 = 1500;
const PAYMENT: u32 = 6 * TICKS_PER_SECOND;

fn on(rows: &[String]) -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(rows));
    sim.join(US, Faction::Valemark);
    sim.reveal_map(US);
    sim
}

fn open_ground() -> Sim {
    on(&vec![".".repeat(120); 60])
}

fn site(x: i32, y: i32) -> Site {
    Site {
        corner: Cell::new(x, y),
        turns: 0,
    }
}

fn wait(sim: &mut Sim, ticks: u32) {
    for _ in 0..ticks {
        sim.step();
    }
}

#[test]
fn a_farm_with_all_its_land_pays_in_full() {
    let mut sim = open_ground();
    sim.found(US, "millstead", site(30, 28)).unwrap();
    assert_eq!(sim.buildings()[0].claim().percent(), 100);
    wait(&mut sim, PAYMENT - 1);
    assert_eq!(sim.money(US), STARTING_MONEY);
    wait(&mut sim, 1);
    assert_eq!(sim.money(US), STARTING_MONEY + 25);
    wait(&mut sim, 10 * PAYMENT);
    assert_eq!(sim.money(US), STARTING_MONEY + 11 * 25);
}

#[test]
fn crowded_farms_earn_less_and_older_ones_keep_theirs() {
    let mut sim = open_ground();
    sim.found(US, "millstead", site(30, 28)).unwrap();
    let mut before = 101;
    for (x, name) in [(70, "far"), (50, "nearer"), (36, "beside")] {
        let claim = sim.would_claim("millstead", site(x, 28)).unwrap();
        assert!(claim.percent() < before, "{name}: {}%", claim.percent());
        before = claim.percent();
    }
    let expected = sim.would_claim("millstead", site(36, 28)).unwrap();
    sim.found(US, "millstead", site(36, 28)).unwrap();
    let [old, new] = [0, 1].map(|i| &sim.buildings()[i]);
    assert_eq!((old.claim().percent(), new.claim()), (100, expected));
    assert!(new.earns() < 12, "{} beside another", new.earns());
}

#[test]
fn the_river_rocks_and_the_edge_of_the_map_give_nothing() {
    let river: Vec<String> = (0..60)
        .map(|_| format!("{}{}", ".".repeat(60), "~".repeat(60)))
        .collect();
    let by_the_river = on(&river).would_claim("millstead", site(56, 28)).unwrap();
    assert!((50..60).contains(&by_the_river.percent()));
    let corner = open_ground().would_claim("millstead", site(0, 0)).unwrap();
    assert!((25..45).contains(&corner.percent()));
}

#[test]
fn other_buildings_take_a_little_land() {
    let mut sim = open_ground();
    sim.found(US, "muster_hall", site(36, 28)).unwrap();
    let claim = sim.would_claim("millstead", site(30, 28)).unwrap();
    assert!((90..100).contains(&claim.percent()), "{}%", claim.percent());
}

#[test]
fn buildings_cost_money_and_earn_only_once_finished() {
    let mut sim = open_ground();
    let kind = "millstead".to_string();
    let site = site(30, 28);
    let builders = builder(&mut sim, US, site);
    let order = Command::Build {
        builders,
        kind,
        site,
    };
    sim.order(US, order);
    sim.step();
    assert_eq!(sim.money(US), STARTING_MONEY - 300);
    wait(&mut sim, 22 * TICKS_PER_SECOND);
    assert_eq!(sim.money(US), STARTING_MONEY - 300);
    wait(&mut sim, PAYMENT);
    assert_eq!(sim.money(US), STARTING_MONEY - 300 + 25);
}

#[test]
fn nobody_builds_what_they_cannot_pay_for() {
    let mut sim = open_ground();
    let place = site(30, 28);
    let refusal = sim.can_build(US, "bridgehold", place);
    assert_eq!(refusal, Err(Refusal::TooExpensive));
    let kind = "bridgehold".to_string();
    let builders = builder(&mut sim, US, place);
    let order = Command::Build {
        builders,
        kind,
        site: place,
    };
    sim.order(US, order);
    sim.step();
    assert!(sim.buildings().is_empty());
    assert_eq!(sim.money(US), STARTING_MONEY);
}

#[test]
fn a_fortress_pays_whatever_its_land_is_like() {
    let mut sim = open_ground();
    sim.found(US, "bridgehold", site(30, 28)).unwrap();
    sim.found(US, "millstead", site(38, 28)).unwrap();
    assert_eq!(sim.buildings()[0].earns(), 25);
    let farm = sim.buildings()[1].earns();
    wait(&mut sim, PAYMENT);
    assert_eq!(sim.money(US), STARTING_MONEY + 25 + farm);
}

#[test]
fn many_farms_earn_less_each() {
    // The source's ResourceModifierValues.
    let theirs = [100, 100, 100, 95, 90, 85, 80, 75, 71, 68, 66, 66];
    let rows = vec![".".repeat(140); 140];
    let mut sim = on(&rows);
    for (i, percent) in theirs.into_iter().enumerate() {
        let (x, y) = (16 + i as i32 % 4 * 32, 16 + i as i32 / 4 * 32);
        sim.found(US, "millstead", site(x, y)).unwrap();
        wait(&mut sim, 1);
        for farm in sim.buildings() {
            assert_eq!(farm.claim().percent(), 100);
            assert_eq!(farm.earns(), 25 * percent / 100, "with {} farms", i + 1);
        }
    }
}
