//! How matches end and what is counted in them, through the public interface.

mod common;

use cairnhold_sim::{
    Attack, BuildingId, Cell, Command, DamageType, Ending, Faction, Fx, GameData, Map, PlayerId,
    Sim, Site, TICKS_PER_SECOND, Vec2,
};
use common::builder;

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn open_ground() -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 120]));
    for (player, faction) in [(US, Faction::Valemark), (THEM, Faction::HollowCourt)] {
        sim.join(player, faction);
        sim.reveal_map(player);
    }
    sim
}

fn found(sim: &mut Sim, player: PlayerId, kind: &str, x: i32, y: i32) -> BuildingId {
    let site = Site {
        corner: Cell::new(x, y),
        turns: 0,
    };
    sim.found(player, kind, site).unwrap()
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn fell(sim: &mut Sim, building: BuildingId) {
    let damage = Fx::from_int(30_000);
    let kind = DamageType::Siege;
    for _ in 0..50 {
        sim.hurt_building(building, Attack { damage, kind });
    }
    sim.step();
    assert!(sim.building(building).is_none());
}

/// Both have a fortress.
fn match_of_two() -> (Sim, BuildingId, BuildingId) {
    let mut sim = open_ground();
    let ours = found(&mut sim, US, "bridgehold", 10, 10);
    let theirs = found(&mut sim, THEM, "heartwood", 90, 90);
    sim.step();
    (sim, ours, theirs)
}

#[test]
fn fortresses_and_halls_that_train_keep_a_player_in() {
    // As the source's `VictoryConditionStructureObjectFilter` has it: not its farms, forge
    // and treasure trove, nor walls, towers and outposts.
    let data = GameData::builtin().unwrap();
    let keep: Vec<&str> = data
        .buildings
        .iter()
        .filter(|(_, stats)| stats.keeps_alive)
        .map(|(kind, _)| kind.as_str())
        .collect();
    assert_eq!(
        keep,
        [
            "bridgehold",
            "ford_stables",
            "heartwood",
            "moss_warren",
            "muster_hall",
            "stag_ring",
            "thorn_hollow",
            "weir_range",
        ]
    );
}

#[test]
fn the_last_with_a_hall_wins() {
    let (mut sim, _, fortress) = match_of_two();
    let hall = found(&mut sim, THEM, "moss_warren", 70, 90);
    // Neither of these saves them.
    found(&mut sim, THEM, "rootdelve", 90, 60);
    let stats = sim.data().battalions["mossbound"].clone();
    sim.spawn(
        THEM,
        &stats,
        Vec2::from_ints(100, 100),
        Vec2::from_ints(1, 0),
    );
    fell(&mut sim, fortress);
    assert_eq!(sim.ending(), None);
    assert!(!sim.is_out(THEM));
    fell(&mut sim, hall);
    assert_eq!(sim.ending(), Some(Ending::Won(US)));
    assert!(sim.is_out(THEM) && !sim.is_out(US));
}

#[test]
fn the_beaten_give_no_more_orders() {
    let (mut sim, _, theirs) = match_of_two();
    let farm = found(&mut sim, THEM, "rootdelve", 90, 60);
    fell(&mut sim, theirs);
    sim.order(THEM, Command::Sell { building: farm });
    wait(&mut sim, 1);
    assert!(sim.building(farm).is_some());
}

#[test]
fn giving_up_ends_a_match() {
    let (mut sim, _, _) = match_of_two();
    sim.order(US, Command::Surrender);
    sim.step();
    assert_eq!(sim.ending(), Some(Ending::Won(THEM)));
}

#[test]
fn nobody_wins_if_both_fall_at_once() {
    let (mut sim, ours, theirs) = match_of_two();
    for building in [ours, theirs] {
        for _ in 0..50 {
            let (damage, kind) = (Fx::from_int(30_000), DamageType::Siege);
            sim.hurt_building(building, Attack { damage, kind });
        }
    }
    sim.step();
    assert_eq!(sim.ending(), Some(Ending::Draw));
}

#[test]
fn a_match_without_buildings_goes_on() {
    let mut sim = open_ground();
    wait(&mut sim, 1);
    assert_eq!(sim.ending(), None);
}

#[test]
fn money_and_buildings_are_counted() {
    let (mut sim, fortress, _) = match_of_two();
    let tally = |sim: &Sim| *sim.player(US).unwrap().tally();
    let start = sim.money(US);
    sim.grant(US, 5000);
    let site = Site {
        corner: Cell::new(10, 40),
        turns: 0,
    };
    let kind = "muster_hall".to_string();
    let cost = sim.data().buildings[&kind].cost;
    let builders = builder(&mut sim, US, site);
    sim.order(
        US,
        Command::Build {
            builders,
            kind,
            site,
        },
    );
    sim.step();
    assert_eq!((tally(&sim).spent, tally(&sim).built), (cost, 0));
    wait(&mut sim, 60);
    assert_eq!(tally(&sim).built, 1);
    let is_hall = |b: &&cairnhold_sim::Building| b.kind() == "muster_hall";
    let hall = sim.buildings().iter().find(is_hall).unwrap().id();

    // What is cancelled wasn't spent, nor was it earned.
    let kind = "bridgeward".to_string();
    let train = Command::Train {
        building: hall,
        kind,
    };
    sim.order(US, train.clone());
    sim.step();
    assert!(tally(&sim).spent > cost);
    let place = 0;
    let building = hall;
    sim.order(US, Command::CancelTraining { building, place });
    sim.step();
    assert_eq!(tally(&sim).spent, cost);
    sim.order(US, train);
    wait(&mut sim, 60);
    assert_eq!(tally(&sim).trained, 1);

    // All the money is accounted for. The fortress has brought some in.
    let now = tally(&sim);
    assert!(now.earned > 0);
    assert_eq!(start + 5000 + now.earned - now.spent, sim.money(US));

    // Selling isn't losing.
    sim.order(US, Command::Sell { building: hall });
    wait(&mut sim, 10);
    assert!(sim.building(hall).is_none());
    assert_eq!(tally(&sim).lost, 0);
    fell(&mut sim, fortress);
    assert_eq!(tally(&sim).lost, 1);
}

#[test]
fn soldiers_and_buildings_that_fall_to_the_enemy_are_counted() {
    let (mut sim, _, _) = match_of_two();
    let farm = found(&mut sim, THEM, "rootdelve", 60, 60);
    let spawn = |sim: &mut Sim, player, kind: &str, x, y| {
        let stats = sim.data().battalions[kind].clone();
        sim.spawn(player, &stats, Vec2::from_ints(x, y), Vec2::from_ints(0, 1))
    };
    let ours: Vec<_> = (0..4)
        .map(|i| spawn(&mut sim, US, "bridgeward", 100 + 10 * i, 105))
        .collect();
    spawn(&mut sim, THEM, "mossbound", 115, 110);
    wait(&mut sim, 40);
    let command = Command::AttackBuilding {
        battalions: ours,
        building: farm,
    };
    sim.order(US, command);
    wait(&mut sim, 240);
    assert!(sim.building(farm).is_none(), "the farm still stands");
    let [us, them] = [US, THEM].map(|id| *sim.player(id).unwrap().tally());
    assert!(them.fallen > 0);
    assert_eq!((us.killed, them.killed), (them.fallen, us.fallen));
    assert_eq!((us.razed, them.lost), (1, 1));
}
