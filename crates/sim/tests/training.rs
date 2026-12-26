//! Training battalions, through the public interface.

mod common;

use cairnhold_sim::{
    BuildingId, CannotTrain, Cell, Command, Destination, Faction, LONGEST_QUEUE, Map, PlayerId,
    Rally, Sim, Site, TICKS_PER_SECOND, Vec2,
};
use common::builder;

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn site(x: i32, y: i32) -> Site {
    Site {
        corner: Cell::new(x, y),
        turns: 0,
    }
}

/// A fortress, a hall that trains swordsmen and pikemen, and plenty of money.
fn town() -> (Sim, BuildingId) {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 120]));
    sim.join(US, Faction::Valemark);
    sim.reveal_map(US);
    sim.join(THEM, Faction::HollowCourt);
    sim.reveal_map(THEM);
    sim.grant(US, 8500);
    sim.found(US, "bridgehold", site(10, 60)).unwrap();
    let hall = sim.found(US, "muster_hall", site(40, 60)).unwrap();
    (sim, hall)
}

fn train(sim: &mut Sim, building: BuildingId, kind: &str) {
    let kind = kind.into();
    sim.order(US, Command::Train { building, kind });
    sim.step();
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

#[test]
fn a_battalion_is_paid_for_trained_and_walks_out() {
    let (mut sim, hall) = town();
    train(&mut sim, hall, "bridgeward");
    assert_eq!(sim.money(US), 10_000 - 200);
    let queue = sim.building(hall).unwrap().queue();
    assert_eq!((queue.len(), queue[0].kind.as_str()), (1, "bridgeward"));
    wait(&mut sim, 19);
    assert!(sim.battalions().is_empty());
    wait(&mut sim, 1);
    assert!(sim.building(hall).unwrap().queue().is_empty());
    wait(&mut sim, 10);
    let [battalion] = sim.battalions() else {
        panic!("{} battalions", sim.battalions().len());
    };
    assert_eq!((battalion.owner(), battalion.soldiers().len()), (US, 15));
    let hall = sim.building(hall).unwrap();
    let ahead = (battalion.position() - hall.position()).dot(hall.site().facing());
    assert_eq!(ahead.floor(), 15, "in front of the door");
}

#[test]
fn a_queue_trains_one_at_a_time_in_order() {
    let (mut sim, hall) = town();
    train(&mut sim, hall, "reedguard");
    train(&mut sim, hall, "bridgeward");
    wait(&mut sim, 21);
    let names = |sim: &Sim| -> Vec<String> {
        let own = sim.battalions().iter();
        own.map(|b| b.stats().name.clone()).collect()
    };
    assert_eq!(names(&sim), ["Reedguard"]);
    wait(&mut sim, 20);
    assert_eq!(names(&sim), ["Reedguard", "Bridgeward"]);
}

#[test]
fn cancelling_gives_the_money_and_the_points_back() {
    let (mut sim, hall) = town();
    train(&mut sim, hall, "bridgeward");
    train(&mut sim, hall, "reedguard");
    assert_eq!(sim.command_points(US).used, 120);
    let cancel = |place| Command::CancelTraining {
        building: hall,
        place,
    };
    // Only by the owner, and only what is there.
    sim.order(THEM, cancel(0));
    sim.order(US, cancel(5));
    sim.step();
    assert_eq!(sim.building(hall).unwrap().queue().len(), 2);
    sim.order(US, cancel(0));
    sim.step();
    assert_eq!(sim.money(US), 10_000 - 400);
    assert_eq!(sim.command_points(US).used, 60);
    // The next one starts from the beginning.
    assert!(sim.building(hall).unwrap().queue()[0].progress().to_f32() < 0.01);
}

#[test]
fn says_why_a_battalion_cannot_be_trained() {
    let (mut sim, hall) = town();
    let can = |sim: &Sim, player, kind| sim.can_train(player, hall, kind);
    assert_eq!(can(&sim, US, "bridgeward"), Ok(()));
    assert_eq!(can(&sim, US, "weirbow"), Err(CannotTrain::NotHere));
    assert_eq!(can(&sim, THEM, "bridgeward"), Err(CannotTrain::NotHere));
    // 200 points are enough for three.
    for _ in 0..5 {
        train(&mut sim, hall, "bridgeward");
    }
    assert_eq!(sim.building(hall).unwrap().queue().len(), 3);
    assert_eq!(sim.money(US), 10_000 - 3 * 200, "no money for the refused");
    assert_eq!(can(&sim, US, "bridgeward"), Err(CannotTrain::ArmyTooLarge));

    for x in 0..9 {
        sim.found(US, "millstead", site(5 + 8 * x, 10)).unwrap();
    }
    for _ in 0..20 {
        train(&mut sim, hall, "bridgeward");
    }
    assert_eq!(sim.building(hall).unwrap().queue().len(), LONGEST_QUEUE);
    assert_eq!(can(&sim, US, "bridgeward"), Err(CannotTrain::QueueFull));

    let mut poor = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 120]));
    poor.join(US, Faction::Valemark);
    poor.reveal_map(US);
    let hall = poor.found(US, "muster_hall", site(40, 60)).unwrap();
    let kind = "millstead".to_string();
    for x in 0..5 {
        let (kind, site) = (kind.clone(), site(5 + 8 * x, 10));
        let builders = builder(&mut poor, US, site);
        poor.order(
            US,
            Command::Build {
                builders,
                kind,
                site,
            },
        );
    }
    poor.step();
    let refusal = poor.can_train(US, hall, "bridgeward");
    assert_eq!(refusal, Err(CannotTrain::TooExpensive));
}

#[test]
fn battalions_rally_to_a_place_or_to_each_other() {
    let (mut sim, hall) = town();
    let place = Vec2::from_ints(130, 90);
    let rally = |rally| Command::SetRally {
        building: hall,
        rally,
    };
    sim.order(US, rally(Rally::To(place)));
    train(&mut sim, hall, "bridgeward");
    wait(&mut sim, 45);
    let first = sim.battalions()[0].id();
    assert_eq!(sim.battalions()[0].position(), place);

    let elsewhere = Destination {
        at: Vec2::from_ints(60, 90),
        facing: None,
    };
    let battalions = vec![first];
    sim.order(
        US,
        Command::Move {
            battalions,
            to: elsewhere,
        },
    );
    sim.order(US, rally(Rally::Join(first)));
    train(&mut sim, hall, "bridgeward");
    wait(&mut sim, 45);
    let gap = sim.battalions()[1].position() - elsewhere.at;
    assert!(gap.length().to_f32() < 5.0, "{gap:?} away");
}

#[test]
fn only_the_owner_sets_a_rally_point() {
    let (mut sim, hall) = town();
    let rally = Rally::To(Vec2::from_ints(100, 100));
    let building = hall;
    sim.order(THEM, Command::SetRally { building, rally });
    sim.step();
    assert_eq!(sim.building(hall).unwrap().rally(), None);
}
