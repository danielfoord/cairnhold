//! The limit on the size of armies, through the public interface.

mod common;

use cairnhold_sim::{
    Attack, Cell, Command, CommandPoints, DamageType, Faction, Fx, Map, PlayerId, Sim, Site,
    TICKS_PER_SECOND, Vec2,
};
use common::builder;

const US: PlayerId = PlayerId(0);

fn open_ground() -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(150); 150]));
    sim.join(US, Faction::Valemark);
    sim.reveal_map(US);
    sim
}

fn site(x: i32, y: i32) -> Site {
    Site {
        corner: Cell::new(x, y),
        turns: 0,
    }
}

#[test]
fn battalions_use_points_until_they_are_gone() {
    let mut sim = open_ground();
    let stats = sim.data().battalions["bridgeward"].clone();
    let at = Vec2::from_ints(20, 20);
    let id = sim.spawn(US, &stats, at, Vec2::ZERO);
    sim.spawn(PlayerId(1), &stats, Vec2::from_ints(200, 200), Vec2::ZERO);
    let points = CommandPoints {
        used: 60,
        allowed: 100,
    };
    assert_eq!(sim.command_points(US), points);
    for slot in 0..15 {
        let damage = Fx::from_int(10_000);
        let kind = DamageType::Blade;
        sim.hurt(id, slot, Attack { damage, kind });
    }
    sim.step();
    assert_eq!(sim.command_points(US).used, 0);
}

#[test]
fn finished_farms_and_fortresses_allow_more() {
    let mut sim = open_ground();
    sim.found(US, "bridgehold", site(10, 10)).unwrap();
    assert_eq!(sim.command_points(US).allowed, 200);
    let kind = "millstead".to_string();
    let site = site(40, 40);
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
    assert_eq!(sim.command_points(US).allowed, 200, "not finished yet");
    for _ in 0..22 * TICKS_PER_SECOND {
        sim.step();
    }
    assert_eq!(sim.command_points(US).allowed, 250);
}

#[test]
fn nobody_goes_beyond_the_most() {
    let mut sim = open_ground();
    for i in 0..30 {
        let place = site(5 + 6 * (i % 10), 5 + 6 * (i / 10));
        sim.found(US, "millstead", place).unwrap();
    }
    let most = sim.data().rules.most_command_points;
    assert_eq!((sim.command_points(US).allowed, most), (1000, 1000));
}
