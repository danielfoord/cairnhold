//! Placing buildings, through the public interface.

mod common;

use cairnhold_sim::{
    BattalionId, BuildingId, Cell, Command, Destination, Faction, GameData, Map, PlayerId, Refusal,
    Sim, Site, Vec2,
};
use common::builder;

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn on(map: Map) -> Sim {
    let mut sim = Sim::on_map(0, map);
    sim.join(US, Faction::Valemark);
    sim.reveal_map(US);
    sim.join(THEM, Faction::HollowCourt);
    sim.reveal_map(THEM);
    sim
}

fn open_ground() -> Sim {
    on(Map::from_drawing(&vec![".".repeat(80); 60]))
}

fn site(x: i32, y: i32) -> Site {
    Site {
        corner: Cell::new(x, y),
        turns: 0,
    }
}

/// Gives them the money that a fortress costs, and more.
fn enrich(sim: &mut Sim, player: PlayerId) {
    sim.grant(player, 10_000);
}

fn build(sim: &mut Sim, player: PlayerId, kind: &str, site: Site) {
    enrich(sim, player);
    let builders = builder(sim, player, site);
    let kind = kind.into();
    let order = Command::Build {
        builders,
        kind,
        site,
    };
    sim.order(player, order);
    sim.step();
}

fn spawn(sim: &mut Sim, x: i32, y: i32) -> BattalionId {
    let data = GameData::builtin().unwrap();
    let stats = &data.battalions["bridgeward"];
    sim.spawn(US, stats, Vec2::from_ints(x, y), Vec2::from_ints(1, 0))
}

#[test]
fn a_building_goes_up_in_its_build_time() {
    let mut sim = open_ground();
    build(&mut sim, US, "millstead", site(10, 10));
    let id = sim.buildings()[0].id();
    assert_eq!(id, BuildingId(0));
    for _ in 0..22 * 20 - 2 {
        sim.step();
    }
    assert!(!sim.building(id).unwrap().is_finished());
    sim.step();
    assert!(sim.building(id).unwrap().is_finished());
}

#[test]
fn says_why_a_building_cannot_stand_there() {
    let rows: Vec<String> = (0..40)
        .map(|_| format!("{}~~~~{}", ".".repeat(30), ".".repeat(46)))
        .collect();
    let mut sim = on(Map::from_drawing(&rows));
    spawn(&mut sim, 20, 60);
    sim.found(US, "millstead", site(10, 10)).unwrap();
    sim.found(THEM, "rootdelve", site(70, 10)).unwrap();
    let can = |kind, x, y| sim.can_build(US, kind, site(x, y));
    assert_eq!(can("millstead", 20, 10), Ok(()));
    assert_eq!(can("millstead", 14, 10), Ok(()), "they may touch");
    assert_eq!(can("rootdelve", 20, 10), Err(Refusal::NotYours));
    assert_eq!(can("no such thing", 20, 10), Err(Refusal::NotYours));
    assert_eq!(can("millstead", 1, 10), Err(Refusal::OffMap), "2 m from it");
    assert_eq!(can("millstead", 2, 10), Ok(()), "4 m from it");
    assert_eq!(can("millstead", 28, 10), Err(Refusal::BadGround));
    assert_eq!(can("millstead", 13, 13), Err(Refusal::Occupied));
    assert_eq!(can("millstead", 60, 10), Ok(()), "beside an enemy");
    assert_eq!(can("millstead", 8, 28), Err(Refusal::SoldiersInTheWay));
    assert_eq!(
        sim.can_build(PlayerId(7), "millstead", site(20, 10)),
        Err(Refusal::NotYours)
    );
}

#[test]
fn slopes_are_too_steep_somewhere_but_not_everywhere() {
    let sim = on(Map::river_valley(0));
    let count = |wanted| {
        (0..150)
            .flat_map(|y| (0..180).map(move |x| site(x, y)))
            .filter(|&site| sim.can_build(US, "millstead", site) == wanted)
            .count()
    };
    let (fine, steep) = (count(Ok(())), count(Err(Refusal::TooSteep)));
    assert!(fine > 5000 && steep > 500, "{fine} fine, {steep} too steep");
}

#[test]
fn the_only_way_through_stays_open() {
    // Two fields joined by a gap of four cells.
    let rows: Vec<String> = (0..20)
        .map(|y| {
            let middle = if (8..12).contains(&y) {
                "....."
            } else {
                "#####"
            };
            format!("{0}{middle}{0}", ".".repeat(20))
        })
        .collect();
    let mut sim = on(Map::from_drawing(&rows));
    let gap = site(20, 8);
    assert_eq!(
        sim.can_build(US, "millstead", gap),
        Err(Refusal::BlocksTheWay)
    );
    build(&mut sim, US, "millstead", gap);
    assert!(sim.buildings().is_empty());
}

#[test]
fn battalions_walk_around_a_building_put_in_their_way() {
    let mut sim = open_ground();
    let id = spawn(&mut sim, 20, 60);
    let to = Destination {
        at: Vec2::from_ints(120, 60),
        facing: None,
    };
    let battalions = vec![id];
    sim.order(US, Command::Move { battalions, to });
    for _ in 0..40 {
        sim.step();
    }
    let site = site(30, 26);
    build(&mut sim, US, "bridgehold", site);
    assert_eq!(sim.buildings().len(), 1);
    let size = sim.buildings()[0].stats().size;
    for _ in 0..40 * 20 {
        sim.step();
        for soldier in sim.battalion(id).unwrap().soldiers() {
            let cell = Cell::containing(soldier.position);
            assert!(sim.map().passable(cell), "a soldier walked into it");
            assert!(site.cells(size).all(|own| own != cell));
        }
    }
    let at = sim.battalion(id).unwrap().position();
    assert_eq!(at, to.at);
}

#[test]
fn a_destination_under_a_new_building_moves_beside_it() {
    let mut sim = open_ground();
    let id = spawn(&mut sim, 20, 60);
    let to = Destination {
        at: Vec2::from_ints(100, 60),
        facing: None,
    };
    let battalions = vec![id];
    sim.order(US, Command::AttackMove { battalions, to });
    sim.step();
    build(&mut sim, US, "bridgehold", site(46, 26));
    for _ in 0..40 * 20 {
        sim.step();
    }
    let battalion = sim.battalion(id).unwrap();
    assert_eq!(battalion.destination(), None);
    let gap = (battalion.position() - to.at).length().to_f32();
    assert!((8.0..16.0).contains(&gap), "stopped {gap} m away");
}

#[test]
fn a_finished_fortress_is_a_haven() {
    let mut sim = open_ground();
    build(&mut sim, US, "bridgehold", site(20, 20));
    assert!(sim.havens().is_empty());
    for _ in 0..120 * 20 {
        sim.step();
    }
    assert_eq!(sim.havens().len(), 1);
    assert!(
        sim.map()
            .passable(Cell::containing(sim.havens()[0].position))
    );
}

#[test]
fn the_same_orders_give_the_same_buildings() {
    let play = || {
        let mut sim = open_ground();
        spawn(&mut sim, 20, 60);
        build(&mut sim, US, "muster_hall", site(20, 20));
        build(&mut sim, THEM, "moss_warren", site(60, 20));
        for _ in 0..100 {
            sim.step();
        }
        sim.state_hash()
    };
    assert_eq!(play(), play());
}
