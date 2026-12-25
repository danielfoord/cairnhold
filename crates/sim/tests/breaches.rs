//! Ways through broken walls, through the public interface.

use cairnhold_sim::{
    BattalionId, Cell, Command, Destination, Faction, Fx, Map, PlayerId, Sim, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

/// 120 m each way, with a wall of ours from the west edge to `end`.
fn walled(end: i32) -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(60); 60]));
    sim.join(US, Faction::Valemark);
    sim.join(THEM, Faction::HollowCourt);
    sim.found_wall(US, "wall", Cell::new(0, 30), Cell::new(end, 30));
    sim.step();
    sim
}

fn put(sim: &mut Sim, kind: &str, x: i32, y: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(THEM, &stats, Vec2::from_ints(x, y), Vec2::from_ints(0, -1))
}

fn march(sim: &mut Sim, battalion: BattalionId, x: i32, y: i32) {
    let to = Destination {
        at: Vec2::from_ints(x, y),
        facing: None,
    };
    let battalions = vec![battalion];
    sim.order(THEM, Command::Move { battalions, to });
}

/// Two giants break the piece at a cell. `halfway` happens when half of its health is
/// gone. Returns the cells that opened.
fn breach(sim: &mut Sim, x: i32, halfway: impl FnOnce(&mut Sim)) -> Vec<Cell> {
    let mut pieces = sim.buildings().iter();
    let building = pieces
        .find(|piece| piece.site().corner == Cell::new(x, 30))
        .unwrap()
        .id();
    let battalions = vec![
        put(sim, "stonebough", 2 * x - 4, 72),
        put(sim, "stonebough", 2 * x + 6, 72),
    ];
    sim.order(
        THEM,
        Command::AttackBuilding {
            battalions,
            building,
        },
    );
    let mut halfway = Some(halfway);
    for _ in 0..4_000 {
        sim.step();
        let Some(piece) = sim.building(building) else {
            return sim.map().rubble().collect();
        };
        if piece.health() * Fx::from_int(2) < piece.stats().health
            && let Some(halfway) = halfway.take()
        {
            halfway(sim);
        }
    }
    panic!("the wall still stands");
}

fn y(sim: &Sim, battalion: BattalionId) -> Fx {
    sim.battalion(battalion).unwrap().position().y
}

#[test]
fn a_broken_wall_is_a_way_in() {
    let mut sim = walled(59);
    let (outside, inside) = (Vec2::from_ints(50, 90), Vec2::from_ints(50, 20));
    assert!(!sim.map().for_player(THEM).connects(outside, inside));
    let thorns = put(&mut sim, "thornhedge", 50, 90);
    march(&mut sim, thorns, 50, 20);
    for _ in 0..600 {
        sim.step();
    }
    assert!(
        y(&sim, thorns) > Fx::from_int(61),
        "nobody walks through walls"
    );

    let rubble = breach(&mut sim, 25, |_| ());
    assert!(rubble.contains(&Cell::new(25, 30)), "{rubble:?}");
    assert!(rubble.iter().all(|&cell| sim.map().passable(cell)));
    assert!(sim.map().for_player(THEM).connects(outside, inside));
    march(&mut sim, thorns, 50, 20);
    for _ in 0..1_200 {
        sim.step();
    }
    assert!(
        y(&sim, thorns) < Fx::from_int(25),
        "at {:?}",
        y(&sim, thorns)
    );
}

#[test]
fn a_battalion_on_its_way_round_a_wall_takes_the_way_that_opens() {
    // How far east it goes on the way from (24, 90) to (24, 20). The wall ends at 82.
    let farthest = |opens: bool| {
        let mut sim = walled(40);
        let thorns = put(&mut sim, "thornhedge", 24, 90);
        if opens {
            breach(&mut sim, 12, |sim| march(sim, thorns, 24, 20));
        } else {
            march(&mut sim, thorns, 24, 20);
        }
        let mut east = Fx::ZERO;
        for _ in 0..2_400 {
            sim.step();
            east = east.max(sim.battalion(thorns).unwrap().position().x);
        }
        assert!(y(&sim, thorns) < Fx::from_int(25), "it arrives");
        east
    };
    assert!(farthest(false) > Fx::from_int(80));
    let east = farthest(true);
    assert!(east < Fx::from_int(65), "{east:?}");
}

#[test]
fn a_new_wall_can_stand_on_the_rubble() {
    let mut sim = walled(59);
    let rubble = breach(&mut sim, 25, |_| ());
    let before = sim.state_hash();
    let (first, last) = (rubble[0], rubble[rubble.len() - 1]);
    sim.found_wall(US, "wall", first, last);
    assert_ne!(sim.state_hash(), before);
    assert_eq!(sim.map().rubble().count(), 0);
    assert!(!sim.map().for_player(THEM).passable(first) || sim.map().climb(first) > 0);
}
