//! Battalions carry out move orders on real and hand-made maps.

use cairnhold_sim::{
    BattalionId, Cell, Command, Destination, Fx, GameData, Map, PlayerId, Sim, Vec2,
};

const PLAYER: PlayerId = PlayerId(0);

fn spawn(sim: &mut Sim, at: Vec2) -> BattalionId {
    let data = GameData::builtin().unwrap();
    let north = Vec2::from_ints(0, 1);
    sim.spawn(PLAYER, &data.battalions["reedguard"], at, north)
}

/// Orders battalions to a point and plays until they stop. They must never
/// stand where nobody can walk.
fn march(sim: &mut Sim, battalions: &[BattalionId], at: Vec2) {
    let to = Destination { at, facing: None };
    let battalions = battalions.to_vec();
    sim.order(PLAYER, Command::Move { battalions, to });
    for _ in 0..4_000 {
        sim.step();
        for battalion in sim.battalions() {
            let cell = Cell::containing(battalion.position());
            assert!(sim.map().passable(cell), "standing in {cell:?}");
        }
        if sim.battalions().iter().all(|b| b.destination().is_none()) {
            return;
        }
    }
    panic!("still walking after 200 seconds");
}

#[test]
fn crosses_the_river_by_a_ford() {
    for seed in 0..6 {
        let mut sim = Sim::new(seed);
        let size = sim.map().size();
        let point = |x| Vec2::new(size.x * Fx::ratio(x, 10), size.y * Fx::HALF);
        let id = spawn(&mut sim, point(1));
        let goal = sim.map().nearest_open_point(point(9), point(9));
        march(&mut sim, &[id], goal);
        let end = sim.battalion(id).unwrap().position();
        assert!(
            (end - goal).length() < Fx::ONE,
            "seed {seed}: stopped at {end:?}"
        );
    }
}

#[test]
fn an_unreachable_target_brings_them_as_near_as_possible() {
    let map = Map::from_drawing(&["......~...."; 11]);
    let mut sim = Sim::on_map(0, map);
    let id = spawn(&mut sim, Vec2::from_ints(3, 11));
    march(&mut sim, &[id], Vec2::from_ints(19, 11));
    let end = Cell::containing(sim.battalion(id).unwrap().position());
    assert_eq!(end, Cell::new(5, 5));
}

#[test]
fn a_group_lines_up_without_crossing_over() {
    let map = Map::from_drawing(&vec![".".repeat(60); 60]);
    let mut sim = Sim::on_map(0, map);
    let ids = [70, 50, 30].map(|x| spawn(&mut sim, Vec2::from_ints(x, 20)));
    // Straight north, so the line runs from west to east.
    march(&mut sim, &ids, Vec2::from_ints(50, 90));
    let ends = ids.map(|id| sim.battalion(id).unwrap().position());
    for pair in ends.windows(2) {
        let gap = pair[0].x - pair[1].x;
        assert!(gap > Fx::from_int(7), "too close: {ends:?}");
        assert!(
            (pair[0].y - pair[1].y).abs() < Fx::ONE,
            "not in line: {ends:?}"
        );
    }
}
