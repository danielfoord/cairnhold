//! Walls, through the public interface.

use cairnhold_sim::{
    Cell, Command, Destination, Faction, Map, PlayerId, Refusal, Sim, Site, TICKS_PER_SECOND, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn match_on(map: Map) -> Sim {
    let mut sim = Sim::on_map(0, map);
    sim.join(US, Faction::Valemark);
    sim.join(THEM, Faction::HollowCourt);
    sim.reveal_map(US);
    sim
}

/// 120 m each way.
fn open_ground() -> Sim {
    match_on(Map::from_drawing(&vec![".".repeat(60); 60]))
}

fn build(sim: &mut Sim, from: (i32, i32), to: (i32, i32)) {
    let [from, to] = [from, to].map(|(x, y)| Cell::new(x, y));
    let kind = "wall".into();
    sim.order(US, Command::BuildWall { kind, from, to });
    sim.step();
}

fn plan(sim: &Sim, from: (i32, i32), to: (i32, i32)) -> cairnhold_sim::WallPlan {
    let [from, to] = [from, to].map(|(x, y)| Cell::new(x, y));
    sim.plan_wall(US, "wall", from, to)
}

#[test]
fn a_wall_costs_what_its_plan_says() {
    let mut sim = open_ground();
    let planned = plan(&sim, (10, 10), (25, 14));
    assert_eq!(planned.pieces.len(), 20);
    assert_eq!(planned.cost, 300);
    let before = sim.money(US);
    build(&mut sim, (10, 10), (25, 14));
    assert_eq!(before - sim.money(US), 300);
    assert_eq!(sim.buildings().len(), 20);
    assert!(!sim.map().passable(Cell::new(10, 10)));
    for _ in 0..25 * TICKS_PER_SECOND {
        sim.step();
    }
    assert!(sim.buildings().iter().all(|piece| piece.is_finished()));
}

#[test]
fn walls_join_without_paying_twice() {
    let mut sim = open_ground();
    build(&mut sim, (10, 10), (20, 10));
    // Around the corner, from the last piece.
    let planned = plan(&sim, (20, 10), (20, 15));
    assert_eq!((planned.pieces.len(), planned.cost), (5, 75));
    build(&mut sim, (20, 10), (20, 15));
    assert_eq!(sim.buildings().len(), 16);
    // Across the first one.
    assert_eq!(plan(&sim, (15, 8), (15, 12)).cost, 60);
}

#[test]
fn a_wall_goes_up_only_where_it_can() {
    let mut rows = vec![".".repeat(60); 60];
    rows[40].replace_range(20..23, "###");
    let mut sim = match_on(Map::from_drawing(&rows));
    // Rows are drawn from the north.
    let planned = plan(&sim, (15, 19), (30, 19));
    let refused: Vec<_> = planned.pieces.iter().filter(|(_, a)| a.is_err()).collect();
    assert_eq!(refused.len(), 3);
    assert!(refused.iter().all(|(_, a)| *a == Err(Refusal::BadGround)));
    build(&mut sim, (15, 19), (30, 19));
    assert_eq!(sim.buildings().len(), 13);
}

#[test]
fn nobody_gets_half_a_wall_for_lack_of_money() {
    let mut sim = open_ground();
    build(&mut sim, (1, 1), (58, 1));
    let pieces = sim.buildings().len();
    assert_eq!(pieces, 58);
    assert!(plan(&sim, (1, 5), (58, 58)).cost > sim.money(US));
    build(&mut sim, (1, 5), (58, 58));
    assert_eq!(sim.buildings().len(), pieces);
}

#[test]
fn the_hollow_court_has_no_walls() {
    let sim = open_ground();
    let planned = sim.plan_wall(THEM, "wall", Cell::new(10, 10), Cell::new(15, 10));
    assert_eq!(planned.cost, 0);
}

#[test]
fn nobody_walks_through_a_slanting_wall() {
    let mut sim = open_ground();
    // From one edge of the map to the other.
    let wall = sim.found_wall(US, "wall", Cell::new(0, 20), Cell::new(59, 41));
    assert_eq!(wall.len(), 81);
    let stats = sim.data().battalions["mossbound"].clone();
    let start = Vec2::from_ints(60, 20);
    let id = sim.spawn(THEM, &stats, start, Vec2::from_ints(0, 1));
    let to = Destination {
        at: Vec2::from_ints(60, 110),
        facing: None,
    };
    let battalions = vec![id];
    sim.order(THEM, Command::Move { battalions, to });
    for _ in 0..40 * TICKS_PER_SECOND {
        sim.step();
    }
    let battalion = sim.battalion(id).unwrap();
    assert!(
        (battalion.position() - start).length().to_f32() > 10.0,
        "came near"
    );
    for soldier in battalion.soldiers() {
        let (x, y) = (soldier.position.x.to_f32(), soldier.position.y.to_f32());
        assert!(
            y < 40.0 + x * 42.0 / 120.0 + 3.0,
            "{x}, {y} is behind the wall"
        );
    }
}

#[test]
fn walls_do_not_keep_others_from_building() {
    let mut sim = open_ground();
    sim.reveal_map(THEM);
    sim.found_wall(US, "wall", Cell::new(20, 20), Cell::new(30, 20));
    let corner = Cell::new(24, 24);
    let site = Site { corner, turns: 0 };
    assert_eq!(sim.can_build(THEM, "rootdelve", site), Ok(()));
}
