//! Soldiers walk around each other and through narrow places.

use cairnhold_sim::{
    BattalionId, Cell, Command, Destination, Fx, GameData, Map, PlayerId, Sim, Vec2,
};

const PLAYER: PlayerId = PlayerId(0);

fn spawn(sim: &mut Sim, kind: &str, x: i32, y: i32) -> BattalionId {
    let data = GameData::builtin().unwrap();
    let (at, east) = (Vec2::from_ints(x, y), Vec2::from_ints(1, 0));
    sim.spawn(PLAYER, &data.battalions[kind], at, east)
}

fn order(sim: &mut Sim, id: BattalionId, x: i32, y: i32) {
    let to = Destination {
        at: Vec2::from_ints(x, y),
        facing: None,
    };
    let battalions = vec![id];
    sim.order(PLAYER, Command::Move { battalions, to });
}

fn play(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * cairnhold_sim::TICKS_PER_SECOND {
        sim.step();
        for soldier in sim.battalions().iter().flat_map(|b| b.soldiers()) {
            let cell = Cell::containing(soldier.position);
            assert!(sim.map().passable(cell), "a soldier stands in {cell:?}");
        }
    }
}

/// The shortest distance between any two soldiers.
fn closest(sim: &Sim) -> Fx {
    let all: Vec<Vec2> = sim
        .battalions()
        .iter()
        .flat_map(|b| b.soldiers().iter().map(|s| s.position))
        .collect();
    let mut closest = Fx::from_int(1000);
    for (i, a) in all.iter().enumerate() {
        for b in &all[i + 1..] {
            closest = closest.min((*a - *b).length());
        }
    }
    closest
}

fn farthest_from_slot(sim: &Sim, id: BattalionId) -> Fx {
    let battalion = sim.battalion(id).unwrap();
    (0..battalion.soldiers().len())
        .map(|slot| (battalion.slot(slot) - battalion.soldiers()[slot].position).length())
        .max()
        .unwrap()
}

#[test]
fn a_gap_narrower_than_the_formation_can_be_passed() {
    let mut rows = vec![format!("{}#{}", ".".repeat(15), ".".repeat(24)); 21];
    rows[10] = ".".repeat(40);
    let mut sim = Sim::on_map(0, Map::from_drawing(&rows));
    let id = spawn(&mut sim, "mossbound", 14, 21);
    order(&mut sim, id, 60, 21);
    play(&mut sim, 40);
    let beyond = |s: &cairnhold_sim::Soldier| s.position.x > Fx::from_int(32);
    let soldiers = sim.battalion(id).unwrap().soldiers();
    let through = soldiers.iter().filter(|s| beyond(s)).count();
    assert_eq!(through, soldiers.len(), "some are still behind the wall");
    let error = farthest_from_slot(&sim, id);
    assert!(error < Fx::HALF, "not back in formation: {error:?} m off");
}

#[test]
fn battalions_that_meet_head_on_pass_through_and_reform() {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(50); 20]));
    let a = spawn(&mut sim, "reedguard", 20, 20);
    let b = spawn(&mut sim, "mossbound", 80, 20);
    order(&mut sim, a, 80, 20);
    order(&mut sim, b, 20, 20);
    play(&mut sim, 40);
    for id in [a, b] {
        let error = farthest_from_slot(&sim, id);
        assert!(error < Fx::HALF, "{id:?} is {error:?} m off");
    }
    assert!(closest(&sim) > Fx::HALF, "{:?} m apart", closest(&sim));
}

#[test]
fn soldiers_on_the_same_spot_move_apart() {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(30); 30]));
    for _ in 0..3 {
        spawn(&mut sim, "reedguard", 30, 30);
    }
    assert_eq!(closest(&sim), Fx::ZERO);
    play(&mut sim, 5);
    assert!(
        closest(&sim) > Fx::ratio(3, 10),
        "{:?} m apart",
        closest(&sim)
    );
}
