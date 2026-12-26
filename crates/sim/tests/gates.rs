//! Gates, through the public interface.

use cairnhold_sim::{
    BattalionId, BuildingId, Cell, Command, Destination, Faction, Map, PlayerId, Refusal, Sim,
    Site, TICKS_PER_SECOND, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

/// 120 m each way, with our wall across the middle, 60 m north.
fn walled() -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(60); 60]));
    sim.join(US, Faction::Valemark);
    sim.join(THEM, Faction::HollowCourt);
    for player in [US, THEM] {
        sim.reveal_map(player);
    }
    sim.found_wall(US, "wall", Cell::new(0, 30), Cell::new(59, 30));
    sim
}

fn site() -> Site {
    Site {
        corner: Cell::new(28, 30),
        turns: 0,
    }
}

fn with_gate() -> (Sim, BuildingId) {
    let mut sim = walled();
    let gate = sim.found(US, "gate", site()).unwrap();
    (sim, gate)
}

fn army(sim: &mut Sim, player: PlayerId, x: i32, y: i32) -> BattalionId {
    let kind = if player == US {
        "bridgeward"
    } else {
        "mossbound"
    };
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(player, &stats, Vec2::from_ints(x, y), Vec2::from_ints(0, 1))
}

fn send(sim: &mut Sim, player: PlayerId, id: BattalionId, x: i32, y: i32) {
    let to = Destination {
        at: Vec2::from_ints(x, y),
        facing: None,
    };
    let battalions = vec![id];
    sim.order(player, Command::Move { battalions, to });
}

fn run(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

/// How many of its soldiers are south and north of the wall.
fn sides(sim: &Sim, id: BattalionId) -> (usize, usize) {
    let soldiers = sim.battalion(id).unwrap().soldiers();
    let south = soldiers.iter().filter(|s| s.position.y.to_f32() < 61.0);
    let south = south.count();
    (south, soldiers.len() - south)
}

#[test]
fn a_gate_takes_the_place_of_the_wall() {
    let mut sim = walled();
    assert_eq!(sim.buildings().len(), 60);
    let money = sim.money(US);
    let (kind, site) = ("gate".into(), site());
    sim.order(
        US,
        Command::Build {
            builders: vec![],
            kind,
            site,
        },
    );
    sim.step();
    assert_eq!(money - sim.money(US), 300);
    assert_eq!(sim.buildings().len(), 58);
    let gate = sim.buildings().last().unwrap().id();
    assert!(!sim.building(gate).unwrap().is_open(), "not finished yet");
    run(&mut sim, 25);
    assert!(sim.building(gate).unwrap().is_open());
}

#[test]
fn its_owner_goes_through_a_gate() {
    let (mut sim, _) = with_gate();
    let id = army(&mut sim, US, 30, 30);
    let all = sim.battalion(id).unwrap().soldiers().len();
    send(&mut sim, US, id, 30, 90);
    run(&mut sim, 60);
    assert_eq!(sides(&sim, id), (0, all));
}

#[test]
fn others_do_not_go_through_a_gate() {
    let (mut sim, _) = with_gate();
    let id = army(&mut sim, THEM, 58, 30);
    let all = sim.battalion(id).unwrap().soldiers().len();
    send(&mut sim, THEM, id, 58, 90);
    run(&mut sim, 40);
    assert_eq!(sides(&sim, id), (all, 0));
}

#[test]
fn a_locked_gate_is_shut_to_its_owner_too() {
    let (mut sim, gate) = with_gate();
    sim.order(US, Command::ToggleGate { building: gate });
    let id = army(&mut sim, US, 58, 30);
    let all = sim.battalion(id).unwrap().soldiers().len();
    sim.step();
    assert!(!sim.building(gate).unwrap().is_open());
    send(&mut sim, US, id, 58, 90);
    run(&mut sim, 30);
    assert_eq!(sides(&sim, id), (all, 0));

    sim.order(US, Command::ToggleGate { building: gate });
    sim.step();
    send(&mut sim, US, id, 58, 90);
    run(&mut sim, 40);
    assert_eq!(sides(&sim, id), (0, all));
}

#[test]
fn others_cannot_lock_a_gate() {
    let (mut sim, gate) = with_gate();
    sim.order(THEM, Command::ToggleGate { building: gate });
    sim.step();
    assert!(!sim.building(gate).unwrap().is_locked());
}

#[test]
fn a_gate_does_not_shut_on_a_battalion() {
    let (mut sim, gate) = with_gate();
    let id = army(&mut sim, US, 58, 45);
    let all = sim.battalion(id).unwrap().soldiers().len();
    send(&mut sim, US, id, 58, 90);
    while sides(&sim, id).1 < 3 {
        sim.step();
        assert!(sim.tick() < 2_000, "never gets there");
    }
    sim.order(US, Command::ToggleGate { building: gate });
    sim.step();
    let locked = sim.building(gate).unwrap();
    assert!(locked.is_locked() && locked.is_open());
    run(&mut sim, 40);
    assert_eq!(sides(&sim, id), (0, all));
    assert!(!sim.building(gate).unwrap().is_open());
}

#[test]
fn a_gate_needs_a_way_through() {
    let mut sim = walled();
    // A second wall right behind the first.
    sim.found_wall(US, "wall", Cell::new(27, 31), Cell::new(32, 31));
    assert_eq!(
        sim.can_build(US, "gate", site()),
        Err(Refusal::NoWayThrough)
    );
    // Along the wall there is none either.
    let site = Site { turns: 1, ..site() };
    assert_eq!(sim.can_build(US, "gate", site), Err(Refusal::NoWayThrough));
}

#[test]
fn a_gate_finds_its_place_in_the_wall() {
    let sim = walled();
    let near = sim.gate_site(US, "gate", Vec2::from_ints(59, 64)).unwrap();
    assert_eq!(near, site());
    let far = sim.gate_site(US, "gate", Vec2::from_ints(59, 90));
    assert_eq!(far, None);
    assert_eq!(sim.gate_site(THEM, "gate", Vec2::from_ints(59, 61)), None);
}

#[test]
fn defenders_behind_a_wall_do_not_stop_an_attack_on_it() {
    let mut sim = walled();
    // A giant, as blades do nothing to walls.
    let stats = sim.data().battalions["stonebough"].clone();
    let id = sim.spawn(THEM, &stats, Vec2::from_ints(58, 45), Vec2::from_ints(0, 1));
    army(&mut sim, US, 58, 68);
    let wall = sim
        .buildings()
        .iter()
        .find(|b| b.site().corner == Cell::new(29, 30));
    let building = wall.unwrap().id();
    let before = sim.building(building).unwrap().health();
    let battalions = vec![id];
    let attack = Command::AttackBuilding {
        battalions,
        building,
    };
    sim.order(THEM, attack);
    run(&mut sim, 40);
    let hurt = sim.buildings().iter().filter(|b| b.health() < before);
    assert!(hurt.count() > 0, "nobody hit the wall");
}
