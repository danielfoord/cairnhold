//! Stances and attack-move decide which enemies a battalion goes after.

use cairnhold_sim::{
    BattalionId, Command, Destination, Fx, GameData, Map, PlayerId, Sim, Stance, TICKS_PER_SECOND,
    Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn field() -> Sim {
    Sim::on_map(3, Map::from_drawing(&vec![".".repeat(110); 40]))
}

fn spawn(sim: &mut Sim, player: PlayerId, kind: &str, x: i32) -> BattalionId {
    let data = GameData::builtin().unwrap();
    let facing = Vec2::from_ints(if player == US { 1 } else { -1 }, 0);
    let at = Vec2::from_ints(x, 40);
    sim.spawn(player, &data.battalions[kind], at, facing)
}

fn set(sim: &mut Sim, player: PlayerId, id: BattalionId, stance: Stance) {
    let battalions = vec![id];
    sim.order(player, Command::SetStance { battalions, stance });
}

fn to(x: i32) -> Destination {
    Destination {
        at: Vec2::from_ints(x, 40),
        facing: None,
    }
}

fn play(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn x(sim: &Sim, id: BattalionId) -> i32 {
    sim.battalion(id).unwrap().position().x.floor()
}

/// How far a battalion at 60 m goes in 6 s when an enemy that holds its own
/// ground is this far away.
fn moved(stance: Stance, distance: i32) -> i32 {
    let mut sim = field();
    let ours = spawn(&mut sim, US, "reedguard", 60);
    let theirs = spawn(&mut sim, THEM, "reedguard", 60 + distance);
    set(&mut sim, US, ours, stance);
    set(&mut sim, THEM, theirs, Stance::Hold);
    play(&mut sim, 6);
    x(&sim, ours) - 60
}

#[test]
fn each_stance_goes_after_enemies_at_its_own_distance() {
    assert_eq!([12, 30, 60].map(|d| moved(Stance::Hold, d)), [0, 0, 0]);
    let [near, far, farther] = [15, 30, 60].map(|d| moved(Stance::Defend, d));
    assert!(
        near > 2 && far == 0 && farther == 0,
        "{near} {far} {farther}"
    );
    let [near, far, farther] = [15, 30, 60].map(|d| moved(Stance::Pursue, d));
    assert!(
        near > 2 && far > 15 && farther == 0,
        "{near} {far} {farther}"
    );
}

#[test]
fn one_that_holds_still_fights_what_reaches_it() {
    let mut sim = field();
    let ours = spawn(&mut sim, US, "reedguard", 60);
    let theirs = spawn(&mut sim, THEM, "burrcaster", 72);
    set(&mut sim, US, ours, Stance::Hold);
    let battalions = vec![theirs];
    // Slingers would stop to shoot, so they are sent right into it.
    let to = to(60);
    sim.order(THEM, Command::Move { battalions, to });
    play(&mut sim, 12);
    assert_eq!(x(&sim, ours), 60);
    let left = sim.battalion(theirs).map_or(0, |b| b.soldiers().len());
    assert!(left < 18, "nobody was hurt");
}

#[test]
fn a_defender_lets_go_and_returns_but_a_pursuer_does_not() {
    let after = |stance| {
        let mut sim = field();
        let ours = spawn(&mut sim, US, "reedguard", 60);
        // Faster, so it gets away.
        let bait = spawn(&mut sim, THEM, "mossbound", 76);
        set(&mut sim, US, ours, stance);
        let battalions = vec![bait];
        let to = to(200);
        sim.order(THEM, Command::Move { battalions, to });
        play(&mut sim, 25);
        x(&sim, ours)
    };
    assert_eq!(after(Stance::Defend), 60);
    assert!(after(Stance::Pursue) > 100);
}

#[test]
fn attack_move_fights_on_the_way_and_then_goes_on() {
    let run = |fight: bool| {
        let mut sim = field();
        let ours = spawn(&mut sim, US, "reedguard", 20);
        // Beside the way, not on it.
        let data = GameData::builtin().unwrap();
        let (at, west) = (Vec2::from_ints(80, 52), Vec2::from_ints(-1, 0));
        let guard = sim.spawn(THEM, &data.battalions["burrcaster"], at, west);
        set(&mut sim, THEM, guard, Stance::Hold);
        let (battalions, to) = (vec![ours], to(150));
        sim.order(
            US,
            if fight {
                Command::AttackMove { battalions, to }
            } else {
                Command::Move { battalions, to }
            },
        );
        play(&mut sim, 80);
        assert_eq!(x(&sim, ours), 150);
        sim.battalion(guard).map_or(0, |b| b.soldiers().len())
    };
    assert!(run(true) < 9, "went past the guard");
    assert_eq!(run(false), 20, "stopped to fight on a plain move");
}

#[test]
fn an_attack_order_is_carried_out_whatever_the_stance() {
    let mut sim = field();
    let ours = spawn(&mut sim, US, "reedguard", 30);
    let theirs = spawn(&mut sim, THEM, "burrcaster", 120);
    set(&mut sim, US, ours, Stance::Hold);
    set(&mut sim, THEM, theirs, Stance::Hold);
    let (battalions, target) = (vec![ours], theirs);
    sim.order(US, Command::Attack { battalions, target });
    play(&mut sim, 80);
    // Beaten, though the last of them may outrun the pikes.
    let left = sim.battalion(theirs).map_or(0, |b| b.soldiers().len());
    assert!(left < 10, "{left} left");
    let battalion = sim.battalion(ours).unwrap();
    assert!(battalion.position().x > Fx::from_int(100), "went back");
}
