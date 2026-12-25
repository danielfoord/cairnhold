//! Archers shoot from afar, and distance and movement matter.

use cairnhold_sim::{
    BattalionId, Command, Destination, Fx, GameData, Map, PlayerId, Sim, TICKS_PER_SECOND, Vec2,
};

fn field() -> Sim {
    Sim::on_map(3, Map::from_drawing(&vec![".".repeat(90); 60]))
}

fn spawn(sim: &mut Sim, player: u8, kind: &str, x: i32, y: i32) -> BattalionId {
    let data = GameData::builtin().unwrap();
    let facing = Vec2::from_ints(if player == 0 { 1 } else { -1 }, 0);
    let at = Vec2::from_ints(x, y);
    sim.spawn(PlayerId(player), &data.battalions[kind], at, facing)
}

fn go(sim: &mut Sim, player: u8, id: BattalionId, x: i32, y: i32) {
    let to = Destination {
        at: Vec2::from_ints(x, y),
        facing: None,
    };
    let battalions = vec![id];
    sim.order(PlayerId(player), Command::Move { battalions, to });
}

fn attack(sim: &mut Sim, id: BattalionId, target: BattalionId) {
    let battalions = vec![id];
    sim.order(PlayerId(0), Command::Attack { battalions, target });
}

fn health(sim: &Sim, id: BattalionId) -> Fx {
    let soldiers = sim.battalion(id).map_or(&[][..], |b| b.soldiers());
    soldiers.iter().fold(Fx::ZERO, |sum, s| sum + s.health)
}

fn play(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

#[test]
fn arrows_take_time_to_arrive() {
    let mut sim = field();
    spawn(&mut sim, 0, "weirbow", 40, 60);
    let target = spawn(&mut sim, 1, "reedguard", 70, 60);
    let before = health(&sim, target);
    while sim.projectiles().is_empty() {
        sim.step();
        assert!(sim.tick() < 100, "nobody shoots");
    }
    let first = sim.projectiles()[0].clone();
    // About 30 m at 30 m/s.
    assert!((14..=26).contains(&(first.lands - first.shot)), "{first:?}");
    while sim.tick() + 1 < first.lands {
        assert_eq!(health(&sim, target), before, "hurt before anything landed");
        sim.step();
    }
    play(&mut sim, 1);
    assert!(health(&sim, target) < before);
}

#[test]
fn archers_walk_into_range_and_stop_there() {
    let mut sim = field();
    let archers = spawn(&mut sim, 0, "weirbow", 30, 60);
    let target = spawn(&mut sim, 1, "burrcaster", 130, 60);
    // So that it stays where it is.
    attack(&mut sim, archers, target);
    play(&mut sim, 10);
    assert!(sim.projectiles().is_empty(), "shot from too far");
    while sim.projectiles().is_empty() {
        sim.step();
        assert!(sim.tick() < 600, "never got there");
    }
    let apart = |sim: &Sim| {
        let at = |id| sim.battalion(id).unwrap().position();
        (at(archers) - at(target)).length()
    };
    let distance = apart(&sim);
    assert!(distance > Fx::from_int(25), "{distance:?} m is too close");
}

#[test]
fn moving_targets_are_missed_more() {
    let harm = |moving: bool| {
        let mut sim = field();
        let archers = spawn(&mut sim, 0, "weirbow", 40, 60);
        // One stands still in front of them, the other crosses their line of fire.
        let y = if moving { 40 } else { 60 };
        let target = spawn(&mut sim, 1, "reedguard", 72, y);
        attack(&mut sim, archers, target);
        if moving {
            go(&mut sim, 1, target, 72, 80);
        }
        let before = health(&sim, target);
        play(&mut sim, 7);
        before - health(&sim, target)
    };
    let (still, moving) = (harm(false), harm(true));
    println!("{still:?} standing, {moving:?} moving");
    assert!(moving * Fx::from_int(2) < still, "{moving:?} of {still:?}");
}

#[test]
fn archers_caught_close_fight_by_hand() {
    let mut sim = field();
    let archers = spawn(&mut sim, 0, "weirbow", 40, 60);
    let raid = spawn(&mut sim, 1, "mossbound", 44, 60);
    play(&mut sim, 1);
    let battalion = sim.battalion(archers).unwrap();
    let close = battalion.soldiers().iter().filter(|s| {
        let foe = s.foe.map_or(Fx::from_int(99), |foe| foe.length());
        foe < Fx::from_int(4)
    });
    assert!(close.count() > 5);
    assert!(health(&sim, raid) < Fx::from_int(2400));
    play(&mut sim, 30);
    assert_eq!(sim.battalion(archers), None, "archers win by hand");
}

#[test]
fn the_same_volleys_every_time() {
    let run = || {
        let mut sim = field();
        spawn(&mut sim, 0, "weirbow", 40, 60);
        spawn(&mut sim, 1, "burrcaster", 66, 60);
        play(&mut sim, 15);
        sim.state_hash()
    };
    assert_eq!(run(), run());
}
