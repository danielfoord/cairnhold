//! Battalions close, fight, and one of them wins.

use cairnhold_sim::{
    BattalionId, Command, Destination, Fx, GameData, Map, PlayerId, Sim, Stance, TICKS_PER_SECOND,
    Vec2,
};

const EAST: (i32, i32) = (1, 0);
const WEST: (i32, i32) = (-1, 0);

fn field() -> Sim {
    Sim::on_map(5, Map::from_drawing(&vec![".".repeat(60); 40]))
}

fn spawn(sim: &mut Sim, player: u8, kind: &str, at: (i32, i32), facing: (i32, i32)) -> BattalionId {
    let data = GameData::builtin().unwrap();
    let (at, facing) = (
        Vec2::from_ints(at.0, at.1),
        Vec2::from_ints(facing.0, facing.1),
    );
    sim.spawn(PlayerId(player), &data.battalions[kind], at, facing)
}

fn attack(sim: &mut Sim, player: u8, id: BattalionId, target: BattalionId) {
    let battalions = vec![id];
    sim.order(PlayerId(player), Command::Attack { battalions, target });
}

fn play(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn count(sim: &Sim, id: BattalionId) -> usize {
    sim.battalion(id).map_or(0, |b| b.soldiers().len())
}

fn health(sim: &Sim, id: BattalionId) -> Fx {
    let soldiers = sim.battalion(id).map_or(&[][..], |b| b.soldiers());
    soldiers.iter().fold(Fx::ZERO, |sum, s| sum + s.health)
}

#[test]
fn an_attack_goes_all_the_way_and_ends_with_one_side() {
    let mut sim = field();
    let a = spawn(&mut sim, 0, "reedguard", (30, 40), EAST);
    let b = spawn(&mut sim, 1, "mossbound", (85, 40), WEST);
    play(&mut sim, 5);
    assert_eq!(
        (count(&sim, a), count(&sim, b)),
        (15, 20),
        "too far to notice"
    );
    attack(&mut sim, 0, a, b);
    let mut seconds = 0;
    while count(&sim, a) > 0 && count(&sim, b) > 0 {
        play(&mut sim, 1);
        seconds += 1;
        assert!(
            seconds < 180,
            "{} against {}",
            count(&sim, a),
            count(&sim, b)
        );
    }
    assert!(seconds > 20, "over in {seconds} s");
    assert!(count(&sim, a) + count(&sim, b) > 0);
}

#[test]
fn idle_battalions_defend_themselves_and_stand_down_after() {
    let mut sim = field();
    let guard = spawn(&mut sim, 0, "reedguard", (40, 40), EAST);
    let help = spawn(&mut sim, 0, "reedguard", (40, 50), EAST);
    let raid = spawn(&mut sim, 1, "mossbound", (56, 44), WEST);
    while sim.battalion(raid).is_some_and(|b| !b.is_routed()) {
        sim.step();
        assert!(sim.tick() < 2000, "the raid isn't beaten");
    }
    play(&mut sim, 40);
    assert!(count(&sim, raid) < 15);
    for id in [guard, help] {
        let Some(battalion) = sim.battalion(id) else {
            continue;
        };
        assert_eq!(battalion.destination(), None);
        for (slot, soldier) in battalion.soldiers().iter().enumerate() {
            let off = (battalion.slot(slot) - soldier.position).length();
            assert!(off < Fx::ONE, "{off:?} m from their slot");
        }
    }
}

#[test]
fn a_second_attack_from_behind_does_more_harm() {
    let harm = |ahead: i32, facing| {
        let mut sim = field();
        let front = spawn(&mut sim, 0, "reedguard", (40, 40), EAST);
        let target = spawn(&mut sim, 1, "reedguard", (50, 40), WEST);
        attack(&mut sim, 1, target, front);
        // Held from the front by now, so it can't turn round.
        play(&mut sim, 4);
        // Both helpers start as far from it.
        let x = sim.battalion(target).unwrap().position().x.floor();
        let helper = spawn(&mut sim, 0, "reedguard", (x + ahead, 40), facing);
        attack(&mut sim, 0, helper, target);
        let before = health(&sim, target);
        play(&mut sim, 3);
        before - health(&sim, target)
    };
    let (front, behind) = (harm(-15, EAST), harm(15, WEST));
    println!("{behind:?} from behind, {front:?} in front");
    assert!(behind > front, "{behind:?} from behind, {front:?} in front");
}

#[test]
fn a_battalion_told_to_move_leaves_the_fight() {
    let mut sim = field();
    let a = spawn(&mut sim, 0, "mossbound", (40, 40), EAST);
    let b = spawn(&mut sim, 1, "reedguard", (50, 40), WEST);
    play(&mut sim, 5);
    assert!(health(&sim, b) < Fx::from_int(4800), "no fight");
    let to = Destination {
        at: Vec2::from_ints(10, 40),
        facing: None,
    };
    let battalions = vec![a];
    sim.order(PlayerId(0), Command::Move { battalions, to });
    play(&mut sim, 6);
    let position = sim.battalion(a).unwrap().position();
    assert!(position.x < Fx::from_int(25), "still at {position:?}");
}

#[test]
fn nobody_attacks_their_own_side() {
    let mut sim = field();
    let a = spawn(&mut sim, 0, "reedguard", (40, 40), EAST);
    let b = spawn(&mut sim, 0, "mossbound", (44, 40), WEST);
    attack(&mut sim, 0, a, b);
    play(&mut sim, 5);
    assert_eq!(health(&sim, a), Fx::from_int(4800));
    assert_eq!(health(&sim, b), Fx::from_int(1000));
}

#[test]
fn the_same_battle_is_the_same_every_time() {
    let run = || {
        let mut sim = field();
        for i in 0..3 {
            spawn(&mut sim, 0, "reedguard", (40, 25 + 12 * i), EAST);
            spawn(&mut sim, 1, "mossbound", (56, 25 + 12 * i), WEST);
        }
        play(&mut sim, 25);
        assert!(sim.battalions().iter().any(|b| b.soldiers().len() < 20));
        sim.state_hash()
    };
    assert_eq!(run(), run());
}

#[test]
fn poisoned_blades_go_on_hurting_and_wear_off() {
    let data = cairnhold_sim::GameData::builtin().unwrap();
    let mut sim = Sim::on_map(3, Map::from_drawing(&vec![".".repeat(90); 60]));
    let at = Vec2::from_ints;
    let us = PlayerId(0);
    let raiders = sim.spawn(us, &data.battalions["mossbound"], at(60, 60), at(1, 0));
    // They only stand there, whatever is done to them.
    let mut victim = data.battalions["bridgeward"].clone();
    victim.health = Fx::from_int(5000);
    victim.morale = Fx::from_int(10_000);
    victim.attack.damage = Fx::ratio(1, 100);
    let victims = sim.spawn(PlayerId(1), &victim, at(66, 60), at(-1, 0));
    let is_sick = |sim: &Sim| {
        let soldiers = sim.battalion(victims).unwrap().soldiers();
        soldiers.iter().any(|s| s.is_poisoned())
    };
    let seconds = |sim: &mut Sim, count: u32| (0..count * 20).for_each(|_| sim.step());
    seconds(&mut sim, 5);
    assert!(!is_sick(&sim), "nobody told them to");
    let poison = |sim: &mut Sim| {
        let battalions = vec![raiders];
        sim.order(us, cairnhold_sim::Command::PoisonBlades { battalions });
        sim.step();
    };
    let can = |sim: &Sim| sim.battalion(raiders).unwrap().can_poison();
    assert_eq!(can(&sim), Some(true));
    poison(&mut sim);
    assert_eq!(can(&sim), Some(false));
    let reach = |sim: &Sim| sim.battalion(raiders).unwrap().stats().reach;
    assert_eq!(reach(&sim), Fx::from_int(3));
    seconds(&mut sim, 3);
    assert!(is_sick(&sim));
    // Away from them, only the poison is left.
    let to = cairnhold_sim::Destination {
        at: at(10, 60),
        facing: None,
    };
    let battalions = vec![raiders];
    sim.order(us, cairnhold_sim::Command::Move { battalions, to });
    seconds(&mut sim, 5);
    let health = |sim: &Sim| {
        let soldiers = sim.battalion(victims).unwrap().soldiers().iter();
        soldiers.fold(Fx::ZERO, |sum, s| sum + s.health)
    };
    let sick = sim.battalion(victims).unwrap().soldiers().iter();
    let sick = sick.filter(|s| s.is_poisoned()).count() as i32;
    let before = health(&sim);
    seconds(&mut sim, 1);
    let lost = before - health(&sim);
    assert!(
        (lost - Fx::from_int(6 * sick)).abs() < Fx::ONE,
        "{lost:?} from {sick}"
    );
    seconds(&mut sim, 14);
    assert!(!is_sick(&sim), "15 seconds after the last blow");
    assert_eq!(reach(&sim), Fx::from_int(2), "and off the blades");
    seconds(&mut sim, 33);
    assert_eq!(can(&sim), Some(false));
    seconds(&mut sim, 5);
    assert_eq!(can(&sim), Some(true), "after a minute");
}

/// The harm that one blow or shot does to the first of a battalion that looks east, from
/// this many metres east and north of them.
fn first_harm(by: &str, east: i32, north: i32) -> f32 {
    let mut sim = field();
    let target = spawn(&mut sim, 1, "bridgeward", (60, 40), EAST);
    let hold = Command::SetStance {
        battalions: vec![target],
        stance: Stance::Hold,
    };
    sim.order(PlayerId(1), hold);
    let shooter = spawn(&mut sim, 0, by, (60 + east, 40 + north), WEST);
    attack(&mut sim, 0, shooter, target);
    let full = health(&sim, target);
    loop {
        sim.step();
        let hurt = sim.battalion(target).unwrap().soldiers().iter();
        let least = hurt.map(|s| s.health).min().unwrap();
        if health(&sim, target) < full {
            return (Fx::from_int(200) - least).to_f32();
        }
        assert!(sim.tick() < 1000, "never hit");
    }
}

#[test]
fn only_the_back_takes_more() {
    // 25 damage, and 125% of arrows through a soldier's armour.
    let (front, side, back) = (
        first_harm("weirbow", 28, 0),
        first_harm("weirbow", 0, 28),
        first_harm("weirbow", -28, 0),
    );
    assert!((front - 31.25).abs() < 0.1, "{front} from the front");
    assert!((side - 31.25).abs() < 0.1, "{side} from the side");
    assert!((back - 31.25 * 1.33).abs() < 0.1, "{back} from behind");
}
