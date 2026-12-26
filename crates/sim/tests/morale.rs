//! Battalions lose heart, run, and may come back.

use cairnhold_sim::{
    Attack, BattalionId, Command, DamageType, Destination, Fx, GameData, HouseRules, Map, PlayerId,
    Sim, Stance, TICKS_PER_SECOND, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn field() -> Sim {
    usual_field().with(HouseRules {
        morale: true,
        ..HouseRules::default()
    })
}

fn usual_field() -> Sim {
    Sim::on_map(4, Map::from_drawing(&vec![".".repeat(100); 60]))
}

fn spawn(sim: &mut Sim, player: PlayerId, kind: &str, x: i32, facing: i32) -> BattalionId {
    let data = GameData::builtin().unwrap();
    let (at, facing) = (Vec2::from_ints(x, 60), Vec2::from_ints(facing, 0));
    sim.spawn(player, &data.battalions[kind], at, facing)
}

fn play(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn morale(sim: &Sim, id: BattalionId) -> Fx {
    sim.battalion(id).unwrap().morale()
}

/// Kills this many.
fn kill(sim: &mut Sim, id: BattalionId, count: usize) {
    let attack = Attack {
        damage: Fx::from_int(5000),
        kind: DamageType::Blade,
    };
    for slot in 0..count {
        sim.hurt(id, slot, attack);
    }
    sim.step();
}

#[test]
fn losses_cost_morale_and_break_a_battalion_before_it_is_dead() {
    let mut sim = field();
    let id = spawn(&mut sim, US, "reedguard", 60, 1);
    let full = morale(&sim, id);
    kill(&mut sim, id, 4);
    let after = morale(&sim, id);
    assert!(after < full && !sim.battalion(id).unwrap().is_routed());
    kill(&mut sim, id, 7);
    let battalion = sim.battalion(id).unwrap();
    assert!(battalion.is_routed());
    assert_eq!(battalion.soldiers().len(), 4);
}

#[test]
fn an_attack_from_behind_breaks_a_battalion_sooner() {
    let left_when_broken = |facing: i32| {
        let mut sim = field();
        let target = spawn(&mut sim, THEM, "reedguard", 80, facing);
        let battalions = vec![target];
        let stance = Stance::Hold;
        sim.order(THEM, Command::SetStance { battalions, stance });
        // Archers don't make it turn round.
        for x in [48, 52] {
            let archers = spawn(&mut sim, US, "weirbow", x, 1);
            let battalions = vec![archers];
            sim.order(US, Command::Attack { battalions, target });
        }
        while !sim.battalion(target).unwrap().is_routed() {
            sim.step();
            assert!(sim.tick() < 4000, "never breaks");
        }
        sim.battalion(target).unwrap().soldiers().len()
    };
    let (front, behind) = (left_when_broken(-1), left_when_broken(1));
    println!("breaks with {front} left from the front, {behind} from behind");
    assert!(behind > front, "{behind} from behind, {front} in front");
}

#[test]
fn leaders_nearby_steady_a_battalion_and_rally_it_sooner() {
    let run = |x: i32| {
        let mut sim = field();
        let id = spawn(&mut sim, US, "reedguard", 60, 1);
        // What a hero will be.
        let mut leader = GameData::builtin().unwrap().battalions["fordlance"].clone();
        leader.inspires = Some(Fx::from_int(20));
        let at = Vec2::from_ints(x, 60);
        sim.spawn(US, &leader, at, Vec2::from_ints(1, 0));
        let full = morale(&sim, id);
        kill(&mut sim, id, 6);
        let lost = full - morale(&sim, id);
        while morale(&sim, id) < full {
            sim.step();
        }
        (lost, sim.tick())
    };
    let (near, far) = (run(72), run(120));
    assert!(near.0 < far.0 * Fx::ratio(6, 10), "{near:?}, {far:?}");
    assert!(near.1 < far.1, "{near:?}, {far:?}");
}

#[test]
fn a_routed_battalion_runs_takes_no_orders_and_rallies_when_it_is_safe() {
    let mut sim = field();
    let ours = spawn(&mut sim, US, "reedguard", 80, 1);
    let theirs = spawn(&mut sim, THEM, "reedguard", 100, -1);
    let battalions = vec![theirs];
    let stance = Stance::Hold;
    sim.order(THEM, Command::SetStance { battalions, stance });
    kill(&mut sim, ours, 14);
    assert!(sim.battalion(ours).unwrap().is_routed());
    let to = Destination {
        at: Vec2::from_ints(100, 60),
        facing: None,
    };
    let order = |sim: &mut Sim| {
        let battalions = vec![ours];
        sim.order(US, Command::Move { battalions, to });
    };
    order(&mut sim);
    play(&mut sim, 3);
    let battalion = sim.battalion(ours).unwrap();
    assert!(battalion.is_routed());
    assert!(battalion.position().x < Fx::from_int(75), "didn't run");
    play(&mut sim, 25);
    let battalion = sim.battalion(ours).unwrap();
    assert!(!battalion.is_routed(), "never rallied");
    let before = battalion.position().x;
    order(&mut sim);
    play(&mut sim, 3);
    let after = sim.battalion(ours).unwrap().position().x;
    assert!(after > before + Fx::from_int(3), "ignores orders");
}

#[test]
fn a_routed_battalion_against_the_edge_stays_on_the_map() {
    let mut sim = field();
    let ours = spawn(&mut sim, US, "reedguard", 8, 1);
    spawn(&mut sim, THEM, "mossbound", 24, -1);
    kill(&mut sim, ours, 14);
    let size = sim.map().size();
    for _ in 0..20 * TICKS_PER_SECOND {
        sim.step();
        for soldier in sim.battalion(ours).map_or(&[][..], |b| b.soldiers()) {
            let at = soldier.position;
            assert!(at.x >= Fx::ZERO && at.y >= Fx::ZERO && at.x <= size.x && at.y <= size.y);
        }
    }
}

#[test]
fn nobody_runs_in_a_usual_match() {
    let mut sim = usual_field();
    let id = spawn(&mut sim, US, "bridgeward", 60, 1);
    spawn(&mut sim, THEM, "bridgeward", 80, -1);
    kill(&mut sim, id, 14);
    for _ in 0..5 * TICKS_PER_SECOND {
        sim.step();
        if let Some(battalion) = sim.battalion(id) {
            assert!(!battalion.is_routed());
            assert_eq!(battalion.morale(), battalion.full_morale());
        }
    }
}
