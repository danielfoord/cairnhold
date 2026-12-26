//! Battalions learn from fighting, and make up their losses near a haven.

use cairnhold_sim::{
    Attack, BattalionId, DamageType, Fx, GameData, Map, PlayerId, Sim, TICKS_PER_SECOND, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn field() -> Sim {
    Sim::on_map(6, Map::from_drawing(&vec![".".repeat(100); 40]))
}

fn spawn(sim: &mut Sim, player: PlayerId, kind: &str, x: i32) -> BattalionId {
    let data = GameData::builtin().unwrap();
    let facing = Vec2::from_ints(if player == US { 1 } else { -1 }, 0);
    let at = Vec2::from_ints(x, 40);
    sim.spawn(player, &data.battalions[kind], at, facing)
}

fn play(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn count(sim: &Sim, id: BattalionId) -> usize {
    sim.battalion(id).unwrap().soldiers().len()
}

fn kill(sim: &mut Sim, id: BattalionId, count: usize) {
    let attack = Attack {
        damage: Fx::from_int(5000),
        kind: DamageType::Blade,
    };
    for slot in 0..count {
        sim.hurt(id, slot, attack);
    }
}

#[test]
fn fighting_gives_experience_and_rank() {
    let mut sim = field();
    // They live long enough to shoot everyone.
    let mut stats = sim.data().battalions["weirbow"].clone();
    stats.health = Fx::from_int(20_000);
    let (at, east) = (Vec2::from_ints(40, 40), Vec2::from_ints(1, 0));
    let archers = sim.spawn(US, &stats, at, east);
    let idle = spawn(&mut sim, US, "weirbow", 160);
    // One such battalion is worth 40, and a rank takes 50.
    let mut stubborn = sim.data().battalions["mossbound"].clone();
    stubborn.morale = Fx::from_int(10_000);
    for x in [56, 64] {
        sim.spawn(THEM, &stubborn, Vec2::from_ints(x, 40), Vec2::ZERO - east);
    }
    let mut last = Fx::ZERO;
    while sim.battalion(archers).unwrap().rank() == 0 {
        sim.step();
        let now = sim.battalion(archers).unwrap().experience();
        assert!(now >= last);
        last = now;
        assert!(sim.tick() < 4000, "only {now:?} experience");
    }
    assert_eq!(sim.battalion(idle).unwrap().experience(), Fx::ZERO);
}

#[test]
fn losses_refill_near_a_haven_and_nowhere_else() {
    let mut sim = field();
    let near = spawn(&mut sim, US, "reedguard", 40);
    let far = spawn(&mut sim, US, "reedguard", 90);
    // Theirs, so of no use to us.
    sim.add_haven(THEM, Vec2::from_ints(90, 50));
    sim.add_haven(US, Vec2::from_ints(40, 52));
    kill(&mut sim, near, 4);
    kill(&mut sim, far, 4);
    play(&mut sim, 4);
    assert_eq!(count(&sim, near), 11, "replaced right after the fight");
    play(&mut sim, 30);
    assert_eq!((count(&sim, near), count(&sim, far)), (15, 11));
    // Everyone has reached their place.
    let battalion = sim.battalion(near).unwrap();
    for (slot, soldier) in battalion.soldiers().iter().enumerate() {
        let off = (battalion.slot(slot) - soldier.position).length();
        assert!(off < Fx::ONE, "{off:?} m from their slot");
    }
}

#[test]
fn nobody_is_replaced_during_a_fight() {
    let mut sim = field();
    let ours = spawn(&mut sim, US, "reedguard", 40);
    spawn(&mut sim, THEM, "mossbound", 48);
    sim.add_haven(US, Vec2::from_ints(40, 52));
    let mut least = 20;
    for _ in 0..12 * TICKS_PER_SECOND {
        sim.step();
        let now = count(&sim, ours);
        assert!(now <= least, "one joined in the middle of a fight");
        least = now;
    }
    assert!(least < 20, "nobody was lost");
}
