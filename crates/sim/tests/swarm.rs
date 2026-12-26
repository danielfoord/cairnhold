//! Many weak soldiers together, through the public interface.

use cairnhold_sim::{
    Attack, BattalionId, Command, DamageType, Destination, Fx, Map, PlayerId, Sim, Stance,
    TICKS_PER_SECOND, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn field() -> Sim {
    Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 60]))
}

/// This many battalions, in a row from south to north with this many metres between.
fn row(sim: &mut Sim, player: PlayerId, kind: &str, count: i32, room: i32) -> Vec<BattalionId> {
    let stats = sim.data().battalions[kind].clone();
    let first = 60 - room * (count - 1) / 2;
    (0..count)
        .map(|i| {
            let at = Vec2::from_ints(60, first + room * i);
            sim.spawn(player, &stats, at, Vec2::from_ints(1, 0))
        })
        .collect()
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn swarming(sim: &Sim) -> usize {
    let all = sim.battalions().iter();
    all.filter(|b| b.swarming().is_some()).count()
}

#[test]
fn a_hundred_together_swarm() {
    let mut sim = field();
    row(&mut sim, US, "mossbound", 3, 7);
    row(&mut sim, US, "burrcaster", 2, 7);
    wait(&mut sim, 1);
    assert_eq!(swarming(&sim), 5);
}

#[test]
fn fewer_or_scattered_ones_do_not() {
    for (count, room) in [(4, 5), (6, 20)] {
        let mut sim = field();
        row(&mut sim, US, "mossbound", count, room);
        wait(&mut sim, 1);
        assert_eq!(swarming(&sim), 0, "{count} with {room} m between");
    }
}

#[test]
fn enemies_and_other_soldiers_do_not_count() {
    for (player, kind) in [(THEM, "mossbound"), (US, "thornhedge")] {
        let mut sim = field();
        for id in row(&mut sim, US, "mossbound", 4, 5) {
            let (battalions, stance) = (vec![id], Stance::Hold);
            sim.order(US, Command::SetStance { battalions, stance });
        }
        row(&mut sim, player, kind, 2, 5);
        sim.step();
        for _ in 0..TICKS_PER_SECOND {
            sim.step();
            assert_eq!(swarming(&sim), 0, "with {kind} of {player:?}");
        }
    }
}

#[test]
fn a_swarm_ends_with_its_hundredth_soldier() {
    let mut sim = field();
    let all = row(&mut sim, US, "mossbound", 5, 5);
    wait(&mut sim, 1);
    assert_eq!(swarming(&sim), 5);
    let (damage, kind) = (Fx::from_int(5000), DamageType::Blade);
    sim.hurt(all[0], 0, Attack { damage, kind });
    wait(&mut sim, 1);
    assert_eq!(swarming(&sim), 0);
}

#[test]
fn swarms_walk_faster() {
    let walked = |count| {
        let mut sim = field();
        let battalions = row(&mut sim, US, "mossbound", count, 5);
        wait(&mut sim, 1);
        let start = sim.battalions()[0].position();
        let to = Destination {
            at: Vec2::from_ints(200, 60),
            facing: None,
        };
        sim.order(US, Command::Move { battalions, to });
        wait(&mut sim, 6);
        (sim.battalions()[0].position() - start).length().to_f32()
    };
    let more = walked(6) / walked(4);
    assert!((1.2..1.3).contains(&more), "{more} times as far");
}

#[test]
fn swarms_do_half_as_much_damage_again() {
    // What the first shot takes from the one it hits, with this many Mossbound around.
    let harm = |around| {
        let mut sim = field();
        let shooter = row(&mut sim, US, "burrcaster", 1, 0)[0];
        row(&mut sim, US, "mossbound", around, 5);
        wait(&mut sim, 1);
        let stats = sim.data().battalions["bridgeward"].clone();
        let (at, facing) = (Vec2::from_ints(84, 60), Vec2::from_ints(-1, 0));
        let target = sim.spawn(THEM, &stats, at, facing);
        for (player, id) in [(US, shooter), (THEM, target)] {
            let (battalions, stance) = (vec![id], Stance::Hold);
            sim.order(player, Command::SetStance { battalions, stance });
        }
        let least = |sim: &Sim| {
            let soldiers = sim.battalion(target).unwrap().soldiers();
            soldiers.iter().map(|s| s.health).min().unwrap()
        };
        let full = least(&sim);
        while least(&sim) == full {
            sim.step();
            assert!(sim.tick() < 200, "never hit");
        }
        (full - least(&sim)).to_f32()
    };
    let more = harm(5) / harm(3);
    assert!((1.49..1.51).contains(&more), "{more} times the harm");
}
