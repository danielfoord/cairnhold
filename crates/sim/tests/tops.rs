//! Soldiers on walls, through the public interface.

use cairnhold_sim::{
    Attack, BattalionId, Cell, Command, DamageType, Destination, Faction, Fx, Map, PlayerId,
    Refusal, Sim, Site, TICKS_PER_SECOND, Vec2, WALL_TOP,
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

/// South of the wall, with their back to it.
fn stairs() -> Site {
    Site {
        corner: Cell::new(29, 28),
        turns: 0,
    }
}

fn with_stairs() -> Sim {
    let mut sim = walled();
    sim.found(US, "stairs", stairs()).unwrap();
    sim
}

fn army(sim: &mut Sim, player: PlayerId, kind: &str, x: i32, y: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(player, &stats, Vec2::from_ints(x, y), Vec2::from_ints(0, 1))
}

fn send(sim: &mut Sim, id: BattalionId, x: i32, y: i32) {
    let to = Destination {
        at: Vec2::from_ints(x, y),
        facing: None,
    };
    let battalions = vec![id];
    let player = sim.battalion(id).unwrap().owner();
    sim.order(player, Command::Move { battalions, to });
}

fn run(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn on_wall(sim: &Sim, id: BattalionId) -> usize {
    let soldiers = sim.battalion(id).unwrap().soldiers().iter();
    let climb = |at| sim.map().climb(Cell::containing(at));
    soldiers.filter(|s| climb(s.position) == WALL_TOP).count()
}

/// Archers on the wall, over the stairs.
fn manned() -> (Sim, BattalionId) {
    let mut sim = with_stairs();
    let id = army(&mut sim, US, "weirbow", 60, 40);
    send(&mut sim, id, 60, 61);
    run(&mut sim, 40);
    (sim, id)
}

#[test]
fn stairs_lead_onto_a_wall() {
    let (sim, id) = manned();
    let all = sim.battalion(id).unwrap().soldiers().len();
    assert_eq!(on_wall(&sim, id), all);
    // Along it, not all in one place.
    let xs = sim.battalion(id).unwrap().soldiers().iter();
    let xs: Vec<f32> = xs.map(|s| s.position.x.to_f32()).collect();
    let width =
        xs.iter().copied().fold(f32::MIN, f32::max) - xs.iter().copied().fold(f32::MAX, f32::min);
    assert!(width > 8.0, "{width} m");
}

#[test]
fn nobody_gets_onto_a_wall_without_stairs() {
    let mut sim = walled();
    let id = army(&mut sim, US, "weirbow", 60, 40);
    send(&mut sim, id, 60, 61);
    run(&mut sim, 30);
    assert_eq!(on_wall(&sim, id), 0);
}

#[test]
fn soldiers_come_down_by_the_stairs() {
    let (mut sim, id) = manned();
    send(&mut sim, id, 60, 30);
    run(&mut sim, 40);
    assert_eq!(on_wall(&sim, id), 0);
    let soldiers = sim.battalion(id).unwrap().soldiers();
    assert!(soldiers.iter().all(|s| s.position.y.to_f32() < 60.0));
}

#[test]
fn a_wall_is_no_way_across_for_those_outside() {
    let mut sim = with_stairs();
    let id = army(&mut sim, THEM, "mossbound", 60, 90);
    send(&mut sim, id, 60, 30);
    run(&mut sim, 30);
    let soldiers = sim.battalion(id).unwrap().soldiers();
    assert!(soldiers.iter().all(|s| s.position.y.to_f32() > 62.0));
}

#[test]
fn stairs_need_a_wall_behind_them() {
    let sim = walled();
    let away = Site {
        corner: Cell::new(29, 20),
        turns: 0,
    };
    assert_eq!(sim.can_build(US, "stairs", away), Err(Refusal::NoWall));
    assert_eq!(sim.can_build(US, "stairs", stairs()), Ok(()));
    let found = sim.stairs_site(US, "stairs", Vec2::from_ints(60, 58));
    assert_eq!(found, Some(stairs()));
}

#[test]
fn a_wall_covers_those_on_it() {
    let (mut sim, id) = manned();
    let ground = army(&mut sim, US, "weirbow", 20, 20);
    let attack = Attack {
        damage: Fx::from_int(20),
        kind: DamageType::Arrow,
    };
    let taken = [id, ground].map(|id| {
        let before = sim.battalion(id).unwrap().soldiers()[0].health;
        sim.hurt(id, 0, attack);
        before - sim.battalion(id).unwrap().soldiers()[0].health
    });
    assert!(taken[1] > Fx::ZERO);
    assert_eq!(taken[0], taken[1] * Fx::ratio(4, 5));
}

#[test]
fn archers_shoot_farther_from_a_wall() {
    let (mut sim, id) = manned();
    let range = sim.battalion(id).unwrap().stats().ranged.unwrap().range;
    // Farther than any of them could shoot from the ground.
    let y = 61 + (range * Fx::ratio(21, 20)).floor();
    let enemy = army(&mut sim, THEM, "mossbound", 60, y);
    let target = enemy;
    let hold = |sim: &mut Sim, player, id| {
        let battalions = vec![id];
        let stance = cairnhold_sim::Stance::Hold;
        sim.order(player, Command::SetStance { battalions, stance });
    };
    hold(&mut sim, THEM, enemy);
    let battalions = vec![id];
    sim.order(US, Command::Attack { battalions, target });
    let mut shot_from = Vec::new();
    for _ in 0..5 * TICKS_PER_SECOND {
        sim.step();
        let flying = sim.projectiles().iter();
        shot_from.extend(flying.map(|p| ((p.to - p.from).length(), p.from)));
    }
    let far = shot_from.iter().filter(|(distance, _)| *distance > range);
    assert!(far.count() > 0, "{} shots", shot_from.len());
    let climb = |at| sim.map().climb(Cell::containing(at));
    assert!(shot_from.iter().all(|&(_, at)| climb(at) == WALL_TOP));
}

#[test]
fn defenders_stay_on_the_wall() {
    let (mut sim, id) = manned();
    // Inside, where the stairs lead to them, but out of range.
    army(&mut sim, THEM, "mossbound", 60, 12);
    let all = sim.battalion(id).unwrap().soldiers().len();
    for _ in 0..3 * TICKS_PER_SECOND {
        sim.step();
        assert_eq!(on_wall(&sim, id), all);
    }
}

#[test]
fn soldiers_fall_with_the_wall() {
    let (mut sim, id) = manned();
    let full = sim.battalion(id).unwrap().stats().health;
    let climbers = on_wall(&sim, id);
    let under = sim.buildings().iter().filter(|b| b.stats().wall);
    let under: Vec<_> = under
        .filter(|b| (24..36).contains(&b.site().corner.x))
        .map(|b| b.id())
        .collect();
    for wall in under {
        let attack = Attack {
            damage: Fx::from_int(5_000),
            kind: DamageType::Siege,
        };
        sim.hurt_building(wall, attack);
    }
    sim.step();
    assert_eq!(on_wall(&sim, id), 0);
    let soldiers = sim.battalion(id).unwrap().soldiers().iter();
    let hurt = soldiers.filter(|s| s.health <= full * Fx::HALF).count();
    assert_eq!(hurt, climbers);
    // They can walk again, on the ground.
    send(&mut sim, id, 60, 90);
    run(&mut sim, 40);
    let soldiers = sim.battalion(id).unwrap().soldiers();
    assert!(soldiers.iter().all(|s| s.position.y.to_f32() > 80.0));
}

#[test]
fn soldiers_climb_down_when_their_stairs_are_gone() {
    let (mut sim, id) = manned();
    let stairs = sim.buildings().iter().find(|b| b.stats().stairs);
    let stairs = stairs.unwrap().id();
    let attack = Attack {
        damage: Fx::from_int(5_000),
        kind: DamageType::Siege,
    };
    sim.hurt_building(stairs, attack);
    sim.step();
    assert!(on_wall(&sim, id) > 0);
    send(&mut sim, id, 60, 30);
    run(&mut sim, 40);
    assert_eq!(on_wall(&sim, id), 0);
}
