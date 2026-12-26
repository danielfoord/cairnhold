//! Rams, stone throwers and giants, through the public interface.

use cairnhold_sim::{
    Attack, BattalionId, BuildingId, Cell, Command, DamageType, Destination, Faction, Fx, Map,
    PlayerId, Sim, Site, TICKS_PER_SECOND, Vec2, WALL_TOP,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

/// 160 m each way, with the wall of one side across it, 80 m north.
fn walled(owner: PlayerId) -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(80); 80]));
    sim.join(US, Faction::Valemark);
    sim.join(
        THEM,
        if owner == THEM {
            Faction::Valemark
        } else {
            Faction::HollowCourt
        },
    );
    for player in [US, THEM] {
        sim.reveal_map(player);
    }
    sim.found_wall(owner, "wall", Cell::new(0, 40), Cell::new(79, 40));
    sim
}

fn army(sim: &mut Sim, player: PlayerId, kind: &str, x: i32, y: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(player, &stats, Vec2::from_ints(x, y), Vec2::from_ints(0, 1))
}

fn wall_at(sim: &Sim, x: i32) -> BuildingId {
    let corner = Cell::new(x, 40);
    let mut all = sim.buildings().iter();
    all.find(|b| b.site().corner == corner).unwrap().id()
}

/// A hall of theirs, south of the wall. A ram's blow takes half of its 3,000 health.
fn hall(sim: &mut Sim) -> BuildingId {
    let corner = Cell::new(38, 32);
    let site = Site { corner, turns: 0 };
    sim.found(THEM, "muster_hall", site).unwrap()
}

fn besiege(sim: &mut Sim, id: BattalionId, building: BuildingId) {
    let player = sim.battalion(id).unwrap().owner();
    let battalions = vec![id];
    let attack = Command::AttackBuilding {
        battalions,
        building,
    };
    sim.order(player, attack);
}

fn run(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn health(sim: &Sim, id: BuildingId) -> Fx {
    sim.building(id).map_or(Fx::ZERO, |b| b.health())
}

/// Ticks until something about the match is true.
fn ticks_until(sim: &mut Sim, done: impl Fn(&Sim) -> bool) -> u32 {
    let mut ticks = 0;
    while !done(sim) {
        sim.step();
        ticks += 1;
        assert!(ticks < 2_000, "never happens");
    }
    ticks
}

/// Leaves an engine with this much of its crew.
fn thin(sim: &mut Sim, id: BattalionId, left: usize) {
    let all = sim.battalion(id).unwrap().soldiers().len();
    for slot in left..all {
        let attack = Attack {
            damage: Fx::from_int(5_000),
            kind: DamageType::Siege,
        };
        sim.hurt(id, slot, attack);
    }
}

#[test]
fn a_ram_hurts_only_what_it_touches() {
    let mut sim = walled(THEM);
    let ram = army(&mut sim, US, "oak_ram", 82, 45);
    let wall = hall(&mut sim);
    let full = health(&sim, wall);
    besiege(&mut sim, ram, wall);
    while health(&sim, wall) == full {
        sim.step();
        assert!(sim.tick() < 1_000, "never strikes");
    }
    let at = sim.battalion(ram).unwrap().position().y.to_f32();
    assert!((60.0..64.0).contains(&at), "struck from {at}");
    assert_eq!(full - health(&sim, wall), Fx::from_int(1_500));
    // It heals a little between blows, which are 4.3 seconds apart, so two aren't enough.
    let ticks = ticks_until(&mut sim, |sim| sim.building(wall).is_none());
    assert!((170..=176).contains(&ticks), "{ticks} ticks");
}

#[test]
fn a_ram_leaves_soldiers_alone() {
    let mut sim = walled(THEM);
    let ram = army(&mut sim, US, "oak_ram", 80, 40);
    let enemy = army(&mut sim, THEM, "weirbow", 80, 60);
    let battalions = vec![ram];
    let target = enemy;
    sim.order(US, Command::Attack { battalions, target });
    sim.step();
    sim.step();
    let ram = sim.battalion(ram).unwrap();
    assert_eq!((ram.target(), ram.destination()), (None, None));
}

#[test]
fn a_thrower_breaks_a_wall_from_afar() {
    let mut sim = walled(THEM);
    let thrower = army(&mut sim, US, "spanbreaker", 81, 20);
    let wall = wall_at(&sim, 40);
    besiege(&mut sim, thrower, wall);
    ticks_until(&mut sim, |sim| sim.building(wall).is_none());
    let position = sim.battalion(thrower).unwrap().position();
    assert!((78.0 - position.y.to_f32()) > 29.0, "from {position:?}");
    // The pieces beside it were hurt too, but less.
    let full = sim.data().buildings["wall"].health;
    let beside = health(&sim, wall_at(&sim, 44));
    assert!(beside > Fx::ZERO && beside < full, "{beside:?}");
    assert_eq!(health(&sim, wall_at(&sim, 60)), full);
}

#[test]
fn a_thrower_backs_off_from_what_is_too_near() {
    let mut sim = walled(THEM);
    let thrower = army(&mut sim, US, "spanbreaker", 81, 70);
    let wall = wall_at(&sim, 40);
    let full = health(&sim, wall);
    besiege(&mut sim, thrower, wall);
    run(&mut sim, 4);
    assert_eq!(health(&sim, wall), full);
    ticks_until(&mut sim, |sim| health(sim, wall) < full);
    let y = sim.battalion(thrower).unwrap().position().y.to_f32();
    assert!(80.0 - y >= 30.0, "from {y}");
}

#[test]
fn a_thrower_cannot_shoot_enemies_that_are_near() {
    let shots = |away: i32| {
        let mut sim = walled(US);
        army(&mut sim, US, "spanbreaker", 80, 20);
        let enemy = army(&mut sim, THEM, "mossbound", 80, 20 + away);
        let battalions = vec![enemy];
        let stance = cairnhold_sim::Stance::Hold;
        sim.order(THEM, Command::SetStance { battalions, stance });
        let mut shots = 0;
        for _ in 0..5 * TICKS_PER_SECOND {
            sim.step();
            shots = shots.max(sim.projectiles().len());
        }
        shots
    };
    assert_eq!(shots(20), 0);
    assert_eq!(shots(42), 1);
}

#[test]
fn a_rock_harms_all_enemies_around_it_and_no_friends() {
    let mut sim = walled(US);
    army(&mut sim, US, "spanbreaker", 80, 20);
    let enemy = army(&mut sim, THEM, "mossbound", 80, 60);
    let friend = army(&mut sim, US, "reedguard", 88, 60);
    let hold = |sim: &mut Sim, player, id| {
        let battalions = vec![id];
        let stance = cairnhold_sim::Stance::Hold;
        sim.order(player, Command::SetStance { battalions, stance });
    };
    hold(&mut sim, THEM, enemy);
    hold(&mut sim, US, friend);
    let before = sim.battalion(enemy).unwrap().soldiers().len();
    ticks_until(&mut sim, |sim| !sim.projectiles().is_empty());
    let healths = |sim: &Sim| -> Vec<Fx> {
        let soldiers = sim.battalion(friend).unwrap().soldiers().iter();
        soldiers.map(|s| s.health).collect()
    };
    let mut last = healths(&sim);
    while !sim.projectiles().is_empty() {
        last = healths(&sim);
        sim.step();
    }
    let left = sim.battalion(enemy).map_or(0, |b| b.soldiers().len());
    assert!(before > left, "{left} of {before} left");
    // The least that a rock does to anyone it harms is half of 390. Those beside them do less.
    let now = healths(&sim);
    assert_eq!(now.len(), last.len());
    let lost = last.iter().zip(now).map(|(last, now)| *last - now);
    assert!(lost.max().unwrap() < Fx::from_int(195));
}

#[test]
fn an_engine_is_slower_with_fewer_hands() {
    let time = |crew: usize| {
        let mut sim = walled(THEM);
        let ram = army(&mut sim, US, "oak_ram", 82, 58);
        thin(&mut sim, ram, crew);
        let wall = hall(&mut sim);
        let full = health(&sim, wall);
        besiege(&mut sim, ram, wall);
        ticks_until(&mut sim, |sim| health(sim, wall) < full);
        ticks_until(&mut sim, |sim| sim.building(wall).is_none())
    };
    let (all, half) = (time(10), time(5));
    assert!((half as i32 - 2 * all as i32).abs() <= 2, "{all}, {half}");
}

#[test]
fn an_engine_without_its_crew_is_lost() {
    for kind in ["oak_ram", "spanbreaker"] {
        let mut sim = walled(THEM);
        let engine = army(&mut sim, US, kind, 80, 40);
        let crew = sim.data().battalions[kind].soldiers as usize;
        // It is worked until the last one falls, and nobody runs.
        thin(&mut sim, engine, 1);
        run(&mut sim, 1);
        assert!(crew > 1 && !sim.battalion(engine).unwrap().is_routed());
        thin(&mut sim, engine, 0);
        sim.step();
        assert!(sim.battalion(engine).is_none());
    }
}

#[test]
fn a_giant_throws_rocks_at_walls() {
    let mut sim = walled(US);
    let giant = army(&mut sim, THEM, "stonebough", 80, 140);
    let wall = wall_at(&sim, 40);
    besiege(&mut sim, giant, wall);
    ticks_until(&mut sim, |sim| sim.building(wall).is_none());
    let y = sim.battalion(giant).unwrap().position().y.to_f32();
    assert!(y - 82.0 >= 19.0, "from {y}");
}

#[test]
fn a_giant_fights_those_who_get_close() {
    let mut sim = walled(US);
    army(&mut sim, THEM, "stonebough", 80, 60);
    let enemy = army(&mut sim, US, "bridgeward", 80, 50);
    let before = sim.battalion(enemy).unwrap().soldiers().len();
    run(&mut sim, 12);
    let left = sim.battalion(enemy).map_or(0, |b| b.soldiers().len());
    assert!(left < before, "{left} of {before} left");
}

#[test]
fn engines_do_not_climb() {
    let mut sim = walled(US);
    let corner = Cell::new(39, 38);
    sim.found(US, "stairs", Site { corner, turns: 0 }).unwrap();
    let ram = army(&mut sim, US, "oak_ram", 80, 60);
    let to = Destination {
        at: Vec2::from_ints(80, 81),
        facing: None,
    };
    let battalions = vec![ram];
    sim.order(US, Command::Move { battalions, to });
    for _ in 0..20 * TICKS_PER_SECOND {
        sim.step();
        let mut crew = sim.battalion(ram).unwrap().soldiers().iter();
        assert!(crew.all(|s| sim.map().climb(Cell::containing(s.position)) != WALL_TOP));
    }
}
