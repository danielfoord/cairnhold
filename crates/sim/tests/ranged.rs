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
    let target = spawn(&mut sim, 1, "reedguard", 65, 60);
    let before = health(&sim, target);
    while sim.projectiles().is_empty() {
        sim.step();
        assert!(sim.tick() < 100, "nobody shoots");
    }
    let first = sim.projectiles()[0].clone();
    // About 25 m at 32 m/s.
    assert!((12..=20).contains(&(first.lands - first.shot)), "{first:?}");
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
fn shots_find_targets_that_move() {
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
    assert!(moving * Fx::from_int(2) > still, "{moving:?} of {still:?}");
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
    // They cost far more than the raid, and hardly any of them are left.
    let left = sim.battalion(archers).map_or(0, |b| b.soldiers().len());
    assert!(left <= 5, "{left} archers left after a fight by hand");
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

/// What the first arrow to land takes from its target.
fn first_arrow(shooter: &str, target: &str, upgrade: Option<&str>) -> Fx {
    let mut sim = field();
    let mut data = GameData::builtin().unwrap();
    let stats = data.battalions.get_mut(shooter).unwrap();
    stats.ranged = stats.ranged.or(stats.stowed.take());
    if let (Some(upgrade), Some(ranged)) = (upgrade, &mut stats.ranged) {
        let damage = stats.upgrades[upgrade].fire.unwrap();
        let kind = cairnhold_sim::DamageType::Flame;
        ranged.fire = Some(cairnhold_sim::Attack { damage, kind });
    }
    let (east, west) = (Vec2::from_ints(1, 0), Vec2::from_ints(-1, 0));
    sim.spawn(PlayerId(0), stats, Vec2::from_ints(40, 60), east);
    // They only stand there.
    let mut stats = data.battalions[target].clone();
    stats.ranged = None;
    let target = sim.spawn(PlayerId(1), &stats, Vec2::from_ints(65, 60), west);
    sim.order(
        PlayerId(1),
        Command::SetStance {
            battalions: vec![target],
            stance: cairnhold_sim::Stance::Hold,
        },
    );
    for _ in 0..200 {
        sim.step();
        let soldiers = sim.battalion(target).unwrap().soldiers().iter();
        let hurt = soldiers.map(|s| stats.health - s.health);
        if let Some(least) = hurt.filter(|taken| *taken > Fx::ZERO).min() {
            return least;
        }
    }
    panic!("nobody was hit");
}

fn is_about(value: Fx, expected: Fx) -> bool {
    (value - expected).abs() < Fx::ratio(1, 10)
}

#[test]
fn bows_from_the_saddle_do_little_to_pikes() {
    // 40 damage, of which 125% and 20% get through.
    let soldiers = first_arrow("rootstag", "bridgeward", None);
    assert!(is_about(soldiers, Fx::from_int(50)), "{soldiers:?}");
    let pikes = first_arrow("rootstag", "reedguard", None);
    assert!(is_about(pikes, Fx::from_int(8)), "{pikes:?}");
}

#[test]
fn flames_do_a_quarter_to_soldiers() {
    let plain = first_arrow("weirbow", "bridgeward", None);
    let burning = first_arrow("weirbow", "bridgeward", Some("pitch_arrows"));
    assert!(
        is_about(burning - plain, Fx::from_int(32 / 4)),
        "{plain:?} {burning:?}"
    );
}

#[test]
fn riders_change_between_blades_and_bows() {
    let mut sim = field();
    let stags = spawn(&mut sim, 0, "rootstag", 40, 60);
    let archers = spawn(&mut sim, 0, "weirbow", 40, 90);
    let bow = |sim: &Sim, id| {
        let battalion = sim.battalion(id).unwrap();
        (battalion.has_bow_out(), battalion.stats().ranged.is_some())
    };
    let swap = |sim: &mut Sim| {
        let battalions = vec![stags, archers];
        sim.order(PlayerId(0), Command::SwapWeapons { battalions });
        sim.step();
    };
    assert_eq!(bow(&sim, stags), (false, false), "they start with blades");
    swap(&mut sim);
    assert_eq!(bow(&sim, stags), (true, true));
    assert_eq!(bow(&sim, archers), (false, true), "they have only one");
    swap(&mut sim);
    assert_eq!(bow(&sim, stags), (false, false));
}

#[test]
fn pikes_go_after_riders_who_shoot() {
    let moved = |bows: bool| {
        let mut sim = field();
        let stags = spawn(&mut sim, 0, "rootstag", 40, 60);
        let pikes = spawn(&mut sim, 1, "reedguard", 54, 60);
        let stance = cairnhold_sim::Stance::Hold;
        let battalions = vec![stags];
        sim.order(PlayerId(0), Command::SetStance { battalions, stance });
        if bows {
            let battalions = vec![stags];
            sim.order(PlayerId(0), Command::SwapWeapons { battalions });
        }
        let at = |sim: &Sim| sim.battalion(pikes).unwrap().position().x;
        let before = at(&sim);
        play(&mut sim, 3);
        before - at(&sim)
    };
    assert!(moved(false) < Fx::ONE, "they wait for a charge");
    assert!(moved(true) > Fx::from_int(5), "{:?}", moved(true));
}

/// Archers with poison, and a battalion that only stands there, this far to the east.
fn poisoners(metres: i32) -> (Sim, BattalionId, BattalionId) {
    let mut sim = field();
    let archers = spawn(&mut sim, 0, "burrcaster", 20, 60);
    let mut victim = sim.data().battalions["bridgeward"].clone();
    victim.health = Fx::from_int(5000);
    let (at, west) = (Vec2::from_ints(20 + metres, 60), Vec2::from_ints(-1, 0));
    let target = sim.spawn(PlayerId(1), &victim, at, west);
    sim.reveal_map(PlayerId(0));
    let battalions = vec![target];
    let stance = cairnhold_sim::Stance::Hold;
    sim.order(PlayerId(1), Command::SetStance { battalions, stance });
    (sim, archers, target)
}

fn shoot_poison(sim: &mut Sim, id: BattalionId, target: BattalionId) {
    let battalions = vec![id];
    sim.order(PlayerId(0), Command::ShootPoison { battalions, target });
}

fn sick(sim: &Sim, id: BattalionId) -> usize {
    let soldiers = sim.battalion(id).unwrap().soldiers().iter();
    soldiers.filter(|s| s.is_poisoned()).count()
}

#[test]
fn a_volley_of_poison_reaches_farther_and_goes_on_hurting() {
    let (mut sim, archers, target) = poisoners(48);
    let can = |sim: &Sim| sim.battalion(archers).unwrap().can_shoot_poison();
    play(&mut sim, 3);
    assert!(sim.projectiles().is_empty(), "too far for usual shots");
    assert_eq!(can(&sim), Some(true));
    let stood = sim.battalion(archers).unwrap().position();
    shoot_poison(&mut sim, archers, target);
    play(&mut sim, 1);
    assert_eq!(can(&sim), Some(false));
    assert!(sim.projectiles().is_empty(), "they aim for a second");
    for _ in 0..10 {
        sim.step();
    }
    assert_eq!(sim.projectiles().len(), 20, "one each");
    assert!(sim.projectiles().iter().all(|p| p.is_poisoned()));
    assert_eq!(sim.battalion(archers).unwrap().position(), stood);
    // Told to stay, they do nothing else to them from so far away.
    let (battalions, stance) = (vec![archers], cairnhold_sim::Stance::Hold);
    sim.order(PlayerId(0), Command::SetStance { battalions, stance });
    while !sim.projectiles().is_empty() {
        sim.step();
    }
    let (before, ill) = (health(&sim, target), sick(&sim, target));
    assert!(ill > 5, "{ill}");
    play(&mut sim, 1);
    let lost = before - health(&sim, target);
    let wanted = Fx::from_int(4 * ill as i32);
    assert!((lost - wanted).abs() < Fx::ONE, "{lost:?} from {ill}");
    play(&mut sim, 5);
    assert_eq!(sick(&sim, target), ill, "for 7.5 seconds");
    play(&mut sim, 2);
    assert_eq!(sick(&sim, target), 0);
    play(&mut sim, 33);
    assert_eq!(can(&sim), Some(false));
    play(&mut sim, 5);
    assert_eq!(can(&sim), Some(true), "after 45 seconds");
}

#[test]
fn archers_walk_until_their_poison_reaches() {
    let (mut sim, archers, target) = poisoners(75);
    shoot_poison(&mut sim, archers, target);
    while sim.projectiles().is_empty() {
        sim.step();
        assert!(sim.tick() < 400, "never got there");
    }
    let at = |id| sim.battalion(id).unwrap().position();
    let apart = (at(archers) - at(target)).length();
    assert!(
        apart <= Fx::from_int(50) && apart > Fx::from_int(48),
        "{apart:?}"
    );
}

#[test]
fn another_order_calls_a_volley_off_and_keeps_the_poison() {
    let (mut sim, archers, target) = poisoners(75);
    shoot_poison(&mut sim, archers, target);
    play(&mut sim, 2);
    go(&mut sim, 0, archers, 20, 90);
    play(&mut sim, 5);
    assert!(sim.projectiles().is_empty());
    let archers = sim.battalion(archers).unwrap();
    assert_eq!(archers.can_shoot_poison(), Some(true));
}
