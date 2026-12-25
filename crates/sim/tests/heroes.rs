//! Heroes, through the public interface.

use cairnhold_sim::{
    Attack, BattalionId, BuildingId, CannotTrain, Cell, Command, DamageType, Faction, Fx, Map,
    PlayerId, Sim, Site, TICKS_PER_SECOND, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);
const HERO: &str = "ysolde_fenn";

fn town() -> (Sim, BuildingId) {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 120]));
    sim.join(US, Faction::Valemark);
    sim.join(THEM, Faction::HollowCourt);
    sim.grant(US, 8_500);
    let corner = Cell::new(10, 60);
    let hold = sim.found(US, "bridgehold", Site { corner, turns: 0 });
    (sim, hold.unwrap())
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn call(sim: &mut Sim, building: BuildingId) {
    let kind = HERO.into();
    sim.order(US, Command::Train { building, kind });
    sim.step();
}

fn put(sim: &mut Sim, owner: PlayerId, kind: &str, x: i32, y: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(owner, &stats, Vec2::from_ints(x, y), Vec2::from_ints(0, 1))
}

fn hero(sim: &Sim) -> Option<BattalionId> {
    let mut all = sim.battalions().iter();
    all.find(|b| b.owner() == US && b.is_hero()).map(|b| b.id())
}

fn hit(sim: &mut Sim, id: BattalionId, slot: usize, damage: i32) {
    let damage = Fx::from_int(damage);
    let kind = DamageType::Siege;
    sim.hurt(id, slot, Attack { damage, kind });
}

/// Has a hero destroy battalions until they reach a level. These are weak and don't run,
/// as the hero would lose sight of them.
fn teach(sim: &mut Sim, id: BattalionId, level: u32) {
    let mut stats = sim.data().battalions["mossbound"].clone();
    stats.health = Fx::ONE;
    stats.morale = Fx::from_int(10_000);
    while sim.battalion(id).unwrap().level().unwrap() < level {
        let at = sim.battalion(id).unwrap().position();
        let beside = at + Vec2::from_ints(6, 0);
        let target = sim.spawn(THEM, &stats, beside, Vec2::from_ints(-1, 0));
        let battalions = vec![id];
        sim.order(US, Command::Attack { battalions, target });
        wait(sim, 60);
        let left = sim.battalion(target).map(|foe| foe.soldiers().len());
        assert_eq!(left, None, "soldiers left after a minute");
    }
}

#[test]
fn a_hero_comes_once_and_costs_their_price() {
    let (mut sim, hold) = town();
    call(&mut sim, hold);
    assert_eq!(sim.money(US), 10_000 - 1_250);
    let again = |sim: &Sim| sim.can_train(US, hold, HERO);
    assert_eq!(again(&sim), Err(CannotTrain::HeroIsHere), "on the way");
    wait(&mut sim, 31);
    let id = hero(&sim).unwrap();
    assert_eq!(sim.battalion(id).unwrap().level(), Some(1));
    assert_eq!(again(&sim), Err(CannotTrain::HeroIsHere), "on the field");
}

#[test]
fn levels_make_a_hero_stronger_and_unlock_abilities() {
    let (mut sim, _) = town();
    let id = put(&mut sim, US, HERO, 150, 150);
    let health = |sim: &Sim| sim.battalion(id).unwrap().stats().health;
    let abilities = |sim: &Sim| sim.battalion(id).unwrap().abilities().count();
    assert_eq!(health(&sim), Fx::from_int(2_800));
    teach(&mut sim, id, 2);
    let gain = health(&sim) - Fx::from_int(2_940);
    assert!(gain.abs() < Fx::ONE, "{gain:?}");
    assert_eq!(abilities(&sim), 0);
    teach(&mut sim, id, 5);
    assert_eq!(abilities(&sim), 1);
}

#[test]
fn a_fallen_hero_returns_with_all_levels_for_a_rising_cost() {
    let (mut sim, hold) = town();
    call(&mut sim, hold);
    wait(&mut sim, 31);
    let id = hero(&sim).unwrap();
    hit(&mut sim, id, 0, 100_000);
    sim.step();
    assert_eq!(hero(&sim), None);
    // Half of the price at the first level.
    assert_eq!(sim.price(US, HERO), Some(625));
    let before = sim.money(US);
    call(&mut sim, hold);
    assert_eq!(before - sim.money(US), 625);
    // The training is given back at what was paid.
    let building = hold;
    sim.order(US, Command::CancelTraining { building, place: 0 });
    sim.step();
    assert_eq!(sim.money(US), before);
    call(&mut sim, hold);
    wait(&mut sim, 58);
    assert_eq!(hero(&sim), None, "it takes a minute");
    wait(&mut sim, 3);

    let id = hero(&sim).unwrap();
    teach(&mut sim, id, 3);
    let (level, health) = {
        let hero = sim.battalion(id).unwrap();
        (hero.level(), hero.stats().health)
    };
    hit(&mut sim, id, 0, 100_000);
    sim.step();
    assert!(sim.price(US, HERO) > Some(625), "{:?}", sim.price(US, HERO));
    sim.grant(US, 1_000);
    call(&mut sim, hold);
    wait(&mut sim, 61);
    let back = sim.battalion(hero(&sim).unwrap()).unwrap();
    assert_eq!((back.level(), back.stats().health), (level, health));
    assert_eq!(back.soldiers()[0].health, health);
}

#[test]
fn a_leader_helps_those_nearby() {
    let (mut sim, _) = town();
    let id = put(&mut sim, US, HERO, 100, 60);
    teach(&mut sim, id, 5);
    let at = sim.battalion(id).unwrap().position();
    let (x, y) = (at.x.floor(), at.y.floor());
    let near = put(&mut sim, US, "bridgeward", x + 10, y);
    let far = put(&mut sim, US, "bridgeward", x + 60, y);
    sim.step();
    let led = |id| sim.battalion(id).unwrap().led();
    assert_eq!(
        led(near).map(|led| (led.damage, led.taken)),
        Some((150, 50))
    );
    assert_eq!((led(far), led(id)), (None, None));
    let mut harm = |id: BattalionId| {
        let health = |sim: &Sim| sim.battalion(id).unwrap().soldiers()[0].health;
        let before = health(&sim);
        hit(&mut sim, id, 0, 40);
        before - health(&sim)
    };
    assert_eq!(harm(near) * Fx::from_int(2), harm(far));
}

#[test]
fn a_hero_heals_when_left_alone() {
    let (mut sim, _) = town();
    let id = put(&mut sim, US, HERO, 150, 150);
    hit(&mut sim, id, 0, 2_000);
    let health = |sim: &Sim| sim.battalion(id).unwrap().soldiers()[0].health;
    let hurt = health(&sim);
    wait(&mut sim, 14);
    assert_eq!(health(&sim), hurt);
    wait(&mut sim, 11);
    let healed = health(&sim) - hurt;
    assert!(
        healed > Fx::from_int(280) && healed < Fx::from_int(320),
        "{healed:?}"
    );
}
