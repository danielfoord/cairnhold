//! Heroes, through the public interface.

use cairnhold_sim::{
    Attack, BattalionId, BuildingId, CannotTrain, Cell, Command, DamageType, Faction, Fx,
    HouseRules, Map, PlayerId, Sim, Site, Stance, TICKS_PER_SECOND, Vec2,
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
    stats.attack.damage = Fx::ratio(1, 100);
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
    assert_eq!(sim.money(US), 10_000 - 1_100);
    let again = |sim: &Sim| sim.can_train(US, hold, HERO);
    assert_eq!(again(&sim), Err(CannotTrain::HeroIsHere), "on the way");
    wait(&mut sim, 53);
    let id = hero(&sim).unwrap();
    assert_eq!(sim.battalion(id).unwrap().level(), Some(1));
    assert_eq!(again(&sim), Err(CannotTrain::HeroIsHere), "on the field");
}

#[test]
fn levels_make_a_hero_stronger_and_unlock_abilities() {
    let (mut sim, _) = town();
    let id = put(&mut sim, US, HERO, 150, 150);
    let health = |sim: &Sim| sim.battalion(id).unwrap().stats().health;
    let abilities = |sim: &Sim| {
        let all = sim.battalion(id).unwrap().abilities();
        all.map(|ability| ability.name.clone()).collect::<Vec<_>>()
    };
    assert!(abilities(&sim).is_empty());
    assert_eq!(health(&sim), Fx::from_int(3_200));
    teach(&mut sim, id, 2);
    assert_eq!(health(&sim), Fx::from_int(3_260));
    assert_eq!(abilities(&sim), ["River Horn"]);
    teach(&mut sim, id, 5);
    assert_eq!(abilities(&sim), ["River Horn", "Hold the Line"]);
}

#[test]
fn a_fallen_hero_returns_with_all_levels_for_a_rising_cost() {
    let (mut sim, hold) = town();
    call(&mut sim, hold);
    wait(&mut sim, 53);
    let id = hero(&sim).unwrap();
    hit(&mut sim, id, 0, 100_000);
    sim.step();
    assert_eq!(hero(&sim), None);
    // Half of the price at the first level.
    assert_eq!(sim.price(US, HERO), Some(550));
    let before = sim.money(US);
    call(&mut sim, hold);
    assert_eq!(before - sim.money(US), 550);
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
    teach(&mut sim, id, 5);
    let (level, health) = {
        let hero = sim.battalion(id).unwrap();
        (hero.level(), hero.stats().health)
    };
    hit(&mut sim, id, 0, 100_000);
    sim.step();
    assert_eq!(sim.price(US, HERO), Some(715));
    sim.grant(US, 1_000);
    call(&mut sim, hold);
    wait(&mut sim, 118);
    assert_eq!(hero(&sim), None, "it takes two minutes now");
    wait(&mut sim, 3);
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
    // The regent makes them tougher instead.
    master_of(&mut sim, "antler_regent", x + 60, y + 6);
    let far = put(&mut sim, US, "bridgeward", x + 60, y);
    sim.step();
    let led = |id| sim.battalion(id).unwrap().led();
    assert_eq!(
        led(near).map(|led| (led.damage, led.taken)),
        Some((150, 100))
    );
    let tougher = led(far).map(|led| (led.damage, led.taken));
    assert_eq!((tougher, led(id)), (Some((100, 75)), None));
    let mut harm = |id: BattalionId| {
        let health = |sim: &Sim| sim.battalion(id).unwrap().soldiers()[0].health;
        let before = health(&sim);
        hit(&mut sim, id, 0, 40);
        before - health(&sim)
    };
    assert_eq!(harm(far), harm(near) * Fx::ratio(3, 4));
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

/// A hero with every ability, whatever their level.
fn master(sim: &mut Sim, x: i32, y: i32) -> BattalionId {
    master_of(sim, HERO, x, y)
}

fn master_of(sim: &mut Sim, kind: &str, x: i32, y: i32) -> BattalionId {
    let mut stats = sim.data().battalions[kind].clone();
    let all = stats.hero.iter_mut().flat_map(|hero| &mut hero.abilities);
    all.for_each(|ability| ability.level = 1);
    sim.spawn(US, &stats, Vec2::from_ints(x, y), Vec2::from_ints(0, 1))
}

fn use_ability(sim: &mut Sim, hero: BattalionId, ability: &str) {
    let ability = ability.into();
    sim.order(US, Command::UseAbility { hero, ability });
    sim.step();
}

#[test]
fn the_river_horn_makes_enemies_cower_and_longer_in_the_river() {
    // A river that one can wade through, from south to north.
    let row = ".".repeat(28) + &"=".repeat(6) + &".".repeat(66);
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![row; 100]));
    let hero = master(&mut sim, 70, 100);
    let mut stats = sim.data().battalions["mossbound"].clone();
    // One soldier in each place, who can't reach anyone.
    (stats.soldiers, stats.files) = (1, 1);
    stats.speed = Fx::ratio(1, 1000);
    let north = Vec2::from_ints(0, 1);
    let mut put = |x, y| sim.spawn(THEM, &stats, Vec2::from_ints(x, y), north);
    let (wading, ashore, far) = (put(63, 100), put(74, 106), put(90, 100));
    // The marshal stays, so that they live.
    let hold = Command::SetStance {
        battalions: vec![hero],
        stance: Stance::Hold,
    };
    sim.order(US, hold);
    let down = |sim: &Sim, id| sim.battalion(id).unwrap().soldiers()[0].is_down();
    use_ability(&mut sim, hero, "River Horn");
    let all = [wading, ashore, far];
    assert_eq!(all.map(|id| down(&sim, id)), [true, true, false]);
    wait(&mut sim, 6);
    assert_eq!(all.map(|id| down(&sim, id)), [true, false, false]);
    wait(&mut sim, 5);
    assert_eq!(all.map(|id| down(&sim, id)), [false; 3]);
    // It isn't ready yet.
    use_ability(&mut sim, hero, "River Horn");
    assert!(!down(&sim, ashore));
    let left = sim.battalion(hero).unwrap().ready_in("River Horn");
    assert!(
        left > Fx::from_int(75) && left < Fx::from_int(80),
        "{left:?}"
    );
    wait(&mut sim, 80);
    use_ability(&mut sim, hero, "River Horn");
    assert!(down(&sim, ashore));
}

#[test]
fn a_locked_ability_does_nothing() {
    let (mut sim, _) = town();
    let hero = put(&mut sim, US, HERO, 150, 150);
    use_ability(&mut sim, hero, "River Horn");
    assert_eq!(
        sim.battalion(hero).unwrap().ready_in("River Horn"),
        Fx::ZERO
    );
}

#[test]
fn held_battalions_near_the_marshal_keep_their_morale() {
    let (sim, _) = town();
    let mut sim = sim.with(HouseRules {
        morale: true,
        ..HouseRules::default()
    });
    master(&mut sim, 100, 100);
    let [holds, roams] = [92, 108].map(|x| put(&mut sim, US, "bridgeward", x, 100));
    let (battalions, stance) = (vec![holds], Stance::Hold);
    sim.order(US, Command::SetStance { battalions, stance });
    sim.step();
    for id in [holds, roams] {
        for slot in 0..5 {
            hit(&mut sim, id, slot, 10_000);
        }
    }
    sim.step();
    let share = |id| {
        let battalion = sim.battalion(id).unwrap();
        assert_eq!(battalion.soldiers().len(), 10);
        battalion.morale() / battalion.full_morale()
    };
    assert_eq!(share(holds), Fx::ONE);
    assert!(share(roams) < Fx::ratio(7, 10), "{:?}", share(roams));
}

#[test]
fn drill_teaches_battalions_nearby() {
    let (mut sim, _) = town();
    let hero = master(&mut sim, 100, 100);
    let near = put(&mut sim, US, "bridgeward", 110, 100);
    let far = put(&mut sim, US, "bridgeward", 130, 100);
    use_ability(&mut sim, hero, "Drill");
    let learned = |id| sim.battalion(id).unwrap().experience();
    assert_eq!(learned(near), Fx::from_int(50));
    assert_eq!([learned(far), learned(hero)], [Fx::ZERO; 2]);
    assert!(sim.battalion(near).unwrap().rank() > 0);
}

const REGENT: &str = "antler_regent";

/// A player of the Hollow Court with a hero who has every ability.
fn court() -> (Sim, BattalionId) {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 120]));
    sim.join(US, Faction::HollowCourt);
    sim.join(THEM, Faction::Valemark);
    let hero = master_of(&mut sim, REGENT, 100, 100);
    (sim, hero)
}

/// Lets battalions fall near a point.
fn bury(sim: &mut Sim, battalions: u32, x: i32, y: i32) {
    for _ in 0..battalions {
        let id = put(sim, THEM, "bridgeward", x, y);
        for slot in 0..15 {
            hit(sim, id, slot, 100_000);
        }
        sim.step();
    }
}

#[test]
fn a_barrow_leads_until_it_is_destroyed() {
    let (mut sim, hero) = court();
    // Without the hero's own help.
    let near = put(&mut sim, US, "mossbound", 100, 112);
    sim.order(
        US,
        Command::SetStance {
            battalions: vec![hero, near],
            stance: Stance::Hold,
        },
    );
    use_ability(&mut sim, hero, "Raise Barrow");
    let barrow = sim.buildings()[0].id();
    assert!(sim.building(barrow).unwrap().is_finished());
    hit(&mut sim, hero, 0, 100_000);
    sim.step();
    sim.step();
    assert!(sim.battalion(near).unwrap().led().is_some());
    let foe = put(&mut sim, THEM, "bridgeward", 100, 92);
    let own: Vec<_> = vec![near];
    // Out of the way, but within reach of the barrow.
    sim.order(
        THEM,
        Command::AttackBuilding {
            battalions: vec![foe],
            building: barrow,
        },
    );
    for _ in 0..60 * TICKS_PER_SECOND {
        sim.step();
        if sim.building(barrow).is_none() {
            break;
        }
    }
    assert!(sim.building(barrow).is_none(), "it still stands");
    sim.step();
    for id in own {
        if let Some(battalion) = sim.battalion(id) {
            assert_eq!(battalion.led(), None);
        }
    }
}

#[test]
fn nobody_can_buy_a_barrow() {
    let (mut sim, _) = court();
    let corner = Cell::new(48, 52);
    let (kind, site) = ("barrow".into(), Site { corner, turns: 0 });
    let rootwright = sim.data().battalions["rootwright"].clone();
    let at = Vec2::from_ints(90, 104);
    let builders = vec![sim.spawn(US, &rootwright, at, Vec2::from_ints(1, 0))];
    sim.order(
        US,
        Command::Build {
            builders,
            kind,
            site,
        },
    );
    sim.step();
    assert!(sim.buildings().is_empty());
}

#[test]
fn the_regent_grows_stronger_where_many_have_fallen() {
    let (mut sim, hero) = court();
    let fed = |sim: &Sim| sim.battalion(hero).unwrap().fed();
    wait(&mut sim, 2);
    assert_eq!(fed(&sim), 0);
    bury(&mut sim, 2, 180, 180);
    wait(&mut sim, 2);
    assert_eq!(fed(&sim), 0, "too far away");
    bury(&mut sim, 2, 100, 108);
    wait(&mut sim, 2);
    assert_eq!(fed(&sim), 30);
    bury(&mut sim, 3, 100, 108);
    wait(&mut sim, 2);
    assert_eq!(fed(&sim), 50, "the most");
}

#[test]
fn roots_hurt_and_hold_the_nearest_enemies() {
    let (mut sim, hero) = court();
    let near = put(&mut sim, THEM, "bridgeward", 100, 109);
    let far = put(&mut sim, THEM, "bridgeward", 100, 125);
    use_ability(&mut sim, hero, "Grasping Roots");
    let held = |sim: &Sim, id| {
        sim.battalion(id)
            .unwrap()
            .soldiers()
            .iter()
            .all(|s| s.is_down())
    };
    assert!(held(&sim, near) && !held(&sim, far));
    let battalion = sim.battalion(near).unwrap();
    let full = battalion.stats().health;
    assert!(battalion.soldiers().iter().all(|s| s.health < full));
    wait(&mut sim, 4);
    assert!(!held(&sim, near));
}

#[test]
fn the_buried_rise_once_and_fade() {
    let (mut sim, hero) = court();
    let own = |sim: &Sim| {
        let all = sim.battalions().iter();
        all.filter(|b| b.owner() == US && !b.is_hero()).count()
    };
    bury(&mut sim, 1, 100, 108);
    use_ability(&mut sim, hero, "Call the Buried");
    assert_eq!(own(&sim), 0, "15 are too few");
    let ready = sim.battalion(hero).unwrap().ready_in("Call the Buried");
    assert_eq!(ready, Fx::ZERO, "so it can be tried again");
    // 45 in all.
    bury(&mut sim, 2, 100, 108);
    let at = sim.battalion(hero).unwrap().position();
    let points = sim.command_points(US).used;
    use_ability(&mut sim, hero, "Call the Buried");
    assert_eq!(own(&sim), 2);
    assert_eq!(sim.command_points(US).used, points);
    assert_eq!(sim.fallen_near(at, Fx::from_int(20)), 5, "the others rose");
    wait(&mut sim, 58);
    assert_eq!(own(&sim), 2);
    wait(&mut sim, 3);
    assert_eq!(own(&sim), 0);
}
