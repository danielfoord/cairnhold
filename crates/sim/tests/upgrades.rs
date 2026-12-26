//! Research, and upgrades for battalions, through the public interface.

use cairnhold_sim::{
    Armour, Attack, BattalionId, BuildingId, CannotUpgrade, Cell, Command, DamageType, Faction, Fx,
    Map, PlayerId, Sim, Site, TICKS_PER_SECOND, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn open_ground() -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 120]));
    sim.join(US, Faction::Valemark);
    sim.reveal_map(US);
    sim.join(THEM, Faction::HollowCourt);
    sim.reveal_map(THEM);
    sim.grant(US, 5000);
    sim
}

fn mill(sim: &mut Sim, x: i32) -> BuildingId {
    let corner = Cell::new(x, 48);
    sim.found(US, "hammer_mill", Site { corner, turns: 0 })
        .unwrap()
}

fn spawn(sim: &mut Sim, player: PlayerId, kind: &str, x: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(
        player,
        &stats,
        Vec2::from_ints(x, 40),
        Vec2::from_ints(1, 0),
    )
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn research(sim: &mut Sim, building: BuildingId, upgrade: &str) {
    let upgrade = upgrade.into();
    sim.order(US, Command::Research { building, upgrade });
}

fn buy(sim: &mut Sim, battalions: &[BattalionId], upgrade: &str) {
    let (battalions, upgrade) = (battalions.to_vec(), upgrade.into());
    let command = Command::Upgrade {
        battalions,
        upgrade,
    };
    sim.order(US, command);
}

#[test]
fn research_once_then_buy_for_each_battalion() {
    let mut sim = open_ground();
    let mill = mill(&mut sim, 50);
    let [a, b] = [40, 80].map(|x| spawn(&mut sim, US, "bridgeward", x));
    let steel = "river_steel";
    assert_eq!(
        sim.can_upgrade(US, a, steel),
        Err(CannotUpgrade::NotResearched)
    );
    research(&mut sim, mill, steel);
    wait(&mut sim, 29);
    assert_eq!(sim.money(US), 5500);
    assert!(!sim.knows(US, steel));
    wait(&mut sim, 1);
    assert!(sim.knows(US, steel) && !sim.knows(THEM, steel));

    buy(&mut sim, &[a], steel);
    wait(&mut sim, 9);
    let damage = |sim: &Sim, id| sim.battalion(id).unwrap().stats().attack.damage;
    assert_eq!(damage(&sim, a), Fx::from_int(40), "not ready yet");
    wait(&mut sim, 1);
    assert_eq!(damage(&sim, a), Fx::from_int(90));
    assert_eq!(damage(&sim, b), Fx::from_int(40), "not bought");
    assert_eq!(sim.money(US), 5200);
    assert!(sim.battalion(a).unwrap().has_better_weapons());

    // Buying it for both pays only for the one without.
    buy(&mut sim, &[a, b], steel);
    sim.step();
    assert_eq!(sim.money(US), 4900);
}

#[test]
fn research_happens_once_and_one_at_a_time() {
    let mut sim = open_ground();
    let [first, second] = [50, 62].map(|x| mill(&mut sim, x));
    research(&mut sim, first, "river_steel");
    sim.step();
    for (building, upgrade, answer) in [
        (second, "river_steel", Err(CannotUpgrade::Already)),
        (first, "ford_plate", Err(CannotUpgrade::NeedsLevel(2))),
        (second, "ford_plate", Err(CannotUpgrade::NeedsLevel(2))),
        (second, "ironbark", Err(CannotUpgrade::NotHere)),
    ] {
        assert_eq!(sim.can_research(US, building, upgrade), answer, "{upgrade}");
    }
    // The first is busy with its steel, so only the second gets better.
    let improve = |building| Command::Improve { building };
    sim.order(US, improve(first));
    sim.order(US, improve(second));
    wait(&mut sim, 30);
    let ask = |sim: &Sim, mill| sim.can_research(US, mill, "ford_plate");
    assert_eq!(ask(&sim, second), Ok(()));
    sim.order(US, improve(second));
    sim.step();
    assert_eq!(ask(&sim, second), Err(CannotUpgrade::Busy));
    assert_eq!(ask(&sim, first), Err(CannotUpgrade::NeedsLevel(2)));
    assert_eq!(
        sim.can_research(THEM, second, "ford_plate"),
        Err(CannotUpgrade::NotHere)
    );
}

#[test]
fn cancelling_research_gives_its_price_back() {
    let mut sim = open_ground();
    let building = mill(&mut sim, 50);
    research(&mut sim, building, "river_steel");
    wait(&mut sim, 10);
    assert_eq!(sim.money(US), 5500);
    sim.order(US, Command::CancelResearch { building });
    wait(&mut sim, 30);
    assert_eq!(sim.money(US), 6500);
    assert!(!sim.knows(US, "river_steel"));
}

#[test]
fn research_is_lost_with_its_building() {
    let mut sim = open_ground();
    let building = mill(&mut sim, 50);
    research(&mut sim, building, "river_steel");
    sim.step();
    let damage = Fx::from_int(10_000);
    let kind = DamageType::Siege;
    sim.hurt_building(building, Attack { damage, kind });
    wait(&mut sim, 31);
    assert!(!sim.knows(US, "river_steel"));
}

#[test]
fn better_armour_lets_less_through() {
    let mut sim = open_ground();
    let [plain, plated] = [40, 80].map(|x| spawn(&mut sim, US, "bridgeward", x));
    sim.fit_out(plated);
    let left = [plain, plated].map(|id| {
        let damage = Fx::from_int(100);
        let kind = DamageType::Blade;
        sim.hurt(id, 0, Attack { damage, kind });
        let battalion = sim.battalion(id).unwrap();
        battalion.soldiers()[0].health.to_f32().round()
    });
    assert_eq!(left, [100.0, 150.0]);
    let armour = sim.battalion(plated).unwrap().stats().armour;
    assert_eq!(armour, Armour::HeavySoldier);
}

#[test]
fn burning_arrows_do_more() {
    let health_after = |burning: bool| {
        let mut sim = open_ground();
        let archers = spawn(&mut sim, US, "weirbow", 40);
        let target = spawn(&mut sim, THEM, "thornhedge", 66);
        if burning {
            sim.fit_out(archers);
        }
        let battalions = vec![archers];
        sim.order(US, Command::Attack { battalions, target });
        let mut burns = false;
        for _ in 0..4 * TICKS_PER_SECOND {
            sim.step();
            burns |= sim.projectiles().iter().any(|p| p.burns());
        }
        assert_eq!(burns, burning);
        let soldiers = sim.battalion(target).unwrap().soldiers();
        soldiers.iter().map(|s| s.health.to_f32()).sum::<f32>()
    };
    let (plain, burning) = (health_after(false), health_after(true));
    let lost = |left: f32| 8.0 * 600.0 - left;
    // 180% of 25 from an arrow, and a quarter of 32 from its flame.
    let more = lost(burning) / lost(plain);
    assert!((1.1..1.25).contains(&more), "{more} times as much");
}

#[test]
fn venom_goes_on_hurting_but_spares_buildings() {
    let mut sim = open_ground();
    let stags = spawn(&mut sim, THEM, "rootstag", 60);
    let blades = |sim: &Sim| {
        let stats = sim.battalion(stags).unwrap().stats();
        (stats.attack.damage, stats.against.buildings)
    };
    sim.fit_out(stags);
    let stats = sim.battalion(stags).unwrap().stats();
    let poison = stats.poison.unwrap();
    assert_eq!(
        (poison.damage, poison.seconds),
        (Fx::from_int(6), Fx::ratio(15, 2))
    );
    // Flint edges alone do twice as much to buildings.
    assert_eq!(blades(&sim), (Fx::from_int(200), 100));

    let mut victim = sim.data().battalions["bridgeward"].clone();
    victim.health = Fx::from_int(5000);
    victim.morale = Fx::from_int(10_000);
    let at = Vec2::from_ints(66, 40);
    let victims = sim.spawn(US, &victim, at, Vec2::from_ints(-1, 0));
    wait(&mut sim, 6);
    let sick = |sim: &Sim| {
        let soldiers = sim.battalion(victims).unwrap().soldiers().iter();
        soldiers.filter(|s| s.is_poisoned()).count()
    };
    assert!(sick(&sim) > 0);
}

#[test]
fn venom_needs_the_highest_level() {
    let mut sim = open_ground();
    sim.grant(THEM, 5000);
    let (corner, turns) = (Cell::new(50, 60), 0);
    let ring = sim
        .found(THEM, "stag_ring", Site { corner, turns })
        .unwrap();
    let can = |sim: &Sim| sim.can_research(THEM, ring, "thorn_venom");
    assert_eq!(can(&sim), Err(CannotUpgrade::NeedsLevel(3)));
    for seconds in [30, 60] {
        sim.order(THEM, Command::Improve { building: ring });
        wait(&mut sim, seconds + 1);
    }
    assert_eq!(can(&sim), Ok(()));
}
