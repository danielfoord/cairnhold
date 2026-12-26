//! Attacking, repairing and improving buildings, through the public interface.

use cairnhold_sim::{
    Attack, BattalionId, BuildingId, Cell, Command, DamageType, Destination, Faction, Fx, Map,
    PlayerId, Sim, Site, TICKS_PER_SECOND, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

fn site(x: i32, y: i32) -> Site {
    Site {
        corner: Cell::new(x, y),
        turns: 0,
    }
}

fn open_ground() -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 120]));
    sim.join(US, Faction::Valemark);
    sim.reveal_map(US);
    sim.join(THEM, Faction::HollowCourt);
    sim.reveal_map(THEM);
    sim
}

fn spawn(sim: &mut Sim, player: PlayerId, kind: &str, x: i32, y: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(player, &stats, Vec2::from_ints(x, y), Vec2::from_ints(1, 0))
}

fn attack(sim: &mut Sim, by: BattalionId, building: BuildingId) {
    let battalions = vec![by];
    let command = Command::AttackBuilding {
        battalions,
        building,
    };
    sim.order(US, command);
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

/// Seconds until a building falls, if it does within some minutes.
fn seconds_to_fall(sim: &mut Sim, building: BuildingId) -> Option<u32> {
    (1..400).find(|_| {
        wait(sim, 1);
        sim.building(building).is_none()
    })
}

fn knock(sim: &mut Sim, building: BuildingId, damage: i32) {
    let damage = Fx::from_int(damage);
    let kind = DamageType::Siege;
    sim.hurt_building(building, Attack { damage, kind });
}

#[test]
fn swords_tear_a_building_down_and_the_ground_opens() {
    let mut sim = open_ground();
    let farm = sim.found(THEM, "rootdelve", site(50, 48)).unwrap();
    let ours = spawn(&mut sim, US, "bridgeward", 60, 100);
    attack(&mut sim, ours, farm);
    let seconds = seconds_to_fall(&mut sim, farm).expect("it still stands");
    assert!((10..60).contains(&seconds), "took {seconds} s");
    assert!(sim.map().passable(Cell::new(51, 49)));
    // They notice on the next tick, and take orders again.
    sim.step();
    assert_eq!(sim.battalion(ours).unwrap().besieged(), None);
    let to = Destination {
        at: Vec2::from_ints(104, 100),
        facing: None,
    };
    let battalions = vec![ours];
    sim.order(US, Command::Move { battalions, to });
    wait(&mut sim, 20);
    assert_eq!(sim.battalion(ours).unwrap().position(), to.at);
}

#[test]
fn arrows_do_less_to_buildings_than_swords() {
    let fall = |kind| {
        let mut sim = open_ground();
        let farm = sim.found(THEM, "rootdelve", site(50, 48)).unwrap();
        let ours = spawn(&mut sim, US, kind, 80, 100);
        attack(&mut sim, ours, farm);
        seconds_to_fall(&mut sim, farm).unwrap_or(1000)
    };
    let (swords, arrows) = (fall("bridgeward"), fall("weirbow"));
    assert!(
        swords < arrows,
        "{swords} s with swords, {arrows} s with arrows"
    );
}

#[test]
fn a_fortress_holds_much_longer_than_a_farm() {
    let fall = |kind| {
        let mut sim = open_ground();
        let building = sim.found(THEM, kind, site(50, 48)).unwrap();
        let ours = spawn(&mut sim, US, "bridgeward", 80, 100);
        attack(&mut sim, ours, building);
        seconds_to_fall(&mut sim, building).unwrap_or(1000)
    };
    let (farm, fortress) = (fall("rootdelve"), fall("heartwood"));
    assert!(fortress > 3 * farm, "{farm} s against {fortress} s");
}

#[test]
fn attackers_turn_on_defenders_first() {
    let mut sim = open_ground();
    let farm = sim.found(THEM, "rootdelve", site(50, 48)).unwrap();
    let ours = spawn(&mut sim, US, "bridgeward", 88, 100);
    attack(&mut sim, ours, farm);
    wait(&mut sim, 4);
    let theirs = spawn(&mut sim, THEM, "mossbound", 86, 112);
    wait(&mut sim, 2);
    assert_eq!(sim.battalion(ours).unwrap().target(), Some(theirs));
    assert!(seconds_to_fall(&mut sim, farm).is_some(), "went back to it");
}

#[test]
fn nobody_attacks_their_own_buildings() {
    let mut sim = open_ground();
    let farm = sim.found(US, "millstead", site(50, 48)).unwrap();
    let ours = spawn(&mut sim, US, "bridgeward", 92, 100);
    attack(&mut sim, ours, farm);
    sim.step();
    assert_eq!(sim.battalion(ours).unwrap().besieged(), None);
}

#[test]
fn a_fallen_fortress_takes_its_haven_and_points_with_it() {
    let mut sim = open_ground();
    let fortress = sim.found(US, "bridgehold", site(50, 48)).unwrap();
    assert_eq!(
        (sim.havens().len(), sim.command_points(US).allowed),
        (1, 200)
    );
    knock(&mut sim, fortress, 100_000);
    sim.step();
    assert_eq!(
        (sim.havens().len(), sim.command_points(US).allowed),
        (0, 100)
    );
    assert!(sim.buildings().is_empty());
}

#[test]
fn a_fallen_farm_gives_its_land_to_the_next() {
    let mut sim = open_ground();
    let old = sim.found(US, "millstead", site(50, 48)).unwrap();
    let new = sim.found(US, "millstead", site(56, 48)).unwrap();
    assert!(sim.building(new).unwrap().claim().percent() < 60);
    knock(&mut sim, old, 100_000);
    sim.step();
    assert_eq!(sim.building(new).unwrap().claim().percent(), 100);
}

#[test]
fn repairs_take_time_and_money() {
    let mut sim = open_ground();
    let hall = sim.found(US, "muster_hall", site(50, 48)).unwrap();
    // Half of its 3,000, as 150% gets through.
    knock(&mut sim, hall, 1000);
    sim.order(THEM, Command::Repair { building: hall });
    sim.step();
    assert!(!sim.building(hall).unwrap().is_repairing(), "not theirs");
    sim.order(US, Command::Repair { building: hall });
    wait(&mut sim, 14);
    assert!(sim.building(hall).unwrap().is_repairing());
    wait(&mut sim, 2);
    let hall = sim.building(hall).unwrap();
    assert_eq!(
        (hall.health(), hall.is_repairing()),
        (hall.full_health(), false)
    );
    // Half the damage of a building worth 300, at half its price.
    assert!(
        (74..=76).contains(&(1500 - sim.money(US))),
        "{} left",
        sim.money(US)
    );
}

#[test]
fn a_whole_building_is_not_repaired() {
    let mut sim = open_ground();
    let hall = sim.found(US, "muster_hall", site(50, 48)).unwrap();
    sim.order(US, Command::Repair { building: hall });
    wait(&mut sim, 5);
    assert!(!sim.building(hall).unwrap().is_repairing());
    assert_eq!(sim.money(US), 1500);
}

#[test]
fn a_building_has_little_health_until_it_is_finished() {
    let mut sim = open_ground();
    let kind = "muster_hall".into();
    let site = site(50, 48);
    sim.order(US, Command::Build { kind, site });
    sim.step();
    let health = |sim: &Sim| sim.buildings()[0].health().to_f32();
    assert!((300.0..310.0).contains(&health(&sim)));
    wait(&mut sim, 15);
    assert!((1600.0..1700.0).contains(&health(&sim)), "{}", health(&sim));
    wait(&mut sim, 15);
    assert_eq!(health(&sim), 3000.0);
}

#[test]
fn halls_train_faster_after_training() {
    let mut sim = open_ground();
    sim.grant(US, 5000);
    let hall = sim.found(US, "muster_hall", site(50, 48)).unwrap();
    let train = |sim: &mut Sim| {
        let kind = "bridgeward".into();
        let building = hall;
        sim.order(US, Command::Train { building, kind });
        let before = sim.battalions().len();
        let ticks = (0..1000).find(|_| {
            sim.step();
            sim.battalions().len() > before
        });
        // Makes room for the next.
        let id = sim.battalions()[0].id();
        for slot in 0..15 {
            let damage = Fx::from_int(10_000);
            let kind = DamageType::Blade;
            sim.hurt(id, slot, Attack { damage, kind });
        }
        sim.step();
        ticks.unwrap()
    };
    let times: Vec<i32> = (0..6).map(|_| train(&mut sim)).collect();
    assert_eq!(sim.building(hall).unwrap().rank(), 2);
    assert!(times[1] < times[0] && times[5] < times[1], "{times:?}");
}

#[test]
fn farms_earn_more_and_get_stronger_with_use() {
    let mut sim = open_ground();
    let farm = sim.found(US, "millstead", site(50, 48)).unwrap();
    wait(&mut sim, 6 * 59);
    assert_eq!(sim.building(farm).unwrap().earns(), 25);
    wait(&mut sim, 6);
    let farm = sim.building(farm).unwrap();
    assert_eq!((farm.rank(), farm.earns()), (1, 31));
    assert_eq!(farm.health(), Fx::from_int(2500));
}
