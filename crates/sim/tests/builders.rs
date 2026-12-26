//! Builders, through the public interface. The numbers and rules are those of the source.

mod common;

use cairnhold_sim::{
    Attack, BattalionId, Building, BuildingId, Cell, Command, DamageType, Destination, Faction, Fx,
    Map, PlayerId, Sim, Site, TICKS_PER_SECOND, Vec2,
};
use common::{builder, builder_at};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);
/// Seconds that a Millstead takes.
const FARM: u32 = 22;

fn open_ground() -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 120]));
    for (player, faction) in [(US, Faction::Valemark), (THEM, Faction::HollowCourt)] {
        sim.join(player, faction);
        sim.reveal_map(player);
    }
    sim
}

fn site(x: i32, y: i32) -> Site {
    let corner = Cell::new(x, y);
    Site { corner, turns: 0 }
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

/// Orders a farm, and gives the building that comes of it.
fn farm(sim: &mut Sim, builders: &[BattalionId], site: Site) -> Option<BuildingId> {
    let before = sim.buildings().len();
    let order = Command::Build {
        builders: builders.to_vec(),
        kind: "millstead".into(),
        site,
    };
    sim.order(US, order);
    sim.step();
    sim.buildings().get(before).map(Building::id)
}

fn send(sim: &mut Sim, id: BattalionId, x: i32, y: i32) {
    let to = Destination {
        at: Vec2::from_ints(x, y),
        facing: None,
    };
    let battalions = vec![id];
    sim.order(US, Command::Move { battalions, to });
    sim.step();
}

fn work(sim: &mut Sim, player: PlayerId, builders: &[BattalionId], building: BuildingId) {
    let builders = builders.to_vec();
    sim.order(player, Command::Work { builders, building });
    sim.step();
}

fn knock(sim: &mut Sim, building: BuildingId, damage: i32) {
    let damage = Fx::from_int(damage);
    let kind = DamageType::Siege;
    sim.hurt_building(building, Attack { damage, kind });
}

fn progress(sim: &Sim, building: BuildingId) -> f32 {
    sim.building(building).unwrap().progress().to_f32()
}

#[test]
fn nothing_is_built_without_a_builder() {
    let mut sim = open_ground();
    let guard = sim.data().battalions["bridgeward"].clone();
    let guard = sim.spawn(US, &guard, Vec2::from_ints(50, 50), Vec2::from_ints(1, 0));
    let theirs = builder_at(&mut sim, THEM, Vec2::from_ints(70, 70));
    assert_eq!(farm(&mut sim, &[], site(50, 50)), None);
    assert_eq!(farm(&mut sim, &[guard, theirs], site(50, 50)), None);
    assert_eq!(sim.money(US), 1500);
}

#[test]
fn a_building_waits_for_its_builder_and_is_paid_for_at_once() {
    let mut sim = open_ground();
    // 60 m from it, which takes 10 seconds.
    let id = builder_at(&mut sim, US, Vec2::from_ints(40, 104));
    let farm = farm(&mut sim, &[id], site(50, 50)).unwrap();
    assert_eq!(sim.money(US), 1200);
    let health = |sim: &Sim| sim.building(farm).unwrap().health();
    assert_eq!(health(&sim), Fx::ONE);
    wait(&mut sim, 8);
    assert_eq!((progress(&sim, farm), health(&sim)), (0.0, Fx::ONE));
    assert_eq!(sim.battalion(id).unwrap().works_on(), Some(farm));
    wait(&mut sim, 3 + FARM);
    let farm = sim.building(farm).unwrap();
    assert!(farm.is_finished());
    assert_eq!(farm.health(), farm.full_health());
    assert!(sim.battalion(id).unwrap().is_idle_builder());
}

#[test]
fn the_nearest_of_several_builders_goes_and_the_others_do_not_help() {
    let mut sim = open_ground();
    let far = builder_at(&mut sim, US, Vec2::from_ints(60, 104));
    let near = builder(&mut sim, US, site(50, 50))[0];
    let farm = farm(&mut sim, &[far, near], site(50, 50)).unwrap();
    let on = |sim: &Sim, id| sim.battalion(id).unwrap().works_on();
    assert_eq!((on(&sim, near), on(&sim, far)), (Some(farm), None));
    work(&mut sim, US, &[far], farm);
    assert_eq!(on(&sim, far), None, "one at a time");
    wait(&mut sim, FARM - 1);
    assert!(!sim.building(farm).unwrap().is_finished());
    wait(&mut sim, 1);
    assert!(sim.building(farm).unwrap().is_finished());
}

#[test]
fn work_stops_when_the_builder_leaves_and_another_can_go_on() {
    let mut sim = open_ground();
    let first = builder(&mut sim, US, site(50, 50))[0];
    let farm = farm(&mut sim, &[first], site(50, 50)).unwrap();
    wait(&mut sim, FARM / 2);
    send(&mut sim, first, 60, 60);
    let half = progress(&sim, farm);
    assert!((0.45..0.55).contains(&half), "{half}");
    // An idle builder repairs, but doesn't finish what others began.
    let second = builder(&mut sim, US, site(50, 50))[0];
    wait(&mut sim, 20);
    assert_eq!(progress(&sim, farm), half);
    work(&mut sim, US, &[second], farm);
    wait(&mut sim, FARM / 2 + 1);
    assert!(sim.building(farm).unwrap().is_finished());
}

#[test]
fn work_stops_when_the_builder_falls() {
    let mut sim = open_ground();
    let id = builder(&mut sim, US, site(50, 50))[0];
    let farm = farm(&mut sim, &[id], site(50, 50)).unwrap();
    wait(&mut sim, 5);
    let damage = Fx::from_int(10_000);
    let kind = DamageType::Blade;
    sim.hurt(id, 0, Attack { damage, kind });
    sim.step();
    assert!(sim.battalion(id).is_none());
    let before = progress(&sim, farm);
    wait(&mut sim, 30);
    assert_eq!(progress(&sim, farm), before);
}

#[test]
fn a_builder_finds_a_free_side_of_a_crowded_site() {
    let mut sim = open_ground();
    // Buildings on the sides that they come from.
    for (x, y) in [(46, 46), (46, 50), (46, 54), (50, 46), (50, 54)] {
        sim.found(US, "millstead", site(x, y)).unwrap();
    }
    let id = builder_at(&mut sim, US, Vec2::from_ints(80, 104));
    let farm = farm(&mut sim, &[id], site(50, 50)).unwrap();
    wait(&mut sim, 15 + FARM);
    assert!(sim.building(farm).unwrap().is_finished());
}

#[test]
fn a_builder_gets_out_of_a_building_put_on_them() {
    let mut sim = open_ground();
    let id = builder_at(&mut sim, US, Vec2::from_ints(103, 104));
    let farm = farm(&mut sim, &[id], site(50, 50)).unwrap();
    // In steps, not at once.
    let mut before = sim.battalion(id).unwrap().soldiers()[0].position;
    for _ in 0..3 * TICKS_PER_SECOND {
        sim.step();
        let at = sim.battalion(id).unwrap().soldiers()[0].position;
        assert!((at - before).length().to_f32() < 0.6);
        before = at;
    }
    assert!(sim.map().passable(Cell::containing(before)));
    wait(&mut sim, FARM);
    assert!(sim.building(farm).unwrap().is_finished());
}

#[test]
fn a_building_that_is_not_finished_gives_its_whole_price_back() {
    let mut sim = open_ground();
    let id = builder(&mut sim, US, site(50, 50))[0];
    let farm = farm(&mut sim, &[id], site(50, 50)).unwrap();
    wait(&mut sim, 10);
    sim.order(US, Command::Sell { building: farm });
    sim.step();
    assert!(sim.building(farm).is_none());
    assert_eq!(sim.money(US), 1500);
    assert_eq!(sim.player(US).unwrap().tally().spent, 0);
    sim.step();
    assert!(sim.battalion(id).unwrap().is_idle_builder());
}

#[test]
fn a_builder_repairs_two_percent_a_second() {
    let mut sim = open_ground();
    let hall = sim.found(US, "muster_hall", site(50, 50)).unwrap();
    // Half of its 3,000, as 150% gets through.
    knock(&mut sim, hall, 1000);
    let own = builder(&mut sim, US, site(50, 50));
    let theirs = builder_at(&mut sim, THEM, Vec2::from_ints(90, 104));
    work(&mut sim, THEM, &[theirs], hall);
    assert_eq!(sim.battalion(theirs).unwrap().works_on(), None);
    work(&mut sim, US, &own, hall);
    // 60 a second, and 9 more by itself after three seconds.
    wait(&mut sim, 20);
    let health = sim.building(hall).unwrap().health().to_f32();
    let expected = 1500.0 + 20.0 * 60.0 + 17.0 * 9.0;
    assert!((health - expected).abs() < 10.0, "{health}");
    wait(&mut sim, 3);
    assert!(!sim.building(hall).unwrap().is_damaged());
    assert!(sim.battalion(own[0]).unwrap().is_idle_builder());
    assert_eq!(sim.money(US), 1500, "for free");
}

#[test]
fn an_idle_builder_repairs_what_is_near_after_five_seconds() {
    let mut sim = open_ground();
    let hall = sim.found(US, "muster_hall", site(50, 50)).unwrap();
    let middle = sim.building(hall).unwrap().position();
    let near = builder_at(&mut sim, US, middle + Vec2::from_ints(-14, 0));
    let far = builder_at(&mut sim, US, middle + Vec2::from_ints(0, 17));
    knock(&mut sim, hall, 1000);
    let on = |sim: &Sim, id| sim.battalion(id).unwrap().works_on();
    wait(&mut sim, 5);
    assert_eq!(on(&sim, near), None);
    sim.step();
    assert_eq!((on(&sim, near), on(&sim, far)), (Some(hall), None));
}

#[test]
fn a_hall_does_not_repair_itself_but_a_wall_does() {
    let mut sim = open_ground();
    let hall = sim.found(US, "muster_hall", site(50, 50)).unwrap();
    let wall = sim.found_wall(US, "wall", Cell::new(20, 20), Cell::new(20, 20))[0];
    for building in [hall, wall] {
        knock(&mut sim, building, 200);
        sim.order(US, Command::Repair { building });
    }
    sim.step();
    assert!(!sim.building(hall).unwrap().is_repairing());
    assert!(sim.building(wall).unwrap().is_repairing());
}

#[test]
fn builders_do_not_fight_and_enemies_go_for_them() {
    let mut sim = open_ground();
    let id = builder_at(&mut sim, US, Vec2::from_ints(100, 100));
    let raiders = sim.data().battalions["mossbound"].clone();
    let raiders = sim.spawn(
        THEM,
        &raiders,
        Vec2::from_ints(112, 100),
        Vec2::from_ints(-1, 0),
    );
    let attack = Command::Attack {
        battalions: vec![id],
        target: raiders,
    };
    sim.order(US, attack);
    sim.step();
    assert_eq!(sim.battalion(id).unwrap().target(), None);
    assert_eq!(sim.battalion(raiders).unwrap().target(), Some(id));
    wait(&mut sim, 20);
    assert!(sim.battalion(id).is_none());
    let all = sim.battalion(raiders).unwrap();
    let whole = all.stats().health;
    assert!(all.soldiers().iter().all(|s| s.health == whole));
}

#[test]
fn riders_cannot_run_a_builder_down() {
    let mut sim = open_ground();
    let theirs = builder_at(&mut sim, THEM, Vec2::from_ints(120, 100));
    let riders = sim.data().battalions["fordlance"].clone();
    let at = Vec2::from_ints(60, 100);
    let riders = sim.spawn(US, &riders, at, Vec2::from_ints(1, 0));
    let to = Destination {
        at: Vec2::from_ints(200, 100),
        facing: None,
    };
    let battalions = vec![riders];
    sim.order(US, Command::Move { battalions, to });
    for _ in 0..20 * TICKS_PER_SECOND {
        sim.step();
        assert!(!sim.battalion(theirs).unwrap().soldiers()[0].is_down());
    }
    assert!(sim.battalion(riders).unwrap().position().x.to_f32() > 150.0);
}

#[test]
fn a_fortress_trains_builders() {
    let mut sim = open_ground();
    let fortress = sim.found(US, "bridgehold", site(50, 50)).unwrap();
    let kind = "fordwright".to_string();
    let building = fortress;
    sim.order(US, Command::Train { building, kind });
    sim.step();
    assert_eq!(sim.money(US), 1000);
    wait(&mut sim, 30);
    let [builder] = sim.battalions() else {
        panic!("{} battalions", sim.battalions().len());
    };
    assert!(builder.is_builder());
    assert_eq!(sim.command_points(US).used, 0);
}

#[test]
fn a_match_starts_with_two_builders_in_front_of_each_fortress() {
    // `StartingUnitOffset` of Men and of the goblins, whose units are a tenth of a metre.
    let sides = [
        (Faction::Valemark, [(0.1, 13.0), (3.0, 20.0)]),
        (Faction::HollowCourt, [(0.1, 12.0), (3.0, 21.5)]),
    ];
    let sim = Sim::skirmish(1, sides.map(|(faction, _)| faction));
    for (player, (_, offsets)) in (0..).map(PlayerId).zip(sides) {
        let mut own = sim.buildings().iter().filter(|b| b.owner() == player);
        let fortress = own.next().unwrap();
        let facing = fortress.site().facing();
        let own = sim.battalions().iter().filter(|b| b.owner() == player);
        let places = own.map(|b| b.position() - fortress.position());
        let places: Vec<_> = places
            .map(|at| (at.dot(facing.right()).to_f32(), at.dot(facing).to_f32()))
            .collect();
        assert_eq!(places.len(), offsets.len());
        for (at, offset) in places.iter().zip(offsets) {
            let off = (at.0 - offset.0).abs() + (at.1 - offset.1).abs();
            assert!(off < 0.01, "{at:?} instead of {offset:?}");
        }
    }
}
