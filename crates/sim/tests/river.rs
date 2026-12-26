//! Floods and ice, through the public interface.

use cairnhold_sim::{
    BattalionId, Cell, Command, Destination, Faction, Fx, HouseRules, Map, PlayerId, River, Sim,
    Vec2,
};

const US: PlayerId = PlayerId(0);

/// 80 m each way, with a river 8 m wide from north to south and a ford at 12 to 36 m
/// north. The banks are at 36 and 44 m.
fn by_the_river() -> Sim {
    by_a_calm_river().with(HouseRules {
        floods: true,
        ..HouseRules::default()
    })
}

fn by_a_calm_river() -> Sim {
    let row = |river: &str| format!("{}{river}{}", ".".repeat(18), ".".repeat(18));
    let mut rows = vec![row("~~~~"); 40];
    rows[22..34].fill(row("===="));
    let mut sim = Sim::on_map(0, Map::from_drawing(&rows));
    sim.join(US, Faction::Valemark);
    sim
}

fn put(sim: &mut Sim, x: i32, y: i32) -> BattalionId {
    let stats = sim.data().battalions["bridgeward"].clone();
    sim.spawn(US, &stats, Vec2::from_ints(x, y), Vec2::from_ints(1, 0))
}

fn march(sim: &mut Sim, battalion: BattalionId, x: i32, y: i32) {
    let to = Destination {
        at: Vec2::from_ints(x, y),
        facing: None,
    };
    let battalions = vec![battalion];
    sim.order(US, Command::Move { battalions, to });
}

/// Steps until so many ticks before the river next becomes like this.
fn wait_for(sim: &mut Sim, river: River, before: u32) {
    while sim.river().next != river || sim.river().left > before {
        sim.step();
    }
}

fn x(sim: &Sim, battalion: BattalionId) -> Fx {
    sim.battalion(battalion).unwrap().position().x
}

fn health(sim: &Sim, battalion: BattalionId) -> (usize, Fx) {
    let soldiers = sim.battalion(battalion).unwrap().soldiers();
    let least = soldiers.iter().map(|s| s.health).min().unwrap();
    (soldiers.len(), least)
}

#[test]
fn a_flood_shuts_the_fords_and_they_open_again() {
    let mut sim = by_the_river();
    let crosses = |sim: &Sim| {
        let map = sim.map().for_player(US);
        map.connects(Vec2::from_ints(10, 24), Vec2::from_ints(70, 24))
    };
    let own = put(&mut sim, 12, 24);
    assert!(crosses(&sim));
    // Too late to get across.
    wait_for(&mut sim, River::Flood, 40);
    march(&mut sim, own, 70, 24);
    for _ in 0..400 {
        sim.step();
    }
    assert_eq!(sim.map().river(), River::Flood);
    assert!(!crosses(&sim));
    assert!(x(&sim, own) < Fx::from_int(36), "it waits on its bank");
    wait_for(&mut sim, River::Ice, 3_000);
    assert!(crosses(&sim));
    march(&mut sim, own, 70, 24);
    for _ in 0..800 {
        sim.step();
    }
    assert!(x(&sim, own) > Fx::from_int(60));
}

#[test]
fn ice_opens_a_way_where_there_is_no_ford() {
    let mut sim = by_the_river();
    let own = put(&mut sim, 12, 70);
    wait_for(&mut sim, River::Ice, 1);
    assert!(!sim.map().passable(Cell::new(19, 35)));
    march(&mut sim, own, 66, 70);
    sim.step();
    march(&mut sim, own, 66, 70);
    let mut south = Fx::from_int(70);
    for _ in 0..700 {
        sim.step();
        south = south.min(sim.battalion(own).unwrap().position().y);
    }
    assert!(x(&sim, own) > Fx::from_int(60));
    assert!(south > Fx::from_int(65), "straight across, not by the ford");
}

#[test]
fn those_over_deep_water_are_lost_when_the_ice_breaks() {
    let mut sim = by_the_river();
    let [on_ice, on_land, at_ford] = [70, 50, 24].map(|y| put(&mut sim, 12, y));
    wait_for(&mut sim, River::Ice, 1);
    sim.step();
    for (id, east, north) in [(on_ice, 40, 70), (at_ford, 40, 24)] {
        march(&mut sim, id, east, north);
    }
    wait_for(&mut sim, River::Calm, 1);
    let full = sim.battalion(on_land).unwrap().stats().soldiers as usize;
    let count = |sim: &Sim, id| sim.battalion(id).map_or(0, |b| b.soldiers().len());
    let on_water = |sim: &Sim| {
        let soldiers = sim.battalion(on_ice).unwrap().soldiers().iter();
        let river = Fx::from_int(36)..Fx::from_int(44);
        soldiers.filter(|s| river.contains(&s.position.x)).count()
    };
    let lost = on_water(&sim);
    assert!(lost > 5, "{lost} on the ice");
    sim.step();
    assert_eq!(count(&sim, on_ice), full - lost);
    assert_eq!(count(&sim, on_land), full);
    assert_eq!(count(&sim, at_ford), full, "it is shallow there");
}

#[test]
fn a_flood_washes_those_in_a_ford_ashore() {
    let mut sim = by_the_river();
    let own = put(&mut sim, 12, 24);
    march(&mut sim, own, 40, 24);
    wait_for(&mut sim, River::Flood, 1);
    let (count, full) = health(&sim, own);
    sim.step();
    let after = health(&sim, own);
    assert_eq!(after, (count, full * Fx::HALF));
    let battalion = sim.battalion(own).unwrap();
    for soldier in battalion.soldiers() {
        assert!(sim.map().passable(Cell::containing(soldier.position)));
    }
    assert!(sim.map().passable(Cell::containing(battalion.position())));
}

#[test]
fn the_same_commands_give_the_same_river() {
    let run = || {
        let mut sim = by_the_river();
        let own = put(&mut sim, 12, 24);
        march(&mut sim, own, 40, 24);
        (0..10_000).for_each(|_| sim.step());
        sim.state_hash()
    };
    assert_eq!(run(), run());
}

#[test]
fn the_river_stays_calm_in_a_usual_match() {
    let mut sim = by_a_calm_river();
    let id = put(&mut sim, 40, 24);
    // Longer than it takes to flood and freeze with the rule.
    for _ in 0..500 * cairnhold_sim::TICKS_PER_SECOND {
        sim.step();
        assert_eq!(sim.map().river(), River::Calm);
    }
    assert!(!sim.floods());
    let battalion = sim.battalion(id).unwrap();
    let full = battalion.stats().health;
    assert!(battalion.soldiers().iter().all(|s| s.health == full));
}
