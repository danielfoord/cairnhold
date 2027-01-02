//! What a computer player does with an army.

use cairnhold_ai::{Ai, Skill, step};
use cairnhold_sim::{
    BattalionId, Cell, Faction, Fx, Map, PlayerId, Sim, TICKS_PER_SECOND, Vec2, View,
};

const A: PlayerId = PlayerId(0);
const B: PlayerId = PlayerId(1);

fn at(x: i32, y: i32) -> Vec2 {
    Vec2::from_ints(x, y)
}

/// Open grass, with both fortresses where they are in the valley.
fn field() -> Sim {
    field_of([Faction::Valemark, Faction::HollowCourt])
}

fn field_of(factions: [Faction; 2]) -> Sim {
    let row = ".".repeat(188);
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![row.as_str(); 156]));
    sim.settle(A, factions[0]);
    sim.settle(B, factions[1]);
    sim
}

fn spawn(sim: &mut Sim, owner: PlayerId, kind: &str, x: i32, y: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(owner, &stats, at(x, y), at(0, 1))
}

fn army(sim: &mut Sim, owner: PlayerId, kind: &str, count: i32, x: i32, y: i32) {
    for i in 0..count {
        spawn(sim, owner, kind, x + i % 4 * 13, y + i / 4 * 10);
    }
}

fn play(sim: &mut Sim, players: &mut [Ai], seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        step(sim, players);
    }
}

fn home(view: View) -> Vec2 {
    let me = view.player();
    let mut own = view.buildings().filter(|b| b.owner() == me);
    own.find(|b| b.stats().haven).unwrap().position()
}

#[test]
fn a_match_reaches_a_result() {
    for factions in [
        [Faction::Valemark, Faction::HollowCourt],
        [Faction::Valemark; 2],
    ] {
        let mut sim = Sim::skirmish(1, factions);
        let mut players = [Ai::new(A, Skill::Hard), Ai::new(B, Skill::Hard)];
        let fortresses = |sim: &Sim| {
            let all = sim.buildings().iter();
            all.filter(|b| b.stats().haven).count()
        };
        for _ in 0..25 {
            play(&mut sim, &mut players, 60);
            if fortresses(&sim) < 2 {
                break;
            }
        }
        assert!(fortresses(&sim) < 2, "{factions:?}");
    }
}

#[test]
fn it_breaks_through_walls() {
    let mut sim = field_of([Faction::HollowCourt, Faction::Valemark]);
    // Only engines and giants can.
    army(&mut sim, A, "stonebough", 4, 110, 180);
    // All around the enemy's fortress, without a gate.
    let corners = [(26, 113), (54, 113), (54, 139), (26, 139), (26, 113)];
    let corners = corners.map(|(x, y)| Cell::new(x, y));
    for ends in corners.windows(2) {
        sim.found_wall(B, "wall", ends[0], ends[1]);
    }
    let inside = home(sim.view(B)) + at(0, 18);
    let is_open = |sim: &Sim| sim.map().for_player(A).connects(at(124, 200), inside);
    assert!(!is_open(&sim));
    let mut players = [Ai::new(A, Skill::Hard)];
    for _ in 0..8 {
        play(&mut sim, &mut players, 30);
        if is_open(&sim) {
            return;
        }
    }
    panic!("the walls still stand");
}

#[test]
fn it_runs_from_an_army_that_is_much_larger() {
    let mut sim = field();
    army(&mut sim, A, "bridgeward", 5, 120, 80);
    army(&mut sim, B, "thornhedge", 14, 104, 112);
    let start = home(sim.view(A));
    let mut players = [Ai::new(A, Skill::Hard)];
    let distance = |sim: &Sim| {
        let own = sim.battalions().iter().filter(|b| b.owner() == A);
        let all: Vec<_> = own.map(|b| (b.position() - start).length()).collect();
        all.into_iter().max()
    };
    play(&mut sim, &mut players, 25);
    let farthest = distance(&sim).unwrap();
    assert!(farthest < Fx::from_int(75), "{farthest:?}");
}

#[test]
fn it_meets_enemies_at_its_farms() {
    let mut sim = field();
    let site = sim.nearest_site(A, "millstead", at(100, 30), 0);
    let farm = sim.found(A, "millstead", site.unwrap()).unwrap();
    army(&mut sim, A, "bridgeward", 3, 130, 50);
    let raiders = spawn(&mut sim, B, "mossbound", 90, 30);
    play(&mut sim, &mut [Ai::new(A, Skill::Hard)], 45);
    let farm = sim.building(farm).unwrap().position();
    let far = |at: Vec2| (at - farm).length() > Fx::from_int(50);
    // They may have rallied since, but somewhere else.
    let left = sim.battalion(raiders);
    assert!(left.is_none_or(|b| b.soldiers().len() < 10 && far(b.position())));
}

#[test]
fn it_takes_outposts() {
    let mut sim = field();
    let site = sim.nearest_site(PlayerId::NOBODY, "toll_post", at(100, 40), 0);
    let post = sim.found(PlayerId::NOBODY, "toll_post", site.unwrap());
    army(&mut sim, A, "bridgeward", 3, 130, 50);
    play(&mut sim, &mut [Ai::new(A, Skill::Hard)], 50);
    assert_eq!(sim.building(post.unwrap()).unwrap().owner(), A);
}

#[test]
fn it_uses_the_weapons_that_suit_the_enemy() {
    for (enemy, bows) in [("reedguard", true), ("bridgeward", false)] {
        let mut sim = field();
        let riders = spawn(&mut sim, B, "rootstag", 90, 96);
        let moss = spawn(&mut sim, B, "mossbound", 100, 96);
        spawn(&mut sim, A, enemy, 95, 106);
        play(&mut sim, &mut [Ai::new(B, Skill::Hard)], 2);
        assert_eq!(
            sim.battalion(riders).unwrap().has_bow_out(),
            bows,
            "{enemy}"
        );
        assert_eq!(sim.battalion(moss).unwrap().can_poison(), Some(false));
    }
}

#[test]
fn new_battalions_wait_until_they_can_follow_together() {
    let mut sim = field();
    let mut players = [Ai::new(A, Skill::Hard)];
    army(&mut sim, A, "bridgeward", 9, 80, 80);
    play(&mut sim, &mut players, 12);
    let start = home(sim.view(A));
    let far = |sim: &Sim, id| {
        (sim.battalion(id).unwrap().position() - start)
            .length()
            .to_f32()
    };
    let (x, y) = (start.x.to_f32() as i32, start.y.to_f32() as i32);
    let first = spawn(&mut sim, A, "bridgeward", x + 25, y + 20);
    play(&mut sim, &mut players, 8);
    assert!(
        far(&sim, first) < 60.0,
        "went alone, {} m",
        far(&sim, first)
    );
    for i in 0..4 {
        spawn(&mut sim, A, "bridgeward", x - 15 + 13 * i, y + 34);
    }
    play(&mut sim, &mut players, 18);
    assert!(
        far(&sim, first) > 60.0,
        "still there, {} m",
        far(&sim, first)
    );
}

/// A hard player with a hero who has every level.
fn with_hero(hero: &str, faction: Faction) -> (Sim, BattalionId) {
    let mut sim = field_of([faction, Faction::Valemark]);
    let mut stats = sim.data().battalions[hero].clone();
    // It starts with all that the last level needs.
    for level in &mut stats.levels {
        level.experience = Fx::ZERO;
    }
    let hero = sim.spawn(A, &stats, at(100, 100), at(0, 1));
    (sim, hero)
}

#[test]
fn heroes_use_what_they_can() {
    for (hero, faction, ability, enemies) in [
        ("aldric_fenn", Faction::Valemark, "River Horn", true),
        ("aldric_fenn", Faction::Valemark, "Drill", false),
        (
            "antler_regent",
            Faction::HollowCourt,
            "Grasping Roots",
            true,
        ),
        ("antler_regent", Faction::HollowCourt, "Raise Barrow", false),
    ] {
        for (skill, uses) in [(Skill::Hard, true), (Skill::Easy, false)] {
            let (mut sim, hero) = with_hero(hero, faction);
            let friend = if faction == Faction::Valemark {
                "bridgeward"
            } else {
                "mossbound"
            };
            // They stand 14 m apart, five to a row, and Drill reaches 15 m. So it takes a
            // second row to have three of them near the hero.
            army(&mut sim, A, friend, 5, 88, 92);
            if enemies {
                spawn(&mut sim, B, "bridgeward", 100, 107);
            }
            // Without enemies, they first walk to where they stand together.
            let seconds = if enemies { 7 } else { 45 };
            play(&mut sim, &mut [Ai::new(A, skill)], seconds);
            let left = sim.battalion(hero).unwrap().ready_in(ability);
            assert_eq!(left > Fx::ZERO, uses, "{ability}, {skill:?}");
        }
    }
}

#[test]
fn it_chooses_powers_and_uses_them_where_they_help() {
    let mut sim = field();
    let mut players = [Ai::new(A, Skill::Hard)];
    play(&mut sim, &mut players, 2);
    assert_eq!(sim.points(A), 0, "the first points are spent");
    sim.grant_points(A, 100);
    play(&mut sim, &mut players, 8);
    assert!(sim.has_power(A, "ford_riders") && sim.has_power(A, "broken_weir"));
    // With nobody in sight, there is nothing to use them on.
    assert_eq!(sim.power_ready_in(A, "arrow_rain"), Fx::ZERO);
    let own = |sim: &Sim| sim.battalions().iter().filter(|b| b.owner() == A).count();
    let before = own(&sim);
    army(&mut sim, A, "bridgeward", 2, 90, 90);
    army(&mut sim, B, "thornhedge", 8, 80, 104);
    play(&mut sim, &mut players, 3);
    assert!(sim.power_ready_in(A, "arrow_rain") > Fx::ZERO);
    assert!(sim.power_ready_in(A, "ford_riders") > Fx::ZERO);
    assert!(own(&sim) >= before + 5, "{} battalions", own(&sim));
}

#[test]
fn those_who_swarm_wait_close_together() {
    let mut sim = field();
    let start = home(sim.view(B));
    let (x, y) = (start.x.floor(), start.y.floor());
    army(&mut sim, B, "mossbound", 6, x - 60, y - 40);
    let mut players = [Ai::new(B, Skill::Hard)];
    play(&mut sim, &mut players, 25);
    let own = sim.battalions().iter().filter(|b| b.owner() == B);
    let swarming = own.filter(|b| b.swarming().is_some()).count();
    assert!(swarming >= 5, "{swarming} battalions swarm");
}

#[test]
fn archers_shoot_poison_at_those_they_fight() {
    let mut sim = field();
    let home = home(sim.view(B));
    let (x, y) = (home.x.floor(), home.y.floor());
    let archers = spawn(&mut sim, B, "burrcaster", x + 30, y);
    let enemy = spawn(&mut sim, A, "bridgeward", x + 60, y);
    let mut players = [Ai::new(B, Skill::Hard)];
    let sick = |sim: &Sim| {
        let enemy = sim.battalion(enemy);
        enemy.is_none_or(|b| b.soldiers().iter().any(|s| s.is_poisoned()))
    };
    let mut seconds = 0;
    while !sick(&sim) {
        play(&mut sim, &mut players, 1);
        seconds += 1;
        assert!(seconds < 40, "never did");
    }
    let archers = sim.battalion(archers).unwrap();
    assert_eq!(archers.can_shoot_poison(), Some(false));
}
