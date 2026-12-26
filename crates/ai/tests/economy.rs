//! How a computer player grows.

use cairnhold_ai::{Ai, Skill, step};
use cairnhold_sim::{Faction, PlayerId, Sim, TICKS_PER_SECOND, Vec2};

const A: PlayerId = PlayerId(0);
const B: PlayerId = PlayerId(1);
const SIDES: [Faction; 2] = [Faction::Valemark, Faction::HollowCourt];

fn play(sim: &mut Sim, players: &mut [Ai], seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        step(sim, players);
    }
}

fn farms(sim: &Sim, id: PlayerId) -> usize {
    let own = sim.buildings().iter().filter(|b| b.owner() == id);
    own.filter(|b| b.stats().income.is_some()).count()
}

fn battalions(sim: &Sim, id: PlayerId) -> usize {
    let own = sim.battalions().iter().filter(|b| b.owner() == id);
    own.filter(|b| !b.is_builder()).count()
}

#[test]
fn both_factions_build_farms_and_an_army() {
    // One at a time, as two would fight.
    for id in [A, B] {
        let mut sim = Sim::skirmish(1, SIDES);
        let mut players = [Ai::new(id, Skill::Hard)];
        play(&mut sim, &mut players, 90);
        let early = (farms(&sim, id), battalions(&sim, id));
        play(&mut sim, &mut players, 270);
        let now = (farms(&sim, id), battalions(&sim, id));
        assert!(early.0 >= 2, "{id:?} has farms soon: {early:?}");
        assert!(now.0 > early.0 && now.1 > early.1, "{early:?} to {now:?}");
        assert!(now.1 >= 5, "{id:?}: {now:?}");
        let halls = sim.buildings().iter().filter(|b| b.owner() == id);
        let halls = halls.filter(|b| !b.stats().trains.is_empty()).count();
        assert!(halls >= 3, "{id:?} has {halls}");
    }
}

#[test]
fn a_match_goes_the_same_way_every_time() {
    let hash = || {
        let mut sim = Sim::skirmish(5, SIDES);
        play(
            &mut sim,
            &mut [Ai::new(A, Skill::Hard), Ai::new(B, Skill::Hard)],
            420,
        );
        sim.state_hash()
    };
    assert_eq!(hash(), hash());
}

#[test]
fn it_does_not_act_on_what_it_cannot_see() {
    // What the enemy has is in other places, all of them out of its sight.
    let with = |farm: (i32, i32), army: (i32, i32)| {
        let mut sim = Sim::skirmish(1, SIDES);
        let stats = sim.data().battalions["thornhedge"].clone();
        let at = |(x, y)| Vec2::from_ints(x, y);
        let guards = sim.spawn(B, &stats, at(army), Vec2::from_ints(0, -1));
        let site = sim.nearest_site(B, "rootdelve", at(farm), 0);
        let farm = sim.found(B, "rootdelve", site.unwrap()).unwrap();
        let view = sim.view(A);
        assert!(view.building(farm).is_none() && view.battalion(guards).is_none());
        sim
    };
    let mut sim = with((150, 160), (30, 180));
    let mut other = with((30, 150), (100, 170));
    let (mut one, mut two) = (Ai::new(A, Skill::Hard), Ai::new(A, Skill::Hard));
    for _ in 0..40 * TICKS_PER_SECOND {
        let orders = one.think(sim.view(A));
        assert_eq!(orders, two.think(other.view(A)), "at {}", sim.tick());
        for command in orders {
            sim.order(A, command.clone());
            other.order(A, command);
        }
        sim.step();
        other.step();
    }
}

#[test]
fn it_works_with_what_is_left_of_its_base() {
    let mut sim = Sim::skirmish(1, SIDES);
    let mut players = [Ai::new(A, Skill::Hard)];
    play(&mut sim, &mut players, 100);
    let fortress = sim.buildings().iter().find(|b| b.owner() == A).unwrap();
    assert!(fortress.stats().haven);
    let attack = cairnhold_sim::Attack {
        damage: cairnhold_sim::Fx::from_int(30_000),
        kind: cairnhold_sim::DamageType::Siege,
    };
    let id = fortress.id();
    sim.hurt_building(id, attack);
    let before = battalions(&sim, A);
    play(&mut sim, &mut players, 100);
    assert!(sim.building(id).is_none());
    assert!(battalions(&sim, A) > before, "still trains");
}

#[test]
fn it_buys_the_levels_that_its_battalions_need() {
    let mut sim = Sim::skirmish(1, SIDES);
    sim.grant(B, 20_000);
    let mut players = [Ai::new(B, Skill::Medium)];
    let trains = |sim: &Sim, kind: &str| {
        let name = &sim.data().battalions[kind].name;
        let mut own = sim.battalions().iter().filter(|b| b.owner() == B);
        own.any(|b| &b.stats().name == name)
    };
    // Levels 2, 2 and 3 of two halls.
    let kinds = ["rootstag", "thornhedge", "stonebough"];
    for _ in 0..60 {
        play(&mut sim, &mut players, 10);
        if kinds.iter().all(|kind| trains(&sim, kind)) {
            return;
        }
    }
    panic!("{:?}", kinds.map(|kind| trains(&sim, kind)));
}

#[test]
fn it_has_farms_and_a_hall_before_its_hero() {
    for faction in [Faction::Valemark, Faction::HollowCourt] {
        for skill in Skill::ALL {
            let mut sim = Sim::skirmish(0, [faction; 2]);
            let id = PlayerId(0);
            play(&mut sim, &mut [Ai::new(id, skill)], 90);
            let trains = |b: &&cairnhold_sim::Building| {
                b.owner() == id && !b.stats().haven && !b.stats().trains.is_empty()
            };
            let least = if skill == Skill::Easy { 1 } else { 2 };
            assert!(farms(&sim, id) >= least, "{faction:?} {skill:?}");
            assert!(
                sim.buildings().iter().any(|b| trains(&b)),
                "{faction:?} {skill:?}"
            );
            assert!(
                !sim.battalions()
                    .iter()
                    .any(|b| b.owner() == id && b.is_hero())
            );
        }
    }
}

#[test]
fn it_opens_more_halls_for_those_who_swarm() {
    let mut sim = Sim::skirmish(1, [Faction::Valemark, Faction::HollowCourt]);
    let mut players = [0, 1].map(|id| Ai::new(PlayerId(id), Skill::Hard));
    play(&mut sim, &mut players, 180);
    let own = sim.buildings().iter().filter(|b| b.owner() == PlayerId(1));
    let dens = own.filter(|b| b.stats().trains.iter().any(|kind| kind == "mossbound"));
    let dens = dens.filter(|b| !b.stats().haven).count();
    assert!(dens >= 2, "{dens} halls train Mossbound");
}

#[test]
fn it_replaces_builders_and_finishes_what_they_began() {
    let mut sim = Sim::skirmish(1, SIDES);
    let mut players = [Ai::new(A, Skill::Hard)];
    let builders = |sim: &Sim| {
        let own = sim.battalions().iter().filter(|b| b.owner() == A);
        let own = own.filter(|b| b.is_builder());
        own.map(cairnhold_sim::Battalion::id).collect::<Vec<_>>()
    };
    play(&mut sim, &mut players, 15);
    let first = builders(&sim);
    let begun = sim.buildings().iter().filter(|b| b.owner() == A);
    let begun = begun.filter(|b| !b.is_finished()).map(|b| b.id());
    let begun: Vec<_> = begun.collect();
    assert_eq!((first.len(), begun.len()), (2, 2));
    for &id in &first {
        let attack = cairnhold_sim::Attack {
            damage: cairnhold_sim::Fx::from_int(10_000),
            kind: cairnhold_sim::DamageType::Blade,
        };
        sim.hurt(id, 0, attack);
    }
    play(&mut sim, &mut players, 150);
    let now = builders(&sim);
    assert_eq!(now.len(), 2);
    assert!(first.iter().all(|id| !now.contains(id)));
    for id in begun {
        assert!(sim.building(id).unwrap().is_finished());
    }
}

/// Plays with plenty of money, against nobody, until everything is researched.
fn researches_everything(faction: Faction) {
    let mut sim = Sim::skirmish(1, [faction; 2]);
    sim.grant(A, 60_000);
    let mut players = [Ai::new(A, Skill::Hard)];
    let all = sim.data().upgrades.values();
    let all = all.filter(|upgrade| upgrade.faction == faction).count();
    let known = |sim: &Sim| {
        let upgrades = sim.data().upgrades.keys();
        upgrades.filter(|upgrade| sim.knows(A, upgrade)).count()
    };
    assert!(all > 0);
    let mut minutes = 0;
    while known(&sim) < all {
        play(&mut sim, &mut players, 60);
        minutes += 1;
        assert!(minutes < 20, "{} of {all}", known(&sim));
    }
}

#[test]
fn the_valemark_builds_what_it_needs_for_upgrades() {
    researches_everything(Faction::Valemark);
}

#[test]
fn the_court_builds_what_it_needs_for_upgrades() {
    researches_everything(Faction::HollowCourt);
}

#[test]
fn most_of_a_swarming_army_swarms() {
    let mut sim = Sim::skirmish(1, SIDES);
    let mut players = [Ai::new(A, Skill::Hard), Ai::new(B, Skill::Hard)];
    play(&mut sim, &mut players, 240);
    let own = sim.battalions().iter().filter(|b| b.owner() == B);
    let army: Vec<_> = own.filter(|b| !b.is_builder() && !b.is_hero()).collect();
    let swarm = army.iter().filter(|b| b.stats().swarm.is_some()).count();
    assert!(swarm * 3 >= army.len() * 2, "{swarm} of {}", army.len());
}
