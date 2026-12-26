//! What a computer player does with an army.

use cairnhold_ai::{Ai, step};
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
        let mut players = [Ai::new(A), Ai::new(B)];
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
    let mut players = [Ai::new(A)];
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
    let mut players = [Ai::new(A)];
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
    play(&mut sim, &mut [Ai::new(A)], 45);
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
    play(&mut sim, &mut [Ai::new(A)], 50);
    assert_eq!(sim.building(post.unwrap()).unwrap().owner(), A);
}
