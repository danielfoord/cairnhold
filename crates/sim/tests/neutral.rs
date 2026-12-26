//! Outposts that change hands, and lairs with a treasure.

use cairnhold_sim::{
    Attack, BattalionId, BuildingId, Command, DamageType, Faction, Fx, Map, PlayerId, Sim, Site,
    TICKS_PER_SECOND, Vec2,
};

const A: PlayerId = PlayerId(0);
const B: PlayerId = PlayerId(1);

fn at(x: i32, y: i32) -> Vec2 {
    Vec2::from_ints(x, y)
}

/// Two players on open grass, with something of nobody's in the middle.
fn with(kind: &str) -> (Sim, BuildingId) {
    let mut sim = Sim::on_map(3, Map::from_drawing(&vec![".".repeat(80); 80]));
    sim.join(A, Faction::Valemark);
    sim.join(B, Faction::HollowCourt);
    let size = sim.data().buildings[kind].size;
    let site = Site::around(at(80, 80), size, 0);
    let id = sim.found(PlayerId::NOBODY, kind, site).unwrap();
    (sim, id)
}

fn spawn(sim: &mut Sim, owner: PlayerId, kind: &str, x: i32, y: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(owner, &stats, at(x, y), at(0, 1))
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn owner(sim: &Sim, id: BuildingId) -> PlayerId {
    sim.building(id).unwrap().owner()
}

fn knock_down(sim: &mut Sim, id: BuildingId) {
    let attack = Attack {
        damage: Fx::from_int(20_000),
        kind: DamageType::Siege,
    };
    sim.hurt_building(id, attack);
    sim.step();
}

#[test]
fn an_outpost_goes_to_whoever_holds_the_ground() {
    let (mut sim, post) = with("toll_post");
    let limit = sim.command_points(A).allowed;
    spawn(&mut sim, A, "bridgeward", 80, 70);
    wait(&mut sim, 5);
    let (by, part) = sim.building(post).unwrap().taken_by().unwrap();
    assert_eq!(by, A);
    assert!(
        part > Fx::ratio(4, 10) && part < Fx::ratio(6, 10),
        "{part:?}"
    );
    assert_eq!(owner(&sim, post), PlayerId::NOBODY);
    wait(&mut sim, 6);
    assert_eq!(owner(&sim, post), A);
    assert_eq!(sim.building(post).unwrap().taken_by(), None);
    assert_eq!(sim.command_points(A).allowed, limit + 25);
}

#[test]
fn an_outpost_pays_its_owner_only() {
    let (mut sim, post) = with("toll_post");
    let before = (sim.money(A), sim.money(B));
    wait(&mut sim, 25);
    assert_eq!((sim.money(A), sim.money(B)), before, "it is nobody's");
    spawn(&mut sim, A, "bridgeward", 80, 70);
    wait(&mut sim, 11);
    assert_eq!(owner(&sim, post), A);
    let before = (sim.money(A), sim.money(B));
    wait(&mut sim, 20);
    assert_eq!((sim.money(A), sim.money(B)), (before.0 + 120, before.1));
}

#[test]
fn an_outpost_changes_hands_only_when_its_owner_is_gone() {
    let (mut sim, post) = with("toll_post");
    let guards = spawn(&mut sim, A, "bridgeward", 80, 70);
    wait(&mut sim, 11);
    assert_eq!(owner(&sim, post), A);
    spawn(&mut sim, B, "burrcaster", 80, 90);
    sim.step();
    assert_eq!(sim.building(post).unwrap().taken_by(), None);
    let battalions = vec![guards];
    let to = cairnhold_sim::Destination {
        at: at(20, 20),
        facing: None,
    };
    sim.order(A, Command::Move { battalions, to });
    wait(&mut sim, 30);
    assert_eq!(owner(&sim, post), B);
}

#[test]
fn leaving_early_gives_an_outpost_up() {
    let (mut sim, post) = with("toll_post");
    let scouts = spawn(&mut sim, A, "bridgeward", 80, 70);
    wait(&mut sim, 6);
    let to = cairnhold_sim::Destination {
        at: at(80, 20),
        facing: None,
    };
    let battalions = vec![scouts];
    sim.order(A, Command::Move { battalions, to });
    wait(&mut sim, 15);
    assert_eq!(sim.building(post).unwrap().taken_by(), None);
    assert_eq!(owner(&sim, post), PlayerId::NOBODY);
}

#[test]
fn engines_cannot_take_an_outpost() {
    let (mut sim, post) = with("toll_post");
    let crewed = sim.data().battalions.iter().find(|(_, b)| b.crewed);
    let kind = crewed.unwrap().0.clone();
    spawn(&mut sim, A, &kind, 80, 70);
    wait(&mut sim, 15);
    assert_eq!(owner(&sim, post), PlayerId::NOBODY);
}

#[test]
fn a_fallen_outpost_goes_up_again_for_anyone() {
    let (mut sim, post) = with("toll_post");
    knock_down(&mut sim, post);
    assert!(
        sim.building(post).unwrap().is_finished(),
        "nobody's: unhurt"
    );
    let first = spawn(&mut sim, A, "bridgeward", 80, 70);
    wait(&mut sim, 11);
    assert_eq!(owner(&sim, post), A);
    let to = cairnhold_sim::Destination {
        at: at(20, 20),
        facing: None,
    };
    let battalions = vec![first];
    sim.order(A, Command::Move { battalions, to });
    wait(&mut sim, 20);
    knock_down(&mut sim, post);
    let ruin = sim.building(post).unwrap();
    assert_eq!(ruin.owner(), PlayerId::NOBODY);
    assert!(!ruin.is_finished());
    // It can't be taken until it is up.
    spawn(&mut sim, B, "mossbound", 80, 70);
    wait(&mut sim, 38);
    assert_eq!(owner(&sim, post), PlayerId::NOBODY);
    wait(&mut sim, 14);
    assert_eq!(owner(&sim, post), B);
}

#[test]
fn a_lair_has_guards_who_fight_and_are_replaced() {
    let (mut sim, _) = with("reaver_camp");
    sim.step();
    let guards = sim.battalions()[0].clone();
    assert_eq!(guards.owner(), PlayerId::NOBODY);
    assert_eq!(guards.soldiers().len(), 7);
    let post = guards.position();
    let count = |sim: &Sim| sim.battalion(guards.id()).map_or(0, |b| b.soldiers().len());
    let visitors = spawn(&mut sim, A, "bridgeward", 80, 62);
    let before = sim.battalion(visitors).unwrap().soldiers().len();
    wait(&mut sim, 10);
    let left = sim.battalion(visitors).map_or(0, |b| b.soldiers().len());
    assert!(left < before, "they were attacked");
    assert!(count(&sim) < 7, "and fought back");
    // The guards get someone back for every 30 seconds without a fight.
    let mut sim = with("reaver_camp").0;
    sim.step();
    let id = sim.battalions()[0].id();
    let attack = Attack {
        damage: Fx::from_int(5000),
        kind: DamageType::Hero,
    };
    for slot in 0..3 {
        sim.hurt(id, slot, attack);
    }
    sim.step();
    assert_eq!(sim.battalion(id).unwrap().soldiers().len(), 4);
    wait(&mut sim, 31);
    assert_eq!(sim.battalion(id).unwrap().soldiers().len(), 5);
    wait(&mut sim, 60);
    let whole = sim.battalion(id).unwrap();
    assert_eq!(whole.soldiers().len(), 7);
    assert!((whole.position() - post).length() < Fx::from_int(4));
}

#[test]
fn a_fallen_lair_leaves_a_treasure_for_whoever_takes_it() {
    let (mut sim, lair) = with("reaver_camp");
    sim.step();
    knock_down(&mut sim, lair);
    assert!(sim.building(lair).is_none());
    assert_eq!(sim.chests().len(), 4);
    let guards = sim.battalions()[0].id();
    wait(&mut sim, 5);
    assert_eq!(sim.chests().len(), 4, "its guards leave it");
    let attack = Attack {
        damage: Fx::from_int(5000),
        kind: DamageType::Hero,
    };
    for slot in 0..7 {
        sim.hurt(guards, slot, attack);
    }
    let before = (sim.money(A), sim.money(B));
    let finders = spawn(&mut sim, B, "mossbound", 80, 66);
    for chest in sim.chests().to_vec() {
        let to = cairnhold_sim::Destination {
            at: chest.at,
            facing: None,
        };
        let battalions = vec![finders];
        sim.order(B, Command::Move { battalions, to });
        wait(&mut sim, 8);
    }
    assert!(sim.chests().is_empty());
    assert_eq!((sim.money(A), sim.money(B)), (before.0, before.1 + 200));
    // No guards come back without a lair.
    wait(&mut sim, 60);
    assert!(sim.battalions().iter().all(|b| b.owner() == B));
}

#[test]
fn players_can_build_beside_an_outpost_but_cannot_build_one() {
    let (mut sim, post) = with("toll_post");
    sim.reveal_map(A);
    let size = sim.data().buildings["millstead"].size;
    let site = Site::around(at(94, 80), size, 0);
    assert_eq!(sim.can_build(A, "millstead", site), Ok(()));
    assert!(sim.can_build(A, "toll_post", site).is_err());
    let battalions = vec![spawn(&mut sim, A, "bridgeward", 80, 50)];
    let building = post;
    sim.order(
        A,
        Command::AttackBuilding {
            battalions,
            building,
        },
    );
    sim.step();
    assert_eq!(sim.battalions()[0].besieged(), None, "it is only taken");
}
