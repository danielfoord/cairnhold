//! What players see, through the public interface.

use cairnhold_sim::{
    Attack, BattalionId, BuildingId, Cell, Command, DamageType, Destination, Faction, Fx, Map,
    PlayerId, Refusal, Sim, Site, TICKS_PER_SECOND, Vec2, Visibility,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

/// 240 m each way.
fn open_ground() -> Sim {
    let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(120); 120]));
    sim.join(US, Faction::Valemark);
    sim.join(THEM, Faction::HollowCourt);
    sim
}

fn spawn(sim: &mut Sim, player: PlayerId, kind: &str, x: i32) -> BattalionId {
    let stats = sim.data().battalions[kind].clone();
    sim.spawn(
        player,
        &stats,
        Vec2::from_ints(x, 120),
        Vec2::from_ints(1, 0),
    )
}

fn found(sim: &mut Sim, player: PlayerId, kind: &str, x: i32) -> BuildingId {
    let corner = Cell::new(x, 58);
    sim.found(player, kind, Site { corner, turns: 0 }).unwrap()
}

fn go(sim: &mut Sim, player: PlayerId, id: BattalionId, x: i32) {
    let to = Destination {
        at: Vec2::from_ints(x, 120),
        facing: None,
    };
    let battalions = vec![id];
    sim.order(player, Command::Move { battalions, to });
}

fn wait(sim: &mut Sim, seconds: u32) {
    for _ in 0..seconds * TICKS_PER_SECOND {
        sim.step();
    }
}

fn at(sim: &Sim, x: i32) -> Visibility {
    sim.view(US)
        .visibility(Cell::containing(Vec2::from_ints(x, 120)))
}

#[test]
fn ground_is_hidden_then_visible_then_explored() {
    let mut sim = open_ground();
    let scout = spawn(&mut sim, US, "bridgeward", 41);
    assert_eq!(at(&sim, 80), Visibility::Visible, "40 m away");
    assert_eq!(at(&sim, 84), Visibility::Hidden);
    go(&mut sim, US, scout, 141);
    wait(&mut sim, 30);
    assert_eq!(at(&sim, 41), Visibility::Explored);
    assert_eq!(at(&sim, 141), Visibility::Visible);
    assert_eq!(at(&sim, 190), Visibility::Hidden);
}

#[test]
fn enemies_show_only_in_sight() {
    let mut sim = open_ground();
    let ours = spawn(&mut sim, US, "bridgeward", 40);
    let theirs = spawn(&mut sim, THEM, "mossbound", 160);
    let farm = found(&mut sim, THEM, "rootdelve", 90);
    let view = sim.view(US);
    assert!(view.battalion(ours).is_some());
    assert!(view.battalion(theirs).is_none() && view.building(farm).is_none());
    assert_eq!(
        (view.battalions().count(), view.buildings().count()),
        (1, 0)
    );
    assert_eq!(sim.view(THEM).battalions().count(), 1);

    sim.reveal_map(US);
    let view = sim.view(US);
    assert_eq!(
        (view.battalions().count(), view.buildings().count()),
        (2, 1)
    );
}

#[test]
fn the_unseen_cannot_be_attacked() {
    let mut sim = open_ground();
    let ours = spawn(&mut sim, US, "bridgeward", 40);
    let target = spawn(&mut sim, THEM, "mossbound", 160);
    let building = found(&mut sim, THEM, "rootdelve", 90);
    let battalions = vec![ours];
    let commands = [
        Command::Attack {
            battalions: battalions.clone(),
            target,
        },
        Command::AttackBuilding {
            battalions,
            building,
        },
    ];
    for command in commands {
        sim.order(US, command);
        sim.step();
        let ours = sim.battalion(ours).unwrap();
        assert_eq!((ours.target(), ours.besieged()), (None, None));
    }
}

#[test]
fn a_chase_ends_when_the_enemy_is_out_of_sight() {
    let mut sim = open_ground();
    let ours = spawn(&mut sim, US, "reedguard", 40);
    // Much faster.
    let target = spawn(&mut sim, THEM, "rootstag", 74);
    let battalions = vec![ours];
    sim.order(US, Command::Attack { battalions, target });
    go(&mut sim, THEM, target, 220);
    sim.step();
    assert_eq!(sim.battalion(ours).unwrap().target(), Some(target));
    wait(&mut sim, 6);
    assert_eq!(sim.battalion(ours).unwrap().target(), None);
}

#[test]
fn buildings_are_remembered_until_seen_to_be_gone() {
    let mut sim = open_ground();
    let scout = spawn(&mut sim, US, "bridgeward", 80);
    let farm = found(&mut sim, THEM, "rootdelve", 50);
    assert!(sim.view(US).building(farm).is_some());
    go(&mut sim, US, scout, 200);
    wait(&mut sim, 40);
    let damage = Fx::from_int(1000);
    let kind = DamageType::Siege;
    sim.hurt_building(farm, Attack { damage, kind });
    let remembered = |sim: &Sim| sim.view(US).building(farm).map(|b| b.is_damaged());
    assert_eq!(remembered(&sim), Some(false), "as it was");
    sim.hurt_building(farm, Attack { damage, kind });
    sim.step();
    assert!(sim.building(farm).is_none());
    assert_eq!(remembered(&sim), Some(false), "nobody has looked");
    assert_eq!(sim.view(US).buildings().count(), 1);
    go(&mut sim, US, scout, 110);
    wait(&mut sim, 30);
    assert_eq!(remembered(&sim), None);
    assert_eq!(sim.view(US).buildings().count(), 0);
}

#[test]
fn nothing_is_built_out_of_sight() {
    let mut sim = open_ground();
    spawn(&mut sim, US, "bridgeward", 40);
    spawn(&mut sim, THEM, "mossbound", 160);
    let answer = |sim: &Sim, x: i32| {
        let corner = Cell::new(x, 58);
        sim.can_build(US, "millstead", Site { corner, turns: 0 })
    };
    assert_eq!(answer(&sim, 28), Ok(()));
    // Not that soldiers are in the way, which would tell where they are.
    assert_eq!(answer(&sim, 78), Err(Refusal::OutOfSight));
}
