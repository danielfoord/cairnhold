//! The same seed and commands must give the same match.

use cairnhold_sim::{Command, Destination, GameData, PlayerId, Sim, Vec2, first_difference};

const TICKS: u64 = 2_000;

/// Plays a match and returns the state hash after every tick.
fn play(seed: u64, surrender_at: u64) -> Vec<u64> {
    let data = GameData::builtin().unwrap();
    let mut sim = Sim::new(seed);
    for (i, stats) in (0..).zip(data.battalions.values().cycle().take(6)) {
        let player = PlayerId(i as u8 % 2);
        let at = Vec2::from_ints(20 + 25 * i, 40);
        let id = sim.spawn(player, stats, at, Vec2::from_ints(0, 1));
        for leg in 0..5 {
            let to = Destination {
                at: Vec2::from_ints(150 - 20 * i, 30 + 25 * ((leg + i) % 5)),
                facing: Some(Vec2::from_ints(leg - 2, 1)),
            };
            let battalions = vec![id];
            let tick = 1 + 350 * leg as u64;
            sim.schedule(tick, player, Command::Move { battalions, to });
        }
    }
    sim.schedule(surrender_at, PlayerId(1), Command::Surrender);
    (0..TICKS)
        .map(|_| {
            sim.step();
            sim.state_hash()
        })
        .collect()
}

#[test]
fn same_seed_and_commands_give_the_same_match() {
    let difference = first_difference(&play(42, 900), &play(42, 900));
    assert_eq!(difference, None, "runs first differ at this tick");
}

#[test]
fn a_different_seed_or_command_shows_up() {
    assert_eq!(first_difference(&play(42, 900), &play(43, 900)), Some(1));
    // Waiting commands are state too, so the change shows at once.
    assert_eq!(first_difference(&play(42, 900), &play(42, 901)), Some(1));
}
