//! The same seed and commands must give the same match.

use cairnhold_sim::{Command, PlayerId, Sim, first_difference};

const TICKS: u64 = 2_000;

/// Plays a match and returns the state hash after every tick.
fn play(seed: u64, surrender_at: u64) -> Vec<u64> {
    let mut sim = Sim::new(seed);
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
