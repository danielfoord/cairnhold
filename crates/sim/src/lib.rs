//! The rules of Cairnhold, with no rendering, input or clock.
//!
//! This crate must stay deterministic: the same seed and commands always give
//! the same state. It therefore doesn't depend on Bevy.

/// Simulation steps per second of game time.
pub const TICKS_PER_SECOND: u32 = 20;

/// A running match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sim {
    seed: u64,
    tick: u64,
}

impl Sim {
    pub fn new(seed: u64) -> Self {
        Self { seed, tick: 0 }
    }

    /// Advances the match by one tick.
    pub fn step(&mut self) {
        self.tick += 1;
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Ticks played so far.
    pub fn tick(&self) -> u64 {
        self.tick
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_advances_one_tick() {
        let mut sim = Sim::new(7);
        sim.step();
        assert_eq!((sim.seed(), sim.tick()), (7, 1));
    }
}
