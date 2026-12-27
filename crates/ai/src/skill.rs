//! How well a computer player plays. All levels follow the same rules and get the same
//! money, health and damage: they only decide differently.

use serde::{Deserialize, Serialize};

use crate::economy::Goal;

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum Skill {
    Easy,
    #[default]
    Medium,
    Hard,
}

/// What sets a level apart.
pub(crate) struct Habits {
    /// Seconds between decisions.
    pub every: u64,
    pub plan: &'static [Goal],
    /// What a side whose soldiers swarm does instead.
    pub swarm_plan: &'static [Goal],
    /// The strength that the first attack needs, in what battalions cost.
    pub first_attack: i64,
    /// Whether it compares armies before it fights, and runs from much larger ones.
    pub weighs: bool,
    /// Whether worn-out battalions go home for new soldiers.
    pub rests: bool,
    /// Whether it trains what is good against the enemies it has seen.
    pub counters: bool,
    /// Whether it buys researched upgrades for its battalions.
    pub equips: bool,
    /// Whether it opens more halls when money is left over.
    pub expands: bool,
    /// Whether its heroes and powers do more than fight.
    pub uses_powers: bool,
}

impl Skill {
    pub const ALL: [Self; 3] = [Self::Easy, Self::Medium, Self::Hard];

    /// The name that `parse` takes.
    pub fn name(self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Medium => "medium",
            Self::Hard => "hard",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|level| level.name() == name)
    }

    pub(crate) fn habits(self) -> Habits {
        match self {
            Self::Easy => Habits {
                every: 6,
                plan: &EASY,
                swarm_plan: &EASY,
                first_attack: 1500,
                weighs: false,
                rests: false,
                counters: false,
                equips: false,
                expands: false,
                uses_powers: false,
            },
            Self::Medium => Habits {
                every: 3,
                plan: &MEDIUM,
                swarm_plan: &MEDIUM,
                first_attack: 1500,
                weighs: true,
                rests: false,
                counters: false,
                equips: false,
                expands: true,
                uses_powers: true,
            },
            Self::Hard => Habits {
                every: 1,
                plan: &HARD,
                swarm_plan: &HARD_SWARM,
                first_attack: 1500,
                weighs: true,
                rests: true,
                counters: true,
                equips: true,
                expands: true,
                uses_powers: true,
            },
        }
    }
}

/// Few farms, a small army and no hero.
const EASY: [Goal; 10] = [
    Goal::Builders(2),
    Goal::Farms(1),
    Goal::Halls(1),
    Goal::Army(3),
    Goal::Farms(3),
    Goal::Army(4),
    Goal::Halls(2),
    Goal::Farms(5),
    Goal::Army(6),
    Goal::Engines(1),
];

/// Everything, but in its own time.
const MEDIUM: [Goal; 16] = [
    Goal::Builders(2),
    Goal::Farms(2),
    Goal::Halls(1),
    Goal::Army(3),
    Goal::Farms(3),
    Goal::Halls(2),
    Goal::Army(5),
    Goal::Farms(5),
    Goal::Halls(3),
    Goal::Army(7),
    Goal::Hero,
    Goal::Farms(7),
    Goal::Halls(4),
    Goal::Engines(1),
    Goal::Army(10),
    Goal::Farms(10),
];

/// Land first, and then all that money can buy.
const HARD: [Goal; 23] = [
    Goal::Builders(2),
    Goal::Farms(2),
    Goal::Halls(1),
    Goal::Army(3),
    Goal::Farms(4),
    Goal::Halls(2),
    Goal::Army(5),
    Goal::Farms(6),
    Goal::Army(7),
    Goal::Halls(3),
    Goal::Farms(8),
    Goal::Hero,
    Goal::Halls(4),
    Goal::Engines(1),
    Goal::Army(10),
    Goal::Research(1),
    Goal::Farms(10),
    Goal::Research(2),
    Goal::Engines(2),
    Goal::Army(16),
    Goal::Research(3),
    Goal::Farms(16),
    Goal::Research(4),
];

/// The same for a side whose soldiers swarm. They are cheap and take a hall's time, so
/// it opens many of one kind before others, and their hero comes early.
const HARD_SWARM: [Goal; 22] = [
    Goal::Builders(2),
    Goal::Farms(3),
    Goal::Halls(1),
    Goal::Army(3),
    Goal::Farms(5),
    Goal::Dens(3),
    Goal::Army(6),
    Goal::Hero,
    Goal::Dens(4),
    Goal::Army(9),
    Goal::Farms(8),
    Goal::Dens(6),
    Goal::Army(14),
    Goal::Farms(10),
    Goal::Research(1),
    Goal::Army(18),
    Goal::Halls(3),
    Goal::Engines(1),
    Goal::Research(3),
    Goal::Army(22),
    Goal::Farms(16),
    Goal::Research(4),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skills_have_names() {
        for level in Skill::ALL {
            assert_eq!(Skill::parse(level.name()), Some(level));
        }
        assert_eq!(Skill::parse("impossible"), None);
    }
}
