//! The limits of a match, and how much of them each player uses.

use serde::Deserialize;

use crate::{Building, Cycle, DataError, PlayerId, Sim};

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rules {
    pub starting_money: u32,
    /// What each farm earns, in percent, when a player has 1, 2, 3 and so on. The last is
    /// for all numbers above.
    pub farms: Vec<u32>,
    /// What each player may use without any buildings.
    pub command_points: u32,
    /// What nobody may go beyond, whatever they build.
    pub most_command_points: u32,
    pub river: Cycle,
    /// Points for powers that each player has at first.
    pub starting_points: u32,
    /// How much experience in battle earns a point. A battalion destroyed is 100.
    pub point_every: u32,
}

impl Rules {
    /// The rules that ship with the game.
    pub fn builtin() -> Result<Self, DataError> {
        Self::parse("rules.ron", include_str!("../../../data/rules.ron"))
    }

    /// Reads rules from text. `file` is only used in errors.
    pub fn parse(file: &str, text: &str) -> Result<Self, DataError> {
        let error = |problem: String| DataError {
            file: file.into(),
            problem,
        };
        let rules: Self = ron::from_str(text).map_err(|e| error(e.to_string()))?;
        if rules.command_points > rules.most_command_points {
            let problem = "command_points must be at most most_command_points";
            return Err(error(problem.into()));
        }
        if !rules.river.is_valid() {
            let problem = "each state of the river must last longer than its warning";
            return Err(error(problem.into()));
        }
        if rules.farms.is_empty() {
            return Err(error("farms must have a percentage".into()));
        }
        if rules.point_every == 0 {
            return Err(error("point_every must be above 0".into()));
        }
        Ok(rules)
    }
}

/// How large a player's army is, and how large it may be.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommandPoints {
    pub used: u32,
    pub allowed: u32,
}

impl CommandPoints {
    /// Whether something that needs this many still fits.
    pub fn fits(&self, points: u32) -> bool {
        self.used + points <= self.allowed
    }
}

impl Sim {
    /// Battalions in training count too.
    pub fn command_points(&self, player: PlayerId) -> CommandPoints {
        let rules = &self.data.rules;
        let finished = self
            .buildings
            .iter()
            .filter(|b| b.owner == player && b.is_finished());
        let bonus: u32 = finished.map(Building::gives_points).sum();
        CommandPoints {
            used: self.fielded(player) + self.in_training(player),
            allowed: (rules.command_points + bonus).min(rules.most_command_points),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_rules_are_refused() {
        let problem = |points: u32, ice: u32| {
            let river = format!("(calm: 60, flood: 40, ice: {ice}, warning: 30)");
            let text = format!(
                "(starting_money: 1, farms: [100], command_points: {points}, most_command_points: 10, \
                 river: {river}, starting_points: 5, point_every: 1)"
            );
            Rules::parse("test.ron", &text).map_err(|error| error.to_string())
        };
        assert!(problem(10, 40).is_ok());
        let expected = "test.ron: command_points must be at most most_command_points";
        assert_eq!(problem(20, 40).unwrap_err(), expected);
        let expected = "test.ron: each state of the river must last longer than its warning";
        assert_eq!(problem(10, 30).unwrap_err(), expected);
        assert!(Rules::parse("test.ron", "(starting_money: 1)").is_err());
    }

    #[test]
    fn exactly_enough_points_fit() {
        let points = CommandPoints {
            used: 140,
            allowed: 200,
        };
        assert!(points.fits(60));
        assert!(!points.fits(61));
    }
}
