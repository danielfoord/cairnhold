//! Rules that a match can have on top of the usual ones.

use serde::{Deserialize, Serialize};

use crate::Sim;

/// Which of them a match has. Usually it has none. Everyone in a match, and everyone who
/// watches it again, needs the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HouseRules {
    /// Battalions who lose too many or are surprised run away for a while.
    pub morale: bool,
    /// The river floods and freezes.
    pub floods: bool,
}

impl Sim {
    /// The same match with these. For setting one up, not for use during it.
    pub fn with(mut self, rules: HouseRules) -> Self {
        self.house_rules = rules;
        self
    }

    pub fn house_rules(&self) -> HouseRules {
        self.house_rules
    }
}
