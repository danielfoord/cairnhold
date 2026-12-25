//! Stats, read from the RON files in `data/`.

use std::collections::BTreeMap;
use std::fmt;

use serde::Deserialize;

use crate::{Armour, Attack, Fx};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
pub enum Faction {
    Valemark,
    HollowCourt,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BattalionStats {
    pub name: String,
    pub faction: Faction,
    pub soldiers: u32,
    /// Soldiers side by side in a full rank.
    pub files: u32,
    /// Metres between neighbours in formation.
    pub spacing: Fx,
    /// Metres per second.
    pub speed: Fx,
    /// Of each soldier.
    pub health: Fx,
    pub armour: Armour,
    pub attack: Attack,
    /// Metres at which a blow lands.
    pub reach: Fx,
    /// Seconds between blows.
    pub attack_every: Fx,
}

/// What is wrong with a data file, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataError {
    pub file: String,
    pub problem: String,
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.file, self.problem)
    }
}

impl std::error::Error for DataError {}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GameData {
    pub battalions: BTreeMap<String, BattalionStats>,
}

impl GameData {
    /// The data that ships with the game.
    pub fn builtin() -> Result<Self, DataError> {
        Self::parse(
            "battalions.ron",
            include_str!("../../../data/battalions.ron"),
        )
    }

    /// Reads battalion stats from text. `file` is only used in errors.
    pub fn parse(file: &str, text: &str) -> Result<Self, DataError> {
        let error = |problem: String| DataError {
            file: file.into(),
            problem,
        };
        let battalions: BTreeMap<String, BattalionStats> =
            ron::from_str(text).map_err(|e| error(e.to_string()))?;
        for (id, stats) in &battalions {
            stats
                .check()
                .map_err(|(field, rule)| error(format!("{id}: {field} {rule}")))?;
        }
        Ok(Self { battalions })
    }
}

impl BattalionStats {
    fn check(&self) -> Result<(), (&'static str, &'static str)> {
        let rules = [
            (!self.name.is_empty(), "name", "must not be empty"),
            (
                (1..=200).contains(&self.soldiers),
                "soldiers",
                "must be from 1 to 200",
            ),
            (
                (1..=self.soldiers).contains(&self.files),
                "files",
                "must be from 1 to the number of soldiers",
            ),
            (self.spacing >= Fx::HALF, "spacing", "must be at least 0.5"),
            (self.speed > Fx::ZERO, "speed", "must be above 0"),
            (self.health > Fx::ZERO, "health", "must be above 0"),
            (
                self.attack.damage > Fx::ZERO,
                "attack.damage",
                "must be above 0",
            ),
            (
                self.reach >= Fx::ONE && self.reach <= Fx::from_int(4),
                "reach",
                "must be from 1 to 4",
            ),
            (
                self.attack_every >= Fx::ratio(1, 5),
                "attack_every",
                "must be at least 0.2",
            ),
        ];
        match rules.into_iter().find(|(ok, ..)| !ok) {
            Some((_, field, rule)) => Err((field, rule)),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r#"{"guard": (name: "Guard", faction: Valemark, soldiers: 4, files: 2,
        spacing: 1.5, speed: 3.0, health: 50.0, armour: Mail,
        attack: (damage: 9.0, kind: Blade), reach: 1.5, attack_every: 1.0)}"#;

    fn error_after(from: &str, to: &str) -> String {
        assert!(GOOD.contains(from));
        GameData::parse("test.ron", &GOOD.replace(from, to))
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn builtin_data_is_valid() {
        let data = GameData::builtin().unwrap_or_else(|error| panic!("{error}"));
        assert!(!data.battalions.is_empty());
    }

    #[test]
    fn reads_decimals_exactly() {
        let data = GameData::parse("test.ron", GOOD).unwrap();
        assert_eq!(data.battalions["guard"].spacing, Fx::ratio(3, 2));
    }

    #[test]
    fn errors_name_the_file_and_field() {
        for (from, to, field) in [
            ("speed: 3.0", "speed: 0.0", "speed"),
            ("speed: 3.0", "sped: 3.0", "sped"),
            (", speed: 3.0", "", "speed"),
            ("soldiers: 4", "soldiers: 0", "soldiers"),
            ("files: 2", "files: 5", "files"),
            ("spacing: 1.5", "spacing: 0.1", "spacing"),
            ("health: 50.0", "health: 0.0", "health"),
            ("damage: 9.0", "damage: -1.0", "damage"),
            ("reach: 1.5", "reach: 9.0", "reach"),
            ("attack_every: 1.0", "attack_every: 0.0", "attack_every"),
            ("armour: Mail", "armour: Paper", "Paper"),
            (r#"name: "Guard""#, r#"name: """#, "name"),
        ] {
            let error = error_after(from, to);
            assert!(
                error.starts_with("test.ron: ") && error.contains(field),
                "{to}: {error}"
            );
        }
    }

    #[test]
    fn wrong_types_give_the_line() {
        let error = error_after("speed: 3.0", "speed: \"fast\"");
        assert!(error.starts_with("test.ron: 2:"), "{error}");
    }
}
