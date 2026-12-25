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
    /// How much it can take before it breaks. Most have about 100.
    pub morale: Fx,
    /// Metres within which it steadies battalions on its side.
    #[serde(default)]
    pub inspires: Option<Fx>,
    /// For riders: what they do to those on foot whom they run down at full speed.
    #[serde(default)]
    pub trample: Option<Attack>,
    /// Whether they set their pikes against a charge when they stand still.
    #[serde(default)]
    pub braces: bool,
    /// For archers and the like, who fight hand to hand only when they have to.
    #[serde(default)]
    pub ranged: Option<Ranged>,
}

/// Shooting. Distances are in metres.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ranged {
    pub attack: Attack,
    pub range: Fx,
    /// Enemies nearer than this can't be shot.
    pub min_range: Fx,
    /// Of the projectile, in metres per second.
    pub speed: Fx,
    /// Seconds between shots.
    pub every: Fx,
    /// How far shots stray, in percent of the distance.
    pub spread: Fx,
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
        let morale = [(self.morale > Fx::ZERO, "morale", "must be above 0")];
        let trample = self.trample.map(|trample| {
            [(
                trample.damage > Fx::ZERO,
                "trample.damage",
                "must be above 0",
            )]
        });
        let ranged = self.ranged.map(|ranged| {
            [
                (
                    ranged.attack.damage > Fx::ZERO,
                    "ranged.attack.damage",
                    "must be above 0",
                ),
                (
                    ranged.min_range >= Fx::ZERO && ranged.min_range < ranged.range,
                    "ranged.min_range",
                    "must be from 0 to below the range",
                ),
                (
                    ranged.range <= Fx::from_int(100),
                    "ranged.range",
                    "must be at most 100",
                ),
                (
                    ranged.speed >= Fx::ONE,
                    "ranged.speed",
                    "must be at least 1",
                ),
                (
                    ranged.every >= Fx::ratio(1, 5),
                    "ranged.every",
                    "must be at least 0.2",
                ),
                (
                    ranged.spread >= Fx::ZERO && ranged.spread <= Fx::from_int(50),
                    "ranged.spread",
                    "must be from 0 to 50",
                ),
            ]
        });
        let rules = rules
            .into_iter()
            .chain(ranged.into_iter().flatten())
            .chain(morale)
            .chain(trample.into_iter().flatten());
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
        attack: (damage: 9.0, kind: Blade), reach: 1.5, attack_every: 1.0, morale: 100.0)}"#;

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
    fn ranged_stats_are_checked() {
        let good =
            "attack_every: 1.0, ranged: Some((attack: (damage: 5.0, kind: Arrow), range: 30.0,
            min_range: 5.0, speed: 25.0, every: 2.0, spread: 3.0))";
        let with = |from: &str, to: &str| {
            assert!(good.contains(from));
            let text = GOOD.replace("attack_every: 1.0", &good.replace(from, to));
            GameData::parse("test.ron", &text)
        };
        assert!(with("5.0", "5.0").is_ok());
        for (from, to, field) in [
            ("min_range: 5.0", "min_range: 30.0", "min_range"),
            ("speed: 25.0", "speed: 0.0", "ranged.speed"),
            ("every: 2.0", "every: 0.0", "ranged.every"),
            ("spread: 3.0", "spread: -1.0", "spread"),
        ] {
            let error = with(from, to).unwrap_err().to_string();
            assert!(error.contains(field), "{to}: {error}");
        }
    }

    #[test]
    fn wrong_types_give_the_line() {
        let error = error_after("speed: 3.0", "speed: \"fast\"");
        assert!(error.starts_with("test.ron: 2:"), "{error}");
    }
}
