//! What weapons do to armour.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::{DataError, Fx};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
pub enum DamageType {
    Blade,
    Pike,
    Arrow,
    Crush,
    Siege,
    Flame,
    /// A rider's weapon.
    Rider,
    /// A hero's weapon.
    Hero,
    /// A bow shot from the saddle.
    RiderArrow,
    /// Goes on for some seconds after a blow.
    Poison,
}

/// Each kind of soldier has their own, which is what makes one beat another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
pub enum Armour {
    Soldier,
    Pikeman,
    Archer,
    Rider,
    Swarm,
    Brute,
    SwarmArcher,
    BeastRider,
    // The same with better armour.
    HeavySoldier,
    HeavyPikeman,
    HeavyArcher,
    HeavyRider,
    HeavySwarm,
    HeavyBrute,
    HeavySwarmArcher,
    /// Engines, with their crews, and giants.
    Ram,
    Thrower,
    Giant,
    /// Where battalions are trained.
    Hall,
    Farm,
    /// Lighter buildings of the Hollow Court.
    Shelter,
    Lair,
    Fortress,
    Wall,
    /// Heroes.
    Champion,
    Builder,
}

/// One blow or shot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attack {
    /// Health taken when all of it gets through.
    pub damage: Fx,
    pub kind: DamageType,
}

/// The percentage of each type of damage that gets through each armour.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DamageTable(BTreeMap<DamageType, BTreeMap<Armour, u32>>);

impl DamageType {
    pub const ALL: [Self; 10] = [
        Self::Hero,
        Self::Rider,
        Self::Blade,
        Self::Pike,
        Self::Arrow,
        Self::Crush,
        Self::Siege,
        Self::Flame,
        Self::RiderArrow,
        Self::Poison,
    ];
}

impl Armour {
    /// How much more it lets through from behind, in percent.
    pub fn from_behind(self) -> u32 {
        match self {
            Self::Soldier | Self::Swarm => 33,
            Self::HeavyPikeman | Self::HeavyBrute => 75,
            Self::Pikeman
            | Self::Archer
            | Self::Rider
            | Self::Brute
            | Self::SwarmArcher
            | Self::BeastRider
            | Self::HeavySoldier
            | Self::HeavyArcher
            | Self::HeavyRider
            | Self::HeavySwarm
            | Self::HeavySwarmArcher => 50,
            Self::Ram
            | Self::Thrower
            | Self::Giant
            | Self::Champion
            | Self::Builder
            | Self::Hall
            | Self::Farm
            | Self::Shelter
            | Self::Lair
            | Self::Fortress
            | Self::Wall => 0,
        }
    }

    pub const ALL: [Self; 26] = [
        Self::Soldier,
        Self::Pikeman,
        Self::Archer,
        Self::Rider,
        Self::Swarm,
        Self::Brute,
        Self::SwarmArcher,
        Self::BeastRider,
        Self::HeavySoldier,
        Self::HeavyPikeman,
        Self::HeavyArcher,
        Self::HeavyRider,
        Self::HeavySwarm,
        Self::HeavyBrute,
        Self::HeavySwarmArcher,
        Self::Ram,
        Self::Thrower,
        Self::Giant,
        Self::Hall,
        Self::Farm,
        Self::Shelter,
        Self::Lair,
        Self::Fortress,
        Self::Wall,
        Self::Champion,
        Self::Builder,
    ];
}

impl DamageTable {
    /// The table that ships with the game.
    pub fn builtin() -> Result<Self, DataError> {
        Self::parse("damage.ron", include_str!("../../../data/damage.ron"))
    }

    /// Reads a table from text. `file` is only used in errors.
    pub fn parse(file: &str, text: &str) -> Result<Self, DataError> {
        let error = |problem: String| DataError {
            file: file.into(),
            problem,
        };
        let table = Self(ron::from_str(text).map_err(|e| error(e.to_string()))?);
        for kind in DamageType::ALL {
            for armour in Armour::ALL {
                match table.percent(kind, armour) {
                    None => return Err(error(format!("{kind:?} against {armour:?} is missing"))),
                    Some(percent) if percent > 1000 => {
                        let problem = format!("{kind:?} against {armour:?} must be at most 1000");
                        return Err(error(problem));
                    }
                    Some(_) => {}
                }
            }
        }
        Ok(table)
    }

    pub(crate) fn percent(&self, kind: DamageType, armour: Armour) -> Option<u32> {
        self.0.get(&kind)?.get(&armour).copied()
    }

    /// The health that an attack takes from someone in this armour.
    pub fn dealt(&self, attack: Attack, armour: Armour) -> Fx {
        let percent = self.percent(attack.kind, armour).unwrap_or(100);
        attack.damage * Fx::ratio(percent as i32, 100)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Fx, b: Fx) -> bool {
        (a - b).abs() < Fx::ratio(1, 100)
    }

    #[test]
    fn builtin_table_has_every_pair() {
        DamageTable::builtin().unwrap_or_else(|error| panic!("{error}"));
    }

    #[test]
    fn damage_depends_on_type_and_armour() {
        let table = DamageTable::builtin().unwrap();
        for (kind, armour, expected) in [
            (DamageType::Blade, Armour::Soldier, Fx::from_int(10)),
            (DamageType::Blade, Armour::Pikeman, Fx::from_int(20)),
            (DamageType::Pike, Armour::Rider, Fx::from_int(20)),
            (DamageType::Arrow, Armour::Hall, Fx::ratio(1, 10)),
            (DamageType::Siege, Armour::Shelter, Fx::from_int(15)),
        ] {
            let damage = Fx::from_int(10);
            let dealt = table.dealt(Attack { damage, kind }, armour);
            assert!(close(dealt, expected), "{kind:?} on {armour:?}: {dealt:?}");
        }
    }

    #[test]
    fn a_missing_or_unlikely_entry_is_named() {
        let text = include_str!("../../../data/damage.ron");
        for (from, to, expected) in [
            (
                "BeastRider: 150, ",
                "",
                "Pike against BeastRider is missing",
            ),
            (
                "BeastRider: 150",
                "BeastRider: 2000",
                "Pike against BeastRider must be",
            ),
        ] {
            assert!(text.contains(from));
            let error = DamageTable::parse("test.ron", &text.replace(from, to)).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}
