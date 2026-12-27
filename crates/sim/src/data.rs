//! Stats, read from the RON files in `data/`.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{
    Armour, Attack, BuildingStats, Effect, Fx, Gain, HeroStats, Power, Rank, Rules, Upgrade,
    powers, veterans,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
pub enum Faction {
    Valemark,
    HollowCourt,
    /// Those who belong to no side.
    Neutral,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BattalionStats {
    pub name: String,
    pub faction: Faction,
    /// Price of the battalion.
    pub cost: u32,
    /// Seconds that it takes to train.
    pub train_time: Fx,
    /// How much of its owner's limit it takes up.
    pub command_points: u32,
    pub soldiers: u32,
    /// Soldiers side by side in a full rank.
    pub files: u32,
    /// Metres between neighbours in formation.
    pub spacing: Fx,
    /// Metres per second.
    pub speed: Fx,
    /// Metres.
    pub sight: Fx,
    /// Of each soldier.
    pub health: Fx,
    pub armour: Armour,
    pub attack: Attack,
    /// Who takes more or less of a blow.
    #[serde(default)]
    pub against: Against,
    /// What a blow leaves in the one it hits.
    #[serde(default)]
    pub poison: Option<Poison>,
    /// How much more its blows do from behind, in percent.
    #[serde(default)]
    pub from_behind: u32,
    /// Whether its back is all of the half behind it, instead of a quarter.
    #[serde(default)]
    pub wide_back: bool,
    #[serde(default)]
    pub swarm: Option<Swarm>,
    /// Poison that they can put on their blades for a while.
    #[serde(default)]
    pub venom: Option<Venom>,
    /// Poison that they can shoot at someone.
    #[serde(default)]
    pub volley: Option<Volley>,
    /// Metres at which a blow lands.
    pub reach: Fx,
    /// Seconds between blows.
    pub attack_every: Fx,
    /// How much it can take before it breaks. Most have about 100.
    pub morale: Fx,
    /// The ladder of ranks that it climbs, by its name in the data. Without one it learns
    /// nothing.
    #[serde(default)]
    pub ranks: String,
    /// What a player with a tithe gets for each soldier who falls to them.
    #[serde(default)]
    pub bounty: u32,
    /// Those ranks. The first is where it starts.
    #[serde(skip)]
    pub levels: Vec<Rank>,
    /// Metres within which it steadies battalions on its side.
    #[serde(default)]
    pub inspires: Option<Fx>,
    /// For riders: what they do to those on foot whom they run down at full speed.
    #[serde(default)]
    pub trample: Option<Attack>,
    /// How much more that does from behind, in percent.
    #[serde(default)]
    pub trample_behind: u32,
    /// What a rider takes for running one of them down, or for meeting their set
    /// pikes. It is of the same kind as their attack.
    #[serde(default)]
    pub revenge: Fx,
    /// Whether they set their pikes against a charge when they stand still.
    #[serde(default)]
    pub braces: bool,
    /// For archers and the like, who fight hand to hand only when they have to.
    #[serde(default)]
    pub ranged: Option<Ranged>,
    /// What they can take in hand instead of what they fight with now: a bow, or blades
    /// if they are shooting.
    #[serde(default)]
    pub stowed: Option<Ranged>,
    /// Whether the soldiers are the crew of an engine, which strikes or shoots once for
    /// all of them. With fewer hands it is slower.
    #[serde(default)]
    pub crewed: bool,
    /// For what is too big for stairs and walls.
    #[serde(default)]
    pub grounded: bool,
    /// For builders, who put buildings up and mend them, and don't fight.
    #[serde(default)]
    pub builds: bool,
    /// For a hero, who is a battalion of one.
    #[serde(default)]
    pub hero: Option<HeroStats>,
    /// What each upgrade does for it, by the upgrades' names in the data.
    #[serde(default)]
    pub upgrades: BTreeMap<String, Gain>,
}

/// What soldiers gain while many of them are together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Swarm {
    /// Soldiers on their side who can swarm, with their own.
    pub count: u32,
    /// Metres from the middle of the battalion within which they are.
    pub range: Fx,
    /// In percent.
    pub damage: u32,
    pub speed: u32,
}

/// Poison for the blades of a battalion, which its player can have it use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Venom {
    pub poison: Poison,
    /// Seconds that the poison goes on for once they have better blades.
    pub longer: Fx,
    /// Their reach in the meantime.
    pub reach: Fx,
    /// Seconds that it stays on the blades.
    pub lasts: Fx,
    /// Seconds between uses.
    pub reload: Fx,
}

/// One poisoned shot from each of a battalion, at an enemy that its player picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Volley {
    pub poison: Poison,
    /// Metres from which they shoot it.
    pub range: Fx,
    /// Seconds that they take aim.
    pub aim: Fx,
    /// Seconds until they do something else.
    pub lasts: Fx,
    /// Seconds between uses.
    pub reload: Fx,
}

/// The percentage of a blow's damage that it does to some, on top of what their armour
/// makes of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Against {
    /// Soldiers on foot who aren't heroes.
    pub foot: u32,
    pub heroes: u32,
    pub buildings: u32,
}

impl Default for Against {
    fn default() -> Self {
        Self {
            foot: 100,
            heroes: 100,
            buildings: 100,
        }
    }
}

impl Against {
    /// The part that someone of a battalion takes.
    pub(crate) fn part(self, stats: &BattalionStats) -> Fx {
        let is_foot = stats.trample.is_none() && !stats.crewed && !stats.grounded;
        let percent = match &stats.hero {
            Some(_) => self.heroes,
            None if is_foot => self.foot,
            None => 100,
        };
        Fx::ratio(percent as i32, 100)
    }
}

/// Harm that goes on after a blow. Another blow starts it again, and doesn't add to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Poison {
    /// Health taken each second when all of it gets through.
    pub damage: Fx,
    pub seconds: Fx,
    /// Metres around the one who was hit within which it gets into others too.
    #[serde(default)]
    pub spread: Fx,
}

/// Shooting. Distances are in metres.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ranged {
    pub attack: Attack,
    /// What a burning shot does besides.
    #[serde(default)]
    pub fire: Option<Attack>,
    pub range: Fx,
    /// Enemies nearer than this can't be shot.
    pub min_range: Fx,
    /// Of the projectile, in metres per second.
    pub speed: Fx,
    /// Seconds between shots.
    pub every: Fx,
    /// Metres from where it lands within which a rock does harm. 0 if it hits only the
    /// one it was shot at.
    #[serde(default)]
    pub splash: Fx,
    /// The same for walls and gates, if it is more.
    #[serde(default)]
    pub on_walls: Fx,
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
    pub buildings: BTreeMap<String, BuildingStats>,
    pub upgrades: BTreeMap<String, Upgrade>,
    pub powers: BTreeMap<String, Power>,
    pub rules: Rules,
}

impl GameData {
    /// The data that ships with the game.
    pub fn builtin() -> Result<Self, DataError> {
        Self::parse(
            "battalions.ron",
            include_str!("../../../data/battalions.ron"),
        )
    }

    /// Reads battalion stats from text, to use with the game's own buildings and
    /// rules. `file` is only used in errors.
    pub fn parse(file: &str, text: &str) -> Result<Self, DataError> {
        let error = |problem: String| DataError {
            file: file.into(),
            problem,
        };
        let mut battalions: BTreeMap<String, BattalionStats> =
            ron::from_str(text).map_err(|e| error(e.to_string()))?;
        let ladders = veterans::parse("ranks.ron", include_str!("../../../data/ranks.ron"))?;
        for (id, stats) in &mut battalions {
            if !stats.ranks.is_empty() {
                let Some(levels) = ladders.get(&stats.ranks) else {
                    return Err(error(format!("{id}: no ranks {:?}", stats.ranks)));
                };
                stats.levels = levels.clone();
            }
            stats
                .check()
                .map_err(|(field, rule)| error(format!("{id}: {field} {rule}")))?;
        }
        let buildings =
            parse_buildings("buildings.ron", include_str!("../../../data/buildings.ron"))?;
        let upgrades = parse_upgrades()?;
        for (id, stats) in &battalions {
            for upgrade in stats.upgrades.keys() {
                if upgrades.get(upgrade).map(|u| u.faction) != Some(stats.faction) {
                    return Err(error(format!("{id}: no upgrade {upgrade} for its faction")));
                }
            }
        }
        for (id, stats) in &battalions {
            for ability in stats.hero.iter().flat_map(|hero| &hero.abilities) {
                let raises = &ability.raises;
                let is_known = match ability.does {
                    Effect::Raise { .. } => buildings.get(raises).is_some_and(|b| b.raised),
                    Effect::Call { .. } => battalions.contains_key(raises),
                    _ => raises.is_empty(),
                };
                if !is_known {
                    let name = &ability.name;
                    return Err(error(format!("{id}: {name} can't raise {raises:?}")));
                }
            }
        }
        let powers = powers::parse("powers.ron", include_str!("../../../data/powers.ron"))?;
        Ok(Self {
            battalions,
            buildings,
            upgrades,
            powers,
            rules: Rules::builtin()?,
        })
    }
}

fn parse_upgrades() -> Result<BTreeMap<String, Upgrade>, DataError> {
    let error = |problem: String| DataError {
        file: "upgrades.ron".into(),
        problem,
    };
    let text = include_str!("../../../data/upgrades.ron");
    let upgrades: BTreeMap<String, Upgrade> =
        ron::from_str(text).map_err(|e| error(e.to_string()))?;
    for (id, stats) in &upgrades {
        stats
            .check()
            .map_err(|(field, rule)| error(format!("{id}: {field} {rule}")))?;
    }
    Ok(upgrades)
}

fn parse_buildings(file: &str, text: &str) -> Result<BTreeMap<String, BuildingStats>, DataError> {
    let error = |problem: String| DataError {
        file: file.into(),
        problem,
    };
    let buildings: BTreeMap<String, BuildingStats> =
        ron::from_str(text).map_err(|e| error(e.to_string()))?;
    for (id, stats) in &buildings {
        stats
            .check()
            .map_err(|(field, rule)| error(format!("{id}: {field} {rule}")))?;
    }
    Ok(buildings)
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
            (self.train_time > Fx::ZERO, "train_time", "must be above 0"),
            (self.spacing >= Fx::HALF, "spacing", "must be at least 0.5"),
            (self.speed > Fx::ZERO, "speed", "must be above 0"),
            (
                self.sight >= Fx::ONE && self.sight <= Fx::from_int(100),
                "sight",
                "must be from 1 to 100",
            ),
            (self.health > Fx::ZERO, "health", "must be above 0"),
            (
                (self.attack.damage > Fx::ZERO) != self.builds,
                "attack.damage",
                "must be above 0, or 0 for builders",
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
        if let Some(hero) = &self.hero {
            hero.check(self.levels.len() as u32)?;
        }
        let morale = [
            (
                self.hero.is_none() && !self.builds || self.soldiers == 1,
                "soldiers",
                "must be 1 for a hero or a builder",
            ),
            (self.morale > Fx::ZERO, "morale", "must be above 0"),
        ];
        let trample = self.trample.map(|trample| {
            [(
                trample.damage > Fx::ZERO,
                "trample.damage",
                "must be above 0",
            )]
        });
        let coated = self.poison.or(self.venom.map(|v| v.poison));
        let poison = coated.or(self.volley.map(|v| v.poison)).map(|poison| {
            [(
                poison.damage > Fx::ZERO && poison.seconds >= Fx::ONE,
                "poison",
                "must do some damage for at least a second",
            )]
        });
        let ranged = self.ranged.or(self.stowed).map(|ranged| {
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
            ]
        });
        let rules = rules
            .into_iter()
            .chain(ranged.into_iter().flatten())
            .chain(morale)
            .chain(poison.into_iter().flatten())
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

    const GOOD: &str = r#"{"guard": (name: "Guard", faction: Valemark, cost: 100, train_time: 20.0, command_points: 60, soldiers: 4, files: 2,
        spacing: 1.5, speed: 3.0, sight: 20.0, health: 50.0, armour: Soldier,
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
            ("armour: Soldier", "armour: Paper", "Paper"),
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
            min_range: 5.0, speed: 25.0, every: 2.0))";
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

    #[test]
    fn building_errors_name_the_building_and_field() {
        let text = r#"{"hut": (name: "Hut", faction: Valemark, cost: 1, build_time: 1.0,
            health: 1.0, armour: Hall, size: (2, 13))}"#;
        let error = parse_buildings("test.ron", text).unwrap_err().to_string();
        assert_eq!(
            error,
            "test.ron: hut: size must be from 1 to 12 cells each way"
        );
    }

    #[test]
    fn every_upgrade_can_be_researched_and_helps_someone() {
        let data = GameData::builtin().unwrap();
        for (id, upgrade) in &data.upgrades {
            let workshops = data
                .buildings
                .values()
                .filter(|b| b.researches.contains(id));
            let factions: Vec<_> = workshops.map(|b| b.faction).collect();
            assert_eq!(factions, [upgrade.faction], "{id}");
            let mut battalions = data.battalions.values();
            assert!(battalions.any(|b| b.upgrades.contains_key(id)), "{id}");
        }
        let researched = data.buildings.values().flat_map(|b| &b.researches);
        for id in researched {
            assert!(data.upgrades.contains_key(id), "{id}");
        }
    }

    #[test]
    fn upgrades_must_be_known() {
        let text = include_str!("../../../data/battalions.ron");
        let error = GameData::parse("test.ron", &text.replace("\"ironbark\"", "\"iron\""));
        let error = error.unwrap_err().to_string();
        assert!(error.contains("no upgrade iron"), "{error}");
    }

    #[test]
    fn every_battalion_is_trained_by_one_building_of_its_faction() {
        let data = GameData::builtin().unwrap();
        for (kind, stats) in &data.battalions {
            let trainers: Vec<_> = data
                .buildings
                .values()
                .filter(|building| building.trains.contains(kind))
                .map(|building| building.faction)
                .collect();
            if stats.faction == Faction::Neutral {
                let mut lairs = data.buildings.values().filter_map(|b| b.lair.as_ref());
                assert!(lairs.any(|lair| lair.guards == *kind), "{kind}");
                assert!(trainers.is_empty(), "{kind}");
                continue;
            }
            assert_eq!(trainers, [stats.faction], "{kind}");
        }
        for building in data.buildings.values() {
            for kind in &building.trains {
                assert!(data.battalions.contains_key(kind), "no {kind}");
            }
            if let Some(lair) = &building.lair {
                assert!(data.battalions.contains_key(&lair.guards), "no guards");
            }
        }
    }

    #[test]
    fn every_faction_has_one_kind_of_fortress() {
        let data = GameData::builtin().unwrap();
        let factions = data.buildings.values().map(|b| b.faction);
        for faction in factions.filter(|&faction| faction != Faction::Neutral) {
            let own = data.buildings.values().filter(|b| b.faction == faction);
            assert_eq!(own.filter(|b| b.haven).count(), 1, "{faction:?}");
        }
    }

    #[test]
    fn powers_bring_battalions_that_there_are() {
        let data = GameData::builtin().unwrap();
        for (id, power) in &data.powers {
            if let crate::PowerEffect::Summon { kind, .. } = &power.does {
                let stats = &data.battalions[kind];
                assert_eq!(stats.faction, power.faction, "{id}");
            }
        }
    }
}
