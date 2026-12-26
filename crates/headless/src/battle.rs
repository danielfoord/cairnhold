//! Battles described in a file, played to the end.

use cairnhold_sim::{
    BattalionId, CELL_SIZE, Command, Destination, GameData, Map, PlayerId, Sim, Stance,
    TICKS_PER_SECOND, Vec2,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub map: Field,
    /// Seconds before the battle is called a draw.
    pub limit: u32,
    pub armies: Vec<Army>,
}

#[derive(Clone, Debug, Deserialize)]
pub enum Field {
    /// The map of the game.
    Valley,
    /// Flat grass of this many metres.
    Open { east: i32, north: i32 },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Army {
    pub facing: (i32, i32),
    pub battalions: Vec<Unit>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Unit {
    pub kind: String,
    pub at: (i32, i32),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Report {
    pub scenario: String,
    pub seed: u64,
    /// The player whose battalions still stand, if only one has any.
    pub winner: Option<usize>,
    pub ticks: u64,
    pub seconds: u64,
    pub armies: Vec<ArmyReport>,
    /// A hash of the match at the end.
    pub state: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ArmyReport {
    pub player: usize,
    pub soldiers: usize,
    pub left: usize,
    pub battalions: Vec<UnitReport>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UnitReport {
    pub kind: String,
    pub soldiers: usize,
    pub left: usize,
    pub routed: bool,
    /// These two are unknown once it's destroyed.
    pub rank: Option<usize>,
    pub experience: Option<i32>,
}

impl Scenario {
    pub fn parse(text: &str) -> Result<Self, String> {
        let scenario: Self = ron::from_str(text).map_err(|error| error.to_string())?;
        scenario.check()?;
        Ok(scenario)
    }

    fn check(&self) -> Result<(), String> {
        if let Field::Open { east, north } = self.map
            && !((20..=1000).contains(&east) && (20..=1000).contains(&north))
        {
            return Err("an open map must be from 20 to 1000 m each way".into());
        }
        if !(1..=3600).contains(&self.limit) {
            return Err("limit must be from 1 to 3600 seconds".into());
        }
        if !(2..=8).contains(&self.armies.len()) {
            return Err("there must be from 2 to 8 armies".into());
        }
        let size = self.map().size();
        let on_map = |(x, y): (i32, i32)| {
            (0..=size.x.floor()).contains(&x) && (0..=size.y.floor()).contains(&y)
        };
        for (player, army) in self.armies.iter().enumerate() {
            if army.battalions.is_empty() {
                return Err(format!("army {player} has no battalions"));
            }
            if army.facing == (0, 0) {
                return Err(format!("army {player} faces nowhere"));
            }
            for at in army.battalions.iter().map(|unit| unit.at) {
                if !on_map(at) {
                    return Err(format!("army {player}: {at:?} is off the map"));
                }
            }
        }
        Ok(())
    }

    fn map(&self) -> Map {
        match self.map {
            Field::Valley => Map::river_valley(0),
            Field::Open { east, north } => {
                let row = ".".repeat((east / CELL_SIZE) as usize);
                Map::from_drawing(&vec![row; (north / CELL_SIZE) as usize])
            }
        }
    }

    /// Plays until at most one side still stands, or time is up.
    pub fn play(&self, name: &str, data: &GameData, seed: u64) -> Result<Report, String> {
        let mut sim = Sim::on_map(seed, self.map());
        let mut armies: Vec<Vec<BattalionId>> = Vec::new();
        for (i, army) in self.armies.iter().enumerate() {
            let player = PlayerId(i as u8);
            let mut battalions = Vec::new();
            for unit in &army.battalions {
                let stats = data
                    .battalions
                    .get(&unit.kind)
                    .ok_or(format!("army {i}: there is no unit {:?}", unit.kind))?;
                battalions.push(sim.spawn(player, stats, point(unit.at), point(army.facing)));
            }
            let command = Command::SetStance {
                battalions: battalions.clone(),
                stance: Stance::Pursue,
            };
            sim.order(player, command);
            armies.push(battalions);
        }
        let limit = u64::from(self.limit * TICKS_PER_SECOND);
        while standing(&sim, self.armies.len()).len() > 1 && sim.tick() < limit {
            if sim.tick().is_multiple_of(u64::from(TICKS_PER_SECOND)) {
                command(&mut sim);
            }
            sim.step();
        }
        let winner = match standing(&sim, self.armies.len())[..] {
            [player] => Some(player),
            _ => None,
        };
        let armies = armies.iter().zip(&self.armies).enumerate();
        let armies = armies
            .map(|(player, (ids, army))| {
                let units = ids.iter().zip(&army.battalions);
                let battalions: Vec<UnitReport> = units
                    .map(|(&id, unit)| unit_report(&sim, data, id, &unit.kind))
                    .collect();
                ArmyReport {
                    player,
                    soldiers: battalions.iter().map(|b| b.soldiers).sum(),
                    left: battalions.iter().map(|b| b.left).sum(),
                    battalions,
                }
            })
            .collect();
        Ok(Report {
            scenario: name.into(),
            seed,
            winner,
            ticks: sim.tick(),
            seconds: sim.tick() / u64::from(TICKS_PER_SECOND),
            armies,
            state: format!("{:016x}", sim.state_hash()),
        })
    }
}

fn point((x, y): (i32, i32)) -> Vec2 {
    Vec2::from_ints(x, y)
}

/// Does what a player would: sends those with nothing to do to the nearest enemy.
fn command(sim: &mut Sim) {
    let mut orders = Vec::new();
    for battalion in sim.battalions() {
        // They use what they have, as a player would.
        let (player, battalions) = (battalion.owner(), vec![battalion.id()]);
        if battalion.fighting() && battalion.can_poison() == Some(true) {
            orders.push((player, Command::PoisonBlades { battalions }));
        } else if battalion.can_shoot_poison() == Some(true)
            && let Some(target) = battalion.target().filter(|_| !battalion.fighting())
        {
            orders.push((player, Command::ShootPoison { battalions, target }));
        } else if battalion.can_swap() && !battalion.has_bow_out() {
            orders.push((player, Command::SwapWeapons { battalions }));
        }
        let idle = battalion.destination().is_none() && battalion.target().is_none();
        if !idle || battalion.is_routed() {
            continue;
        }
        let nearest = sim
            .battalions()
            .iter()
            .filter(|enemy| enemy.owner() != battalion.owner() && !enemy.is_routed())
            .min_by_key(|enemy| {
                let distance = (enemy.position() - battalion.position()).length();
                (distance, enemy.id())
            });
        if let Some(enemy) = nearest {
            let to = Destination {
                at: enemy.position(),
                facing: None,
            };
            let battalions = vec![battalion.id()];
            orders.push((battalion.owner(), Command::AttackMove { battalions, to }));
        }
    }
    for (player, order) in orders {
        sim.order(player, order);
    }
}

/// The players with a battalion that hasn't routed.
fn standing(sim: &Sim, players: usize) -> Vec<usize> {
    (0..players)
        .filter(|&player| {
            let mut own = sim
                .battalions()
                .iter()
                .filter(|b| usize::from(b.owner().0) == player);
            own.any(|battalion| !battalion.is_routed())
        })
        .collect()
}

fn unit_report(sim: &Sim, data: &GameData, id: BattalionId, kind: &str) -> UnitReport {
    let battalion = sim.battalion(id);
    UnitReport {
        kind: kind.into(),
        soldiers: data.battalions[kind].soldiers as usize,
        left: battalion.map_or(0, |b| b.soldiers().len()),
        routed: battalion.is_some_and(|b| b.is_routed()),
        rank: battalion.map(|b| b.rank()),
        experience: battalion.map(|b| b.experience().floor()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SKIRMISH: &str = include_str!("../../../data/scenarios/skirmish.ron");

    fn play(seed: u64) -> Report {
        let data = GameData::builtin().unwrap();
        let scenario = Scenario::parse(SKIRMISH).unwrap();
        scenario.play("skirmish", &data, seed).unwrap()
    }

    #[test]
    fn the_same_input_gives_the_same_report() {
        let (first, second) = (play(7), play(7));
        assert_eq!(first, second);
        let json = [first, second].map(|report| serde_json::to_string_pretty(&report).unwrap());
        assert_eq!(json[0], json[1]);
        assert_ne!(play(8).state, play(7).state, "the seed changes nothing");
    }

    #[test]
    fn battles_end_even_after_battalions_rally() {
        for seed in 0..10 {
            let report = play(seed);
            assert!(report.winner.is_some(), "seed {seed}: no end");
        }
    }

    #[test]
    fn a_battle_is_fought_to_the_end() {
        let report = play(1);
        let winner = report.winner.expect("nobody won");
        let loser = &report.armies[1 - winner];
        assert!(loser.battalions.iter().all(|b| b.routed || b.left == 0));
        assert!(report.armies[winner].left > 0);
        for army in &report.armies {
            assert!(
                army.left < army.soldiers,
                "player {} lost nobody",
                army.player
            );
        }
    }

    #[test]
    fn it_is_a_draw_when_time_is_up() {
        let data = GameData::builtin().unwrap();
        let mut scenario = Scenario::parse(SKIRMISH).unwrap();
        scenario.limit = 2;
        let report = scenario.play("short", &data, 0).unwrap();
        assert_eq!((report.winner, report.ticks), (None, 40));
    }

    #[test]
    fn mistakes_in_a_scenario_are_named() {
        for (from, to, problem) in [
            ("limit: 300", "limit: 0", "limit"),
            (
                "at: (50, 66)",
                "at: (999, 66)",
                "army 0: (999, 66) is off the map",
            ),
            ("facing: (-1, 0)", "facing: (0, 0)", "army 1 faces nowhere"),
            ("east: 200", "east: 5", "open map"),
            ("limit:", "limits:", "limits"),
        ] {
            assert!(SKIRMISH.contains(from), "{from}");
            let error = Scenario::parse(&SKIRMISH.replacen(from, to, 1)).unwrap_err();
            assert!(error.contains(problem), "{to}: {error}");
        }
        let data = GameData::builtin().unwrap();
        let unknown = SKIRMISH.replacen("rootstag", "unicorn", 1);
        let error = Scenario::parse(&unknown).unwrap().play("", &data, 0);
        assert!(error.unwrap_err().contains("unicorn"));
    }
}
