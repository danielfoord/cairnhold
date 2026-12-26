//! Every unit against every other, to see whether their numbers make sense.

use std::fmt::Write;
use std::thread;

use cairnhold_sim::{BattalionStats, GameData};

use crate::battle::{Army, Field, Scenario, Unit};

/// How one side does against another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matchup {
    pub wins: u64,
    pub rounds: u64,
    /// The average length.
    pub seconds: u64,
}

impl Matchup {
    pub fn percent(self) -> u64 {
        self.wins * 100 / self.rounds
    }
}

/// Fights this many battles on open ground, starting 50 m apart. Those who shoot
/// stand behind the others. The sides swap ends every time, so neither gains from
/// being first.
pub fn fight(
    data: &GameData,
    ours: &[&str],
    theirs: &[&str],
    rounds: u64,
) -> Result<Matchup, String> {
    let shoots = |kind: &str| {
        let stats = data.battalions.get(kind);
        stats.is_some_and(|stats| stats.ranged.is_some())
    };
    let army = |kinds: &[&str], east: i32, facing: i32| {
        let (back, front): (Vec<&str>, Vec<&str>) = kinds.iter().partition(|kind| shoots(kind));
        // With nobody to stand behind, they are the front.
        let depth = if front.is_empty() { 0 } else { 14 };
        let mut battalions = Vec::new();
        for (line, behind) in [(front, 0), (back, depth)] {
            let first = 100 - 8 * (line.len() as i32 - 1);
            battalions.extend(line.iter().enumerate().map(|(i, kind)| Unit {
                kind: kind.to_string(),
                at: (east - facing * behind, first + 16 * i as i32),
            }));
        }
        Army {
            facing: (facing, 0),
            battalions,
        }
    };
    let (mut wins, mut ticks) = (0, 0);
    for seed in 0..rounds {
        let swapped = seed % 2 == 1;
        let (left, right) = if swapped {
            (theirs, ours)
        } else {
            (ours, theirs)
        };
        let scenario = Scenario {
            map: Field::Open {
                east: 250,
                north: 200,
            },
            limit: 300,
            armies: vec![army(left, 100, 1), army(right, 150, -1)],
        };
        let report = scenario.play("matchup", data, seed)?;
        if report.winner == Some(usize::from(swapped)) {
            wins += 1;
        }
        ticks += report.ticks;
    }
    Ok(Matchup {
        wins,
        rounds,
        seconds: ticks / rounds / u64::from(cairnhold_sim::TICKS_PER_SECOND),
    })
}

/// What each army in a comparison may cost.
pub const MONEY: u32 = 1750;

/// A faction's units, by what they are for.
#[derive(Clone, Copy, Debug)]
pub struct Roster<'a> {
    pub infantry: &'a str,
    pub pikes: &'a str,
    pub ranged: &'a str,
    pub fast: &'a str,
}

impl<'a> Roster<'a> {
    /// One battalion of each, and as much more infantry as the money buys.
    pub fn army(&self, data: &GameData, money: u32) -> Vec<&'a str> {
        let mut army = vec![self.pikes, self.ranged, self.fast];
        let cost = |kind: &str| data.battalions[kind].cost;
        let spent: u32 = army.iter().map(|kind| cost(kind)).sum();
        let infantry = money.saturating_sub(spent) / cost(self.infantry).max(1);
        army.extend(vec![self.infantry; infantry as usize]);
        army
    }
}

/// The roster of every faction that has one unit for each role.
pub fn rosters(data: &GameData) -> Vec<Roster<'_>> {
    let mut factions = Vec::new();
    for stats in data.battalions.values() {
        if !factions.contains(&stats.faction) {
            factions.push(stats.faction);
        }
    }
    let find = |faction, role: fn(&BattalionStats) -> bool| {
        let mut own = data
            .battalions
            .iter()
            // Without engines, giants and heroes.
            .filter(|(_, stats)| stats.faction == faction)
            .filter(|(_, stats)| !stats.grounded && !stats.builds && stats.hero.is_none());
        own.find(|(_, stats)| role(stats))
            .map(|(id, _)| id.as_str())
    };
    let roster = |faction| {
        Some(Roster {
            infantry: find(faction, |s| {
                !s.braces && s.ranged.is_none() && s.trample.is_none()
            })?,
            pikes: find(faction, |s| s.braces)?,
            ranged: find(faction, |s| s.ranged.is_some())?,
            fast: find(faction, |s| s.trample.is_some())?,
        })
    };
    factions.into_iter().filter_map(roster).collect()
}

/// How whole armies of the same cost compare.
fn battles(data: &GameData, rounds: u64) -> Result<String, String> {
    let names = |kinds: &[&str]| {
        let mut names: Vec<&str> = kinds.iter().map(|k| &*data.battalions[*k].name).collect();
        names.sort();
        let mut counted = Vec::new();
        for same in names.chunk_by(|a, b| a == b) {
            counted.push(format!("{} {}", same.len(), same[0]));
        }
        counted.join(", ")
    };
    let rosters = rosters(data);
    let mut pairs: Vec<(Vec<&str>, Vec<&str>)> = Vec::new();
    for (i, own) in rosters.iter().enumerate() {
        for other in &rosters[i + 1..] {
            pairs.push((own.army(data, MONEY), other.army(data, MONEY)));
        }
    }
    let mut text = String::from("| Army | Against | Wins |\n| --- | --- | ---: |");
    let results = together(&pairs, |(ours, theirs)| fight(data, ours, theirs, rounds));
    for ((ours, theirs), result) in pairs.iter().zip(results) {
        let result = result?;
        let (percent, seconds) = (result.percent(), result.seconds);
        let (ours, theirs) = (names(ours), names(theirs));
        let _ = write!(text, "\n| {ours} | {theirs} | {percent}% ({seconds} s) |");
    }
    Ok(text + "\n")
}

/// Does this for each of them at the same time. The results are in their order.
fn together<T: Sync, R: Send>(
    each: &[T],
    work: impl Fn(&T) -> Result<R, String> + Sync,
) -> Vec<Result<R, String>> {
    thread::scope(|scope| {
        let running: Vec<_> = each.iter().map(|one| scope.spawn(|| work(one))).collect();
        running
            .into_iter()
            .map(|one| one.join().unwrap_or(Err("a battle failed".into())))
            .collect()
    })
}

/// A table of how often each unit beats each other one, in percent, and how many
/// seconds that takes.
pub fn table(data: &GameData, rounds: u64) -> Result<String, String> {
    // Engines are for buildings, and heroes aren't alone.
    let units = data.battalions.iter();
    let units = units.filter(|(_, stats)| !stats.crewed && !stats.builds && stats.hero.is_none());
    let units: Vec<&String> = units.map(|(kind, _)| kind).collect();
    let rows = together(&units, |unit| -> Result<Vec<Matchup>, String> {
        let row = units.iter();
        row.map(|enemy| fight(data, &[unit], &[enemy], rounds))
            .collect()
    });
    let mut text = String::from("| Wins against |");
    for unit in &units {
        let _ = write!(text, " {} |", data.battalions[*unit].name);
    }
    text += "\n| --- |";
    text += &" ---: |".repeat(units.len());
    for (unit, row) in units.iter().zip(rows) {
        let _ = write!(text, "\n| {} |", data.battalions[*unit].name);
        for matchup in row? {
            let _ = write!(text, " {}% ({} s) |", matchup.percent(), matchup.seconds);
        }
    }
    Ok(text + "\n\n" + &battles(data, rounds)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROUNDS: u64 = 10;

    /// Checks that this beats that, whichever factions they are from.
    fn beats(
        winner: fn(&Roster<'static>) -> &'static str,
        loser: fn(&Roster<'static>) -> &'static str,
    ) {
        let data: &'static GameData = Box::leak(Box::new(GameData::builtin().unwrap()));
        let rosters = rosters(data);
        for own in &rosters {
            for other in &rosters {
                let (winner, loser) = (winner(own), loser(other));
                let percent = fight(data, &[winner], &[loser], ROUNDS).unwrap().percent();
                assert!(
                    percent >= 80,
                    "{winner} beat {loser} {percent}% of the time"
                );
            }
        }
    }

    #[test]
    fn every_faction_has_all_four_roles() {
        let data = GameData::builtin().unwrap();
        assert_eq!(rosters(&data).len(), 2);
        let rest = data.battalions.values();
        let rest = rest.filter(|stats| !stats.grounded && !stats.builds && stats.hero.is_none());
        let rest = rest.filter(|stats| stats.faction != cairnhold_sim::Faction::Neutral);
        assert_eq!(rest.count(), 8);
    }

    #[test]
    fn pikes_beat_riders() {
        beats(|r| r.pikes, |r| r.fast);
    }

    #[test]
    fn riders_beat_archers() {
        beats(|r| r.fast, |r| r.ranged);
    }

    #[test]
    fn riders_beat_infantry() {
        beats(|r| r.fast, |r| r.infantry);
    }

    #[test]
    fn valemark_infantry_beats_pikes() {
        let data = GameData::builtin().unwrap();
        for pikes in ["reedguard", "thornhedge"] {
            let percent = fight(&data, &["bridgeward"], &[pikes], ROUNDS)
                .unwrap()
                .percent();
            assert!(percent >= 80, "{percent}% against {pikes}");
        }
    }

    /// Armies of about 1,800 each. Whatever one side brings, the other has something that
    /// wins at least half of the time, or the first side has too much.
    #[test]
    fn every_army_has_an_answer_for_the_same_money() {
        let data = GameData::builtin().unwrap();
        let army = |parts: &[(&'static str, usize)]| -> Vec<&'static str> {
            let kinds = parts.iter().flat_map(|&(kind, count)| vec![kind; count]);
            let army: Vec<_> = kinds.collect();
            let cost: u32 = army.iter().map(|kind| data.battalions[*kind].cost).sum();
            assert!((1_700..=1_900).contains(&cost), "{parts:?} cost {cost}");
            army
        };
        let valemark = [
            army(&[
                ("bridgeward", 3),
                ("fordlance", 1),
                ("reedguard", 1),
                ("weirbow", 1),
            ]),
            army(&[("weirbow", 9)]),
            // In this order: with the riders at the other end it loses to a swarm.
            army(&[("fordlance", 3), ("bridgeward", 1)]),
        ];
        let court = [
            army(&[("mossbound", 23)]),
            army(&[("rootstag", 2), ("mossbound", 7)]),
            army(&[("thornhedge", 3), ("mossbound", 3)]),
        ];
        let pairs: Vec<_> = (0..9).map(|i| (&court[i / 3], &valemark[i % 3])).collect();
        let wins = together(&pairs, |(ours, theirs)| fight(&data, ours, theirs, 8));
        let wins: Vec<u64> = wins.into_iter().map(|m| m.unwrap().percent()).collect();
        for i in 0..3 {
            let against_court = (0..3).any(|j| wins[3 * i + j] <= 50);
            assert!(against_court, "nothing beats {:?}: {wins:?}", court[i]);
            let against_valemark = (0..3).any(|j| wins[3 * j + i] >= 50);
            assert!(
                against_valemark,
                "nothing beats {:?}: {wins:?}",
                valemark[i]
            );
        }
    }
}
