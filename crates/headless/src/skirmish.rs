//! Matches between computer players, from an empty valley.

use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

use cairnhold_ai::{Ai, Skill};
use cairnhold_sim::{Ending, Faction, HouseRules, Place, PlayerId, Sim, TICKS_PER_SECOND};

/// Seconds between rows of the table.
const ROW: u64 = 30;

/// What whole matches are played with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Setup {
    pub place: Place,
    pub rules: HouseRules,
}

impl Setup {
    fn start(self, seed: u64, factions: Pairing) -> Sim {
        Sim::skirmish_in(self.place, seed, factions).with(self.rules)
    }
}

/// How a player stands at some moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Standing {
    pub money: u32,
    /// What their buildings earn in a minute.
    pub income: u32,
    pub farms: usize,
    /// Finished or not.
    pub buildings: usize,
    pub battalions: usize,
    pub upgrades: usize,
}

impl Standing {
    pub fn of(sim: &Sim, id: PlayerId) -> Self {
        let own: Vec<_> = sim.buildings().iter().filter(|b| b.owner() == id).collect();
        let earning = own.iter().filter(|b| b.is_finished());
        let income = earning.filter_map(|b| {
            let every = b.stats().income?.every.to_f32();
            Some(b.earns() as f32 * 60.0 / every)
        });
        let battalions = sim.battalions().iter().filter(|b| b.owner() == id);
        let battalions = battalions.filter(|b| !b.is_builder());
        Self {
            money: sim.money(id),
            income: income.sum::<f32>() as u32,
            farms: own.iter().filter(|b| b.stats().income.is_some()).count(),
            buildings: own.len(),
            battalions: battalions.count(),
            upgrades: sim.player(id).map_or(0, |player| player.researched.len()),
        }
    }
}

/// How two computer players grow, as a table in Markdown.
pub fn table(setup: Setup, minutes: u64, seed: u64) -> String {
    let factions = [Faction::Valemark, Faction::HollowCourt];
    let mut sim = setup.start(seed, factions);
    let ids = [PlayerId(0), PlayerId(1)];
    let mut players = ids.map(|id| Ai::new(id, Skill::Hard));
    let mut text = String::from(
        "| Time | Player | Money | Income a minute | Farms | Buildings | Battalions | Upgrades |\n\
         | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let ticks = minutes * 60 * u64::from(TICKS_PER_SECOND);
    for _ in 0..ticks {
        cairnhold_ai::step(&mut sim, &mut players);
        if let Some(Ending::Won(winner)) = sim.ending() {
            let seconds = sim.tick() / u64::from(TICKS_PER_SECOND);
            let faction = factions[usize::from(winner.0)];
            let _ = writeln!(
                text,
                "\n{faction:?} won after {}:{:02}.",
                seconds / 60,
                seconds % 60
            );
            break;
        }
        let every = ROW * u64::from(TICKS_PER_SECOND);
        if !sim.tick().is_multiple_of(every) {
            continue;
        }
        let seconds = sim.tick() / u64::from(TICKS_PER_SECOND);
        for (id, faction) in ids.into_iter().zip(factions) {
            let now = Standing::of(&sim, id);
            let time = format!("{}:{:02}", seconds / 60, seconds % 60);
            // Writing to a string can't fail.
            let _ = writeln!(
                text,
                "| {time} | {faction:?} | {} | {} | {} | {} | {} | {} |",
                now.money, now.income, now.farms, now.buildings, now.battalions, now.upgrades
            );
        }
    }
    text
}

/// Minutes after which a match counts as a draw.
const TOO_LONG: u64 = 40;

/// Who plays on which side of a match.
type Pairing = [Faction; 2];

/// What came of a match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Outcome {
    /// 0 or 1, or `None` for a draw.
    winner: Option<usize>,
    seconds: u64,
}

fn decide(setup: Setup, seed: u64, factions: Pairing, skills: [Skill; 2]) -> Outcome {
    let mut sim = setup.start(seed, factions);
    let [a, b] = skills;
    let mut players = [Ai::new(PlayerId(0), a), Ai::new(PlayerId(1), b)];
    let second = u64::from(TICKS_PER_SECOND);
    while sim.tick() < TOO_LONG * 60 * second {
        cairnhold_ai::step(&mut sim, &mut players);
        if let Some(Ending::Won(winner)) = sim.ending() {
            return Outcome {
                winner: Some(usize::from(winner.0)),
                seconds: sim.tick() / second,
            };
        }
    }
    Outcome {
        winner: None,
        seconds: TOO_LONG * 60,
    }
}

/// Does all the work on half of the computer's cores, and gives the results in order.
fn share_out<T: Sync, R: Send>(work: &[T], play: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, R)> = std::thread::scope(|scope| {
        let worker = || {
            let mut done = Vec::new();
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = work.get(index) else {
                    return done;
                };
                done.push((index, play(item)));
            }
        };
        let threads: Vec<_> = (0..cores.div_ceil(2))
            .map(|_| scope.spawn(worker))
            .collect();
        let results = threads.into_iter().filter_map(|thread| thread.join().ok());
        results.flatten().collect()
    });
    results.sort_by_key(|(index, _)| *index);
    results.into_iter().map(|(_, result)| result).collect()
}

/// Many matches for each pairing and start, as a table in Markdown.
pub fn matches(setup: Setup, rounds: u64) -> String {
    let (a, b) = (Faction::Valemark, Faction::HollowCourt);
    let pairings: [Pairing; 4] = [[a, b], [b, a], [a, a], [b, b]];
    let work: Vec<(u64, Pairing)> = pairings
        .into_iter()
        .flat_map(|pairing| (0..rounds).map(move |seed| (seed, pairing)))
        .collect();
    let outcomes = share_out(&work, |&(seed, pairing)| {
        decide(setup, seed, pairing, [Skill::Hard; 2])
    });
    let mut text = String::from(
        "| South | North | South won | North won | Draws | Usual length |\n\
         | --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    for (pairing, outcomes) in pairings.iter().zip(outcomes.chunks(rounds as usize)) {
        let won = |player| outcomes.iter().filter(|o| o.winner == player).count();
        let mut lengths: Vec<u64> = outcomes.iter().map(|o| o.seconds).collect();
        lengths.sort_unstable();
        let usual = lengths[lengths.len() / 2];
        let _ = writeln!(
            text,
            "| {:?} | {:?} | {} | {} | {} | {}:{:02} |",
            pairing[0],
            pairing[1],
            won(Some(0)),
            won(Some(1)),
            won(None),
            usual / 60,
            usual % 60
        );
    }
    text
}

/// Matches between computer players of different levels, as a table in Markdown. Each
/// pair of levels plays with all factions and from both starts.
pub fn levels(setup: Setup, rounds: u64) -> String {
    let pairs = [
        [Skill::Medium, Skill::Easy],
        [Skill::Hard, Skill::Medium],
        [Skill::Hard, Skill::Easy],
    ];
    let (a, b) = (Faction::Valemark, Faction::HollowCourt);
    let mut work = Vec::new();
    for pair in pairs {
        for factions in [[a, a], [b, b], [a, b], [b, a]] {
            for seed in 0..rounds {
                // Whether the better one starts in the north.
                work.extend([false, true].map(|swapped| (seed, factions, pair, swapped)));
            }
        }
    }
    let outcomes = share_out(&work, |&(seed, factions, [better, worse], swapped)| {
        let skills = if swapped {
            [worse, better]
        } else {
            [better, worse]
        };
        let winner = decide(setup, seed, factions, skills).winner;
        winner.map(|player| (player == 1) == swapped)
    });
    let mut text = String::from(
        "| Better | Worse | Matches | Better won | Worse won | Draws |\n\
         | --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    for ([better, worse], outcomes) in pairs.iter().zip(outcomes.chunks(rounds as usize * 8)) {
        let count = |wanted| outcomes.iter().filter(|o| **o == wanted).count();
        let all = outcomes.len();
        let won = count(Some(true));
        let _ = writeln!(
            text,
            "| {} | {} | {all} | {won} ({}%) | {} | {} |",
            better.name(),
            worse.name(),
            won * 100 / all,
            count(Some(false)),
            count(None)
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_sides_show_in_each_row_of_time() {
        let table = table(Setup::default(), 1, 0);
        let rows: Vec<&str> = table.lines().skip(2).collect();
        assert_eq!(rows.len(), 4);
        assert!(rows[0].starts_with("| 0:30 | Valemark |"), "{}", rows[0]);
        assert!(rows[3].starts_with("| 1:00 | HollowCourt |"), "{}", rows[3]);
    }

    /// `--levels` compares all levels in many more matches.
    #[test]
    fn a_hard_player_beats_an_easy_one() {
        let (a, b) = (Faction::Valemark, Faction::HollowCourt);
        let work = [([a, a], 0), ([b, b], 1), ([a, b], 1), ([b, a], 0)];
        let won = share_out(&work, |&(factions, better)| {
            let mut skills = [Skill::Easy; 2];
            skills[better] = Skill::Hard;
            decide(Setup::default(), 0, factions, skills).winner == Some(better)
        });
        let count = won.iter().filter(|won| **won).count();
        assert!(count >= 3, "{won:?}");
    }

    #[test]
    fn shared_work_keeps_its_order() {
        let work: Vec<u64> = (0..100).collect();
        let doubled: Vec<u64> = work.iter().map(|n| n * 2).collect();
        assert_eq!(share_out(&work, |n| n * 2), doubled);
    }
}
