//! Matches between computer players, from an empty valley.

use std::fmt::Write;

use cairnhold_ai::Ai;
use cairnhold_sim::{Faction, PlayerId, Sim, TICKS_PER_SECOND};

/// Seconds between rows of the table.
const ROW: u64 = 30;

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
pub fn table(minutes: u64, seed: u64) -> String {
    let factions = [Faction::Valemark, Faction::HollowCourt];
    let mut sim = Sim::skirmish(seed, factions);
    let ids = [PlayerId(0), PlayerId(1)];
    let mut players = ids.map(Ai::new);
    let mut text = String::from(
        "| Time | Player | Money | Income a minute | Farms | Buildings | Battalions | Upgrades |\n\
         | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let ticks = minutes * 60 * u64::from(TICKS_PER_SECOND);
    for _ in 0..ticks {
        cairnhold_ai::step(&mut sim, &mut players);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_sides_show_in_each_row_of_time() {
        let table = table(1, 0);
        let rows: Vec<&str> = table.lines().skip(2).collect();
        assert_eq!(rows.len(), 4);
        assert!(rows[0].starts_with("| 0:30 | Valemark |"), "{}", rows[0]);
        assert!(rows[3].starts_with("| 1:00 | HollowCourt |"), "{}", rows[3]);
    }
}
