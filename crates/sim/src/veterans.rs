//! Experience, ranks, and replacements for the fallen.

use serde::Deserialize;

use crate::battalion::Soldier;
use crate::morale::CALM;
use crate::{Battalion, BuildingId, DataError, Fx, PlayerId, Sim, TICKS_PER_SECOND, Vec2};

/// Experience for destroying a whole battalion.
pub(crate) const WHOLE: Fx = Fx::from_int(100);
/// Metres from a haven within which battalions get replacements.
pub const HAVEN_REACH: i32 = 18;
/// Ticks between replacements.
const REPLACE: u32 = 3 * TICKS_PER_SECOND;

/// What a rank takes and gives. All but the experience is in percent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rank {
    pub experience: Fx,
    pub damage: u32,
    pub taken: u32,
    pub morale: u32,
}

/// From the lowest to the highest.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ranks(Vec<Rank>);

impl Ranks {
    /// The ranks that ship with the game.
    pub fn builtin() -> Result<Self, DataError> {
        Self::parse("ranks.ron", include_str!("../../../data/ranks.ron"))
    }

    /// Reads ranks from text. `file` is only used in errors.
    pub fn parse(file: &str, text: &str) -> Result<Self, DataError> {
        let error = |problem: String| DataError {
            file: file.into(),
            problem,
        };
        let ranks: Vec<Rank> = ron::from_str(text).map_err(|e| error(e.to_string()))?;
        let mut before = Fx::ZERO;
        for (i, rank) in ranks.iter().enumerate() {
            if rank.experience <= before {
                let problem = format!("rank {}: experience must be above the last", i + 1);
                return Err(error(problem));
            }
            before = rank.experience;
            for (name, percent) in [
                ("damage", rank.damage),
                ("taken", rank.taken),
                ("morale", rank.morale),
            ] {
                if !(1..=1000).contains(&percent) {
                    let problem = format!("rank {}: {name} must be from 1 to 1000", i + 1);
                    return Err(error(problem));
                }
            }
        }
        Ok(Self(ranks))
    }

    /// How many ranks this much experience is enough for.
    fn reached(&self, experience: Fx) -> usize {
        self.0.partition_point(|rank| rank.experience <= experience)
    }
}

/// A place where a player's battalions get replacements, such as a building.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Haven {
    pub owner: PlayerId,
    pub position: Vec2,
    /// The building that it belongs to, if any. They fall together.
    pub building: Option<BuildingId>,
}

impl Battalion {
    pub fn experience(&self) -> Fx {
        self.experience
    }

    /// 0 until it has earned one.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Morale when nothing has gone wrong.
    pub fn full_morale(&self) -> Fx {
        self.stats.morale * self.bonus(|rank| rank.morale)
    }

    pub(crate) fn bonus(&self, percent: impl Fn(&Rank) -> u32) -> Fx {
        self.gives
            .as_ref()
            .map_or(Fx::ONE, |rank| Fx::ratio(percent(rank) as i32, 100))
    }

    /// Experience for taking this much health from the enemy.
    pub(crate) fn learn(&mut self, enemy_health: Fx, enemy_total: Fx) {
        let fast = Fx::ratio(self.led.map_or(100, |led| led.learning) as i32, 100);
        self.experience += WHOLE * enemy_health / enemy_total * fast;
    }
}

impl Sim {
    /// Adds a place where a player's battalions get replacements.
    pub fn add_haven(&mut self, owner: PlayerId, position: Vec2) {
        let position = self.map.nearest_open_point(position);
        let building = None;
        self.havens.push(Haven {
            owner,
            position,
            building,
        });
    }

    pub fn havens(&self) -> &[Haven] {
        &self.havens
    }

    /// Gives battalions the ranks they have earned.
    pub(crate) fn promote(&mut self) {
        for battalion in &mut self.battalions {
            if battalion.is_hero() {
                battalion.level_up();
                continue;
            }
            let rank = self.ranks.reached(battalion.experience);
            if rank > battalion.rank {
                let before = battalion.full_morale();
                battalion.rank = rank;
                battalion.gives = Some(self.ranks.0[rank - 1]);
                battalion.morale += battalion.full_morale() - before;
            }
        }
    }

    /// Sends replacements to battalions that rest near one of their havens.
    pub(crate) fn reinforce(&mut self) {
        for battalion in &mut self.battalions {
            let resting = battalion.destination.is_none()
                && battalion.target.is_none()
                && battalion.calm > CALM
                && !battalion.routed
                && battalion.fades.is_none();
            let short = battalion.soldiers.len() < battalion.stats.soldiers as usize;
            let haven = self.havens.iter().find(|haven| {
                haven.owner == battalion.owner
                    && (haven.position - battalion.position).length() <= Fx::from_int(HAVEN_REACH)
            });
            let Some(haven) = haven.filter(|_| resting && short) else {
                battalion.replace_in = REPLACE;
                continue;
            };
            battalion.replace_in = battalion.replace_in.saturating_sub(1);
            if battalion.replace_in == 0 {
                battalion.replace_in = REPLACE;
                // They walk from there to their place in the formation.
                let health = battalion.stats.health;
                let soldier = Soldier::new(self.next_soldier, haven.position, health);
                battalion.soldiers.push(soldier);
                self.next_soldier += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attack, BattalionId, DamageType, GameData, Map};

    fn two_battalions() -> (Sim, BattalionId, BattalionId) {
        let data = GameData::builtin().unwrap();
        let mut sim = Sim::on_map(0, Map::from_drawing(&vec![".".repeat(60); 60]));
        let [a, b] = [(0, 20), (1, 100)].map(|(player, x)| {
            let at = Vec2::from_ints(x, 60);
            sim.spawn(
                PlayerId(player),
                &data.battalions["reedguard"],
                at,
                Vec2::ZERO,
            )
        });
        (sim, a, b)
    }

    #[test]
    fn builtin_ranks_get_better() {
        let ranks = Ranks::builtin().unwrap_or_else(|error| panic!("{error}"));
        assert!(!ranks.0.is_empty());
        for pair in ranks.0.windows(2) {
            assert!(pair[1].damage > pair[0].damage);
            assert!(pair[1].taken < pair[0].taken);
            assert!(pair[1].morale > pair[0].morale);
        }
    }

    #[test]
    fn a_bad_rank_is_named() {
        let good = "(experience: 10.0, damage: 110, taken: 90, morale: 110)";
        for (second, problem) in [
            (good.to_string(), "rank 2: experience"),
            (
                good.replace("10.0", "20.0").replace("90", "0"),
                "rank 2: taken",
            ),
        ] {
            let error = Ranks::parse("test.ron", &format!("[{good}, {second}]")).unwrap_err();
            assert!(error.to_string().contains(problem), "{error}");
        }
    }

    #[test]
    fn ranks_change_stats_as_the_data_says() {
        let (mut sim, veterans, recruits) = two_battalions();
        sim.ranks = Ranks::parse(
            "test.ron",
            "[(experience: 10.0, damage: 150, taken: 50, morale: 200)]",
        )
        .unwrap();
        sim.battalions[0].experience = Fx::from_int(10);
        sim.step();
        let battalion = sim.battalion(veterans).unwrap();
        assert_eq!(battalion.rank(), 1);
        assert_eq!(
            battalion.full_morale(),
            battalion.stats().morale * Fx::from_int(2)
        );
        assert_eq!(battalion.morale(), battalion.full_morale());
        let attack = Attack {
            damage: Fx::from_int(10),
            kind: DamageType::Crush,
        };
        let mut harm = |to: BattalionId, by: BattalionId| {
            let health = |sim: &Sim| sim.battalion(to).unwrap().soldiers()[0].health;
            let before = health(&sim);
            sim.hurt_from(to, 0, attack, Fx::ONE, Some(by));
            before - health(&sim)
        };
        let usual = harm(recruits, recruits);
        let close = |a: Fx, b: Fx| (a - b).abs() < Fx::ratio(1, 100);
        assert!(close(harm(recruits, veterans), usual * Fx::ratio(3, 2)));
        assert!(close(harm(veterans, recruits), usual * Fx::HALF));
    }

    #[test]
    fn a_battalion_destroyed_is_worth_a_hundred() {
        let (mut sim, a, b) = two_battalions();
        let attack = Attack {
            damage: Fx::from_int(5000),
            kind: DamageType::Crush,
        };
        for slot in 0..20 {
            // More than it takes, twice over, counts once.
            for _ in 0..2 {
                sim.hurt_from(b, slot, attack, Fx::ONE, Some(a));
            }
        }
        let gained = sim.battalion(a).unwrap().experience();
        assert!((gained - WHOLE).abs() < Fx::ratio(1, 10), "{gained:?}");
    }
}
