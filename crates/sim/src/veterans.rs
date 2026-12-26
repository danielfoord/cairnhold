//! Experience, ranks, and replacements for the fallen.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::battalion::Soldier;
use crate::morale::CALM;
use crate::{
    Battalion, BattalionId, BuildingId, DataError, Fx, PlayerId, Sim, TICKS_PER_SECOND, Vec2,
};

/// Metres from a haven within which battalions get replacements.
pub const HAVEN_REACH: i32 = 20;
/// Ticks between replacements.
const REPLACE: u32 = 5 * TICKS_PER_SECOND;

/// One step of a ladder. Health and damage are for each soldier, on top of what the
/// ranks before gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rank {
    /// What it takes, from the start.
    pub experience: Fx,
    /// What an enemy learns when a soldier of this rank falls.
    pub award: Fx,
    #[serde(default)]
    pub health: Fx,
    #[serde(default)]
    pub damage: Fx,
}

/// Reads the ladders from text. `file` is only used in errors.
pub(crate) fn parse(file: &str, text: &str) -> Result<BTreeMap<String, Vec<Rank>>, DataError> {
    let error = |problem: String| DataError {
        file: file.into(),
        problem,
    };
    let ladders: BTreeMap<String, Vec<Rank>> =
        ron::from_str(text).map_err(|e| error(e.to_string()))?;
    for (id, ranks) in &ladders {
        if ranks.first().is_none_or(|rank| rank.experience != Fx::ZERO) {
            return Err(error(format!("{id}: must start at no experience")));
        }
        for (i, pair) in ranks.windows(2).enumerate() {
            let rank = pair[1];
            if rank.experience <= pair[0].experience {
                let problem = format!("{id}: rank {}: experience must be above the last", i + 2);
                return Err(error(problem));
            }
            if [rank.award, rank.health, rank.damage]
                .iter()
                .any(|gain| *gain < Fx::ZERO)
            {
                return Err(error(format!("{id}: rank {}: must not be below 0", i + 2)));
            }
        }
    }
    Ok(ladders)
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
        self.stats.morale
    }

    /// What an enemy learns when one of its soldiers falls.
    pub(crate) fn award(&self) -> Fx {
        let rank = self.stats.levels.get(self.rank);
        rank.map_or(Fx::ZERO, |rank| rank.award)
    }

    /// The damage that its ranks have added.
    pub(crate) fn ranks_damage(&self) -> Fx {
        let ranks = self.stats.levels.iter().take(self.rank + 1);
        ranks.fold(Fx::ZERO, |sum, rank| sum + rank.damage)
    }

    pub(crate) fn learn(&mut self, experience: Fx) {
        let fast = Fx::ratio(self.led.map_or(100, |led| led.learning) as i32, 100);
        self.experience += experience * fast;
    }

    /// Gives it the ranks that it has earned. Wounds stay as they are.
    pub(crate) fn rise(&mut self) {
        while let Some(next) = self.stats.levels.get(self.rank + 1).copied() {
            if next.experience > self.experience {
                return;
            }
            self.rank += 1;
            self.stats.health += next.health;
            for soldier in &mut self.soldiers {
                soldier.health += next.health;
            }
            self.stats.attack.damage += next.damage;
            for bow in [&mut self.stats.ranged, &mut self.stats.stowed]
                .into_iter()
                .flatten()
            {
                bow.attack.damage += next.damage;
            }
        }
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
            battalion.rise();
        }
    }

    /// Counts the fall of an enemy for a battalion and its player.
    pub(crate) fn teach(&mut self, id: BattalionId, enemy: PlayerId, award: Fx, bounty: u32) {
        let Ok(index) = self.battalions.binary_search_by_key(&id, |b| b.id) else {
            return;
        };
        let battalion = &mut self.battalions[index];
        let owner = battalion.owner;
        if owner != enemy {
            battalion.learn(award);
            self.earn_points(owner, award);
            self.pay_bounty(owner, bounty);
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
    fn a_bad_rank_is_named() {
        let first = "(experience: 0.0, award: 1.0)";
        for (ranks, problem) in [
            (
                "(experience: 5.0, award: 1.0)".to_string(),
                "none: must start",
            ),
            (format!("{first}, {first}"), "none: rank 2: experience"),
            (
                format!("{first}, (experience: 5.0, award: 1.0, health: -1.0)"),
                "none: rank 2: must not",
            ),
        ] {
            let text = format!("{{\"none\": [{ranks}]}}");
            let error = parse("test.ron", &text).unwrap_err();
            assert!(error.to_string().contains(problem), "{error}");
        }
    }

    #[test]
    fn a_rank_adds_health_and_damage_and_leaves_wounds() {
        let (mut sim, veterans, _) = two_battalions();
        let wound = Fx::from_int(30);
        sim.battalions[0].soldiers[0].health -= wound;
        let before = sim.battalions[0].stats.clone();
        // Enough for the third.
        sim.battalions[0].experience = Fx::from_int(100);
        sim.step();
        let battalion = sim.battalion(veterans).unwrap();
        assert_eq!(battalion.rank(), 2);
        let (health, damage) = (Fx::from_int(40), Fx::from_int(20));
        assert_eq!(battalion.stats().health, before.health + health);
        assert_eq!(
            battalion.stats().attack.damage,
            before.attack.damage + damage
        );
        let hurt = battalion.stats().health - wound;
        assert_eq!(battalion.soldiers()[0].health, hurt);
        assert_eq!(battalion.soldiers()[1].health, battalion.stats().health);
    }

    #[test]
    fn those_who_fall_teach_the_one_who_struck_last() {
        let (mut sim, a, b) = two_battalions();
        let attack = |damage| Attack {
            damage: Fx::from_int(damage),
            kind: DamageType::Crush,
        };
        sim.hurt_from(b, 0, attack(1), Fx::ONE, Some(a));
        assert_eq!(sim.battalion(a).unwrap().experience(), Fx::ZERO);
        for slot in 0..15 {
            // Nobody falls twice.
            for _ in 0..2 {
                sim.hurt_from(b, slot, attack(5000), Fx::ONE, Some(a));
            }
        }
        // 15 Tower Guards at 3 each.
        assert_eq!(sim.battalion(a).unwrap().experience(), Fx::from_int(45));
    }

    #[test]
    fn higher_ranks_teach_more() {
        let (mut sim, a, b) = two_battalions();
        sim.battalions[1].experience = Fx::from_int(200);
        sim.step();
        let attack = Attack {
            damage: Fx::from_int(5000),
            kind: DamageType::Crush,
        };
        sim.hurt_from(b, 0, attack, Fx::ONE, Some(a));
        assert_eq!(sim.battalion(a).unwrap().experience(), Fx::from_int(7));
    }
}
