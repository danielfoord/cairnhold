//! The rules of Cairnhold, with no rendering, input or clock.
//!
//! This crate must stay deterministic: the same seed and commands always give
//! the same state. It therefore doesn't depend on Bevy.

mod battalion;
mod build;
mod building;
mod charge;
mod command;
mod damage;
mod data;
mod economy;
mod ending;
mod fight;
mod fixed;
mod gate;
mod hash;
mod hero;
mod house_rules;
mod map;
mod morale;
mod neutral;
mod orders;
mod path;
mod place;
mod powers;
mod river;
mod rng;
mod rules;
mod shoot;
mod siege;
mod sight;
mod skirmish;
mod steering;
mod swarm;
mod tops;
mod training;
mod upgrades;
mod veterans;
mod volley;
mod wall;

use sight::Sight;
use std::collections::{BTreeMap, BTreeSet};

pub use battalion::{Battalion, BattalionId, Destination, Soldier, Stance};
pub use building::{Building, BuildingId, BuildingStats, Leads, Refusal, Site};
pub use command::{Command, CommandQueue, PlayerId};
pub use damage::{Armour, Attack, DamageTable, DamageType};
pub use data::{
    Against, BattalionStats, DataError, Faction, GameData, Poison, Ranged, Swarm, Venom, Volley,
};
pub use economy::{Claim, Income};
pub use ending::{Ending, Tally};
pub use fight::ENGAGE;
pub use fixed::{Fx, Vec2};
pub use hash::first_difference;
pub use hero::{Ability, Effect, HeroStats, Led, Return};
pub use house_rules::HouseRules;
pub use map::{CELL_SIZE, Cell, Ground, Map, Passage, WALL_TOP, WATER_LEVEL};
pub use neutral::{Chest, Hold, Lair, Outpost};
pub use place::Place;
pub use powers::{CannotUse, Power, PowerEffect, Ring, Zone};
pub use river::{Cycle, Forecast, River};
pub use rng::Rng;
pub use rules::{CommandPoints, Rules};
pub use shoot::Projectile;
pub use siege::BuildingRank;
pub use sight::{View, Visibility};
pub use training::{CannotTrain, LONGEST_QUEUE, Rally, Training};
pub use upgrades::{CannotUpgrade, Gain, Study, Upgrade};
pub use veterans::{HAVEN_REACH, Haven, Rank};
pub use wall::WallPlan;

/// Simulation steps per second of game time.
pub const TICKS_PER_SECOND: u32 = 20;

/// Someone who takes part in a match.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Player {
    pub faction: Faction,
    pub money: u32,
    /// The upgrades they can buy for battalions, by their names in the data.
    pub researched: BTreeSet<String>,
    /// Heroes who have fallen and aren't back, with their experience.
    pub(crate) fallen: BTreeMap<String, Fx>,
    /// To spend on powers.
    pub(crate) points: u32,
    /// Harm done in battle since the last point.
    pub(crate) battle: Fx,
    /// The powers they have, with the ticks until each can be used again.
    pub(crate) powers: BTreeMap<String, u32>,
    pub(crate) sight: Sight,
    pub(crate) tally: Tally,
    /// Whether they have had a building that keeps them in the match.
    pub(crate) settled: bool,
    /// Whether they have lost the last of those.
    pub(crate) beaten: bool,
}

/// A running match.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Sim {
    seed: u64,
    house_rules: HouseRules,
    tick: u64,
    rng: Rng,
    map: Map,
    data: GameData,
    damage: DamageTable,
    havens: Vec<Haven>,
    /// How many soldiers have fallen on each cell.
    graves: BTreeMap<Cell, u32>,
    /// Powers at work, in the order they began.
    zones: Vec<Zone>,
    commands: CommandQueue,
    surrendered: BTreeSet<PlayerId>,
    players: BTreeMap<PlayerId, Player>,
    /// In order of their IDs.
    buildings: Vec<Building>,
    next_building: u32,
    /// In order of their IDs.
    battalions: Vec<Battalion>,
    next_battalion: u32,
    next_soldier: u32,
    /// In the order they were shot.
    projectiles: Vec<Projectile>,
    next_projectile: u32,
    /// In the order they were left.
    chests: Vec<Chest>,
    next_chest: u32,
}

impl Sim {
    pub fn new(seed: u64) -> Self {
        Self::on_map(seed, Map::river_valley(seed))
    }

    pub fn on_map(seed: u64, map: Map) -> Self {
        Self {
            seed,
            house_rules: HouseRules::default(),
            tick: 0,
            rng: Rng::new(seed),
            map,
            // These are part of the program and tested, so they can't fail in a match.
            data: GameData::builtin().unwrap_or_else(|error| panic!("{error}")),
            damage: DamageTable::builtin().unwrap_or_else(|error| panic!("{error}")),
            havens: Vec::new(),
            graves: BTreeMap::new(),
            zones: Vec::new(),
            commands: CommandQueue::default(),
            surrendered: BTreeSet::new(),
            players: BTreeMap::new(),
            buildings: Vec::new(),
            next_building: 0,
            battalions: Vec::new(),
            next_battalion: 0,
            next_soldier: 0,
            projectiles: Vec::new(),
            next_projectile: 0,
            chests: Vec::new(),
            next_chest: 0,
        }
    }

    /// Adds a player with the usual money, who can then build.
    pub fn join(&mut self, player: PlayerId, faction: Faction) {
        let money = self.data.rules.starting_money;
        self.players.insert(
            player,
            Player {
                faction,
                money,
                researched: BTreeSet::new(),
                fallen: BTreeMap::new(),
                points: self.data.rules.starting_points,
                battle: Fx::ZERO,
                powers: BTreeMap::new(),
                sight: Sight::nothing(&self.map),
                tally: Tally::default(),
                settled: false,
                beaten: false,
            },
        );
    }

    /// Adds a battalion in formation, on the nearest ground that can be walked on.
    /// For setting up a match, not for use during one.
    pub fn spawn(
        &mut self,
        owner: PlayerId,
        stats: &BattalionStats,
        position: Vec2,
        facing: Vec2,
    ) -> BattalionId {
        let id = BattalionId(self.next_battalion);
        self.next_battalion += 1;
        let position = self.map.nearest_open_point(position);
        let mut battalion = Battalion::new(
            id,
            owner,
            stats.clone(),
            position,
            facing,
            self.next_soldier,
        );
        self.next_soldier += stats.soldiers;
        for slot in 0..battalion.soldiers.len() {
            battalion.soldiers[slot].position =
                steering::place(self.map.for_player(owner), &battalion, slot);
        }
        self.battalions.push(battalion);
        self.look();
        id
    }

    /// Gives a command for the next tick.
    pub fn order(&mut self, player: PlayerId, command: Command) {
        self.schedule(self.tick + 1, player, command);
    }

    /// Gives a command for a chosen tick. One in the past runs on the next tick.
    pub fn schedule(&mut self, tick: u64, player: PlayerId, command: Command) {
        self.commands.push(tick.max(self.tick + 1), player, command);
    }

    /// What a player has ordered for the next tick so far. To give the same orders in
    /// another match with the same seed is to play the same match.
    pub fn given(&self, player: PlayerId) -> &[Command] {
        self.commands.due(self.tick + 1, player)
    }

    /// Advances the match by one tick.
    pub fn step(&mut self) {
        self.tick += 1;
        for (player, command) in self.commands.take_due(self.tick) {
            if !self.is_out(player) {
                self.apply(player, command);
            }
        }
        self.turn_river();
        self.raise();
        self.take_outposts();
        self.guard_lairs();
        self.pick_up();
        self.mind_gates();
        self.open_tops();
        self.earn();
        self.train_all();
        self.improve();
        self.repair();
        self.flee();
        self.aim_poison();
        self.chase();
        self.besiege();
        self.work();
        for battalion in &mut self.battalions {
            let map = self.map.for_battalion(battalion);
            battalion.step(map);
        }
        let foes = fight::find_foes(&self.map, &self.battalions);
        let walls = self.find_walls();
        steering::step(&self.map, &mut self.battalions, &foes, &walls);
        self.feed();
        self.lead();
        self.swarm();
        self.trample();
        self.strike(&foes, &walls);
        self.ram();
        self.shoot();
        self.land();
        self.sicken();
        self.run_powers();
        self.remove_dead();
        self.remove_fallen();
        self.find_beaten();
        self.promote();
        self.feel();
        self.mend();
        self.reload_abilities();
        self.fade();
        self.reinforce();
        self.keep_looking();
    }

    /// Takes health from one soldier. They leave at the end of the tick if none is
    /// left, so everyone who is hit in a tick can still hit back in it.
    pub fn hurt(&mut self, id: BattalionId, slot: usize, attack: Attack) {
        self.hurt_from(id, slot, attack, Fx::ONE, None);
    }

    /// The same, with how much more a blow does from the side it came from, and
    /// the battalion that gave it.
    pub(crate) fn hurt_from(
        &mut self,
        id: BattalionId,
        slot: usize,
        attack: Attack,
        side: Fx,
        by: Option<BattalionId>,
    ) {
        let find = |id| self.battalions.binary_search_by_key(&id, |b| b.id).ok();
        let by = by.and_then(find);
        let power = by.map_or(Fx::ONE, |by| {
            let by = &self.battalions[by];
            let led = by.led.map_or(100, |led| led.damage);
            let fed = Fx::ratio(100 + by.fed as i32, 100);
            let many = by.swarming().map_or(100, |swarm| swarm.damage);
            Fx::ratio(led as i32, 100) * Fx::ratio(many as i32, 100) * fed
        });
        let Ok(index) = self.battalions.binary_search_by_key(&id, |b| b.id) else {
            return;
        };
        let battalion = &mut self.battalions[index];
        let stands = battalion.soldiers.get(slot).map(|s| s.position);
        let cover = stands.map_or(Fx::ONE, |at| self.map.taken_at(at));
        let dealt = self.damage.dealt(attack, battalion.stats.armour)
            * side
            * power
            * cover
            * Fx::ratio(battalion.led.map_or(100, |led| led.taken) as i32, 100);
        if let Some(soldier) = battalion.soldiers.get_mut(slot) {
            let stood = soldier.health > Fx::ZERO;
            soldier.health -= dealt;
            let fell = stood && soldier.health <= Fx::ZERO;
            battalion.shaken(dealt, side);
            let (owner, award) = (battalion.owner, battalion.award());
            let bounty = battalion.stats.bounty;
            if let Some(by) = by.filter(|_| fell) {
                let by = &self.battalions[by];
                let (id, own) = (by.id, by.owner);
                self.teach(id, owner, award, bounty);
                if own != owner {
                    self.count(own, |tally| tally.killed += 1);
                }
            }
        }
    }

    fn remove_dead(&mut self) {
        for battalion in &mut self.battalions {
            let before = battalion.soldiers.len();
            for soldier in battalion.soldiers.iter().filter(|s| s.health <= Fx::ZERO) {
                let cell = Cell::containing(soldier.position);
                *self.graves.entry(cell).or_default() += 1;
            }
            battalion.remove_dead();
            let fallen = before - battalion.soldiers.len();
            battalion.mourn(fallen);
            if let Some(player) = self.players.get_mut(&battalion.owner) {
                player.tally.fallen += fallen as u32;
            }
        }
        self.remember_heroes();
        self.battalions.retain(|b| !b.soldiers.is_empty());
    }

    fn apply(&mut self, player: PlayerId, command: Command) {
        match command {
            Command::Surrender => {
                self.surrendered.insert(player);
            }
            Command::Move { battalions, to } => self.move_battalions(player, &battalions, to),
            Command::AttackMove { battalions, to } => {
                self.move_battalions(player, &battalions, to);
                for battalion in self.fighters(player, &battalions) {
                    battalion.engage_on_the_way();
                }
            }
            Command::ChoosePower { power } => self.choose_power(player, &power),
            Command::UsePower { power, at } => self.use_power(player, &power, at),
            Command::UseAbility { hero, ability } => self.use_ability(player, hero, &ability),
            Command::SetStance { battalions, stance } => {
                for battalion in self.chosen(player, &battalions) {
                    battalion.stance = stance;
                }
            }
            Command::PoisonBlades { battalions } => {
                for battalion in self.chosen(player, &battalions) {
                    battalion.poison_blades();
                }
            }
            Command::ShootPoison { battalions, target } => {
                self.order_poison(player, &battalions, target);
            }
            Command::SwapWeapons { battalions } => {
                for battalion in self.chosen(player, &battalions) {
                    battalion.swap_weapons();
                }
            }
            Command::Attack { battalions, target } => {
                if self
                    .view(player)
                    .battalion(target)
                    .is_none_or(|enemy| enemy.owner == player)
                {
                    return;
                }
                for battalion in self.fighters(player, &battalions) {
                    battalion.attack(target);
                }
            }
            Command::BuildWall { kind, from, to } => {
                self.buy_wall(player, &kind, from, to);
            }
            Command::ToggleGate { building } => self.toggle_gate(player, building),
            Command::Build {
                builders,
                kind,
                site,
            } => self.order_building(player, &builders, &kind, site),
            Command::Work { builders, building } => self.order_work(player, &builders, building),
            Command::AttackBuilding {
                battalions,
                building,
            } => self.attack_building(player, &battalions, building),
            Command::Sell { building } => self.sell(player, building),
            Command::Repair { building } => self.toggle_repair(player, building),
            Command::Research { building, upgrade } => self.research(player, building, &upgrade),
            Command::Improve { building } => self.improve_building(player, building),
            Command::CancelResearch { building } => self.cancel_research(player, building),
            Command::Upgrade {
                battalions,
                upgrade,
            } => self.upgrade(player, &battalions, &upgrade),
            Command::Train { building, kind } => self.train(player, building, &kind),
            Command::CancelTraining { building, place } => {
                self.cancel_training(player, building, place);
            }
            Command::SetRally { building, rally } => self.set_rally(player, building, rally),
        }
    }

    /// Those of the battalions that are the player's and take orders.
    pub(crate) fn chosen(
        &mut self,
        player: PlayerId,
        ids: &[BattalionId],
    ) -> impl Iterator<Item = &mut Battalion> {
        self.battalions
            .iter_mut()
            .filter(move |b| b.owner == player && !b.routed && ids.contains(&b.id))
    }

    /// The same, without builders.
    pub(crate) fn fighters(
        &mut self,
        player: PlayerId,
        ids: &[BattalionId],
    ) -> impl Iterator<Item = &mut Battalion> {
        self.chosen(player, ids).filter(|b| !b.stats.builds)
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn data(&self) -> &GameData {
        &self.data
    }

    pub fn player(&self, player: PlayerId) -> Option<&Player> {
        self.players.get(&player)
    }

    pub fn map(&self) -> &Map {
        &self.map
    }

    pub fn battalions(&self) -> &[Battalion] {
        &self.battalions
    }

    pub fn battalion(&self, id: BattalionId) -> Option<&Battalion> {
        let index = self.battalions.binary_search_by_key(&id, |b| b.id).ok()?;
        self.battalions.get(index)
    }

    /// Ticks played so far.
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// A hash of everything that affects the rest of the match.
    pub fn state_hash(&self) -> u64 {
        hash::stable_hash(self)
    }

    pub fn has_surrendered(&self, player: PlayerId) -> bool {
        self.surrendered.contains(&player)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_advances_one_tick() {
        let mut sim = Sim::new(7);
        sim.step();
        assert_eq!((sim.seed(), sim.tick()), (7, 1));
    }

    #[test]
    fn commands_run_on_their_tick() {
        let mut sim = Sim::new(0);
        sim.schedule(2, PlayerId(1), Command::Surrender);
        sim.step();
        assert!(!sim.has_surrendered(PlayerId(1)));
        sim.step();
        assert!(sim.has_surrendered(PlayerId(1)));
    }

    #[test]
    fn players_move_only_their_own_battalions() {
        let data = GameData::builtin().unwrap();
        let mut sim = Sim::new(0);
        let at = Vec2::from_ints(290, 60);
        let ids = [0, 1].map(|player| {
            let stats = &data.battalions["reedguard"];
            sim.spawn(PlayerId(player), stats, at, Vec2::ZERO)
        });
        let to = Destination {
            at: Vec2::from_ints(300, 60),
            facing: None,
        };
        let battalions = ids.to_vec();
        sim.order(PlayerId(0), Command::Move { battalions, to });
        sim.step();
        let positions = ids.map(|id| sim.battalion(id).unwrap().position());
        assert!(positions[0].x > at.x);
        assert_eq!(positions[1], at);
    }

    #[test]
    fn armour_decides_who_dies_and_empty_battalions_go() {
        let data = GameData::builtin().unwrap();
        let mut sim = Sim::new(0);
        let at = Vec2::from_ints(20, 20);
        let [pikes, swarm] = ["reedguard", "mossbound"]
            .map(|kind| sim.spawn(PlayerId(0), &data.battalions[kind], at, Vec2::ZERO));
        // 108 gets through to the pikemen, who have 320. The others have 50.
        let arrow = Attack {
            damage: Fx::from_int(120),
            kind: DamageType::Arrow,
        };
        for id in [pikes, swarm] {
            for slot in 0..30 {
                sim.hurt(id, slot, arrow);
            }
        }
        assert!(sim.battalion(swarm).is_some(), "gone before the tick ends");
        sim.step();
        assert_eq!(sim.battalion(pikes).unwrap().soldiers().len(), 15);
        assert_eq!(sim.battalion(swarm), None);
        // Orders to it, and more damage, do nothing.
        sim.hurt(swarm, 0, arrow);
        let to = Destination { at, facing: None };
        let battalions = vec![swarm, pikes];
        sim.order(PlayerId(0), Command::Move { battalions, to });
        sim.step();
    }

    #[test]
    fn late_commands_run_on_the_next_tick() {
        let mut sim = Sim::new(0);
        sim.step();
        sim.schedule(0, PlayerId(0), Command::Surrender);
        sim.step();
        assert!(sim.has_surrendered(PlayerId(0)));
    }
}
