//! Training battalions: queues, refunds and rally points.

use serde::{Deserialize, Serialize};

use crate::{
    BattalionId, Building, BuildingId, CommandPoints, Destination, Fx, PlayerId, Sim,
    TICKS_PER_SECOND, Vec2,
};

/// Battalions that can wait in one building.
pub const LONGEST_QUEUE: usize = 9;
/// Metres that new battalions walk away from the door when they have no rally point.
const CLEAR: Fx = Fx::from_int(10);

/// A battalion that is waiting or being trained.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Training {
    /// Its name in the data.
    pub kind: String,
    /// Training so far, in hundredths of a tick.
    done: u32,
    /// How much it takes, in the same.
    ticks: u32,
    /// What it cost.
    paid: u32,
}

/// Where new battalions go.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Rally {
    To(Vec2),
    /// Wherever this battalion is by then.
    Join(BattalionId),
}

/// Why a battalion can't be trained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CannotTrain {
    /// It isn't the player's building, isn't finished, or doesn't train these.
    NotHere,
    QueueFull,
    TooExpensive,
    ArmyTooLarge,
    /// The building must have this level first.
    NeedsLevel(usize),
    /// The player has this hero already.
    HeroIsHere,
}

impl std::fmt::Display for CannotTrain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NeedsLevel(level) => return write!(f, "Needs level {level}"),
            Self::NotHere => "Can't be trained here",
            Self::QueueFull => "The queue is full",
            Self::TooExpensive => "Not enough money",
            Self::ArmyTooLarge => "Not enough command points",
            Self::HeroIsHere => "Already with you",
        })
    }
}

impl Training {
    /// From 0 to 1.
    pub fn progress(&self) -> Fx {
        Fx::ratio(self.done as i32, self.ticks.max(1) as i32)
    }
}

impl Building {
    /// First the one that is being trained, then those that wait.
    pub fn queue(&self) -> &[Training] {
        &self.queue
    }

    pub fn rally(&self) -> Option<Rally> {
        self.rally
    }
}

impl Sim {
    /// Whether a player can add a battalion to a building's queue, and if not, why.
    pub fn can_train(
        &self,
        player: PlayerId,
        building: BuildingId,
        kind: &str,
    ) -> Result<(), CannotTrain> {
        let building = self
            .building(building)
            .filter(|b| b.owner == player && b.is_finished())
            .filter(|b| b.stats.trains.iter().any(|trained| trained == kind));
        let (Some(building), Some(stats)) = (building, self.data.battalions.get(kind)) else {
            return Err(CannotTrain::NotHere);
        };
        if let Some(level) = building.lacks_level(kind) {
            return Err(CannotTrain::NeedsLevel(level));
        }
        if building.queue.len() >= LONGEST_QUEUE {
            return Err(CannotTrain::QueueFull);
        }
        if self.has_hero(player, kind) {
            return Err(CannotTrain::HeroIsHere);
        }
        if self.price(player, kind) > Some(self.money(player)) {
            return Err(CannotTrain::TooExpensive);
        }
        if !self.command_points(player).fits(stats.command_points) {
            return Err(CannotTrain::ArmyTooLarge);
        }
        Ok(())
    }

    /// Pays for a battalion and puts it in the queue.
    pub(crate) fn train(&mut self, player: PlayerId, building: BuildingId, kind: &str) {
        if self.can_train(player, building, kind).is_err() {
            return;
        }
        let price = self.price(player, kind);
        let Some((cost, seconds)) = price.zip(self.train_time(player, kind)) else {
            return;
        };
        self.pay(player, cost);
        if let Some(building) = self.own_building(player, building) {
            building.queue.push(Training {
                kind: kind.into(),
                done: 0,
                ticks: 100 * (seconds * Fx::from_int(TICKS_PER_SECOND as i32)).floor() as u32,
                paid: cost,
            });
        }
    }

    /// Takes a battalion out of the queue and gives all its money back.
    pub(crate) fn cancel_training(&mut self, player: PlayerId, building: BuildingId, place: usize) {
        let Some(building) = self.own_building(player, building) else {
            return;
        };
        if place >= building.queue.len() {
            return;
        }
        let paid = building.queue.remove(place).paid;
        self.refund(player, paid);
    }

    pub(crate) fn set_rally(&mut self, player: PlayerId, building: BuildingId, rally: Rally) {
        if let Rally::Join(battalion) = rally
            && self.battalion(battalion).is_none_or(|b| b.owner != player)
        {
            return;
        }
        if let Some(building) = self.own_building(player, building)
            && !building.stats.trains.is_empty()
        {
            building.rally = Some(rally);
        }
    }

    pub(crate) fn own_building(
        &mut self,
        player: PlayerId,
        id: BuildingId,
    ) -> Option<&mut Building> {
        let index = self.buildings.binary_search_by_key(&id, |b| b.id).ok()?;
        Some(&mut self.buildings[index]).filter(|b| b.owner == player)
    }

    /// Continues the first battalion in each queue, and sends out those that are
    /// ready.
    pub(crate) fn train_all(&mut self) {
        for index in 0..self.buildings.len() {
            let owner = self.buildings[index].owner;
            let speed = self.buildings[index].speed();
            let Some(first) = self.buildings[index].queue.first_mut() else {
                continue;
            };
            first.done = (first.done + speed).min(first.ticks);
            if first.done < first.ticks {
                continue;
            }
            let kind = first.kind.clone();
            let Some(stats) = self.data.battalions.get(&kind).cloned() else {
                continue;
            };
            // The limit may have gone down since they were ordered. They wait inside.
            let points = CommandPoints {
                used: self.fielded(owner),
                ..self.command_points(owner)
            };
            if !points.fits(stats.command_points) {
                continue;
            }
            let building = &mut self.buildings[index];
            building.queue.remove(0);
            let (door, facing) = (
                building.site.door(building.stats.size),
                building.site.facing(),
            );
            let rally = building.rally;
            let id = self.spawn(owner, &stats, door + facing * Fx::from_int(3), facing);
            self.recall(owner, &kind);
            self.count(owner, |tally| tally.trained += 1);
            let at = match rally {
                Some(Rally::To(at)) => Some(at),
                Some(Rally::Join(other)) => self.battalion(other).map(|b| b.position),
                None => None,
            };
            let to = Destination {
                at: at.unwrap_or(door + facing * CLEAR),
                facing: None,
            };
            self.move_battalions(owner, &[id], to);
        }
    }

    /// Command points of the battalions on the field.
    pub(crate) fn fielded(&self, player: PlayerId) -> u32 {
        let own = self.battalions.iter().filter(|b| b.owner == player);
        own.map(|b| b.stats.command_points).sum()
    }

    /// Command points kept for battalions in queues.
    pub(crate) fn in_training(&self, player: PlayerId) -> u32 {
        let own = self.buildings.iter().filter(|b| b.owner == player);
        own.flat_map(|b| &b.queue)
            .filter_map(|training| self.data.battalions.get(&training.kind))
            .map(|stats| stats.command_points)
            .sum()
    }
}
