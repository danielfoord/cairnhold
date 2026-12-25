//! Soldiers on walls: how they get up, how they stand there, and what it gives them.

use crate::battalion::Battalion;
use crate::map::WALL_TOP;
use crate::{Attack, Cell, Fx, Map, Passage, PlayerId, Sim, Site, TICKS_PER_SECOND, Vec2};

/// How much more those on a wall do, and how much less they take.
const DAMAGE: Fx = Fx::ratio(6, 5);
const TAKEN: Fx = Fx::ratio(4, 5);
/// How much farther they shoot and see.
const RANGE: Fx = Fx::ratio(11, 10);
const SIGHT: Fx = Fx::ratio(23, 20);
/// The part of their health that a fall costs soldiers when a wall goes, or a flood.
pub(crate) const FALL: Fx = Fx::HALF;
/// Ticks until they are up again.
pub(crate) const DAZED: u32 = 2 * TICKS_PER_SECOND;

const SIDES: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

impl Map {
    pub(crate) fn is_on_wall(&self, at: Vec2) -> bool {
        self.climb(Cell::containing(at)) == WALL_TOP
    }

    pub(crate) fn damage_from(&self, at: Vec2) -> Fx {
        if self.is_on_wall(at) { DAMAGE } else { Fx::ONE }
    }

    pub(crate) fn taken_at(&self, at: Vec2) -> Fx {
        if self.is_on_wall(at) { TAKEN } else { Fx::ONE }
    }

    pub(crate) fn range_from(&self, at: Vec2) -> Fx {
        if self.is_on_wall(at) { RANGE } else { Fx::ONE }
    }

    pub(crate) fn sight_from(&self, at: Vec2) -> Fx {
        if self.is_on_wall(at) { SIGHT } else { Fx::ONE }
    }
}

impl Battalion {
    /// Metres at which it stops to shoot, from where it is.
    pub(crate) fn shoots_from(&self, map: &Map) -> Fx {
        self.shooting_distance() * map.range_from(self.position)
    }
}

/// Where the soldiers of a battalion on a wall stand: along it, two to a piece, as
/// there is no room for ranks.
pub(crate) struct Lineup {
    /// Cells of the wall, from the middle of the battalion outwards, and the place in
    /// this list of the one before each.
    cells: Vec<(Cell, usize)>,
}

impl Lineup {
    /// `None` if the battalion isn't on a wall.
    pub(crate) fn of(map: Passage, battalion: &Battalion) -> Option<Self> {
        let middle = Cell::containing(battalion.position);
        if map.climb(middle) != WALL_TOP {
            return None;
        }
        let wanted = battalion.soldiers.len().div_ceil(2);
        let mut cells = vec![(middle, 0)];
        let mut next = 0;
        while cells.len() < wanted && next < cells.len() {
            let (cell, _) = cells[next];
            for (x, y) in SIDES {
                let beside = Cell::new(cell.x + x, cell.y + y);
                let is_top = map.passable(beside) && map.climb(beside) == WALL_TOP;
                if is_top && cells.iter().all(|&(cell, _)| cell != beside) {
                    cells.push((beside, next));
                }
            }
            next += 1;
        }
        Some(Self { cells })
    }

    /// The next point for a soldier to walk to. `None` if they aren't on this stretch
    /// of wall.
    pub(crate) fn target(&self, map: Passage, slot: usize, from: Vec2) -> Option<Vec2> {
        let own = (slot / 2) % self.cells.len();
        let here = Cell::containing(from);
        let here = self.cells.iter().position(|&(cell, _)| cell == here)?;
        if here == own {
            return Some(self.post(map, slot));
        }
        // Outwards if their place is farther along this branch, or else back.
        let mut step = own;
        while step != 0 {
            let before = self.cells[step].1;
            if before == here {
                return Some(self.cells[step].0.center());
            }
            step = before;
        }
        Some(self.cells[self.cells[here].1].0.center())
    }

    fn post(&self, map: Passage, slot: usize) -> Vec2 {
        let (cell, _) = self.cells[(slot / 2) % self.cells.len()];
        let is_top = |x| map.climb(Cell::new(cell.x + x, cell.y)) == WALL_TOP;
        let aside = Fx::ratio(if slot.is_multiple_of(2) { 1 } else { -1 }, 2);
        let aside = if is_top(1) || is_top(-1) {
            Vec2::new(aside, Fx::ZERO)
        } else {
            Vec2::new(Fx::ZERO, aside)
        };
        cell.center() + aside
    }
}

impl Sim {
    /// Whether there is a wall of the player's right behind stairs.
    pub(crate) fn leads_up(&self, player: PlayerId, size: (i32, i32), site: Site) -> bool {
        let behind = |cell: Cell| {
            let facing = site.facing();
            Cell::containing(cell.center() - facing * Fx::from_int(crate::CELL_SIZE))
        };
        let cells: Vec<Cell> = site.cells(size).collect();
        cells.iter().map(|&cell| behind(cell)).any(|cell| {
            let mut own = self.buildings.iter().filter(|b| b.owner == player);
            !cells.contains(&cell) && own.any(|b| b.stats.wall && b.site.corner == cell)
        })
    }

    /// Where stairs fit against a player's wall, close to a point.
    pub fn stairs_site(&self, player: PlayerId, kind: &str, point: Vec2) -> Option<Site> {
        const REACH: i32 = 3;
        let stats = self.data.buildings.get(kind).filter(|stats| stats.stairs)?;
        let near = Cell::containing(point);
        (-REACH..=REACH)
            .flat_map(|y| (-REACH..=REACH).map(move |x| Cell::new(near.x + x, near.y + y)))
            .flat_map(|corner| [0, 1, 2, 3].map(|turns| Site { corner, turns }))
            .filter(|&site| self.can_stand(player, kind, site).is_ok())
            .min_by_key(|site| {
                let away = (site.middle(stats.size) - point).length();
                (away, site.corner.y, site.corner.x, site.turns)
            })
    }

    /// Lets soldiers onto walls and stairs that are finished.
    pub(crate) fn open_tops(&mut self) {
        let mut changed = false;
        for building in &mut self.buildings {
            let stats = &building.stats;
            if building.open || !(stats.wall || stats.stairs) || !building.is_finished() {
                continue;
            }
            let (middle, facing) = (building.site.middle(stats.size), building.site.facing());
            for cell in building.site.cells(stats.size) {
                let climb = if stats.wall {
                    WALL_TOP
                } else if (cell.center() - middle).dot(facing) > Fx::ZERO {
                    1
                } else {
                    2
                };
                self.map.set_climb(cell, climb);
            }
            building.open = true;
            changed = true;
        }
        if changed {
            self.map.find_regions();
            self.find_new_routes();
        }
    }

    /// Hurts those who stood on walls that are gone. Call it before the ground under
    /// them is cleared.
    pub(crate) fn fall(&mut self, gone: &[Cell]) {
        for battalion in &mut self.battalions {
            let cost = battalion.stats.health * FALL;
            for soldier in &mut battalion.soldiers {
                let cell = Cell::containing(soldier.position);
                if gone.contains(&cell) && self.map.climb(cell) > 0 {
                    soldier.health -= cost;
                    soldier.down = DAZED;
                }
            }
        }
        self.remove_dead();
    }
}

impl Attack {
    pub(crate) fn times(self, more: Fx) -> Self {
        Self {
            damage: self.damage * more,
            ..self
        }
    }
}
