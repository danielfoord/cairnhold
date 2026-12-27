//! Finding the way: one flow field serves every battalion with the same goal.

use std::cmp::Reverse;
use std::hash::{Hash, Hasher};

use crate::hash::stable_hash;
use crate::{CELL_SIZE, Cell, Fx, Passage, Vec2};

const STRAIGHT: u32 = 10;
const DIAGONAL: u32 = 14;
/// Added next to obstacles, so that formations keep some distance.
const TIGHT: u32 = 12;
/// The most that one step can cost.
const DEAREST: u32 = DIAGONAL + TIGHT;
/// How many cells ahead to look for a straight line.
const LOOK_AHEAD: usize = 14;

const NEIGHBOURS: [(i32, i32); 8] = [
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 0),
    (1, 1),
    (1, -1),
    (-1, -1),
    (-1, 1),
];

/// What is around each cell, looked up once, as finding the way asks for it many times.
/// It has a closed edge around the map, so that every cell has all its neighbours.
struct Grid {
    across: i32,
    open: Vec<bool>,
    climb: Vec<u8>,
    /// Next to something closed.
    tight: Vec<bool>,
}

impl Grid {
    fn new(map: Passage) -> Self {
        let (across, along) = (map.width() + 2, map.height() + 2);
        let cells = (across * along) as usize;
        let mut grid = Self {
            across,
            open: vec![false; cells],
            climb: vec![0; cells],
            tight: vec![false; cells],
        };
        for y in 0..map.height() {
            for x in 0..map.width() {
                let cell = Cell::new(x, y);
                let index = grid.index(cell);
                grid.open[index] = map.passable(cell);
                grid.climb[index] = map.climb(cell);
            }
        }
        for y in 0..map.height() {
            for x in 0..map.width() {
                let is_shut =
                    |(dx, dy): &(i32, i32)| !grid.open[grid.index(Cell::new(x + dx, y + dy))];
                let index = grid.index(Cell::new(x, y));
                grid.tight[index] = NEIGHBOURS.iter().any(is_shut);
            }
        }
        grid
    }

    fn index(&self, cell: Cell) -> usize {
        ((cell.y + 1) * self.across + cell.x + 1) as usize
    }

    /// Whether a step to a neighbour is possible. Diagonal steps don't cut corners.
    fn can_step(&self, from: Cell, dx: i32, dy: i32) -> bool {
        let at = |dx, dy| self.index(Cell::new(from.x + dx, from.y + dy));
        let (from, to, sides) = (at(0, 0), at(dx, dy), [at(dx, 0), at(0, dy)]);
        let is_level = |a: usize, b: usize| self.climb[a].abs_diff(self.climb[b]) <= 1;
        let fits = |side: usize| self.open[side] && is_level(from, side) && is_level(side, to);
        self.open[to] && sides.into_iter().all(fits)
    }
}

/// The way to one cell from everywhere that can reach it.
#[derive(Debug, PartialEq, Eq)]
pub struct FlowField {
    goal: Cell,
    width: i32,
    /// What it costs to get to the goal, by cell. `u32::MAX` where there is no way.
    costs: Vec<u32>,
    /// The next cell on the way, by cell. `None` at the goal and where there is no way.
    next: Vec<Option<Cell>>,
    checksum: u64,
}

/// Like the map, a field is large and never changes.
impl Hash for FlowField {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.checksum.hash(state);
    }
}

impl FlowField {
    pub fn new(map: Passage, goal: Cell) -> Self {
        let cells = (map.width() * map.height()) as usize;
        let mut field = Self {
            goal,
            width: map.width(),
            costs: vec![u32::MAX; cells],
            next: vec![None; cells],
            checksum: 0,
        };
        let mut open = Vec::new();
        if map.passable(goal) {
            let index = field.index(goal);
            field.costs[index] = 0;
            open.push(goal);
        }
        field.spread(map, open);
        field
    }

    pub fn goal(&self) -> Cell {
        self.goal
    }

    /// The field for the map as it is now, if only the `changed` cells differ from when
    /// this one was made. It is the same as a new one, but only the ways that led past
    /// those cells, or are shorter past them now, are worked out again.
    pub fn updated(&self, map: Passage, changed: &[Cell]) -> Self {
        let was_open = self.costs[self.index(self.goal)] == 0;
        if was_open != map.passable(self.goal) {
            return Self::new(map, self.goal);
        }
        let mut field = Self {
            goal: self.goal,
            width: self.width,
            costs: self.costs.clone(),
            next: self.next.clone(),
            checksum: 0,
        };
        let stale = self.led_past(map, changed);
        for &cell in &stale {
            let index = field.index(cell);
            field.costs[index] = u32::MAX;
            field.next[index] = None;
        }
        // On from the cells around them, whose way is still right.
        let near = stale.iter().flat_map(|cell| around(map, *cell));
        let open = near
            .filter(|near| field.costs[field.index(*near)] != u32::MAX)
            .collect();
        field.spread(map, open);
        field
    }

    /// The cells beside changed ones, and all whose way leads through those.
    fn led_past(&self, map: Passage, changed: &[Cell]) -> Vec<Cell> {
        let mut is_stale = vec![false; self.next.len()];
        // The goal is where it was.
        is_stale[self.index(self.goal)] = true;
        let mut stale = Vec::new();
        for &cell in changed {
            for near in around(map, cell).chain([cell]) {
                if !std::mem::replace(&mut is_stale[self.index(near)], true) {
                    stale.push(near);
                }
            }
        }
        let mut done = 0;
        while let Some(&cell) = stale.get(done) {
            done += 1;
            for near in around(map, cell) {
                let index = self.index(near);
                if self.next[index] == Some(cell) && !is_stale[index] {
                    is_stale[index] = true;
                    stale.push(near);
                }
            }
        }
        stale
    }

    /// Finds the way from all cells that are nearer through the open ones. Those have
    /// their cost already.
    fn spread(&mut self, map: Passage, mut open: Vec<Cell>) {
        let grid = Grid::new(map);
        // The most expensive first, to be taken from the end.
        open.sort_unstable_by_key(|cell| Reverse(self.costs[self.index(*cell)]));
        // Cells by what they cost, round and round, as no step costs more than there are
        // lists. In what order the cells of one list come makes no difference.
        let mut waiting: [Vec<Cell>; DEAREST as usize + 1] = Default::default();
        let mut count = 0;
        let mut cost = 0;
        loop {
            if count == 0 {
                // On to the next of the cells that were open at first.
                let Some(cell) = open.last() else { break };
                cost = self.costs[self.index(*cell)].max(cost);
            }
            while let Some(&cell) = open.last()
                && self.costs[self.index(cell)] <= cost
            {
                open.pop();
                // Its cost may have fallen since, and then it has been here.
                if self.costs[self.index(cell)] == cost {
                    waiting[(cost % (DEAREST + 1)) as usize].push(cell);
                    count += 1;
                }
            }
            for cell in std::mem::take(&mut waiting[(cost % (DEAREST + 1)) as usize]) {
                count -= 1;
                if cost > self.costs[self.index(cell)] {
                    continue;
                }
                for (dx, dy) in NEIGHBOURS {
                    if !grid.can_step(cell, dx, dy) {
                        continue;
                    }
                    let from = Cell::new(cell.x + dx, cell.y + dy);
                    let step = if dx == 0 || dy == 0 {
                        STRAIGHT
                    } else {
                        DIAGONAL
                    };
                    let tight = grid.tight[grid.index(from)];
                    let total = cost + step + if tight { TIGHT } else { 0 };
                    let index = self.index(from);
                    // Of equal ways, the first in this order, so that the result doesn't
                    // depend on which cells were worked out when.
                    let is_first = || {
                        self.next[index]
                            .is_some_and(|next| (cost, cell) < (self.costs[self.index(next)], next))
                    };
                    if total < self.costs[index] {
                        self.costs[index] = total;
                        self.next[index] = Some(cell);
                        waiting[(total % (DEAREST + 1)) as usize].push(from);
                        count += 1;
                    } else if total == self.costs[index] && is_first() {
                        self.next[index] = Some(cell);
                    }
                }
            }
            cost += 1;
        }
        self.checksum = stable_hash(&(self.goal, &self.next));
    }

    fn index(&self, cell: Cell) -> usize {
        (cell.y * self.width + cell.x) as usize
    }

    fn next(&self, cell: Cell) -> Option<Cell> {
        let inside = (0..self.width).contains(&cell.x) && cell.y >= 0;
        let index = inside.then(|| (cell.y * self.width + cell.x) as usize)?;
        self.next.get(index).copied().flatten()
    }

    /// A point to walk straight towards: the farthest one along the way that can
    /// be reached in a straight line. `None` at the goal, or if there is no way.
    pub fn waypoint(&self, map: Passage, from: Vec2) -> Option<Vec2> {
        let mut cell = self.next(Cell::containing(from))?;
        let mut waypoint = cell.center();
        for _ in 0..LOOK_AHEAD {
            let Some(ahead) = self.next(cell) else { break };
            if !line_is_clear(map, from, ahead.center()) {
                break;
            }
            waypoint = ahead.center();
            cell = ahead;
        }
        Some(waypoint)
    }
}

/// The up to eight cells around a cell.
fn around(map: Passage<'_>, cell: Cell) -> impl Iterator<Item = Cell> + use<> {
    let (width, height) = (map.width(), map.height());
    NEIGHBOURS
        .into_iter()
        .map(move |(dx, dy)| Cell::new(cell.x + dx, cell.y + dy))
        .filter(move |at| (0..width).contains(&at.x) && (0..height).contains(&at.y))
}

/// Whether a soldier could walk straight from one point to the other: every
/// cell the line touches, even at a corner, can be walked on, and none is a wall's
/// height above the next.
pub fn line_is_clear(map: Passage, from: Vec2, to: Vec2) -> bool {
    // Covers rounding, which could otherwise put a point just over a cell's edge.
    let margin = Fx::ratio(1, 64);
    let size = Fx::from_int(CELL_SIZE);
    let cell = |along: Fx| (along / size).floor();
    let (west, east) = if from.x <= to.x {
        (from, to)
    } else {
        (to, from)
    };
    let way = east - west;
    // Column by column, checking the cells between where the line enters and leaves.
    let mut before = None;
    (cell(west.x - margin)..=cell(east.x + margin)).all(|x| {
        let height_at = |edge: Fx| {
            let along = edge.clamp(west.x, east.x) - west.x;
            west.y + way.y * along / way.x
        };
        let (enter, leave) = if way.x == Fx::ZERO {
            (west.y, east.y)
        } else {
            let edge = Fx::from_int(x * CELL_SIZE);
            (height_at(edge - margin), height_at(edge + size + margin))
        };
        let (low, high) = (enter.min(leave) - margin, enter.max(leave) + margin);
        let rows = cell(low)..=cell(high);
        let west = before.replace(rows.clone());
        rows.clone().all(|y| {
            let here = Cell::new(x, y);
            let is_level = |x, y| map.is_level(Cell::new(x, y), here);
            map.passable(here)
                && (west.as_ref().is_none_or(|west| !west.contains(&y)) || is_level(x - 1, y))
                && (!rows.contains(&(y - 1)) || is_level(x, y - 1))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Map, PlayerId};

    const ME: PlayerId = PlayerId(0);

    /// Follows waypoints in half-metre steps. Returns the points passed.
    fn walk(map: &Map, from: Cell, goal: Cell) -> Vec<Vec2> {
        let field = FlowField::new(map.for_player(ME), goal);
        let mut at = from.center();
        let mut path = vec![at];
        while let Some(waypoint) = field.waypoint(map.for_player(ME), at) {
            at += (waypoint - at).clamped(Fx::HALF);
            path.push(at);
            assert!(path.len() < 2_000, "never arrives: at {at:?}");
        }
        path
    }

    #[test]
    fn goes_around_obstacles() {
        let map = Map::from_drawing(&[
            "........", //
            ".######.", "......#.", "......#.", "........",
        ]);
        let (from, goal) = (Cell::new(4, 2), Cell::new(7, 2));
        let path = walk(&map, from, goal);
        for point in &path {
            assert!(
                map.passable(Cell::containing(*point)),
                "blocked at {point:?}"
            );
        }
        assert_eq!(Cell::containing(path[path.len() - 1]), goal);
    }

    #[test]
    fn open_ground_is_crossed_in_a_straight_line() {
        let map = Map::from_drawing(&["............"; 12]);
        let path = walk(&map, Cell::new(1, 1), Cell::new(10, 6));
        let straight = (path[path.len() - 1] - path[0]).length();
        let walked = Fx::HALF * Fx::from_int(path.len() as i32);
        assert!(
            walked < straight * Fx::ratio(11, 10),
            "walked {walked:?} for {straight:?}"
        );
    }

    #[test]
    fn a_line_that_clips_a_corner_is_not_clear() {
        let map = Map::from_drawing(&["...", ".#.", "..."]);
        let point = |x, y| Vec2::new(Fx::ratio(x, 10), Fx::ratio(y, 10));
        // Rock covers 2 to 4 both ways. This line crosses its corner for 0.1 m.
        for (from, to) in [((10, 31), (31, 10)), ((31, 10), (10, 31))] {
            assert!(!line_is_clear(
                map.for_player(ME),
                point(from.0, from.1),
                point(to.0, to.1)
            ));
        }
        assert!(line_is_clear(
            map.for_player(ME),
            point(10, 28),
            point(28, 10)
        ));
        assert!(line_is_clear(
            map.for_player(ME),
            point(10, 5),
            point(10, 55)
        ));
        assert!(!line_is_clear(
            map.for_player(ME),
            point(30, 5),
            point(30, 55)
        ));
    }

    #[test]
    fn does_not_squeeze_between_diagonal_obstacles() {
        let map = Map::from_drawing(&[".#", "#."]);
        let field = FlowField::new(map.for_player(ME), Cell::new(0, 1));
        assert_eq!(
            field.waypoint(map.for_player(ME), Cell::new(1, 0).center()),
            None
        );
    }

    #[test]
    fn the_same_map_gives_the_same_field() {
        let map = Map::river_valley(5);
        let goal = Cell::new(10, 10);
        assert_eq!(
            FlowField::new(map.for_player(ME), goal),
            FlowField::new(map.for_player(ME), goal)
        );
    }

    #[test]
    fn an_updated_field_is_the_same_as_a_new_one() {
        let mut dice = crate::Rng::new(7);
        let mut map = Map::river_valley(3);
        let goal = map
            .for_player(ME)
            .nearest_reachable(Cell::new(20, 30), Cell::new(20, 30))
            .unwrap();
        let mut field = FlowField::new(map.for_player(ME), goal);
        for round in 0..60 {
            // A stretch of wall goes up, opens its top, or falls.
            let (x, y) = (dice.below(80) as i32, dice.below(90) as i32);
            let cells: Vec<Cell> = (0..12).map(|i| Cell::new(x + i, y + i / 4)).collect();
            match round % 3 {
                0 => map.build_on(&cells),
                1 => {
                    map.build_on(&cells);
                    cells.iter().for_each(|&cell| map.set_climb(cell, 3));
                }
                _ => map.clear(&cells),
            }
            let changed = map.take_changed();
            field = field.updated(map.for_player(ME), &changed);
            let new = FlowField::new(map.for_player(ME), goal);
            assert!(field == new, "round {round}, at {x} {y}");
        }
    }

    #[test]
    fn a_breach_leaves_most_ways_as_they_were() {
        let mut map = Map::from_drawing(&vec![".".repeat(60); 60]);
        let wall: Vec<Cell> = (0..50).map(|x| Cell::new(x, 30)).collect();
        map.build_on(&wall);
        map.take_changed();
        let field = FlowField::new(map.for_player(ME), Cell::new(25, 10));
        let behind = Cell::new(25, 50);
        let before = field.costs[field.index(behind)];

        map.clear(&wall[24..27]);
        let changed = map.take_changed();
        let worked_out = field.led_past(map.for_player(ME), &changed).len();
        assert!(worked_out < 400, "{worked_out} of 3,600 cells");
        let field = field.updated(map.for_player(ME), &changed);
        let after = field.costs[field.index(behind)];
        assert!(after * 3 < before * 2, "{after} after {before}");
    }
}
