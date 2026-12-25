//! Finding the way: one flow field serves every battalion with the same goal.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::hash::{Hash, Hasher};

use crate::hash::stable_hash;
use crate::{CELL_SIZE, Cell, Fx, Passage, Vec2};

const STRAIGHT: u32 = 10;
const DIAGONAL: u32 = 14;
/// Added next to obstacles, so that formations keep some distance.
const TIGHT: u32 = 12;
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

/// The way to one cell from everywhere that can reach it.
#[derive(Debug, PartialEq, Eq)]
pub struct FlowField {
    goal: Cell,
    width: i32,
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
        let width = map.width();
        let index = |cell: Cell| (cell.y * width + cell.x) as usize;
        let cells = (width * map.height()) as usize;
        let mut costs = vec![u32::MAX; cells];
        let mut next = vec![None; cells];
        let mut open = BinaryHeap::new();
        if map.passable(goal) {
            costs[index(goal)] = 0;
            open.push(Reverse((0, goal)));
        }
        // Outwards from the goal. Equal costs are taken in cell order, so the
        // result is the same everywhere.
        while let Some(Reverse((cost, cell))) = open.pop() {
            if cost > costs[index(cell)] {
                continue;
            }
            for (dx, dy) in NEIGHBOURS {
                let from = Cell::new(cell.x + dx, cell.y + dy);
                if !can_step(map, cell, dx, dy) {
                    continue;
                }
                let tight = NEIGHBOURS
                    .iter()
                    .any(|(dx, dy)| !map.passable(Cell::new(from.x + dx, from.y + dy)));
                let step = if dx == 0 || dy == 0 {
                    STRAIGHT
                } else {
                    DIAGONAL
                };
                let total = cost + step + if tight { TIGHT } else { 0 };
                if total < costs[index(from)] {
                    costs[index(from)] = total;
                    next[index(from)] = Some(cell);
                    open.push(Reverse((total, from)));
                }
            }
        }
        let checksum = stable_hash(&(goal, &next));
        Self {
            goal,
            width,
            next,
            checksum,
        }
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

/// Whether a step to a neighbour is possible. Diagonal steps don't cut corners.
fn can_step(map: Passage, from: Cell, dx: i32, dy: i32) -> bool {
    let at = |dx, dy| Cell::new(from.x + dx, from.y + dy);
    let (to, sides) = (at(dx, dy), [at(dx, 0), at(0, dy)]);
    let open = |cell| map.passable(cell);
    let level = |side| map.is_level(from, side) && map.is_level(side, to);
    open(to) && sides.into_iter().all(|side| open(side) && level(side))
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
}
