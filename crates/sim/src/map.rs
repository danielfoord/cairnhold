//! The ground: heights, and where soldiers can walk.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};

use crate::hash::stable_hash;
use crate::place::from_pass;
use crate::{Battalion, Fx, Place, PlayerId, River, Rng, Vec2};

/// Metres along one side of a cell.
pub const CELL_SIZE: i32 = 2;

/// Height of the river's surface.
pub const WATER_LEVEL: Fx = Fx::ZERO;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ground {
    Grass,
    Rock,
    Water,
    /// Water shallow enough to wade.
    Ford,
    /// Trees too dense for soldiers in formation.
    Forest,
}

impl Ground {
    /// Whether one can walk on it, with the river as it is.
    fn passable(self, river: River) -> bool {
        match self {
            Self::Grass => true,
            Self::Rock | Self::Forest => false,
            Self::Ford => river != River::Flood,
            Self::Water => river == River::Ice,
        }
    }
}

/// A square of ground, counted from the south-west corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Cell {
    pub x: i32,
    pub y: i32,
}

impl Cell {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    pub fn containing(point: Vec2) -> Self {
        let size = Fx::from_int(CELL_SIZE);
        Self::new((point.x / size).floor(), (point.y / size).floor())
    }

    pub fn center(self) -> Vec2 {
        let along = |n: i32| Fx::from_int(n * CELL_SIZE) + Fx::from_int(CELL_SIZE) * Fx::HALF;
        Vec2::new(along(self.x), along(self.y))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Map {
    place: Place,
    width: i32,
    height: i32,
    /// One per cell corner, so one more each way than there are cells.
    heights: Vec<Fx>,
    ground: Vec<Ground>,
    river: River,
    /// Cells under buildings.
    built_on: Vec<bool>,
    /// A number for each cell, shared by all cells that can be walked between.
    /// Zero where nobody can walk.
    regions: Vec<u32>,
    /// How high up one stands in each cell: on the ground, on stairs or on a wall.
    climb: Vec<u8>,
    /// Regions on walls that no stairs lead to.
    cut_off: BTreeSet<u32>,
    /// The cells of gates that are open to their owners. They are built on too.
    gates: BTreeMap<Cell, Gate>,
    /// Where walls and gates have fallen and nothing was built since.
    rubble: BTreeSet<Cell>,
    /// Cells that opened, closed or changed height since routes were last renewed.
    changed: BTreeSet<Cell>,
    /// The regions of players with open gates.
    own_regions: BTreeMap<PlayerId, Vec<u32>>,
    checksum: u64,
}

/// The map is large and its ground doesn't change, so its hash is worked out only
/// once. The cells under buildings follow from the match's list of buildings. Rubble
/// and the river are all that is left to add.
impl Hash for Map {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.checksum.hash(state);
        self.rubble.hash(state);
        self.river.hash(state);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gate {
    owner: PlayerId,
    /// Whether somebody is in it.
    busy: bool,
}

/// How high up the top of a wall is. The ground is 0, and stairs are between them.
/// One can step only between cells that differ by one.
pub const WALL_TOP: u8 = 3;

/// Who wants to know where the way is open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Who {
    Player(PlayerId),
    /// Those who fight each other. They reach through a gate only while somebody
    /// is in it.
    Fighters,
}

/// The map as some find it: a gate is open to its owner and a wall to others.
#[derive(Clone, Copy)]
pub struct Passage<'a> {
    map: &'a Map,
    who: Who,
    /// Whether they are too big for stairs and walls.
    grounded: bool,
}

impl Passage<'_> {
    pub fn width(&self) -> i32 {
        self.map.width
    }

    pub fn height(&self) -> i32 {
        self.map.height
    }

    pub fn passable(&self, cell: Cell) -> bool {
        if self.map.passable(cell) {
            return !self.grounded || self.map.climb(cell) == 0;
        }
        self.map
            .gates
            .get(&cell)
            .is_some_and(|gate| match self.who {
                Who::Player(player) => gate.owner == player,
                Who::Fighters => gate.busy,
            })
    }

    fn region(&self, cell: Cell) -> u32 {
        let own = match &self.who {
            Who::Player(player) => self.map.own_regions.get(player),
            Who::Fighters => None,
        };
        if self.map.contains(cell) {
            own.unwrap_or(&self.map.regions)[self.map.index(cell)]
        } else {
            0
        }
    }

    pub fn climb(&self, cell: Cell) -> u8 {
        self.map.climb(cell)
    }

    pub(crate) fn is_level(&self, from: Cell, to: Cell) -> bool {
        self.map.is_level(from, to)
    }

    pub(crate) fn is_cut_off(&self, at: Vec2) -> bool {
        self.map.is_cut_off(at)
    }

    /// Whether one can walk from one place to the other. From a place where nobody
    /// can stand, one can walk anywhere.
    pub fn connects(&self, from: Vec2, to: Vec2) -> bool {
        let [from, to] = [from, to].map(|at| self.region(Cell::containing(at)));
        from == 0 || from == to
    }

    /// The cell nearest to `wanted` that can be walked to from `from`, or simply the
    /// nearest that can be walked on if `from` can't. `None` if there isn't any.
    pub fn nearest_reachable(&self, wanted: Cell, from: Cell) -> Option<Cell> {
        let region = self.region(from);
        let is_free = region == 0 || self.map.is_cut_off(from.center());
        let fits = |cell: &Cell| {
            let own = self.region(*cell);
            // Down from a wall without stairs, one can get to the ground, but not up.
            self.passable(*cell) && (own == region || is_free && self.map.climb(*cell) == 0)
        };
        if fits(&wanted) {
            return Some(wanted);
        }
        (0..self.map.height)
            .flat_map(|y| (0..self.map.width).map(move |x| Cell::new(x, y)))
            .filter(fits)
            .min_by_key(|cell| {
                let (dx, dy) = (i64::from(cell.x - wanted.x), i64::from(cell.y - wanted.y));
                dx * dx + dy * dy
            })
    }

    /// `wanted` itself if it can be walked to from `from`, or else the middle of the
    /// nearest cell that can.
    pub fn nearest_open_point(&self, wanted: Vec2, from: Vec2) -> Vec2 {
        let cell = Cell::containing(wanted);
        match self.nearest_reachable(cell, Cell::containing(from)) {
            Some(open) if open != cell => open.center(),
            _ => wanted,
        }
    }
}

/// Metres around a start that are flat and open.
const OPEN: i32 = 60;

impl Map {
    /// The map as a player's soldiers find it.
    pub fn for_player(&self, player: PlayerId) -> Passage<'_> {
        Passage {
            map: self,
            who: Who::Player(player),
            grounded: false,
        }
    }

    pub(crate) fn for_battalion(&self, battalion: &Battalion) -> Passage<'_> {
        Passage {
            grounded: battalion.stats.grounded,
            ..self.for_player(battalion.owner)
        }
    }

    pub(crate) fn for_fighters(&self) -> Passage<'_> {
        Passage {
            map: self,
            who: Who::Fighters,
            grounded: false,
        }
    }

    /// Opens the cells of a gate to its owner, or shuts them. Call `find_regions`
    /// afterwards.
    pub(crate) fn set_gate(&mut self, cells: &[Cell], open_to: Option<PlayerId>, busy: bool) {
        for &cell in cells {
            let before = match open_to {
                Some(owner) => self.gates.insert(cell, Gate { owner, busy }),
                None => self.gates.remove(&cell),
            };
            if before.map(|gate| gate.owner) != open_to {
                self.changed.insert(cell);
            }
        }
    }

    fn new(width: i32, height: i32, heights: Vec<Fx>, ground: Vec<Ground>) -> Self {
        assert_eq!(heights.len() as i32, (width + 1) * (height + 1));
        assert_eq!(ground.len() as i32, width * height);
        let checksum = stable_hash(&(width, height, &heights, &ground));
        Self {
            place: Place::default(),
            width,
            height,
            heights,
            regions: regions(
                width,
                height,
                |i| ground[i].passable(River::Calm),
                |_, _| true,
            ),
            built_on: vec![false; ground.len()],
            climb: vec![0; ground.len()],
            cut_off: BTreeSet::new(),
            gates: BTreeMap::new(),
            rubble: BTreeSet::new(),
            changed: BTreeSet::new(),
            own_regions: BTreeMap::new(),
            ground,
            river: River::Calm,
            checksum,
        }
    }

    /// Flat ground from a drawing, for tests. North is at the top.
    /// `.` is grass, `#` rock, `~` water, `=` a ford and `^` forest.
    pub fn from_drawing<Row: AsRef<str>>(rows: &[Row]) -> Self {
        let (width, height) = (rows[0].as_ref().len() as i32, rows.len() as i32);
        let ground = rows
            .iter()
            .rev()
            .flat_map(|row| row.as_ref().chars())
            .map(|c| match c {
                '.' => Ground::Grass,
                '#' => Ground::Rock,
                '~' => Ground::Water,
                '=' => Ground::Ford,
                '^' => Ground::Forest,
                _ => panic!("unknown ground {c:?}"),
            })
            .collect();
        let corners = (width + 1) * (height + 1);
        Self::new(width, height, vec![Fx::ZERO; corners as usize], ground)
    }

    /// The land of a place. Each seed makes another.
    pub fn of(place: Place, seed: u64) -> Self {
        let map = match place {
            Place::Valley => Self::river_valley(seed),
            Place::Highland => Self::highland(seed),
        };
        Self { place, ..map }
    }

    pub fn place(&self) -> Place {
        self.place
    }

    /// Whether anything on it floods and freezes.
    pub fn has_river(&self) -> bool {
        let wet = |ground: &Ground| matches!(ground, Ground::Water | Ground::Ford);
        self.ground.iter().any(wet)
    }

    /// Terraces with cliffs between them, broken where one can climb.
    fn highland(seed: u64) -> Self {
        /// Metres from one terrace up to the next, and how high the lowest is.
        const STEP: i32 = 7;
        const LOWEST: i32 = 3;
        let place = Place::Highland;
        let (wide, deep) = place.cells();
        let noise = Mirrored::new(place, seed);
        // From 0 on the level ground around fortresses, outposts and lairs to 1 in the
        // wild.
        let wild = |at: Vec2| {
            let level = place.neutrals().into_iter().map(|(_, east, north, _)| {
                let away = (at - Vec2::from_ints(east, north)).length();
                smooth((away - Fx::from_int(12)) / Fx::from_int(30))
            });
            level.fold(wild(place, at), |least, here| least.min(here))
        };
        // All that is level is as high as the third terrace, the middle one.
        let level = Fx::from_int(LOWEST + 2 * STEP);
        let mut heights = Vec::new();
        for y in 0..=deep {
            for x in 0..=wide {
                let at = Vec2::from_ints(x * CELL_SIZE, y * CELL_SIZE);
                let slope = noise.at(2, at, 72) * Fx::from_int(4);
                let terrace = Fx::from_int(slope.floor());
                let edge = (slope - terrace - Fx::HALF) * Fx::from_int(14) + Fx::HALF;
                let cliffs = terrace + smooth(edge);
                let climb = smooth((noise.at(3, at, 44) - Fx::ratio(62, 100)) * Fx::from_int(8));
                let pass = Fx::ONE - smooth((from_pass(at) - Fx::from_int(10)) / Fx::from_int(8));
                let climb = climb.max(pass);
                let steps = cliffs + (slope - cliffs) * climb;
                let rough = noise.at(5, at, 11) * Fx::HALF;
                let height = Fx::from_int(LOWEST) + steps * Fx::from_int(STEP) + rough;
                heights.push(level + (height - level) * wild(at));
            }
        }
        let mut ground = Vec::new();
        for y in 0..deep {
            for x in 0..wide {
                let corner = |dx, dy| heights[((y + dy) * (wide + 1) + x + dx) as usize];
                let corners = [corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)];
                let low = corners.into_iter().min().unwrap_or_default();
                let high = corners.into_iter().max().unwrap_or_default();
                let middle = Cell::new(x, y).center();
                let has_trees = noise.at(6, middle, 24) > Fx::ratio(68, 100);
                let has_trees = has_trees && from_pass(middle) > Fx::from_int(11);
                ground.push(if high - low > Fx::from_int(2) {
                    Ground::Rock
                } else if wild(middle) > Fx::ZERO && has_trees {
                    Ground::Forest
                } else {
                    Ground::Grass
                });
            }
        }
        join_land(wide, deep, &mut ground);
        Self::new(wide, deep, heights, ground)
    }

    /// Hills either side of a winding river that has two fords.
    pub fn river_valley(seed: u64) -> Self {
        let place = Place::Valley;
        let (wide, deep) = place.cells();
        let size = Vec2::from_ints(wide * CELL_SIZE, deep * CELL_SIZE);
        let mirrored = Mirrored::new(place, seed);
        let noise = &mirrored.noise;
        let noise_at = |layer, at, length| mirrored.at(layer, at, length);
        let wild = |at| wild(place, at);
        let from_river = |at: Vec2| {
            let bend = |y| noise.at(1, Vec2::new(Fx::ZERO, y), 48);
            let bend = (bend(at.y) - bend(size.y - at.y)) * Fx::from_int(40);
            (at.x - size.x * Fx::HALF - bend).abs()
        };
        let from_ford = |at: Vec2| {
            let quarter = size.y / Fx::from_int(4);
            let north = quarter * Fx::from_int(3);
            (at.y - quarter).abs().min((at.y - north).abs())
        };
        let mut heights = Vec::new();
        for y in 0..=deep {
            for x in 0..=wide {
                let at = Vec2::from_ints(x * CELL_SIZE, y * CELL_SIZE);
                let from_river = from_river(at);

                let wild = wild(at);
                let hills = noise_at(2, at, 56) * Fx::from_int(5) + noise_at(3, at, 11) * Fx::HALF;
                let rolling = Fx::from_int(2) + (hills - Fx::from_int(2)) * wild;
                let bank = smooth((from_river - Fx::from_int(6)) / Fx::from_int(14));
                let bed = Fx::from_int(-2);
                let mut ground_height = bed + (rolling + Fx::ONE - bed) * bank;

                // Rocky knolls, well away from the river.
                let knoll = smooth((noise_at(4, at, 26) - Fx::ratio(66, 100)) * Fx::from_int(6));
                if from_river > Fx::from_int(24) {
                    let crag = Fx::from_int(4) + noise_at(5, at, 7) * Fx::from_int(5);
                    ground_height += knoll * crag * wild;
                }

                if from_ford(at) <= Fx::from_int(8) {
                    ground_height = ground_height.max(Fx::ratio(-3, 10));
                }
                heights.push(ground_height);
            }
        }

        let mut ground = Vec::new();
        for y in 0..deep {
            for x in 0..wide {
                let corner = |dx, dy| heights[((y + dy) * (wide + 1) + x + dx) as usize];
                let corners = [corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)];
                let low = corners.into_iter().min().unwrap_or_default();
                let high = corners.into_iter().max().unwrap_or_default();
                // Tracks worn down to the fords stay open, however steep the bank.
                let middle = Cell::new(x, y).center();
                let track =
                    from_ford(middle) < Fx::from_int(7) && from_river(middle) < Fx::from_int(40);
                ground.push(if low < Fx::ratio(-1, 2) {
                    Ground::Water
                } else if low < WATER_LEVEL {
                    Ground::Ford
                } else if track {
                    Ground::Grass
                } else if high - low > Fx::from_int(2) {
                    Ground::Rock
                } else if wild(middle) > Fx::ZERO && noise_at(6, middle, 24) > Fx::ratio(74, 100) {
                    Ground::Forest
                } else {
                    Ground::Grass
                });
            }
        }
        join_land(wide, deep, &mut ground);
        Self::new(wide, deep, heights, ground)
    }

    /// Cells from west to east.
    pub fn width(&self) -> i32 {
        self.width
    }

    /// Cells from south to north.
    pub fn height(&self) -> i32 {
        self.height
    }

    /// The north-east corner, in metres. The south-west corner is zero.
    pub fn size(&self) -> Vec2 {
        Vec2::from_ints(self.width * CELL_SIZE, self.height * CELL_SIZE)
    }

    pub fn contains(&self, cell: Cell) -> bool {
        (0..self.width).contains(&cell.x) && (0..self.height).contains(&cell.y)
    }

    /// The ground of a cell. Everything off the map is rock.
    pub fn ground(&self, cell: Cell) -> Ground {
        if self.contains(cell) {
            self.ground[(cell.y * self.width + cell.x) as usize]
        } else {
            Ground::Rock
        }
    }

    /// Whether anyone can walk there. See `for_player` for gates.
    pub fn passable(&self, cell: Cell) -> bool {
        self.ground(cell).passable(self.river) && (!self.is_built_on(cell) || self.climb(cell) > 0)
    }

    /// How high up one stands in a cell: 0 on the ground, `WALL_TOP` on a wall, and
    /// 1 or 2 on stairs.
    pub fn climb(&self, cell: Cell) -> u8 {
        if self.contains(cell) {
            self.climb[self.index(cell)]
        } else {
            0
        }
    }

    /// Lets soldiers stand on a building. Call `find_regions` afterwards.
    pub(crate) fn set_climb(&mut self, cell: Cell, climb: u8) {
        let index = self.index(cell);
        self.climb[index] = climb;
        self.changed.insert(cell);
    }

    /// Whether a place is on a wall that no stairs lead to.
    pub(crate) fn is_cut_off(&self, at: Vec2) -> bool {
        let cell = Cell::containing(at);
        self.climb(cell) == WALL_TOP && self.cut_off.contains(&self.regions[self.index(cell)])
    }

    /// Whether one can step from a cell to one beside it, if both are open.
    pub(crate) fn is_level(&self, from: Cell, to: Cell) -> bool {
        self.climb(from).abs_diff(self.climb(to)) <= 1
    }

    pub fn is_built_on(&self, cell: Cell) -> bool {
        self.contains(cell) && self.built_on[self.index(cell)]
    }

    fn index(&self, cell: Cell) -> usize {
        (cell.y * self.width + cell.x) as usize
    }

    /// Closes the cells under a new building. Call `find_regions` afterwards.
    pub(crate) fn build_on(&mut self, cells: &[Cell]) {
        for &cell in cells {
            let index = self.index(cell);
            self.built_on[index] = true;
            self.rubble.remove(&cell);
            self.changed.insert(cell);
        }
    }

    pub(crate) fn find_regions(&mut self) {
        self.regions = self.regions_without(&[], self.river);
        let owners: BTreeSet<PlayerId> = self.gates.values().map(|gate| gate.owner).collect();
        self.own_regions = owners
            .into_iter()
            .map(|owner| {
                let mut open = self.open_cells(self.river);
                for (&cell, _) in self.gates.iter().filter(|(_, gate)| gate.owner == owner) {
                    open[self.index(cell)] = true;
                }
                (owner, self.regions_of(&open))
            })
            .collect();
        let mut grounded = BTreeSet::new();
        for (region, climb) in self.regions.iter().zip(&self.climb) {
            if *climb < WALL_TOP {
                grounded.insert(*region);
            }
        }
        let all: BTreeSet<u32> = self.regions.iter().copied().collect();
        self.cut_off = all.difference(&grounded).copied().collect();
    }

    /// Opens the cells under a building that is gone.
    pub(crate) fn clear(&mut self, cells: &[Cell]) {
        for &cell in cells {
            let index = self.index(cell);
            self.built_on[index] = false;
            self.climb[index] = 0;
            self.gates.remove(&cell);
            self.changed.insert(cell);
        }
        self.find_regions();
    }

    pub fn river(&self) -> River {
        self.river
    }

    /// Opens and shuts the cells of the river.
    pub(crate) fn set_river(&mut self, river: River) {
        let before = std::mem::replace(&mut self.river, river);
        for y in 0..self.height {
            for x in 0..self.width {
                let ground = self.ground[self.index(Cell::new(x, y))];
                if ground.passable(before) != ground.passable(river) {
                    self.changed.insert(Cell::new(x, y));
                }
            }
        }
        self.find_regions();
    }

    /// What is left of a wall. One can walk over it.
    pub(crate) fn leave_rubble(&mut self, cells: &[Cell]) {
        self.rubble.extend(cells);
    }

    /// Where walls and gates have fallen and nothing was built since.
    pub fn rubble(&self) -> impl Iterator<Item = Cell> + '_ {
        self.rubble.iter().copied()
    }

    pub fn is_rubble(&self, cell: Cell) -> bool {
        self.rubble.contains(&cell)
    }

    /// The cells that changed since this was last called.
    pub(crate) fn take_changed(&mut self) -> Vec<Cell> {
        std::mem::take(&mut self.changed).into_iter().collect()
    }

    /// Whether closing these cells would cut some open ground off from the rest while
    /// the river is calm.
    pub(crate) fn would_split(&self, cells: &[Cell]) -> bool {
        let count = |regions: &[u32]| regions.iter().max().copied().unwrap_or_default();
        let before = if self.river == River::Calm {
            count(&self.regions)
        } else {
            count(&self.regions_without(&[], River::Calm))
        };
        count(&self.regions_without(cells, River::Calm)) > before
    }

    fn open_cells(&self, river: River) -> Vec<bool> {
        (0..self.ground.len())
            .map(|i| self.ground[i].passable(river) && (!self.built_on[i] || self.climb[i] > 0))
            .collect()
    }

    fn regions_without(&self, closed: &[Cell], river: River) -> Vec<u32> {
        let mut open = self.open_cells(river);
        for &cell in closed {
            open[self.index(cell)] = false;
        }
        self.regions_of(&open)
    }

    fn regions_of(&self, open: &[bool]) -> Vec<u32> {
        let steps = |a: usize, b: usize| self.climb[a].abs_diff(self.climb[b]) <= 1;
        regions(self.width, self.height, |i| open[i], steps)
    }

    /// The nearest place on the ground that anyone can walk on.
    pub fn nearest_open_point(&self, wanted: Vec2) -> Vec2 {
        let cell = Cell::containing(wanted);
        if self.passable(cell) && self.climb(cell) == 0 {
            return wanted;
        }
        (0..self.height)
            .flat_map(|y| (0..self.width).map(move |x| Cell::new(x, y)))
            .filter(|&cell| self.passable(cell) && self.climb(cell) == 0)
            .min_by_key(|open| {
                let (dx, dy) = (i64::from(open.x - cell.x), i64::from(open.y - cell.y));
                dx * dx + dy * dy
            })
            .map_or(wanted, Cell::center)
    }

    /// Height of a cell corner. Corners off the map take the nearest edge's height.
    pub fn corner_height(&self, x: i32, y: i32) -> Fx {
        let (x, y) = (x.clamp(0, self.width), y.clamp(0, self.height));
        self.heights[(y * (self.width + 1) + x) as usize]
    }

    /// Height of the ground at a point, on a smooth surface (a cubic B-spline)
    /// guided by the corner heights. The drawn ground uses this too, so soldiers
    /// stand on what the player sees.
    pub fn height_at(&self, point: Vec2) -> Fx {
        let size = self.size();
        let cell_size = Fx::from_int(CELL_SIZE);
        let x = point.x.clamp(Fx::ZERO, size.x) / cell_size;
        let y = point.y.clamp(Fx::ZERO, size.y) / cell_size;
        let (cx, cy) = (x.floor(), y.floor());
        let across = spline_weights(x - Fx::from_int(cx));
        let along = spline_weights(y - Fx::from_int(cy));
        let mut height = Fx::ZERO;
        for (dy, &weight_y) in (-1..).zip(&along) {
            for (dx, &weight_x) in (-1..).zip(&across) {
                height += self.corner_height(cx + dx, cy + dy) * weight_x * weight_y;
            }
        }
        height
    }
}

/// Numbers the areas of open cells that are cut off from each other, from 1.
fn regions(
    width: i32,
    height: i32,
    open: impl Fn(usize) -> bool,
    steps: impl Fn(usize, usize) -> bool,
) -> Vec<u32> {
    let mut regions = vec![0; (width * height) as usize];
    let mut count = 0;
    for start in 0..regions.len() {
        if regions[start] != 0 || !open(start) {
            continue;
        }
        count += 1;
        regions[start] = count;
        let mut waiting = vec![start];
        while let Some(at) = waiting.pop() {
            for i in beside(width, height, at) {
                if regions[i] == 0 && open(i) && steps(at, i) {
                    regions[i] = count;
                    waiting.push(i);
                }
            }
        }
    }
    regions
}

/// The up to four cells that share an edge with a cell.
fn beside(width: i32, height: i32, cell: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (cell as i32 % width, cell as i32 / width);
    [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        .into_iter()
        .filter(move |(x, y)| (0..width).contains(x) && (0..height).contains(y))
        .map(move |(x, y)| (y * width + x) as usize)
}

/// Makes sure that all open land on each side of the river can be reached
/// without crossing it: paths are cut through forest, or rock if there's no
/// other way, and small pockets are filled in.
fn join_land(width: i32, height: i32, ground: &mut [Ground]) {
    const POCKET: usize = 12;
    // Areas that only water separates from all others.
    let mut finished = Vec::new();
    loop {
        let regions = regions(width, height, |i| ground[i] == Ground::Grass, |_, _| true);
        let mut areas: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (cell, &region) in regions.iter().enumerate() {
            if region != 0 {
                areas.entry(region).or_default().push(cell);
            }
        }
        // Each is known by its first cell, as numbers change when areas join.
        let Some((&region, cells)) = areas
            .iter()
            .filter(|(_, cells)| !finished.contains(&cells[0]))
            .min_by_key(|(_, cells)| cells.len())
        else {
            return;
        };
        if cells.len() < POCKET {
            for &cell in cells {
                ground[cell] = Ground::Rock;
            }
            continue;
        }
        match cheapest_path(width, height, ground, &regions, region, cells) {
            Some(path) => {
                for cell in path {
                    ground[cell] = Ground::Grass;
                }
                finished.clear();
            }
            None => finished.push(cells[0]),
        }
    }
}

/// The cells to clear to get from one area of land to the nearest other.
fn cheapest_path(
    width: i32,
    height: i32,
    ground: &[Ground],
    regions: &[u32],
    from: u32,
    cells: &[usize],
) -> Option<Vec<usize>> {
    let mut costs = vec![u32::MAX; ground.len()];
    let mut came_from = vec![None; ground.len()];
    let mut open = BinaryHeap::new();
    for &cell in cells {
        costs[cell] = 0;
        open.push(Reverse((0, cell)));
    }
    while let Some(Reverse((cost, cell))) = open.pop() {
        if regions[cell] != 0 && regions[cell] != from {
            return Some(
                std::iter::successors(came_from[cell], |&cell| came_from[cell])
                    .filter(|&cell| regions[cell] == 0)
                    .collect(),
            );
        }
        if cost > costs[cell] {
            continue;
        }
        for next in beside(width, height, cell) {
            let step = match ground[next] {
                Ground::Grass => 0,
                Ground::Forest => 1,
                Ground::Rock => 4,
                Ground::Water | Ground::Ford => continue,
            };
            if cost + step < costs[next] {
                costs[next] = cost + step;
                came_from[next] = Some(cell);
                open.push(Reverse((cost + step, next)));
            }
        }
    }
    None
}

/// How much the four nearest corners count, `t` of the way from the second to the third.
fn spline_weights(t: Fx) -> [Fx; 4] {
    let six = Fx::from_int(6);
    let rest = Fx::ONE - t;
    let first = rest * rest * rest / six;
    let last = t * t * t / six;
    let third = (Fx::ONE + (t + t * t - t * t * t) * Fx::from_int(3)) / six;
    // Taking the remainder keeps the sum at exactly one.
    [first, Fx::ONE - first - third - last, third, last]
}

/// Eases from 0 to 1, flat at both ends.
fn smooth(t: Fx) -> Fx {
    let t = t.clamp(Fx::ZERO, Fx::ONE);
    t * t * (Fx::from_int(3) - t * Fx::from_int(2))
}

/// From 0 in the open, flat land around a start to 1 in the wild.
fn wild(place: Place, at: Vec2) -> Fx {
    let away = place.starts().map(|start| (at - start).length()).min();
    let away = away.unwrap_or(Fx::from_int(OPEN));
    smooth((away - Fx::from_int(OPEN)) / Fx::from_int(30))
}

/// Hills that are the same from both starts: the map looks the same upside down.
struct Mirrored {
    noise: Noise,
    size: Vec2,
}

impl Mirrored {
    fn new(place: Place, seed: u64) -> Self {
        let (wide, deep) = place.cells();
        Self {
            noise: Noise(seed),
            size: Vec2::from_ints(wide * CELL_SIZE, deep * CELL_SIZE),
        }
    }

    fn at(&self, layer: u64, at: Vec2, spacing: i32) -> Fx {
        let other = self.noise.at(layer, self.size - at, spacing);
        let both = self.noise.at(layer, at, spacing) + other;
        // Two of them together vary less than one.
        (both - Fx::ONE) * Fx::ratio(7, 10) + Fx::HALF
    }
}

/// Smooth random hills, from 0 to 1.
struct Noise(u64);

impl Noise {
    fn at(&self, layer: u64, point: Vec2, spacing: i32) -> Fx {
        let (x, y) = (
            point.x / Fx::from_int(spacing),
            point.y / Fx::from_int(spacing),
        );
        let (ix, iy) = (x.floor(), y.floor());
        let (tx, ty) = (smooth(x - Fx::from_int(ix)), smooth(y - Fx::from_int(iy)));
        let value = |dx, dy| {
            let key = stable_hash(&(self.0, layer, ix + dx, iy + dy));
            Fx::ratio(Rng::new(key).below(1 << 12) as i32, 1 << 12)
        };
        let row = |dy| value(0, dy) + (value(1, dy) - value(0, dy)) * tx;
        row(0) + (row(1) - row(0)) * ty
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawing_has_north_at_the_top() {
        let map = Map::from_drawing(&["#~", ".="]);
        assert_eq!(map.ground(Cell::new(0, 0)), Ground::Grass);
        assert_eq!(map.ground(Cell::new(0, 1)), Ground::Rock);
        assert!(map.passable(Cell::new(1, 0)));
        assert!(!map.passable(Cell::new(1, 1)));
        assert!(!map.passable(Cell::new(-1, 0)));
    }

    #[test]
    fn finds_the_nearest_reachable_cell() {
        let map = Map::from_drawing(&["..~..", "..~.."]);
        let (west, east) = (Cell::new(0, 0), Cell::new(4, 0));
        assert_eq!(
            map.for_fighters().nearest_reachable(east, west),
            Some(Cell::new(1, 0))
        );
        assert_eq!(map.for_fighters().nearest_reachable(east, east), Some(east));
        // From the river itself, any bank will do.
        let river = Cell::new(2, 1);
        assert_eq!(
            map.for_fighters().nearest_reachable(river, river),
            Some(Cell::new(1, 1))
        );
        let sea = Map::from_drawing(&["~"]);
        assert_eq!(sea.for_fighters().nearest_reachable(west, west), None);
    }

    #[test]
    fn each_ford_joins_all_the_land() {
        let mut cut_off = Vec::new();
        for seed in 0..40 {
            let map = Map::river_valley(seed);
            let middle = map.width() * map.height() / 2;
            for south in [true, false] {
                // With the other ford closed, everything must still be joined.
                let open = |i: usize| match map.ground[i] {
                    Ground::Ford => ((i as i32) < middle) == south,
                    ground => ground == Ground::Grass,
                };
                let regions = regions(map.width(), map.height(), open, |_, _| true);
                let land = (0..regions.len()).filter(|&i| map.ground[i] == Ground::Grass);
                let areas: std::collections::BTreeSet<u32> = land.map(|i| regions[i]).collect();
                if areas.len() != 1 {
                    cut_off.push((seed, if south { "south" } else { "north" }));
                }
            }
        }
        assert!(
            cut_off.is_empty(),
            "{} fords of 80: {cut_off:?}",
            cut_off.len()
        );
    }

    #[test]
    fn joining_land_cuts_forest_before_rock_and_never_crosses_water() {
        let rows = [
            "....#....~....", //
            "....#....~....",
            "....^....~....",
            "....#....~....",
        ];
        let mut ground = Map::from_drawing(&rows).ground;
        join_land(14, 4, &mut ground);
        let expected = Map::from_drawing(&rows.map(|row| row.replace('^', "."))).ground;
        assert_eq!(ground, expected);
    }

    #[test]
    fn cells_and_points_agree() {
        for cell in [Cell::new(0, 0), Cell::new(7, 3), Cell::new(-1, 2)] {
            assert_eq!(Cell::containing(cell.center()), cell);
        }
    }

    /// Ground that rises one metre per metre to the east.
    fn ramp() -> Map {
        let heights = (0..=6).flat_map(|_| (0..=6).map(|x| Fx::from_int(x * CELL_SIZE)));
        Map::new(6, 6, heights.collect(), vec![Ground::Grass; 36])
    }

    #[test]
    fn height_follows_an_even_slope() {
        let map = ramp();
        for tenths in 20..100 {
            let x = Fx::ratio(tenths, 10);
            let error = (map.height_at(Vec2::new(x, Fx::from_int(5))) - x).abs();
            assert!(error < Fx::ratio(1, 100), "off by {error:?} at {x:?}");
        }
    }

    #[test]
    fn height_off_the_map_is_the_edge_height() {
        let map = ramp();
        let edge = map.height_at(Vec2::from_ints(12, 5));
        assert_eq!(map.height_at(Vec2::from_ints(50, 5)), edge);
    }

    #[test]
    fn highlands_have_cliffs_and_wide_ways_between_the_starts() {
        for seed in 0..20 {
            let map = Map::of(Place::Highland, seed);
            assert!(!map.has_river());
            let share = |wanted| {
                let cells = map.ground.iter().filter(|ground| **ground == wanted);
                cells.count() * 100 / map.ground.len()
            };
            let (rock, grass) = (share(Ground::Rock), share(Ground::Grass));
            assert!((3..20).contains(&rock), "seed {seed}: {rock}% rock");
            assert!(grass >= 50, "seed {seed}: {grass}% grass");
            // Open ground for 6 m all around: enough for a battalion to march through.
            let is_open = |i: usize| {
                let (x, y) = (i as i32 % map.width, i as i32 / map.width);
                let open = |dx, dy| map.ground(Cell::new(x + dx, y + dy)) == Ground::Grass;
                (-3..=3).all(|dy| (-3..=3).all(|dx| open(dx, dy)))
            };
            let regions = regions(map.width, map.height, is_open, |_, _| true);
            let of = |at| regions[map.index(Cell::containing(at))];
            let starts: Vec<u32> = Place::Highland.starts().map(of).collect();
            assert!(
                starts[0] != 0 && starts[0] == starts[1],
                "seed {seed}: no way"
            );
        }
    }

    #[test]
    fn valleys_have_a_river_with_two_fords() {
        for seed in 0..20 {
            let map = Map::river_valley(seed);
            let mut crossings = 0;
            let mut was_open = false;
            for y in 0..map.height() {
                let row: Vec<_> = (0..map.width())
                    .map(|x| map.ground(Cell::new(x, y)))
                    .collect();
                let deep = row.contains(&Ground::Water);
                assert!(
                    deep || row.contains(&Ground::Ford),
                    "seed {seed} row {y}: dry"
                );
                crossings += i32::from(!deep && !was_open);
                was_open = !deep;
            }
            assert_eq!(crossings, 2, "seed {seed}");
        }
    }
}
