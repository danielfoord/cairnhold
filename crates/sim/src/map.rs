//! The ground: heights, and where soldiers can walk.

use std::hash::{Hash, Hasher};

use crate::hash::stable_hash;
use crate::{Fx, Rng, Vec2};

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
    pub fn passable(self) -> bool {
        matches!(self, Self::Grass | Self::Ford)
    }
}

/// A square of ground, counted from the south-west corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
    width: i32,
    height: i32,
    /// One per cell corner, so one more each way than there are cells.
    heights: Vec<Fx>,
    ground: Vec<Ground>,
    checksum: u64,
}

/// The map is large and doesn't change, so its hash is worked out only once.
impl Hash for Map {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.checksum.hash(state);
    }
}

impl Map {
    fn new(width: i32, height: i32, heights: Vec<Fx>, ground: Vec<Ground>) -> Self {
        assert_eq!(heights.len() as i32, (width + 1) * (height + 1));
        assert_eq!(ground.len() as i32, width * height);
        let checksum = stable_hash(&(width, height, &heights, &ground));
        Self {
            width,
            height,
            heights,
            ground,
            checksum,
        }
    }

    /// Flat ground from a drawing, for tests. North is at the top.
    /// `.` is grass, `#` rock, `~` water, `=` a ford and `^` forest.
    pub fn from_drawing(rows: &[&str]) -> Self {
        let (width, height) = (rows[0].len() as i32, rows.len() as i32);
        let ground = rows
            .iter()
            .rev()
            .flat_map(|row| row.chars())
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

    /// Hills either side of a winding river that has two fords.
    pub fn river_valley(seed: u64) -> Self {
        const CELLS: i32 = 96;
        let noise = Noise(seed);
        let size = Fx::from_int(CELLS * CELL_SIZE);
        let mut heights = Vec::new();
        for y in 0..=CELLS {
            for x in 0..=CELLS {
                let at = Vec2::from_ints(x * CELL_SIZE, y * CELL_SIZE);
                let bend =
                    (noise.at(1, Vec2::new(Fx::ZERO, at.y), 48) - Fx::HALF) * Fx::from_int(60);
                let from_river = (at.x - size * Fx::HALF - bend).abs();

                let rolling = noise.at(2, at, 32) * Fx::from_int(6) + noise.at(3, at, 11);
                let bank = smooth((from_river - Fx::from_int(6)) / Fx::from_int(14));
                let bed = Fx::from_int(-2);
                let mut ground_height = bed + (rolling + Fx::ONE - bed) * bank;

                // Rocky knolls, well away from the river.
                let knoll = smooth((noise.at(4, at, 26) - Fx::ratio(66, 100)) * Fx::from_int(6));
                if from_river > Fx::from_int(24) {
                    let crag = Fx::from_int(4) + noise.at(5, at, 7) * Fx::from_int(5);
                    ground_height += knoll * crag;
                }

                let quarter = size / Fx::from_int(4);
                let from_ford = (at.y - quarter)
                    .abs()
                    .min((at.y - quarter * Fx::from_int(3)).abs());
                if from_ford <= Fx::from_int(8) {
                    ground_height = ground_height.max(Fx::ratio(-3, 10));
                }
                heights.push(ground_height);
            }
        }

        let mut ground = Vec::new();
        for y in 0..CELLS {
            for x in 0..CELLS {
                let corner = |dx, dy| heights[((y + dy) * (CELLS + 1) + x + dx) as usize];
                let corners = [corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)];
                let low = corners.into_iter().min().unwrap_or_default();
                let high = corners.into_iter().max().unwrap_or_default();
                ground.push(if low < Fx::ratio(-1, 2) {
                    Ground::Water
                } else if low < WATER_LEVEL {
                    Ground::Ford
                } else if high - low > Fx::from_int(2) {
                    Ground::Rock
                } else if low > Fx::from_int(2)
                    && noise.at(6, Cell::new(x, y).center(), 24) > Fx::ratio(64, 100)
                {
                    Ground::Forest
                } else {
                    Ground::Grass
                });
            }
        }
        Self::new(CELLS, CELLS, heights, ground)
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

    pub fn passable(&self, cell: Cell) -> bool {
        self.ground(cell).passable()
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
