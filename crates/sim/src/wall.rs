//! Walls: rows of small pieces, placed between two cells.

use crate::{BuildingId, Cell, PlayerId, Refusal, Sim, Site};

/// The most pieces to place at once.
const LONGEST: usize = 100;

/// What placing a wall would do.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WallPlan {
    /// Every new piece, and why some can't stand. Where the player has a wall
    /// already, there is none.
    pub pieces: Vec<(Cell, Result<(), Refusal>)>,
    /// Of the pieces that can stand.
    pub cost: u32,
}

impl WallPlan {
    pub fn standing(&self) -> impl Iterator<Item = Cell> {
        let pieces = self.pieces.iter();
        pieces
            .filter(|(_, answer)| answer.is_ok())
            .map(|&(cell, _)| cell)
    }
}

/// The cells from one to another, each sharing a side with the next, so that nobody
/// slips through between two corners.
fn row(from: Cell, to: Cell) -> impl Iterator<Item = Cell> {
    let (across, along) = ((to.x - from.x).abs(), (to.y - from.y).abs());
    let (east, north) = ((to.x - from.x).signum(), (to.y - from.y).signum());
    let (mut x, mut y) = (0, 0);
    let mut next = Some(from);
    std::iter::from_fn(move || {
        let now = next?;
        next = if (x, y) == (across, along) {
            None
        } else if (1 + 2 * x) * along < (1 + 2 * y) * across {
            x += 1;
            Some(Cell::new(now.x + east, now.y))
        } else {
            y += 1;
            Some(Cell::new(now.x, now.y + north))
        };
        Some(now)
    })
}

fn site(corner: Cell) -> Site {
    Site { corner, turns: 0 }
}

impl Sim {
    /// What a player would get by placing a wall between two cells now.
    pub fn plan_wall(&self, player: PlayerId, kind: &str, from: Cell, to: Cell) -> WallPlan {
        let Some(stats) = self.data.buildings.get(kind).filter(|stats| stats.wall) else {
            return WallPlan::default();
        };
        let has_wall = |cell: Cell| {
            let mut walls = self.buildings.iter().filter(|b| b.stats.wall);
            walls.any(|b| b.owner == player && b.site.corner == cell)
        };
        let pieces: Vec<_> = row(from, to)
            .take(LONGEST)
            .filter(|&cell| !has_wall(cell))
            .map(|cell| (cell, self.may_stand(player, kind, site(cell))))
            .collect();
        let standing = pieces.iter().filter(|(_, answer)| answer.is_ok()).count();
        WallPlan {
            cost: stats.cost * standing as u32,
            pieces,
        }
    }

    /// Starts all pieces that can stand, if the player can pay for all of them.
    pub(crate) fn buy_wall(&mut self, player: PlayerId, kind: &str, from: Cell, to: Cell) {
        let plan = self.plan_wall(player, kind, from, to);
        if plan.cost > self.money(player) || plan.cost == 0 {
            return;
        }
        for cell in plan.standing() {
            self.add_building(player, kind, site(cell));
        }
        self.pay(player, plan.cost);
        self.ground_changed();
    }

    /// Adds a finished wall for free. For setting up a match, not for use during one.
    pub fn found_wall(
        &mut self,
        player: PlayerId,
        kind: &str,
        from: Cell,
        to: Cell,
    ) -> Vec<BuildingId> {
        let mut built = Vec::new();
        for cell in row(from, to) {
            if self.can_stand(player, kind, site(cell)).is_ok()
                && let Some(id) = self.add_building(player, kind, site(cell))
            {
                self.complete(id);
                built.push(id);
            }
        }
        self.ground_changed();
        self.open_tops();
        self.look();
        built
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_has_no_gaps() {
        let from = Cell::new(10, 10);
        for (x, y) in [(20, 10), (10, 3), (17, 14), (3, 19), (10, 10), (20, 20)] {
            let to = Cell::new(x, y);
            let cells: Vec<Cell> = row(from, to).collect();
            assert_eq!((cells[0], *cells.last().unwrap()), (from, to));
            assert_eq!(cells.len() as i32, (x - 10).abs() + (y - 10).abs() + 1);
            for pair in cells.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                assert_eq!((a.x - b.x).abs() + (a.y - b.y).abs(), 1, "{a:?}, {b:?}");
            }
        }
    }
}
