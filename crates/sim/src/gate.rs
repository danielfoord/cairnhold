//! Gates: ways through a wall for their owner's soldiers only.

use crate::{BuildingId, BuildingStats, Cell, Fx, PlayerId, Sim, Site, Vec2};

/// Metres from a gate within which a battalion counts as going through it.
const NEAR: Fx = Fx::from_int(12);

impl crate::Building {
    /// Whether the owner wants a gate shut. It stays open until everyone is through.
    pub fn is_locked(&self) -> bool {
        self.locked
    }

    /// Whether the owner's soldiers can go through it.
    pub fn is_open(&self) -> bool {
        self.open
    }
}

impl Sim {
    /// The cells of walls that a new gate would take the place of.
    pub(crate) fn replaced(
        &self,
        player: PlayerId,
        stats: &BuildingStats,
        site: Site,
    ) -> Vec<Cell> {
        if !stats.gate {
            return Vec::new();
        }
        let cells: Vec<Cell> = site.cells(stats.size).collect();
        self.buildings
            .iter()
            .filter(|b| b.owner == player && b.stats.wall)
            .map(|b| b.site.corner)
            .filter(|corner| cells.contains(corner))
            .collect()
    }

    /// Whether nothing is built in front of a gate or behind it.
    pub(crate) fn has_room(&self, size: (i32, i32), site: Site) -> bool {
        let ahead = if site.turns.is_multiple_of(2) {
            (0, 1)
        } else {
            (1, 0)
        };
        let gate: Vec<Cell> = site.cells(size).collect();
        gate.iter().all(|cell| {
            [1, -1].into_iter().all(|way| {
                let beside = Cell::new(cell.x + ahead.0 * way, cell.y + ahead.1 * way);
                let is_free = self.map.passable(beside) && !self.map.is_built_on(beside);
                gate.contains(&beside) || is_free
            })
        })
    }

    pub(crate) fn replace_walls(&mut self, player: PlayerId, stats: &BuildingStats, site: Site) {
        let cells = self.replaced(player, stats, site);
        if !cells.is_empty() {
            self.map.clear(&cells);
            self.buildings
                .retain(|b| !(b.stats.wall && cells.contains(&b.site.corner)));
        }
    }

    /// Where a gate fits into a player's wall, close to a point.
    pub fn gate_site(&self, player: PlayerId, kind: &str, point: Vec2) -> Option<Site> {
        const REACH: i32 = 3;
        let stats = self.data.buildings.get(kind).filter(|stats| stats.gate)?;
        let near = Cell::containing(point);
        (-REACH..=REACH)
            .flat_map(|y| (-REACH..=REACH).map(move |x| Cell::new(near.x + x, near.y + y)))
            .flat_map(|corner| [0, 1].map(|turns| Site { corner, turns }))
            .filter(|&site| {
                let cells = site.cells(stats.size).count();
                self.replaced(player, stats, site).len() == cells
                    && self.can_stand(player, kind, site).is_ok()
            })
            .min_by_key(|site| {
                let away = (site.middle(stats.size) - point).length();
                (away, site.corner.y, site.corner.x, site.turns)
            })
    }

    pub(crate) fn toggle_gate(&mut self, player: PlayerId, id: BuildingId) {
        if let Some(building) = self.own_building(player, id)
            && building.stats.gate
        {
            building.locked = !building.locked;
        }
    }

    /// Opens gates that are finished, and shuts locked ones once nobody is in them
    /// and no battalion is halfway through.
    pub(crate) fn mind_gates(&mut self) {
        let mut changed = false;
        for index in 0..self.buildings.len() {
            let gate = &self.buildings[index];
            if !gate.stats.gate || !gate.is_finished() {
                continue;
            }
            let cells: Vec<Cell> = gate.site.cells(gate.stats.size).collect();
            let own = || self.battalions.iter().filter(|b| b.owner == gate.owner);
            let inside = |at: Vec2| cells.contains(&Cell::containing(at));
            let busy =
                own().any(|b| inside(b.position) || b.soldiers.iter().any(|s| inside(s.position)));
            let middle = gate.site.middle(gate.stats.size);
            let near = |at: Vec2| (at - middle).length() <= NEAR;
            // As if all gates were shut.
            let shut = self.map.for_fighters();
            let halfway = || {
                own().any(|b| {
                    let mut soldiers = b.soldiers.iter().map(|s| s.position);
                    soldiers.any(|at| near(at) && !shut.connects(b.position, at))
                })
            };
            let open = !gate.locked || gate.open && (busy || halfway());
            changed |= open != gate.open;
            let owner = open.then_some(gate.owner);
            self.map.set_gate(&cells, owner, busy);
            self.buildings[index].open = open;
        }
        if changed {
            self.map.find_regions();
            self.find_new_routes();
        }
    }
}
