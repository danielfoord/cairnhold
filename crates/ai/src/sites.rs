//! Where to put buildings.

use cairnhold_sim::{BuildingStats, CELL_SIZE, Cell, Fx, Ground, PlayerId, Site};

use crate::economy::Household;

/// Cells between the places it tries.
const STEP: i32 = 3;
/// Cells from the fortress within which it builds farms, and other buildings.
const REACH: [i32; 2] = [60, 30];
/// Cells to leave free around a building, for soldiers to get by.
const MARGIN: i32 = 2;
/// The least share of its land, in percent, that a farm is worth building for.
const ENOUGH: u32 = 30;
/// The same for players with this much money. Farms also make room for a larger army.
const ENOUGH_FOR_THE_RICH: u32 = 5;
const RICH: u32 = 1000;

/// Metres to stay away from the enemy's buildings.
const AWAY: Fx = Fx::from_int(60);

/// The best place that the player sees for a building: for a farm the one with most
/// land, for others the nearest to the fortress.
pub(crate) fn find(house: &Household, kind: &str, stats: &BuildingStats) -> Option<Site> {
    let (view, home) = (house.view, house.home);
    let middle = home.position();
    let (map, turns) = (view.map(), home.site().turns);
    let enough = if house.purse >= RICH {
        ENOUGH_FOR_THE_RICH
    } else {
        ENOUGH
    };
    let me = view.player();
    let others = view.buildings().filter(|b| b.owner() != me);
    let others = others.filter(|b| b.owner() != PlayerId::NOBODY);
    let enemies: Vec<_> = others.map(|b| b.position()).collect();
    let mut places = Vec::new();
    let reach = REACH[usize::from(stats.income.is_none())];
    for y in (-reach..=reach).step_by(STEP as usize) {
        for x in (-reach..=reach).step_by(STEP as usize) {
            let metres = |cells: i32| Fx::from_int(cells * CELL_SIZE);
            let at = middle + cairnhold_sim::Vec2::new(metres(x), metres(y));
            let site = Site::around(at, stats.size, turns);
            let is_open = |cell| map.contains(cell) && map.ground(cell) == Ground::Grass;
            if !site.cells(stats.size).all(is_open) {
                continue;
            }
            if !has_margin(house, stats, site) || blocks_a_door(house, stats, site) {
                continue;
            }
            let place = site.middle(stats.size);
            if enemies.iter().any(|&at| (at - place).length() < AWAY) {
                continue;
            }
            let far = (place - middle).length();
            let land = match stats.income {
                Some(_) => view.would_claim(kind, site).map_or(0, |c| c.percent()),
                None => 100,
            };
            if land >= enough {
                places.push((100 - land, far, site));
            }
        }
    }
    // Three metres farther away are as bad as a percent less land.
    places.sort_by_key(|&(less, far, site)| {
        let far = far.floor() as u32;
        (less + far / 3, site.corner)
    });
    let mut best = places.into_iter().map(|(_, _, site)| site);
    best.find(|&site| view.can_build(kind, site).is_ok())
}

/// Whether there is free ground all around.
fn has_margin(house: &Household, stats: &BuildingStats, site: Site) -> bool {
    let map = house.view.map();
    let (east, north) = site.extent(stats.size);
    let around = (-MARGIN..north + MARGIN)
        .flat_map(|y| (-MARGIN..east + MARGIN).map(move |x| (x, y)))
        .map(|(x, y)| Cell::new(site.corner.x + x, site.corner.y + y));
    let mut around = around.filter(|&cell| map.contains(cell));
    around.all(|cell| !map.is_built_on(cell))
}

/// Whether it would stand where battalions come out of another building.
fn blocks_a_door(house: &Household, stats: &BuildingStats, site: Site) -> bool {
    let middle = site.middle(stats.size);
    let (east, north) = site.extent(stats.size);
    let half = Fx::from_int(east.max(north) * CELL_SIZE / 2 + 4);
    house.own.iter().any(|building| {
        let out = building.site().facing() * Fx::from_int(6);
        let door = building.site().door(building.stats().size) + out;
        let trains = !building.stats().trains.is_empty();
        trains && (door - middle).length() < half
    })
}
