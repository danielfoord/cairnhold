//! What several tests need.

use cairnhold_sim::{BattalionId, PlayerId, Sim, Site, Vec2};

/// A builder who stands beside a site.
pub fn builder(sim: &mut Sim, player: PlayerId, site: Site) -> Vec<BattalionId> {
    let at = Vec2::from_ints(2 * site.corner.x - 1, 2 * site.corner.y + 3);
    vec![builder_at(sim, player, at)]
}

pub fn builder_at(sim: &mut Sim, player: PlayerId, at: Vec2) -> BattalionId {
    let faction = sim.player(player).unwrap().faction;
    let mut kinds = sim.data().battalions.values();
    let kind = kinds.find(|b| b.builds && b.faction == faction);
    let kind = kind.unwrap().clone();
    sim.spawn(player, &kind, at, Vec2::from_ints(1, 0))
}
