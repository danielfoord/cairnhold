//! Carrying out orders given to several battalions at once.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::path::FlowField;
use crate::{Battalion, BattalionId, Cell, Destination, Fx, PlayerId, Sim, Vec2};

/// Metres between battalions standing in line.
const GAP: i32 = 2;
/// Battalions side by side, at least. More of them stand in rows, as many as there are
/// in each.
const ABREAST: usize = 3;

impl Sim {
    /// Sends the player's battalions somewhere, to stand side by side in rows.
    pub(crate) fn move_battalions(
        &mut self,
        player: PlayerId,
        ids: &[BattalionId],
        to: Destination,
    ) {
        let chosen: Vec<usize> = (0..self.battalions.len())
            .filter(|&i| {
                let battalion = &self.battalions[i];
                battalion.owner == player && !battalion.routed && ids.contains(&battalion.id)
            })
            .collect();
        if chosen.is_empty() {
            return;
        }

        let count = Fx::from_int(chosen.len() as i32);
        let mut middle = Vec2::ZERO;
        for &i in &chosen {
            middle += self.battalions[i].position * (Fx::ONE / count);
        }
        let forward = to.facing.unwrap_or(to.at - middle).normalized();
        let right = if forward == Vec2::ZERO {
            Vec2::from_ints(1, 0)
        } else {
            forward.right()
        };

        let abreast = (1..).find(|n| n * n >= chosen.len());
        let abreast = abreast.unwrap_or(1).max(ABREAST);
        // From front to back as they stand now, and in each row from left to right, so
        // that they don't cross over.
        let mut order = chosen;
        order.sort_by_key(|&i| {
            let battalion = &self.battalions[i];
            (Fx::ZERO - battalion.position.dot(forward), battalion.id)
        });
        let gap = Fx::from_int(GAP);
        let width = |b: &Battalion| b.stats.spacing * Fx::from_int(b.stats.files as i32) + gap;
        let depth = |b: &Battalion| {
            let ranks = b.stats.soldiers.div_ceil(b.stats.files.max(1));
            b.stats.spacing * Fx::from_int(ranks as i32) + gap
        };
        // Each with how far to the right and to the front it goes.
        let mut places: Vec<(usize, Fx, Fx)> = Vec::new();
        let mut back = Fx::ZERO;
        for row in order.chunks_mut(abreast) {
            row.sort_by_key(|&i| {
                let battalion = &self.battalions[i];
                (battalion.position.dot(right), battalion.id)
            });
            let row = || row.iter().map(|&i| (i, &self.battalions[i]));
            let deep = row().map(|(_, b)| depth(b)).max().unwrap_or_default();
            let total = row().fold(Fx::ZERO, |sum, (_, b)| sum + width(b));
            let mut left = Fx::ZERO - total * Fx::HALF;
            for (i, battalion) in row() {
                let wide = width(battalion);
                places.push((i, left + wide * Fx::HALF, Fx::ZERO - back - deep * Fx::HALF));
                left += wide;
            }
            back += deep;
        }

        let mut fields: BTreeMap<(Cell, bool), Arc<FlowField>> = BTreeMap::new();
        for (i, across, ahead) in places {
            let battalion = &mut self.battalions[i];
            // The middle of them all goes where they were sent.
            let place = to.at + right * across + forward * (ahead + back * Fx::HALF);

            let from = battalion.position;
            let map = self.map.for_battalion(battalion);
            let Some(goal) = map.nearest_reachable(Cell::containing(to.at), Cell::containing(from))
            else {
                continue;
            };
            let field = fields
                .entry((goal, battalion.stats.grounded))
                .or_insert_with(|| Arc::new(FlowField::new(map, goal)));
            battalion.order(
                Destination {
                    at: map.nearest_open_point(place, from),
                    facing: to.facing,
                },
                field.clone(),
            );
        }
    }
}
