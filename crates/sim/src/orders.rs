//! Carrying out orders given to several battalions at once.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::path::FlowField;
use crate::{Battalion, BattalionId, Cell, Destination, Fx, PlayerId, Sim, Vec2};

/// Metres between battalions standing in line.
const GAP: i32 = 2;

impl Sim {
    /// Sends the player's battalions somewhere, to stand side by side.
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

        // From left to right as they stand now, so that they don't cross over.
        let mut line = chosen;
        line.sort_by_key(|&i| {
            let battalion = &self.battalions[i];
            (battalion.position.dot(right), battalion.id)
        });
        let width = |battalion: &Battalion| {
            battalion.stats.spacing * Fx::from_int(battalion.stats.files as i32) + Fx::from_int(GAP)
        };
        let total = line
            .iter()
            .fold(Fx::ZERO, |sum, &i| sum + width(&self.battalions[i]));

        let mut fields: BTreeMap<(Cell, bool), Arc<FlowField>> = BTreeMap::new();
        let mut left = Fx::ZERO - total * Fx::HALF;
        for i in line {
            let battalion = &mut self.battalions[i];
            let width = width(battalion);
            let place = to.at + right * (left + width * Fx::HALF);
            left += width;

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
