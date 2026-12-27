//! Where matches are played, and what is where in each.

use serde::{Deserialize, Serialize};

use crate::{CELL_SIZE, Fx, Vec2};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Place {
    /// Hills either side of a river with two fords.
    #[default]
    Valley,
    /// Broken terraces without a river. The ways between them are where the cliffs end.
    Highland,
}

/// A kind of building, metres east and north, and quarter turns.
type Neutral = (&'static str, i32, i32, u8);

/// Outposts and lairs, as many on the way of each player.
const VALLEY: [Neutral; 6] = [
    ("toll_post", 300, 250, 3),
    ("toll_post", 76, 62, 1),
    ("reaver_camp", 312, 196, 3),
    ("reaver_camp", 64, 116, 1),
    ("reaver_camp", 120, 70, 0),
    ("reaver_camp", 256, 242, 2),
];

/// As far from both starts as those of the source's map in the mountains.
const HIGHLAND: [Neutral; 6] = [
    ("toll_post", 229, 112, 3),
    ("toll_post", 171, 438, 1),
    ("reaver_camp", 103, 205, 0),
    ("reaver_camp", 297, 345, 2),
    ("reaver_camp", 324, 162, 3),
    ("reaver_camp", 76, 388, 1),
];

/// The passes through the highland from the southern start to the middle of the map, in
/// metres. Each goes on to the other start, the same upside down.
const PASSES: [&[(i32, i32)]; 3] = [
    &[(110, 98), (165, 245), (200, 275)],
    // Past an outpost and a lair in the east, to the lair near the other start.
    &[(110, 98), (229, 112), (324, 162), (335, 255), (297, 345)],
    // To the lair in the west.
    &[(110, 98), (103, 205)],
];

/// How far a point is from the nearest pass of the highland.
pub(crate) fn from_pass(at: Vec2) -> Fx {
    let (wide, deep) = Place::Highland.cells();
    let other = Vec2::from_ints(wide * CELL_SIZE, deep * CELL_SIZE) - at;
    let legs = PASSES.iter().flat_map(|pass| pass.windows(2));
    let point = |(east, north)| Vec2::from_ints(east, north);
    let away = legs.flat_map(|leg| {
        let (from, to) = (point(leg[0]), point(leg[1]));
        [at, other].map(|at| from_line(at, from, to))
    });
    away.min().unwrap_or_default()
}

/// How far a point is from the line between two others.
fn from_line(at: Vec2, from: Vec2, to: Vec2) -> Fx {
    let length = (to - from).length();
    let along = (to - from) * (Fx::ONE / length);
    let done = (at - from).dot(along).clamp(Fx::ZERO, length);
    (at - from - along * done).length()
}

impl Place {
    pub const ALL: [Self; 2] = [Self::Valley, Self::Highland];

    pub fn name(self) -> &'static str {
        match self {
            Self::Valley => "valley",
            Self::Highland => "highland",
        }
    }

    /// The place with a name, if there is one.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|place| place.name() == name)
    }

    /// Cells from west to east and from south to north.
    pub(crate) fn cells(self) -> (i32, i32) {
        match self {
            Self::Valley => (188, 156),
            Self::Highland => (200, 275),
        }
    }

    /// Where the players' fortresses go: metres east and north, and quarter turns.
    pub(crate) fn fortresses(self) -> [(i32, i32, u8); 2] {
        match self {
            Self::Valley => [(296, 60, 2), (80, 252, 0)],
            Self::Highland => [(110, 98, 2), (290, 452, 0)],
        }
    }

    pub(crate) fn neutrals(self) -> [Neutral; 6] {
        match self {
            Self::Valley => VALLEY,
            Self::Highland => HIGHLAND,
        }
    }

    pub fn starts(self) -> impl Iterator<Item = Vec2> + use<> {
        let at = |(east, north, _)| Vec2::from_ints(east, north);
        self.fortresses().into_iter().map(at)
    }
}
