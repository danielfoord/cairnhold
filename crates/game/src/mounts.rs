//! The figures of those who charge: Fordlance riders and Rootstags.

use bevy::prelude::*;

use crate::{
    builder::Builder,
    soldiers::{FLINT, Gear, RIVER_STEEL},
};

/// Metres covered in one cycle of a gallop.
pub const STRIDE: f32 = 5.2;

/// Four legs at a gallop, or standing. `at` is the hip of the front right one.
fn legs(f: &mut Builder, phase: Option<f32>, at: Vec3, back: f32, thick: f32, colors: [Vec3; 2]) {
    for (i, (side, z, offset)) in [
        (1.0, at.z, 0.0),
        (-1.0, at.z, 0.7),
        (1.0, back, 2.9),
        (-1.0, back, 3.6),
    ]
    .into_iter()
    .enumerate()
    {
        let (swing, fold) = match phase {
            Some(phase) => {
                let angle = phase + offset;
                (angle.sin() * 0.75, angle.cos().max(0.0) * 1.1)
            }
            None => ([0.04, -0.08, 0.06, -0.05][i], 0.0),
        };
        let hip = Vec3::new(at.x * side, at.y, z);
        let half = at.y / 2.0;
        // Forward is -z.
        let down = |angle: f32| Vec3::new(0.0, -angle.cos(), -angle.sin()) * half;
        let knee = hip + down(swing + fold * 0.3);
        let mut hoof = knee + down(swing - fold);
        hoof.y = hoof.y.max(0.06);
        f.limb(hip, knee, [thick * 1.9, thick], colors[0]);
        f.limb(knee, hoof, [thick, thick * 0.75], colors[0] * 0.85);
        f.limb(
            hoof + Vec3::Y * 0.09,
            hoof - Vec3::Y * 0.05,
            [thick * 0.8, thick * 1.25],
            colors[1],
        );
    }
}

/// The body rocks and rises at a gallop.
fn gait(phase: Option<f32>) -> (Vec3, Quat) {
    phase.map_or((Vec3::ZERO, Quat::IDENTITY), |phase| {
        let rise = Vec3::Y * (phase + 0.8).sin() * 0.09;
        (rise, Quat::from_rotation_x(phase.cos() * 0.07))
    })
}

/// Valemark heavy horse: a bay under a teal cloth, its rider with a long lance.
pub fn fordlance(phase: Option<f32>, coarse: bool, gear: Gear) -> Mesh {
    let bay = Vec3::new(0.150, 0.072, 0.036);
    let dark = Vec3::new(0.030, 0.022, 0.018);
    let teal = Vec3::new(0.012, 0.130, 0.140);
    let ivory = Vec3::new(0.620, 0.560, 0.430);
    let steel = Vec3::new(0.330, 0.350, 0.370);
    let leather = Vec3::new(0.095, 0.052, 0.028);
    let brass = Vec3::new(0.480, 0.290, 0.070);
    let wood = Vec3::new(0.210, 0.125, 0.060);

    let mut f = Builder {
        coarse,
        ..default()
    };
    let (rise, rock) = gait(phase);
    let pivot = Vec3::Y * 1.2;
    let at = |x: f32, y: f32, z: f32| pivot + rock * (Vec3::new(x, y, z) - pivot) + rise;
    legs(
        &mut f,
        phase,
        Vec3::new(0.19, 1.02, -0.52),
        0.62,
        0.062,
        [bay, dark],
    );

    // Barrel, chest and rump.
    f.blob(
        at(0.0, 1.20, 0.05),
        Vec3::new(0.310, 0.330, 0.740),
        rock,
        bay,
    );
    f.blob(
        at(0.0, 1.24, -0.48),
        Vec3::new(0.270, 0.340, 0.330),
        rock,
        bay,
    );
    f.blob(
        at(0.0, 1.27, 0.60),
        Vec3::new(0.300, 0.330, 0.340),
        rock,
        bay,
    );
    // A cloth over the back, with an ivory hem.
    f.limb(
        at(0.0, 1.50, 0.16),
        at(0.0, 0.92, 0.16),
        [0.300, 0.440],
        teal,
    );
    f.limb(
        at(0.0, 0.94, 0.16),
        at(0.0, 0.86, 0.16),
        [0.442, 0.455],
        ivory,
    );
    f.blob(
        at(0.0, 1.30, 0.50),
        Vec3::new(0.325, 0.300, 0.400),
        rock,
        teal,
    );
    if gear.armour {
        // Plates on the horse's chest and rump, and down its neck.
        for (y, z, size) in [
            (1.22, -0.56, Vec3::new(0.300, 0.310, 0.300)),
            (1.36, 0.60, Vec3::new(0.335, 0.270, 0.360)),
        ] {
            f.blob(at(0.0, y, z), size, rock, steel * 1.2);
            f.blob(
                at(0.0, y - size.y * 0.55, z),
                Vec3::new(size.x * 0.93, 0.030, size.z * 0.93),
                rock,
                brass,
            );
        }
        for i in 0..4 {
            let up = 0.12 + i as f32 * 0.22;
            let neck = at(0.0, 1.38, -0.62).lerp(at(0.0, 1.98, -1.05), up);
            let wide = 0.235 - up * 0.10;
            f.blob(neck, Vec3::new(wide, 0.085, wide), rock, steel);
        }
    }
    // Neck, mane and head.
    let (withers, poll) = (at(0.0, 1.38, -0.62), at(0.0, 1.98, -1.05));
    f.limb(withers, poll, [0.225, 0.115], bay);
    for i in 0..6 {
        let up = i as f32 / 5.0;
        let root = withers.lerp(poll, up) + Vec3::new(0.0, 0.10, 0.10);
        f.blob(root, Vec3::new(0.035, 0.125, 0.085), rock, dark);
    }
    let muzzle = at(0.0, 1.70, -1.47);
    f.blob(poll, Vec3::new(0.105, 0.125, 0.140), rock, bay);
    f.limb(poll, muzzle, [0.120, 0.068], bay);
    f.blob(muzzle, Vec3::new(0.070, 0.070, 0.080), rock, dark);
    // A steel plate down the face.
    f.limb(
        poll + Vec3::new(0.0, 0.08, -0.05),
        muzzle + Vec3::new(0.0, 0.075, 0.08),
        [0.070, 0.035],
        steel,
    );
    for side in [-1.0, 1.0] {
        let ear = poll + Vec3::new(0.06 * side, 0.10, 0.02);
        f.limb(
            ear,
            ear + Vec3::new(0.02 * side, 0.13, -0.02),
            [0.032, 0.004],
            bay,
        );
    }
    let dock = at(0.0, 1.42, 0.90);
    f.limb(dock, at(0.0, 1.10, 1.16), [0.065, 0.095], dark);
    f.limb(
        at(0.0, 1.10, 1.16),
        at(0.0, 0.66, 1.18),
        [0.095, 0.015],
        dark,
    );

    // The rider, leaning into the lance.
    let lean = if phase.is_some() { -0.12 } else { 0.0 };
    let seat = |x: f32, y: f32, z: f32| at(x, y, z + (y - 1.55) * lean * 2.0);
    f.blob(
        at(0.0, 1.56, 0.16),
        Vec3::new(0.200, 0.075, 0.270),
        rock,
        leather,
    );
    for side in [-1.0, 1.0] {
        let knee = at(0.37 * side, 1.30, -0.12);
        f.limb(
            at(0.14 * side, 1.62, 0.10),
            knee,
            [0.105, 0.080],
            ivory * 0.6,
        );
        f.limb(knee, at(0.38 * side, 0.88, 0.02), [0.078, 0.055], leather);
        f.blob(
            at(0.38 * side, 0.85, -0.06),
            Vec3::new(0.055, 0.050, 0.130),
            rock,
            leather,
        );
    }
    f.blob(
        seat(0.0, 1.90, 0.12),
        Vec3::new(0.215, 0.310, 0.160),
        rock,
        teal,
    );
    f.blob(
        seat(0.0, 1.98, 0.02),
        Vec3::new(0.165, 0.190, 0.090),
        rock,
        steel,
    );
    for side in [-1.0, 1.0] {
        f.blob(
            seat(0.215 * side, 2.10, 0.10),
            Vec3::new(0.105, 0.085, 0.110),
            rock,
            steel,
        );
    }
    f.limb(
        seat(0.0, 2.10, 0.10),
        seat(0.0, 2.29, 0.09),
        [0.140, 0.095],
        steel * 0.7,
    );
    f.blob(
        seat(0.0, 2.33, 0.06),
        Vec3::new(0.090, 0.110, 0.100),
        rock,
        Vec3::new(0.440, 0.250, 0.170),
    );
    f.blob(
        seat(0.0, 2.40, 0.08),
        Vec3::new(0.205, 0.022, 0.215),
        rock,
        steel,
    );
    f.blob(
        seat(0.0, 2.43, 0.08),
        Vec3::new(0.122, 0.115, 0.128),
        rock,
        steel,
    );
    f.limb(
        seat(0.0, 2.52, 0.08),
        seat(0.0, 2.62, 0.30),
        [0.045, 0.012],
        ivory,
    );
    // The lance: level at a gallop, upright at rest.
    let hand = seat(0.36, 1.78, -0.10);
    let aim = if phase.is_some() {
        Vec3::new(-0.05, 0.02, -1.0)
    } else {
        Vec3::new(0.02, 1.0, -0.12)
    }
    .normalize();
    let elbow = seat(0.38, 1.82, 0.22);
    f.limb(seat(0.225, 2.09, 0.10), elbow, [0.075, 0.058], ivory * 0.85);
    f.limb(elbow, hand, [0.058, 0.046], ivory * 0.85);
    f.blob(hand, Vec3::splat(0.058), rock, leather);
    let tip = hand + aim * 2.35;
    f.limb(hand - aim * 0.80, tip, [0.034, 0.022], wood);
    if gear.weapon {
        f.limb(tip, tip + aim * 0.50, [0.075, 0.002], RIVER_STEEL);
    } else {
        f.limb(tip, tip + aim * 0.36, [0.050, 0.002], steel * 1.4);
    }
    f.limb(hand + aim * 0.16, hand + aim * 0.10, [0.036, 0.095], brass);
    // The same leaf-shaped shield as the pikemen's, on the left arm.
    let grip = seat(-0.36, 1.84, -0.06);
    f.limb(seat(-0.225, 2.09, 0.10), grip, [0.075, 0.050], ivory * 0.85);
    let turn = rock * Quat::from_rotation_y(1.15);
    let shield = grip + Vec3::new(-0.07, -0.02, 0.0);
    f.blob(shield, Vec3::new(0.200, 0.360, 0.034), turn, ivory);
    let front = |out: f32| shield + turn * Vec3::new(0.0, 0.0, -out);
    f.blob(
        front(0.012),
        Vec3::new(0.135, 0.275, 0.035),
        turn,
        teal * 1.3,
    );
    f.blob(front(0.030), Vec3::new(0.026, 0.330, 0.028), turn, brass);
    f.build()
}

/// A Hollow Court beast: a stag-shaped tangle of roots around old bones.
pub fn rootstag(phase: Option<f32>, coarse: bool, gear: Gear) -> Mesh {
    let bone = Vec3::new(0.520, 0.460, 0.330);
    let root = Vec3::new(0.105, 0.066, 0.040);
    let moss = Vec3::new(0.075, 0.115, 0.022);
    let bright_moss = Vec3::new(0.150, 0.190, 0.035);
    let amber = Vec3::new(1.000, 0.420, 0.040);

    let mut f = Builder {
        coarse,
        ..default()
    };
    let (rise, rock) = gait(phase);
    let pivot = Vec3::Y * 1.3;
    let at = |x: f32, y: f32, z: f32| pivot + rock * (Vec3::new(x, y, z) - pivot) + rise;
    legs(
        &mut f,
        phase,
        Vec3::new(0.20, 1.16, -0.48),
        0.66,
        0.050,
        [bone, root],
    );

    // Heavy shoulders and a hollow belly with the ribs showing.
    f.blob(
        at(0.0, 1.42, -0.42),
        Vec3::new(0.330, 0.400, 0.400),
        rock,
        root,
    );
    f.blob(
        at(0.0, 1.32, 0.62),
        Vec3::new(0.265, 0.300, 0.340),
        rock,
        root * 1.2,
    );
    f.limb(
        at(0.0, 1.62, -0.40),
        at(0.0, 1.50, 0.75),
        [0.120, 0.085],
        root,
    );
    for i in 0..5 {
        let z = -0.16 + i as f32 * 0.16;
        for side in [-1.0, 1.0] {
            let bulge = at(0.27 * side, 1.28, z + 0.03);
            f.limb(at(0.05 * side, 1.56, z), bulge, [0.032, 0.030], bone);
            f.limb(bulge, at(0.07 * side, 1.02, z + 0.05), [0.030, 0.014], bone);
        }
    }
    // Moss along the back, trailing at the sides.
    for (i, (x, y, z, size)) in [
        (0.0, 1.80, -0.50, 0.300),
        (-0.20, 1.68, -0.25, 0.200),
        (0.21, 1.66, -0.30, 0.210),
        (0.0, 1.66, 0.05, 0.215),
        (0.04, 1.58, 0.42, 0.205),
        (-0.05, 1.56, 0.74, 0.215),
    ]
    .into_iter()
    .enumerate()
    {
        let color = [moss, bright_moss * 0.8, moss * 0.8][i % 3];
        f.blob(at(x, y, z), Vec3::new(size, size * 0.55, size), rock, color);
    }
    for i in 0..10 {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let z = -0.68 + (i / 2) as f32 * 0.30;
        let length = 0.38 + 0.16 * (i * 3 % 4) as f32 / 3.0;
        f.limb(
            at(0.25 * side, 1.58, z),
            at(0.35 * side, 1.58 - length, z + 0.10),
            [0.060, 0.008],
            if i % 3 == 0 { bright_moss * 0.8 } else { moss },
        );
    }
    // A thick neck, head low when it runs.
    let low = if phase.is_some() { -0.30 } else { 0.0 };
    let (nape, head) = (at(0.0, 1.58, -0.70), at(0.0, 1.98 + low, -1.16));
    f.limb(nape, head, [0.225, 0.110], root);
    f.blob(
        nape.lerp(head, 0.4) - Vec3::Y * 0.12,
        Vec3::new(0.150, 0.240, 0.170),
        rock,
        moss,
    );
    let muzzle = head + Vec3::new(0.0, -0.24, -0.38);
    f.blob(head, Vec3::new(0.110, 0.120, 0.150), rock, bone);
    f.limb(head, muzzle, [0.105, 0.052], bone);
    for side in [-1.0, 1.0] {
        f.blob(
            head + Vec3::new(0.092 * side, -0.02, -0.09),
            Vec3::splat(0.026),
            rock,
            amber,
        );
        // Wide antlers like bare branches.
        let points = [
            (0.06, 0.08, 0.02),
            (0.34, 0.30, 0.16),
            (0.62, 0.56, 0.10),
            (0.74, 0.92, -0.10),
        ]
        .map(|(x, y, z)| head + Vec3::new(x * side, y, z));
        for (i, pair) in points.windows(2).enumerate() {
            let thick = 0.050 - 0.012 * i as f32;
            f.limb(pair[0], pair[1], [thick, thick - 0.012], bone);
        }
        for (from, x, y, z) in [
            (1, 0.02, 0.26, -0.26),
            (1, 0.16, 0.02, -0.24),
            (2, -0.12, 0.34, -0.06),
            (2, 0.24, 0.12, -0.16),
        ] {
            let tine = points[from] + Vec3::new(x * side, y, z);
            if gear.weapon {
                let tip = points[from].lerp(tine, 1.25);
                f.limb(points[from], tip, [0.052, 0.004], FLINT);
            } else {
                f.limb(points[from], tine, [0.032, 0.005], bone * 1.1);
            }
        }
        f.limb(
            points[2],
            points[2] - Vec3::Y * 0.30,
            [0.030, 0.004],
            bright_moss,
        );
    }
    f.limb(
        at(0.0, 1.46, 0.92),
        at(0.0, 1.18, 1.10),
        [0.070, 0.010],
        moss,
    );
    f.build()
}
