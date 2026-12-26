//! Cavalry beats loose infantry, and loses to set pikes.

use cairnhold_sim::{
    BattalionId, Command, Fx, GameData, Map, PlayerId, Sim, Stance, TICKS_PER_SECOND, Vec2,
};

const US: PlayerId = PlayerId(0);
const THEM: PlayerId = PlayerId(1);

struct Clash {
    sim: Sim,
    riders: BattalionId,
    foot: BattalionId,
}

impl Clash {
    /// Riders to the west of a battalion that stands and faces `facing`.
    fn new(foot: &str, distance: i32, facing: i32) -> Self {
        Self::with(&GameData::builtin().unwrap(), foot, distance, facing)
    }

    fn with(data: &GameData, foot: &str, distance: i32, facing: i32) -> Self {
        let mut sim = Sim::on_map(9, Map::from_drawing(&vec![".".repeat(90); 40]));
        let mut spawn = |player, kind: &str, x, facing| {
            let (at, facing) = (Vec2::from_ints(x, 40), Vec2::from_ints(facing, 0));
            sim.spawn(player, &data.battalions[kind], at, facing)
        };
        let riders = spawn(US, "fordlance", 100 - distance, 1);
        let foot = spawn(THEM, foot, 100, facing);
        let battalions = vec![foot];
        let stance = Stance::Hold;
        sim.order(THEM, Command::SetStance { battalions, stance });
        let (battalions, target) = (vec![riders], foot);
        sim.order(US, Command::Attack { battalions, target });
        Self { sim, riders, foot }
    }

    fn health(&self, id: BattalionId) -> Fx {
        let soldiers = self.sim.battalion(id).map_or(&[][..], |b| b.soldiers());
        soldiers.iter().fold(Fx::ZERO, |sum, s| sum + s.health)
    }

    /// Health lost by the riders and the foot in the three seconds after they meet.
    fn losses(&mut self) -> (Fx, Fx) {
        let (riders, foot) = (self.health(self.riders), self.health(self.foot));
        while self.health(self.riders) == riders && self.health(self.foot) == foot {
            self.sim.step();
            assert!(self.sim.tick() < 600, "they never meet");
        }
        for _ in 0..3 * TICKS_PER_SECOND {
            self.sim.step();
        }
        (
            riders - self.health(self.riders),
            foot - self.health(self.foot),
        )
    }
}

#[test]
fn a_charge_needs_a_run_up() {
    let (_, charged) = Clash::new("bridgeward", 50, -1).losses();
    let (_, walked) = Clash::new("bridgeward", 9, -1).losses();
    println!("{charged:?} with a run-up, {walked:?} without");
    assert!(
        charged > walked * Fx::ratio(3, 2),
        "{charged:?}, {walked:?}"
    );
}

#[test]
fn set_pikes_stop_a_charge_and_hurt_it() {
    let (riders, pikes) = Clash::new("reedguard", 50, -1).losses();
    println!("riders lose {riders:?}, pikes {pikes:?}");
    assert!(riders > pikes * Fx::from_int(2), "{riders:?}, {pikes:?}");
}

#[test]
fn pikes_hit_from_behind_are_run_down() {
    let (_, front) = Clash::new("reedguard", 50, -1).losses();
    let (riders, behind) = Clash::new("reedguard", 50, 1).losses();
    println!("{front:?} in front, {behind:?} from behind for {riders:?}");
    assert!(behind > front * Fx::from_int(2), "{behind:?}, {front:?}");
}

#[test]
fn riders_beat_loose_infantry_and_lose_to_pikes() {
    for (foot, riders_win) in [
        ("weirbow", true),
        ("burrcaster", true),
        ("reedguard", false),
    ] {
        let mut clash = Clash::new(foot, 50, -1);
        // Gone, or running away.
        let beaten = |clash: &Clash, id| clash.sim.battalion(id).is_none_or(|b| b.is_routed());
        while !beaten(&clash, clash.riders) && !beaten(&clash, clash.foot) {
            clash.sim.step();
            assert!(clash.sim.tick() < 3000, "no end against {foot}");
        }
        assert_eq!(beaten(&clash, clash.foot), riders_win, "against {foot}");
        assert_eq!(beaten(&clash, clash.riders), !riders_win, "against {foot}");
    }
}

#[test]
fn those_who_do_not_see_riders_coming_are_hurt_most() {
    // What the first one to be run down loses by it. Others may be struck before.
    let mut data = GameData::builtin().unwrap();
    // Enough to survive it, so that all of the harm shows.
    data.battalions.get_mut("bridgeward").unwrap().health = Fx::from_int(2000);
    let harm = |facing| {
        let mut clash = Clash::with(&data, "bridgeward", 50, facing);
        loop {
            let soldiers = |clash: &Clash| {
                let foot = clash.sim.battalion(clash.foot).unwrap().soldiers();
                foot.iter()
                    .map(|s| (s.health, s.is_down()))
                    .collect::<Vec<_>>()
            };
            let before = soldiers(&clash);
            clash.sim.step();
            let after = soldiers(&clash);
            assert_eq!(
                before.len(),
                after.len(),
                "one fell before any was run down"
            );
            if let Some(hit) = after.iter().position(|&(_, is_down)| is_down) {
                return (before[hit].0 - after[hit].0).to_f32();
            }
            assert!(clash.sim.tick() < 600, "they never meet");
        }
    };
    let (front, behind) = (harm(-1), harm(1));
    // 200% more for the riders, and 33% more for the armour.
    let more = behind / front;
    assert!((3.9..4.1).contains(&more), "{behind} instead of {front}");
}
