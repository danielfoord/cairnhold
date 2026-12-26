//! `--bench`: measures a thousand marching soldiers, then quits.

use std::{
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use bevy::{
    prelude::*,
    render::{Render, RenderApp, RenderSystems, render_resource::PollType, renderer::RenderDevice},
};
use cairnhold_sim::{
    BattalionId, Command, Destination, GameData, PlayerId, Sim, TICKS_PER_SECOND, Vec2 as SimVec2,
};

use crate::{Match, loading::loaded, step_match};

/// Frames before measuring starts, while shaders compile and armies set off.
const WARM_UP: usize = 240;
const MEASURED: usize = 900;

/// The least number of soldiers to test with.
const SOLDIERS: usize = 1_000;

pub struct BenchPlugin;

#[derive(Resource)]
struct Times {
    /// Whether the warm-up is over.
    measuring: bool,
    tick_started: Instant,
    ticks: Vec<Duration>,
}

/// When the graphics card finished each frame. Only that shows how evenly they come:
/// the systems of a frame can end late, and the next frame be on time again.
#[derive(Resource, Clone, Default)]
struct Finished(Arc<Mutex<Vec<Instant>>>);

impl Plugin for BenchPlugin {
    fn build(&self, app: &mut App) {
        let now = Instant::now();
        let finished = Finished::default();
        app.insert_resource(finished.clone());
        app.insert_resource(Times {
            measuring: false,
            tick_started: now,
            ticks: Vec::new(),
        })
        .add_systems(
            FixedUpdate,
            (start_tick.before(step_match), end_tick.after(step_match)),
        )
        .add_systems(Last, measure.run_if(loaded));
        // Without a window nothing waits for the graphics card, so frames would
        // seem faster than they are. Waiting for each one to finish counts both.
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render.insert_resource(finished).add_systems(
                Render,
                wait_for_gpu
                    .after(RenderSystems::Render)
                    .before(RenderSystems::Cleanup),
            );
        }
    }
}

fn wait_for_gpu(device: Res<RenderDevice>, finished: Res<Finished>) {
    if let Err(error) = device.poll(PollType::wait_indefinitely()) {
        error!("waiting for the graphics card: {error}");
    }
    let mut finished = finished.0.lock().unwrap_or_else(PoisonError::into_inner);
    finished.push(Instant::now());
}

fn start_tick(mut times: ResMut<Times>) {
    times.tick_started = Instant::now();
}

fn end_tick(mut times: ResMut<Times>) {
    let taken = times.tick_started.elapsed();
    times.ticks.push(taken);
}

/// Both armies, sent back and forth across the river for as long as the test lasts.
pub fn marching_armies() -> Sim {
    let data = GameData::builtin().unwrap_or_else(|error| panic!("{error}"));
    let mut sim = Sim::new(0);
    let mut armies: [Vec<BattalionId>; 2] = default();
    let mut count = 0;
    for i in 0.. {
        if count >= SOLDIERS {
            break;
        }
        let side = i % 2;
        let stats = &data.battalions[["reedguard", "mossbound"][side]];
        let (row, column) = ((i / 2 / 5) as i32, (i / 2 % 5) as i32);
        let east = [116 + 11 * column, 260 - 11 * column][side];
        let at = SimVec2::from_ints(east, 120 + 14 * row);
        let player = PlayerId(side as u8);
        armies[side].push(sim.spawn(player, stats, at, SimVec2::from_ints(0, 1)));
        count += stats.soldiers as usize;
    }
    for leg in 0..8 {
        for (side, battalions) in armies.iter().enumerate() {
            let to = Destination {
                at: SimVec2::from_ints([232, 142][(leg + side) % 2], [190, 130][side]),
                facing: None,
            };
            let battalions = battalions.clone();
            let tick = 1 + leg as u64 * 25 * u64::from(TICKS_PER_SECOND);
            let player = PlayerId(side as u8);
            sim.schedule(tick, player, Command::Move { battalions, to });
        }
    }
    sim
}

fn measure(
    mut times: ResMut<Times>,
    finished: Res<Finished>,
    mut loading: Local<Option<usize>>,
    current: Res<Match>,
    mut exit: MessageWriter<AppExit>,
) {
    let finished = finished.0.lock().unwrap_or_else(PoisonError::into_inner);
    // Those drawn while it was loading don't count.
    let start = *loading.get_or_insert(finished.len()) + WARM_UP;
    if !times.measuring && finished.len() > start {
        times.measuring = true;
        times.ticks.clear();
    }
    let Some(measured) = finished.get(start..=start + MEASURED) else {
        return;
    };
    let frames: Vec<_> = measured.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let battalions = current.0.battalions();
    let soldiers: usize = battalions.iter().map(|b| b.soldiers().len()).sum();
    let walking = battalions
        .iter()
        .filter(|b| b.destination().is_some())
        .count();
    println!(
        "{soldiers} soldiers in {} battalions, {walking} still marching",
        battalions.len()
    );
    println!("frame: {}", summary(&frames));
    println!("tick:  {}", summary(&times.ticks));
    exit.write(AppExit::Success);
}

fn summary(times: &[Duration]) -> String {
    let mut sorted: Vec<f64> = times.iter().map(|t| t.as_secs_f64() * 1e3).collect();
    sorted.sort_by(f64::total_cmp);
    let Some(worst) = sorted.last() else {
        return "nothing measured".into();
    };
    let at = |share: f64| sorted[(sorted.len() as f64 * share) as usize];
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    format!(
        "mean {mean:.2} ms, median {:.2}, 95% under {:.2}, 99% under {:.2}, worst {worst:.2} ({} measured)",
        at(0.5),
        at(0.95),
        at(0.99),
        sorted.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn armies_are_large_enough_and_march() {
        let mut sim = marching_armies();
        let soldiers: usize = sim.battalions().iter().map(|b| b.soldiers().len()).sum();
        assert!((SOLDIERS..SOLDIERS + 50).contains(&soldiers), "{soldiers}");
        sim.step();
        assert!(sim.battalions().iter().all(|b| b.destination().is_some()));
    }

    #[test]
    fn summary_orders_times() {
        let times: Vec<_> = (1..=100).rev().map(Duration::from_millis).collect();
        let text = summary(&times);
        assert!(text.contains("median 51.00"), "{text}");
        assert!(text.contains("worst 100.00"), "{text}");
        assert_eq!(summary(&[]), "nothing measured");
    }
}
