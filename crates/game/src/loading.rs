//! Shows a message until the match can be drawn.
//!
//! Making the world takes a few seconds. The first start after a build takes
//! longer, because the system has to prepare the shaders.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use bevy::{
    ecs::schedule::ScheduleLabel,
    prelude::*,
    render::{Render, RenderApp, RenderSystems, render_resource::PipelineCache},
};

use crate::{
    Match,
    look::{FAINT, Picture, WORK, gauge, label},
    matches::{self, CatchUp},
};

/// Makes everything that is drawn. Runs once, after the message has appeared.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
pub struct MakeWorld;

/// Frames in a row without waiting for a shader before going on. New things to
/// draw ask for their shaders a frame or two after they appear.
const READY_FRAMES: u32 = 10;

#[derive(Default)]
pub struct LoadingPlugin {
    /// Never goes on, for a picture of the message.
    pub stay: bool,
    /// Loads nothing until a match is chosen.
    pub title: bool,
}

#[derive(Resource)]
pub struct Stay;

/// A run condition: there is only the message to see.
pub fn stays(stay: Option<Res<Stay>>) -> bool {
    stay.is_some()
}

/// How far loading has got.
#[derive(Resource, Default, Debug, PartialEq)]
pub enum Loading {
    /// There is no match.
    Title,
    #[default]
    Message,
    Shaders,
    Done,
}

/// Whether the renderer has every shader it has asked for. Shared with it.
#[derive(Resource, Clone, Default)]
struct ShadersReady(Arc<AtomicBool>);

/// Model files that must be read before the world is made.
#[derive(Resource, Default)]
pub struct Awaited(pub Vec<UntypedHandle>);

impl Awaited {
    /// How many have been read, or can't be. Bevy logs why not.
    fn settled(&self, assets: &AssetServer) -> usize {
        let settled = self.0.iter().filter(|file| {
            let state = assets.recursive_dependency_load_state(*file);
            state.is_loaded() || state.is_failed()
        });
        settled.count()
    }
}

#[derive(Component)]
struct Message;

/// The part of the bar that is filled.
#[derive(Component)]
struct Filled;

/// A run condition: the world is made and can be drawn.
pub fn loaded(loading: Res<Loading>) -> bool {
    *loading == Loading::Done
}

/// A run condition: the world is made, though maybe not drawn yet.
pub fn world_made(loading: Res<Loading>) -> bool {
    matches!(*loading, Loading::Shaders | Loading::Done)
}

/// A run condition: there is no match, only menus.
pub fn at_title(loading: Res<Loading>) -> bool {
    *loading == Loading::Title
}

/// Loads the match that is set up now.
pub fn start(world: &mut World) {
    world.insert_resource(Loading::Message);
    if let Err(error) = world.run_system_cached(show_message) {
        error!("can't show that the match loads: {error}");
    }
}

impl Plugin for LoadingPlugin {
    fn build(&self, app: &mut App) {
        let ready = ShadersReady::default();
        if self.stay {
            app.insert_resource(Stay);
        }
        app.init_schedule(MakeWorld)
            .insert_resource(if self.title {
                Loading::Title
            } else {
                Loading::Message
            })
            .init_resource::<Awaited>()
            .insert_resource(ready.clone())
            .add_systems(Startup, show_message.run_if(not(at_title)))
            .add_systems(First, load.run_if(not(stays)))
            .add_systems(Update, fill_bar.run_if(not(loaded)));
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render
                .insert_resource(ready)
                .add_systems(Render, check_shaders.after(RenderSystems::Render));
        }
    }
}

fn check_shaders(cache: Res<PipelineCache>, ready: Res<ShadersReady>) {
    let done = cache.waiting_pipelines().next().is_none();
    ready.0.store(done, Ordering::Relaxed);
}

fn show_message(mut commands: Commands) {
    let mut screen = commands.spawn((
        Message,
        Node {
            width: percent(100),
            height: percent(100),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            flex_direction: FlexDirection::Column,
            row_gap: px(28),
            ..default()
        },
        BackgroundColor(Color::srgb(0.035, 0.050, 0.050)),
        GlobalZIndex(100),
    ));
    screen.with_children(|screen| {
        let logo = Node {
            width: px(460),
            height: px(322),
            ..default()
        };
        screen.spawn((logo, Picture::logo()));
        let bar = Node {
            width: px(460),
            height: px(12),
            ..default()
        };
        gauge(screen, Filled, WORK, bar);
        screen.spawn(label("Loading", 21.0, FAINT));
    });
}

/// How much is done. Making the world is one step, as nothing is drawn during it.
/// `played` is how far a saved match has come again.
fn done(loading: &Loading, played: f32, settled: usize, files: usize) -> f32 {
    match loading {
        Loading::Title => 0.0,
        Loading::Message => 0.05 + 0.6 * played,
        Loading::Shaders => 0.7 + 0.25 * settled as f32 / files.max(1) as f32,
        Loading::Done => 1.0,
    }
}

fn fill_bar(
    loading: Res<Loading>,
    awaited: Res<Awaited>,
    current: Option<Res<Match>>,
    catch_up: Option<Res<CatchUp>>,
    assets: Option<Res<AssetServer>>,
    mut bar: Query<&mut Node, With<Filled>>,
) {
    let settled = assets.map_or(0, |assets| awaited.settled(&assets));
    let played = current
        .zip(catch_up)
        .map_or(0.0, |(current, catch_up)| catch_up.share(&current.0));
    for mut bar in &mut bar {
        let wanted = percent(done(&loading, played, settled, awaited.0.len()) * 100.0);
        if bar.width != wanted {
            bar.width = wanted;
        }
    }
}

/// Shows the match.
pub fn finish(world: &mut World) {
    world.insert_resource(Loading::Done);
    let mut messages = world.query_filtered::<Entity, With<Message>>();
    let messages: Vec<Entity> = messages.iter(world).collect();
    for message in messages {
        world.despawn(message);
    }
}

fn load(world: &mut World, mut frames: Local<u32>) {
    if matches!(world.resource(), Loading::Title | Loading::Done) {
        *frames = 0;
        return;
    }
    let ready = world.resource::<ShadersReady>().0.load(Ordering::Relaxed);
    let read = world.get_resource::<AssetServer>().is_none_or(|assets| {
        let awaited = world.resource::<Awaited>();
        awaited.settled(assets) == awaited.0.len()
    });
    *frames = if ready && read { *frames + 1 } else { 0 };
    if *frames < READY_FRAMES {
        return;
    }
    *frames = 0;
    match world.resource::<Loading>() {
        // The message has its own shaders. Making the world blocks, so the
        // message must be on the screen before it.
        Loading::Message => {
            if !matches::catch_up(world) {
                // On with it in the next frame.
                *frames = READY_FRAMES;
                return;
            }
            world.run_schedule(MakeWorld);
            world.insert_resource(Loading::Shaders);
        }
        Loading::Shaders => finish(world),
        Loading::Title | Loading::Done => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bar_never_goes_back() {
        let steps = [
            done(&Loading::Message, 0.0, 0, 0),
            done(&Loading::Message, 0.5, 0, 0),
            done(&Loading::Message, 1.0, 0, 0),
            done(&Loading::Shaders, 0.0, 0, 40),
            done(&Loading::Shaders, 0.0, 20, 40),
            done(&Loading::Shaders, 0.0, 40, 40),
            done(&Loading::Done, 0.0, 40, 40),
        ];
        assert!(steps.is_sorted(), "{steps:?}");
        assert_eq!(steps[6], 1.0);
        assert!(done(&Loading::Shaders, 0.0, 0, 0).is_finite());
    }

    #[test]
    fn waits_for_the_world_and_then_for_shaders() {
        #[derive(Resource)]
        struct Made(u32);

        let mut app = App::new();
        app.add_plugins(LoadingPlugin::default())
            .insert_resource(Made(0))
            .add_systems(MakeWorld, |mut made: ResMut<Made>| made.0 += 1);
        let ready = |app: &mut App, ready: bool, frames: u32| {
            app.world()
                .resource::<ShadersReady>()
                .0
                .store(ready, Ordering::Relaxed);
            for _ in 0..frames {
                app.update();
            }
            app.world().resource::<Made>().0
        };
        assert_eq!(
            ready(&mut app, false, 100),
            0,
            "the message isn't drawn yet"
        );
        assert_eq!(ready(&mut app, true, READY_FRAMES), 1);
        assert_eq!(ready(&mut app, false, 100), 1);
        assert_eq!(*app.world().resource::<Loading>(), Loading::Shaders);
        assert_eq!(ready(&mut app, true, READY_FRAMES), 1, "made only once");
        assert_eq!(*app.world().resource::<Loading>(), Loading::Done);
        let mut messages = app.world_mut().query::<&Message>();
        assert_eq!(messages.iter(app.world()).count(), 0);
    }
}
