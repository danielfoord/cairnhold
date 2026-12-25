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

/// Makes everything that is drawn. Runs once, after the message has appeared.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
pub struct MakeWorld;

/// Frames in a row without waiting for a shader before going on. New things to
/// draw ask for their shaders a frame or two after they appear.
const READY_FRAMES: u32 = 10;

pub struct LoadingPlugin;

/// How far loading has got.
#[derive(Resource, Default, Debug, PartialEq)]
pub enum Loading {
    #[default]
    Message,
    Shaders,
    Done,
}

/// Whether the renderer has every shader it has asked for. Shared with it.
#[derive(Resource, Clone, Default)]
struct ShadersReady(Arc<AtomicBool>);

/// Model files that must be read before the match is shown.
#[derive(Resource, Default)]
pub struct Awaited(pub Vec<UntypedHandle>);

impl Awaited {
    /// Whether each has been read, or can't be. Bevy logs why not.
    fn settled(&self, assets: &AssetServer) -> bool {
        self.0.iter().all(|file| {
            let state = assets.recursive_dependency_load_state(file);
            state.is_loaded() || state.is_failed()
        })
    }
}

#[derive(Component)]
struct Message;

/// A run condition: the world is made and can be drawn.
pub fn loaded(loading: Res<Loading>) -> bool {
    *loading == Loading::Done
}

/// A run condition: the world is made, though maybe not drawn yet.
pub fn world_made(loading: Res<Loading>) -> bool {
    *loading != Loading::Message
}

impl Plugin for LoadingPlugin {
    fn build(&self, app: &mut App) {
        let ready = ShadersReady::default();
        app.init_schedule(MakeWorld)
            .init_resource::<Loading>()
            .init_resource::<Awaited>()
            .insert_resource(ready.clone())
            .add_systems(Startup, show_message)
            .add_systems(First, load);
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
    commands.spawn((
        Message,
        Node {
            width: percent(100),
            height: percent(100),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        },
        BackgroundColor(Color::srgb(0.035, 0.050, 0.050)),
        GlobalZIndex(100),
        children![(
            Text::new("Loading..."),
            TextFont::from_font_size(30.0),
            TextColor(Color::srgb(0.80, 0.76, 0.64)),
        )],
    ));
}

fn load(world: &mut World, mut frames: Local<u32>) {
    let ready = world.resource::<ShadersReady>().0.load(Ordering::Relaxed);
    let read = world
        .get_resource::<AssetServer>()
        .is_none_or(|assets| world.resource::<Awaited>().settled(assets));
    *frames = if ready && read { *frames + 1 } else { 0 };
    if *frames < READY_FRAMES {
        return;
    }
    *frames = 0;
    match world.resource::<Loading>() {
        // The message has its own shaders. Making the world blocks, so the
        // message must be on the screen before it.
        Loading::Message => {
            world.run_schedule(MakeWorld);
            world.insert_resource(Loading::Shaders);
        }
        Loading::Shaders => {
            world.insert_resource(Loading::Done);
            let mut messages = world.query_filtered::<Entity, With<Message>>();
            let messages: Vec<Entity> = messages.iter(world).collect();
            for message in messages {
                world.despawn(message);
            }
        }
        Loading::Done => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_for_the_world_and_then_for_shaders() {
        #[derive(Resource)]
        struct Made(u32);

        let mut app = App::new();
        app.add_plugins(LoadingPlugin)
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
