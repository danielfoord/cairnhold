//! `--screenshot FILE.png`: save one picture of the game, then quit.
//!
//! It draws to an image, without a window: the system gives a hidden window
//! nothing but black frames.

use std::{path::PathBuf, time::Duration};

use bevy::{
    app::{PluginGroupBuilder, ScheduleRunnerPlugin},
    camera::{NormalizedRenderTarget, RenderTarget},
    picking::pointer::{Location, PointerAction, PointerButton, PointerId, PointerInput},
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};

use crate::{
    loading::{at_title, loaded, stays},
    pages,
    replay::Watching,
};

/// Frames to wait first, so that shaders are compiled and the scene is drawn.
const WARM_UP_FRAMES: u32 = 150;

/// Frames between two things that the pointer does.
const POINTER_FRAMES: u32 = 5;

/// Blank pictures to allow before giving up.
const MAX_BLANKS: u32 = 10;

/// Draws to an image. Saves it and quits if there is a path.
pub struct ScreenshotPlugin {
    pub path: Option<PathBuf>,
    pub size: UVec2,
    /// Where to click first, in turn.
    pub clicks: Vec<Vec2>,
    /// Where the pointer is in the picture.
    pub point: Option<Vec2>,
}

/// What the pointer still does, the next one last.
#[derive(Resource)]
struct Pointer(Vec<(Vec2, PointerAction)>);

#[derive(Resource)]
struct Target {
    path: Option<PathBuf>,
    image: Handle<Image>,
}

/// Bevy's plugins, without a window. A frame takes at least `frame`.
pub fn windowless_plugins(frame: Duration) -> PluginGroupBuilder {
    DefaultPlugins
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .disable::<WinitPlugin>()
        .add(ScheduleRunnerPlugin::run_loop(frame))
}

impl Plugin for ScreenshotPlugin {
    fn build(&self, app: &mut App) {
        let image = Image::new_target_texture(
            self.size.x,
            self.size.y,
            TextureFormat::Rgba8UnormSrgb,
            None,
        );
        let image = app.world_mut().resource_mut::<Assets<Image>>().add(image);
        app.insert_resource(Target {
            path: self.path.clone(),
            image,
        })
        .insert_resource(Pointer(steps(&self.clicks, self.point)))
        .add_systems(PostStartup, aim_camera)
        .add_systems(
            Update,
            (capture, use_pointer)
                .run_if(loaded.or_else(stays).or_else(at_title))
                .run_if(pages::shown),
        );
    }
}

const MOVE: PointerAction = PointerAction::Move { delta: Vec2::ZERO };

fn steps(clicks: &[Vec2], point: Option<Vec2>) -> Vec<(Vec2, PointerAction)> {
    let left = PointerButton::Primary;
    let click = [
        MOVE,
        PointerAction::Press(left),
        PointerAction::Release(left),
    ];
    let clicks = clicks.iter();
    let steps = clicks.flat_map(|&at| click.map(|action| (at, action)));
    let mut steps: Vec<_> = steps.chain(point.map(|at| (at, MOVE))).collect();
    steps.reverse();
    steps
}

/// Does one thing every few frames, so that what a click opens is there for the next one.
fn use_pointer(
    mut pointer: ResMut<Pointer>,
    mut inputs: MessageWriter<PointerInput>,
    target: Res<Target>,
    mut frame: Local<u32>,
) {
    *frame += 1;
    if !frame.is_multiple_of(POINTER_FRAMES) {
        return;
    }
    if let Some((position, action)) = pointer.0.pop() {
        let target = NormalizedRenderTarget::Image(target.image.clone().into());
        let location = Location { target, position };
        inputs.write(PointerInput::new(PointerId::Mouse, location, action));
    }
}

fn aim_camera(mut commands: Commands, cameras: Query<Entity, With<Camera3d>>, target: Res<Target>) {
    for camera in &cameras {
        commands.entity(camera).insert((
            RenderTarget::Image(target.image.clone().into()),
            IsDefaultUiCamera,
        ));
    }
}

fn capture(
    mut commands: Commands,
    mut frame: Local<u32>,
    target: Res<Target>,
    pointer: Res<Pointer>,
    watching: Option<Res<Watching>>,
) {
    let is_seeking = watching.is_some_and(|watching| watching.is_seeking());
    if target.path.is_none() || !pointer.0.is_empty() || is_seeking {
        return;
    }
    *frame += 1;
    // Keeps trying: `save` quits at the first picture that isn't blank.
    if frame.is_multiple_of(WARM_UP_FRAMES) {
        commands
            .spawn(Screenshot::image(target.image.clone()))
            .observe(save);
    }
}

fn save(
    captured: On<ScreenshotCaptured>,
    target: Res<Target>,
    mut blanks: Local<u32>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(path) = &target.path else { return };
    if captured.image.data.as_deref().is_none_or(is_blank) {
        *blanks += 1;
        if *blanks == MAX_BLANKS {
            error!("nothing was drawn");
            exit.write(AppExit::error());
        }
        return;
    }
    let saved = captured
        .image
        .clone()
        .try_into_dynamic()
        .map_err(|error| error.to_string())
        .and_then(|image| {
            image
                .to_rgb8()
                .save(path)
                .map_err(|error| error.to_string())
        });
    exit.write(match saved {
        Ok(()) => AppExit::Success,
        Err(error) => {
            error!("can't save {}: {error}", path.display());
            AppExit::error()
        }
    });
}

/// Whether every pixel, four bytes each, is the same.
fn is_blank(pixels: &[u8]) -> bool {
    let (pixels, _) = pixels.as_chunks::<4>();
    pixels.iter().all(|pixel| *pixel == pixels[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clicks_in_turn_and_then_points() {
        let (a, b, c) = (Vec2::X, Vec2::Y, Vec2::ONE);
        let mut steps = steps(&[a, b], Some(c));
        steps.reverse();
        assert_eq!(steps.len(), 7);
        assert_eq!([steps[0].0, steps[3].0, steps[6].0], [a, b, c]);
        assert!(matches!(steps[4].1, PointerAction::Press(_)));
        // They have to be done before the picture is taken.
        const { assert!(WARM_UP_FRAMES / POINTER_FRAMES > 20) };
    }

    #[test]
    fn spots_a_blank_picture() {
        assert!(is_blank(&[0, 0, 0, 255, 0, 0, 0, 255]));
        assert!(!is_blank(&[0, 0, 0, 255, 0, 9, 0, 255]));
    }
}
