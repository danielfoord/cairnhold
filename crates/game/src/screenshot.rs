//! `--screenshot FILE.png`: save one picture of the game, then quit.
//!
//! It draws to an image, without a window: the system gives a hidden window
//! nothing but black frames.

use std::{path::PathBuf, time::Duration};

use bevy::{
    app::{PluginGroupBuilder, ScheduleRunnerPlugin},
    camera::RenderTarget,
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};

use crate::loading::loaded;

/// Frames to wait first, so that shaders are compiled and the scene is drawn.
const WARM_UP_FRAMES: u32 = 150;

/// Blank pictures to allow before giving up.
const MAX_BLANKS: u32 = 10;

/// Draws to an image. Saves it and quits if there is a path.
pub struct ScreenshotPlugin {
    pub path: Option<PathBuf>,
    pub size: UVec2,
}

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
        .add_systems(PostStartup, aim_camera)
        .add_systems(Update, capture.run_if(loaded));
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

fn capture(mut commands: Commands, mut frame: Local<u32>, target: Res<Target>) {
    if target.path.is_none() {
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
    fn spots_a_blank_picture() {
        assert!(is_blank(&[0, 0, 0, 255, 0, 0, 0, 255]));
        assert!(!is_blank(&[0, 0, 0, 255, 0, 9, 0, 255]));
    }
}
