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

/// Frames to wait first, so that shaders are compiled and the scene is drawn.
const WARM_UP_FRAMES: u32 = 150;

/// Blank pictures to allow before giving up.
const MAX_BLANKS: u32 = 10;

pub struct ScreenshotPlugin {
    pub path: PathBuf,
}

#[derive(Resource)]
struct Target {
    path: PathBuf,
    image: Handle<Image>,
}

/// Bevy's plugins, without a window.
pub fn windowless_plugins() -> PluginGroupBuilder {
    DefaultPlugins
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .disable::<WinitPlugin>()
        .add(ScheduleRunnerPlugin::run_loop(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
}

impl Plugin for ScreenshotPlugin {
    fn build(&self, app: &mut App) {
        let image = Image::new_target_texture(1920, 1080, TextureFormat::Rgba8UnormSrgb, None);
        let image = app.world_mut().resource_mut::<Assets<Image>>().add(image);
        app.insert_resource(Target {
            path: self.path.clone(),
            image,
        })
        .add_systems(PostStartup, aim_camera)
        .add_systems(Update, capture);
    }
}

fn aim_camera(mut commands: Commands, cameras: Query<Entity, With<Camera3d>>, target: Res<Target>) {
    for camera in &cameras {
        commands
            .entity(camera)
            .insert(RenderTarget::Image(target.image.clone().into()));
    }
}

fn capture(mut commands: Commands, mut frame: Local<u32>, target: Res<Target>) {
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
                .save(&target.path)
                .map_err(|error| error.to_string())
        });
    exit.write(match saved {
        Ok(()) => AppExit::Success,
        Err(error) => {
            error!("can't save {}: {error}", target.path.display());
            AppExit::error()
        }
    });
}

/// Whether every pixel, four bytes each, is the same.
fn is_blank(pixels: &[u8]) -> bool {
    let (pixels, _) = pixels.as_chunks::<4>();
    pixels.iter().all(|pixel| *pixel == pixels[0])
}

/// Reads the screenshot path, if one was asked for.
pub fn path_from_args(args: impl IntoIterator<Item = String>) -> Result<Option<PathBuf>, String> {
    let mut args = args.into_iter();
    let mut path = None;
    while let Some(flag) = args.next() {
        if flag != "--screenshot" {
            return Err(format!("unknown argument: {flag}"));
        }
        path = Some(args.next().ok_or("--screenshot needs a file")?.into());
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Option<PathBuf>, String> {
        path_from_args(args.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn spots_a_blank_picture() {
        assert!(is_blank(&[0, 0, 0, 255, 0, 0, 0, 255]));
        assert!(!is_blank(&[0, 0, 0, 255, 0, 9, 0, 255]));
    }

    #[test]
    fn reads_the_path() {
        assert_eq!(parse(&[]), Ok(None));
        assert_eq!(parse(&["--screenshot", "a.png"]), Ok(Some("a.png".into())));
    }

    #[test]
    fn rejects_bad_arguments() {
        assert!(parse(&["--screenshot"]).is_err());
        assert!(parse(&["--picture", "a.png"]).is_err());
    }
}
