//! `--screenshot FILE.png`: save one picture of the window, then quit.

use std::path::PathBuf;

use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
};

/// Frames to wait first, so that shaders are compiled and the scene is drawn.
const WARM_UP_FRAMES: u32 = 90;

pub struct ScreenshotPlugin {
    pub path: PathBuf,
}

#[derive(Resource)]
struct Target(PathBuf);

impl Plugin for ScreenshotPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Target(self.path.clone()))
            .add_systems(Update, capture);
    }
}

fn capture(mut commands: Commands, mut frame: Local<u32>, target: Res<Target>) {
    *frame += 1;
    if *frame == WARM_UP_FRAMES {
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(target.0.clone()))
            .observe(quit);
    }
}

fn quit(_: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>) {
    exit.write(AppExit::Success);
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
