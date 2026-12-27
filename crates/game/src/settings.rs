//! The settings: what they are, where they are kept, and what those for graphics change.

use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bevy::{
    camera::{CameraOutputMode, ImageRenderTarget, RenderTarget},
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    light::{
        CascadeShadowConfig, CascadeShadowConfigBuilder, DirectionalLightShadowMap,
        EnvironmentMapLight, SimulationLightSystems,
    },
    prelude::*,
    render::render_resource::{
        BlendComponent, BlendFactor, BlendOperation, BlendState, TextureFormat,
    },
    window::{MonitorSelection, PresentMode, PrimaryWindow, WindowMode},
};
use serde::{Deserialize, Serialize};

use crate::{
    keys::Keys,
    loading::world_made,
    matches::Lasting,
    sky::{self, Sky},
};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Level {
    Off,
    Low,
    High,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Preset {
    Low,
    Medium,
    High,
}

/// How good the picture is. Presets set all of it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Quality {
    pub shadows: Level,
    pub grass: Level,
    pub full_trees: bool,
    /// Whether shiny things show the sky.
    pub reflections: bool,
    /// Metres from the camera within which soldiers have all their detail.
    pub soldier_detail: u32,
    /// Percent of the window's own resolution, each way.
    pub resolution: u32,
    pub smooth_edges: bool,
}

#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub quality: Quality,
    pub full_screen: bool,
    pub vertical_sync: bool,
    /// Frames per second, or 0 for no limit.
    pub frame_limit: u32,
    pub show_frame_rate: bool,
    pub keys: Keys,
}

impl Preset {
    pub const ALL: [Self; 3] = [Self::Low, Self::Medium, Self::High];

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|preset| format!("{preset:?}").eq_ignore_ascii_case(name))
    }

    pub fn quality(self) -> Quality {
        match self {
            Self::Low => Quality {
                shadows: Level::Off,
                grass: Level::Off,
                full_trees: false,
                reflections: false,
                soldier_detail: 15,
                resolution: 50,
                smooth_edges: false,
            },
            Self::Medium => Quality {
                shadows: Level::Low,
                grass: Level::Low,
                full_trees: false,
                reflections: true,
                soldier_detail: 25,
                resolution: 75,
                smooth_edges: true,
            },
            Self::High => Quality {
                shadows: Level::High,
                grass: Level::High,
                full_trees: true,
                reflections: true,
                soldier_detail: 40,
                resolution: 100,
                smooth_edges: true,
            },
        }
    }
}

impl Default for Quality {
    fn default() -> Self {
        Preset::Medium.quality()
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            quality: Quality::default(),
            full_screen: false,
            vertical_sync: true,
            frame_limit: 0,
            show_frame_rate: false,
            keys: Keys::default(),
        }
    }
}

impl Settings {
    /// The player's saved settings, or the defaults. A file that can't be read is
    /// reported and left alone.
    pub fn load() -> Self {
        let Some(path) = file() else {
            return Self::default();
        };
        Self::read(&path).unwrap_or_else(|error| {
            eprintln!("can't use {}: {error}", path.display());
            Self::default()
        })
    }

    fn read(path: &Path) -> Result<Self, String> {
        match std::fs::read_to_string(path) {
            Ok(text) => ron::from_str::<Self>(&text)
                .map(Self::limited)
                .map_err(|error| error.to_string()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error.to_string()),
        }
    }

    /// Keeps the settings for the next start.
    pub fn save(&self) -> Result<(), String> {
        let path = file().ok_or("there is no folder for settings")?;
        self.write(&path)
    }

    fn write(&self, path: &Path) -> Result<(), String> {
        let text = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|error| error.to_string())?;
        // Written beside the old file first, so a failure can't leave half a file.
        let new = path.with_extension("new");
        path.parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&new, text))
            .and_then(|()| std::fs::rename(&new, path))
            .map_err(|error| error.to_string())
    }

    /// Keeps hand-written numbers within what can be drawn.
    fn limited(mut self) -> Self {
        self.quality.resolution = self.quality.resolution.clamp(25, 100);
        self.quality.soldier_detail = self.quality.soldier_detail.min(200);
        if self.frame_limit != 0 {
            self.frame_limit = self.frame_limit.max(20);
        }
        self
    }
}

/// Where the settings are kept.
fn file() -> Option<PathBuf> {
    Some(folder()?.join("settings.ron"))
}

/// The game's own folder on this computer.
pub fn folder() -> Option<PathBuf> {
    let from = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let folder = if cfg!(target_os = "macos") {
        from("HOME")?.join("Library/Application Support")
    } else if cfg!(target_os = "windows") {
        from("APPDATA")?
    } else {
        from("XDG_CONFIG_HOME").or_else(|| Some(from("HOME")?.join(".config")))?
    };
    Some(folder.join("Cairnhold"))
}

/// Shown only when the grass setting is at least this.
#[derive(Component)]
pub struct GrassLayer(pub Level);

/// A tree's leaves, with all of them and with fewer.
#[derive(Component)]
pub struct Crown {
    pub full: Handle<Mesh>,
    pub sparse: Handle<Mesh>,
}

/// Shows what the 3D camera drew, at whatever resolution, across the window.
#[derive(Component)]
struct Screen;

#[derive(Component)]
struct FrameRate;

pub struct SettingsPlugin {
    pub settings: Settings,
}

impl Plugin for SettingsPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.settings.clone())
            .init_resource::<Sky>()
            .add_plugins(FrameTimeDiagnosticsPlugin::default())
            .add_systems(Startup, setup)
            .add_systems(
                Update,
                (
                    (set_shadows, set_grass, set_trees, set_edges, set_sky)
                        .run_if(world_made.and_then(resource_changed::<Settings>)),
                    set_window.run_if(resource_changed::<Settings>),
                    fit_screen,
                    show_frame_rate,
                ),
            )
            // After the camera has moved.
            .add_systems(
                PostUpdate,
                fit_shadows.before(SimulationLightSystems::UpdateDirectionalLightCascades),
            )
            .add_systems(Last, limit_frames);
    }
}

fn setup(mut commands: Commands, window: Query<(), With<PrimaryWindow>>) {
    // Without a window, the 3D camera draws straight to the picture to save.
    if window.is_empty() {
        return;
    }
    commands.spawn((
        Lasting,
        Camera2d,
        Camera {
            order: 1,
            ..default()
        },
        Msaa::Off,
        IsDefaultUiCamera,
    ));
    commands.spawn((
        Lasting,
        Screen,
        ImageNode::default(),
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            height: percent(100),
            ..default()
        },
        GlobalZIndex(-1),
    ));
    commands.spawn((
        Lasting,
        FrameRate,
        Text::default(),
        TextFont::from_font_size(16.0),
        Node {
            position_type: PositionType::Absolute,
            top: px(8),
            right: px(12),
            ..default()
        },
        GlobalZIndex(50),
    ));
}

fn set_sky(
    mut commands: Commands,
    settings: Res<Settings>,
    sky: Res<Sky>,
    camera: Single<Entity, With<Camera3d>>,
) {
    let mut camera = commands.entity(*camera);
    if settings.quality.reflections {
        camera.insert(sky.0.clone());
        commands.insert_resource(GlobalAmbientLight::NONE);
    } else {
        camera.remove::<EnvironmentMapLight>();
        commands.insert_resource(sky::EVEN_LIGHT);
    }
}

fn set_shadows(
    settings: Res<Settings>,
    mut size: ResMut<DirectionalLightShadowMap>,
    mut lights: Query<&mut DirectionalLight>,
) {
    let level = settings.quality.shadows;
    size.size = if level == Level::High { 4096 } else { 2048 };
    for mut light in &mut lights {
        light.shadow_maps_enabled = level != Level::Off;
    }
}

/// How far in front of the camera shadows start and end, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ShadowRange {
    near: f32,
    far: f32,
}

impl ShadowRange {
    /// Shadows end here at most, for when the horizon is in view.
    const FARTHEST: f32 = 260.0;

    /// All the ground that a camera sees. The range changes in steps, as shadows
    /// flicker a little when it does.
    fn seen_from(camera: &Transform, lens: &PerspectiveProjection) -> Self {
        let up = (lens.fov / 2.0).tan();
        let across = up * lens.aspect_ratio;
        let depth = |x: f32, y: f32| {
            // One metre forward, so that its length is in metres of depth.
            let ray = camera.rotation * Vec3::new(x * across, y * up, -1.0);
            let down = -ray.y * Self::FARTHEST;
            if down > camera.translation.y {
                camera.translation.y / -ray.y
            } else {
                Self::FARTHEST
            }
        };
        let far = depth(-1.0, 1.0).max(depth(1.0, 1.0));
        // Hills, trees and roofs are nearer than the ground behind them.
        let near = depth(0.0, -1.0) * 0.6;
        let step = |depth: f32| depth.log(1.15);
        Self {
            near: 1.15_f32.powf(step(near.max(3.0)).floor()),
            far: 1.15_f32.powf(step(far).ceil()).min(Self::FARTHEST),
        }
    }

    fn cascades(self, count: usize) -> CascadeShadowConfig {
        CascadeShadowConfigBuilder {
            num_cascades: count,
            minimum_distance: self.near,
            // Each is as many times as deep as the one before.
            first_cascade_far_bound: self.near * (self.far / self.near).powf(1.0 / count as f32),
            maximum_distance: self.far,
            ..default()
        }
        .build()
    }
}

/// Fits the shadows to the view, so that none are missing and none are wasted.
fn fit_shadows(
    settings: Res<Settings>,
    camera: Single<(&Transform, &Projection), With<Camera3d>>,
    mut lights: Query<&mut CascadeShadowConfig>,
    mut last: Local<Option<(ShadowRange, usize)>>,
) {
    let (camera, Projection::Perspective(lens)) = *camera else {
        return;
    };
    let count = if settings.quality.shadows == Level::High {
        3
    } else {
        2
    };
    let next = (ShadowRange::seen_from(camera, lens), count);
    if *last != Some(next) && !lights.is_empty() {
        *last = Some(next);
        for mut cascades in &mut lights {
            *cascades = next.0.cascades(count);
        }
    }
}

fn set_grass(settings: Res<Settings>, mut grass: Query<(&GrassLayer, &mut Visibility)>) {
    let wanted = settings.quality.grass;
    for (layer, mut visibility) in &mut grass {
        let shown = wanted == Level::High || wanted == layer.0;
        visibility.set_if_neq(if shown {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

fn set_trees(settings: Res<Settings>, mut crowns: Query<(&Crown, &mut Mesh3d)>) {
    for (crown, mut mesh) in &mut crowns {
        let wanted = if settings.quality.full_trees {
            &crown.full
        } else {
            &crown.sparse
        };
        if mesh.0 != *wanted {
            mesh.0 = wanted.clone();
        }
    }
}

fn set_edges(settings: Res<Settings>, mut cameras: Query<&mut Msaa, With<Camera3d>>) {
    for mut msaa in &mut cameras {
        msaa.set_if_neq(if settings.quality.smooth_edges {
            Msaa::Sample4
        } else {
            Msaa::Off
        });
    }
}

fn set_window(settings: Res<Settings>, window: Option<Single<&mut Window, With<PrimaryWindow>>>) {
    let Some(mut window) = window else { return };
    let mode = if settings.full_screen {
        WindowMode::BorderlessFullscreen(MonitorSelection::Current)
    } else {
        WindowMode::Windowed
    };
    let present_mode = if settings.vertical_sync {
        PresentMode::AutoVsync
    } else {
        PresentMode::AutoNoVsync
    };
    // Setting the same mode again would still make the system redo it.
    if window.mode != mode {
        window.mode = mode;
    }
    if window.present_mode != present_mode {
        window.present_mode = present_mode;
    }
}

/// The size to draw at, for a window's size in pixels.
pub fn drawn_size(pixels: UVec2, percent: u32) -> UVec2 {
    (pixels * percent / 100).max(UVec2::ONE)
}

/// Writes a picture without see-through parts. Leaves have soft edges, which
/// would let the background through.
fn solid() -> CameraOutputMode {
    CameraOutputMode::Write {
        blend_state: Some(BlendState {
            color: BlendComponent::REPLACE,
            alpha: BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
        }),
        clear_color: ClearColorConfig::Custom(Color::BLACK),
    }
}

/// Keeps the 3D camera's picture at the right size for the window.
fn fit_screen(
    settings: Res<Settings>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    screen: Option<Single<&mut ImageNode, With<Screen>>>,
    mut cameras: Query<(Entity, &mut Camera), With<Camera3d>>,
    mut shown: Local<UVec2>,
    mut images: ResMut<Assets<Image>>,
    mut commands: Commands,
) {
    let (Some(window), Some(mut screen)) = (window, screen) else {
        return;
    };
    let size = drawn_size(window.physical_size(), settings.quality.resolution);
    // A minimized window has no size.
    if size == *shown || window.width() < 1.0 || cameras.is_empty() {
        return;
    }
    *shown = size;
    let format = TextureFormat::Rgba8UnormSrgb;
    let image = images.add(Image::new_target_texture(size.x, size.y, format, None));
    screen.image = image.clone();
    for (camera, mut output) in &mut cameras {
        output.output_mode = solid();
        commands
            .entity(camera)
            .insert(RenderTarget::Image(ImageRenderTarget {
                handle: image.clone(),
                // So that places in the picture match places in the window.
                scale_factor: size.x as f32 / window.width(),
            }));
    }
}

fn show_frame_rate(
    settings: Res<Settings>,
    time: Res<Time<Real>>,
    diagnostics: Res<DiagnosticsStore>,
    mut wait: Local<f32>,
    text: Option<Single<&mut Text, With<FrameRate>>>,
) {
    let Some(mut text) = text else { return };
    if !settings.show_frame_rate {
        if !text.0.is_empty() {
            text.0.clear();
        }
        return;
    }
    *wait -= time.delta_secs();
    if *wait > 0.0 {
        return;
    }
    *wait = 0.25;
    let frame = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|times| times.smoothed());
    if let Some(milliseconds) = frame {
        text.0 = format!("{:.0} fps  {milliseconds:.1} ms", 1000.0 / milliseconds);
    }
}

/// Waits at the end of a frame that was faster than the limit.
fn limit_frames(settings: Res<Settings>, mut next: Local<Option<Instant>>) {
    if settings.frame_limit == 0 {
        *next = None;
        return;
    }
    let frame = Duration::from_secs(1) / settings.frame_limit;
    let now = Instant::now();
    let due = next.unwrap_or(now);
    std::thread::sleep(due.saturating_duration_since(now));
    // After a slow frame, start again from now instead of catching up.
    *next = Some(due.max(now) + frame);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadows_reach_all_the_ground_in_view() {
        for aspect_ratio in [16.0 / 9.0, 21.0 / 9.0] {
            let lens = PerspectiveProjection {
                aspect_ratio,
                ..default()
            };
            // From close by to all the way out, as the camera moves.
            for (height, back) in [(12.0, 15.6), (20.0, 26.1), (30.0, 39.1)] {
                let camera = Transform::from_xyz(0.0, height, back).looking_at(Vec3::ZERO, Vec3::Y);
                let range = ShadowRange::seen_from(&camera, &lens);
                let up = (lens.fov / 2.0).tan();
                for (x, y) in [(-1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.0, -1.0)] {
                    let ray = Vec3::new(x * up * aspect_ratio, y * up, -1.0);
                    let ray = camera.rotation * ray;
                    let depth = if ray.y < 0.0 {
                        height / -ray.y
                    } else {
                        f32::MAX
                    };
                    let shadowed = depth.min(ShadowRange::FARTHEST);
                    assert!(
                        range.near < shadowed && shadowed <= range.far + 0.01,
                        "{range:?} from {height} m, not {depth}"
                    );
                }
                let ends = range.cascades(2).bounds;
                assert!((ends[1] - range.far).abs() < 0.01, "{ends:?}");
            }
        }
    }

    #[test]
    fn presets_are_found_by_name() {
        for preset in Preset::ALL {
            let name = format!("{preset:?}").to_lowercase();
            assert_eq!(Preset::parse(&name), Some(preset));
        }
        assert_eq!(Preset::parse("ultra"), None);
    }

    #[test]
    fn hand_written_settings_can_be_partial_and_are_kept_in_range() {
        let read = |text: &str| ron::from_str::<Settings>(text).map(Settings::limited);
        let some = read("(quality: (resolution: 5), frame_limit: 3)").unwrap();
        assert_eq!(some.quality.resolution, 25);
        assert_eq!(some.quality.shadows, Quality::default().shadows);
        assert_eq!(some.frame_limit, 20);
        assert_eq!(read("()").unwrap(), Settings::default());
        assert!(read("(qualty: ())").is_err());
    }

    #[test]
    fn a_missing_file_gives_the_defaults() {
        let path = Path::new("/nonexistent/settings.ron");
        assert_eq!(Settings::read(path), Ok(Settings::default()));
    }

    #[test]
    fn saved_settings_come_back() {
        let folder = std::env::temp_dir().join(format!("cairnhold-test-{}", std::process::id()));
        let path = folder.join("inner/settings.ron");
        let mut settings = Settings {
            frame_limit: 90,
            ..default()
        };
        for quality in Preset::ALL.map(Preset::quality) {
            settings.quality = quality;
            settings.write(&path).unwrap();
            assert_eq!(Settings::read(&path), Ok(settings.clone()));
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn drawn_size_is_a_share_of_the_window() {
        assert_eq!(
            drawn_size(UVec2::new(2560, 1440), 75),
            UVec2::new(1920, 1080)
        );
        assert_eq!(drawn_size(UVec2::ZERO, 50), UVec2::ONE);
    }

    #[test]
    fn light_comes_from_the_sky_or_evenly_but_never_both() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<Sky>()
            .init_resource::<Settings>()
            .add_systems(Update, set_sky);
        let camera = app.world_mut().spawn(Camera3d::default()).id();
        for on in [true, false, true] {
            app.world_mut()
                .resource_mut::<Settings>()
                .quality
                .reflections = on;
            app.update();
            let world = app.world();
            assert_eq!(world.get::<EnvironmentMapLight>(camera).is_some(), on);
            let even = world.resource::<GlobalAmbientLight>().brightness;
            assert_eq!(even > 0.0, !on);
        }
    }

    #[test]
    fn frames_wait_for_the_limit() {
        let mut app = App::new();
        app.insert_resource(Settings {
            frame_limit: 100,
            ..default()
        })
        .add_systems(Last, limit_frames);
        let start = Instant::now();
        for _ in 0..11 {
            app.update();
        }
        assert!(start.elapsed() >= Duration::from_millis(100));
    }

    #[test]
    fn grass_shows_the_layers_of_its_level() {
        let shown = |level| {
            let mut app = App::new();
            let mut settings = Settings::default();
            settings.quality.grass = level;
            app.insert_resource(settings).add_systems(Update, set_grass);
            for layer in [Level::Low, Level::High] {
                app.world_mut()
                    .spawn((GrassLayer(layer), Visibility::Inherited));
            }
            app.update();
            let mut all = app.world_mut().query::<&Visibility>();
            all.iter(app.world())
                .filter(|v| **v != Visibility::Hidden)
                .count()
        };
        assert_eq!([Level::Off, Level::Low, Level::High].map(shown), [0, 1, 2]);
    }
}
