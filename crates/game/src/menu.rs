//! The settings screen. Changes show at once and are saved when it closes.

use bevy::{
    picking::hover::Hovered,
    prelude::*,
    ui_widgets::{Activate, Button},
};

use crate::settings::{Level, Preset, Settings};

pub const PANEL: Color = Color::srgba(0.035, 0.050, 0.050, 0.94);
pub const EDGE: Color = Color::srgb(0.36, 0.30, 0.18);
const BUTTON: Color = Color::srgb(0.090, 0.125, 0.120);
const HOVERED: Color = Color::srgb(0.160, 0.260, 0.240);
pub const TEXT: Color = Color::srgb(0.86, 0.82, 0.70);
pub const FAINT: Color = Color::srgb(0.58, 0.57, 0.50);

pub struct MenuPlugin {
    /// Start with the screen open.
    pub open: bool,
    /// Whether to keep changes for the next start.
    pub save: bool,
}

#[derive(Resource)]
pub struct Menu {
    open: bool,
    save: bool,
    changed: bool,
}

#[derive(Component)]
struct Panel;

/// One line of the screen.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum Item {
    Preset,
    Resolution,
    Shadows,
    Grass,
    Trees,
    Reflections,
    Soldiers,
    SmoothEdges,
    FullScreen,
    VerticalSync,
    FrameLimit,
    FrameRate,
}

/// What a button does.
#[derive(Component, Clone, Copy)]
pub enum Action {
    Toggle,
    Step(Item, i32),
}

/// A run condition: the settings screen isn't open.
pub fn closed(menu: Res<Menu>) -> bool {
    !menu.open
}

impl Plugin for MenuPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Menu {
            open: self.open,
            save: self.save,
            changed: false,
        })
        .add_observer(act)
        .add_systems(Startup, setup)
        .add_systems(Update, (show, write_values, light_buttons))
        // After the match has had its keys, so that the Escape that closes the
        // screen doesn't also clear the selection.
        .add_systems(
            PostUpdate,
            press_keys.run_if(resource_exists::<ButtonInput<KeyCode>>),
        );
    }
}

impl Item {
    const ALL: [Self; 12] = [
        Self::Preset,
        Self::Resolution,
        Self::Shadows,
        Self::Grass,
        Self::Trees,
        Self::Reflections,
        Self::Soldiers,
        Self::SmoothEdges,
        Self::FullScreen,
        Self::VerticalSync,
        Self::FrameLimit,
        Self::FrameRate,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Preset => "Quality",
            Self::Resolution => "Resolution",
            Self::Shadows => "Shadows",
            Self::Grass => "Grass",
            Self::Trees => "Trees",
            Self::Reflections => "Reflections",
            Self::Soldiers => "Detailed soldiers",
            Self::SmoothEdges => "Smooth edges",
            Self::FullScreen => "Full screen",
            Self::VerticalSync => "Vertical sync",
            Self::FrameLimit => "Frame rate limit",
            Self::FrameRate => "Show frame rate",
        }
    }

    fn value(self, settings: &Settings) -> String {
        let on = |on: bool| if on { "On" } else { "Off" }.to_string();
        let quality = &settings.quality;
        match self {
            Self::Preset => match preset(settings) {
                Some(preset) => format!("{preset:?}"),
                None => "Custom".into(),
            },
            Self::Resolution => format!("{}%", quality.resolution),
            Self::Shadows => format!("{:?}", quality.shadows),
            Self::Grass => format!("{:?}", quality.grass),
            Self::Trees => if quality.full_trees { "High" } else { "Low" }.into(),
            Self::Reflections => on(quality.reflections),
            Self::Soldiers => format!("within {} m", quality.soldier_detail),
            Self::SmoothEdges => on(quality.smooth_edges),
            Self::FullScreen => on(settings.full_screen),
            Self::VerticalSync => on(settings.vertical_sync),
            Self::FrameLimit if settings.frame_limit == 0 => "None".into(),
            Self::FrameLimit => format!("{} fps", settings.frame_limit),
            Self::FrameRate => on(settings.show_frame_rate),
        }
    }

    /// Goes to the next choice, or the one before.
    fn step(self, settings: &mut Settings, by: i32) {
        const LEVELS: [Level; 3] = [Level::Off, Level::Low, Level::High];
        let current = preset(settings);
        let quality = &mut settings.quality;
        match self {
            Self::Preset => {
                let next = match current {
                    Some(preset) => next(&Preset::ALL, preset, by),
                    None => Preset::Medium,
                };
                *quality = next.quality();
            }
            Self::Resolution => {
                quality.resolution = next_number(&[25, 50, 60, 75, 90, 100], quality.resolution, by)
            }
            Self::Shadows => quality.shadows = next(&LEVELS, quality.shadows, by),
            Self::Grass => quality.grass = next(&LEVELS, quality.grass, by),
            Self::Trees => quality.full_trees ^= true,
            Self::Reflections => quality.reflections ^= true,
            Self::Soldiers => {
                quality.soldier_detail = next_number(&[15, 25, 40, 80], quality.soldier_detail, by)
            }
            Self::SmoothEdges => quality.smooth_edges ^= true,
            Self::FullScreen => settings.full_screen ^= true,
            Self::VerticalSync => settings.vertical_sync ^= true,
            Self::FrameLimit => {
                settings.frame_limit = next_number(&[0, 30, 60, 90, 120], settings.frame_limit, by)
            }
            Self::FrameRate => settings.show_frame_rate ^= true,
        }
    }
}

/// The preset that these settings match, if any.
fn preset(settings: &Settings) -> Option<Preset> {
    Preset::ALL
        .into_iter()
        .find(|preset| preset.quality() == settings.quality)
}

fn next<T: Copy + PartialEq>(choices: &[T], current: T, by: i32) -> T {
    let at = choices.iter().position(|&c| c == current).unwrap_or(0) as i32;
    choices[(at + by).rem_euclid(choices.len() as i32) as usize]
}

/// Like `next`, for a number that may be none of the choices.
fn next_number(choices: &[u32], current: u32, by: i32) -> u32 {
    let nearest = choices.iter().copied().min_by_key(|c| c.abs_diff(current));
    next(choices, nearest.unwrap_or(current), by)
}

impl Menu {
    pub fn is_open(&self) -> bool {
        self.open
    }

    fn toggle(&mut self, settings: &Settings) {
        self.open = !self.open;
        if !self.open && self.changed && self.save {
            self.changed = false;
            if let Err(error) = settings.save() {
                error!("can't save the settings: {error}");
            }
        }
    }
}

fn act(
    click: On<Activate>,
    actions: Query<&Action>,
    mut menu: ResMut<Menu>,
    mut settings: ResMut<Settings>,
) {
    match actions.get(click.entity) {
        Ok(Action::Toggle) => menu.toggle(&settings),
        Ok(Action::Step(item, by)) => {
            item.step(&mut settings, *by);
            menu.changed = true;
        }
        Err(_) => {}
    }
}

fn press_keys(keys: Res<ButtonInput<KeyCode>>, mut menu: ResMut<Menu>, settings: Res<Settings>) {
    if keys.just_pressed(KeyCode::F10) || menu.open && keys.just_pressed(KeyCode::Escape) {
        menu.toggle(&settings);
    }
}

fn show(menu: Res<Menu>, mut panel: Single<&mut Visibility, With<Panel>>) {
    panel.set_if_neq(if menu.open {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    });
}

fn write_values(settings: Res<Settings>, mut values: Query<(&Item, &mut Text)>) {
    if settings.is_changed() {
        for (item, mut text) in &mut values {
            text.0 = item.value(&settings);
        }
    }
}

fn light_buttons(
    mut buttons: Query<(&Hovered, &mut BackgroundColor), (With<Button>, Changed<Hovered>)>,
) {
    for (hovered, mut color) in &mut buttons {
        color.0 = if hovered.get() { HOVERED } else { BUTTON };
    }
}

pub fn label(text: &str, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(text),
        TextFont::from_font_size(size),
        TextColor(color),
    )
}

/// A button without what is on it.
pub fn button_look(width: Val, across: JustifyContent) -> impl Bundle {
    button_in(Node {
        width,
        height: px(28),
        padding: UiRect::horizontal(px(10)),
        align_items: AlignItems::Center,
        justify_content: across,
        ..default()
    })
}

/// A button of any shape.
pub fn button_in(node: Node) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        Node {
            border: UiRect::all(px(1)),
            ..node
        },
        BackgroundColor(BUTTON),
        BorderColor::all(EDGE),
    )
}

fn button(text: &str, action: Action, width: Val) -> impl Bundle {
    (
        action,
        button_look(width, JustifyContent::Center),
        children![label(text, 15.0, TEXT)],
    )
}

fn setup(mut commands: Commands, settings: Res<Settings>) {
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: px(10),
                left: px(10),
                ..default()
            },
            GlobalZIndex(20),
        ))
        .with_child(button("Settings (F10)", Action::Toggle, Val::Auto));

    let screen = (
        Panel,
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            height: percent(100),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        },
        GlobalZIndex(30),
        Visibility::Hidden,
    );
    let panel = (
        Node {
            width: px(500),
            flex_direction: FlexDirection::Column,
            row_gap: px(7),
            padding: UiRect::all(px(24)),
            border: UiRect::all(px(1)),
            ..default()
        },
        BackgroundColor(PANEL),
        BorderColor::all(EDGE),
    );
    let row = Node {
        align_items: AlignItems::Center,
        column_gap: px(8),
        ..default()
    };
    commands.spawn(screen).with_children(|screen| {
        screen.spawn(panel).with_children(|panel| {
            panel.spawn(label("Graphics", 24.0, TEXT));
            for item in Item::ALL {
                panel.spawn(row.clone()).with_children(|row| {
                    row.spawn(Node {
                        flex_grow: 1.0,
                        ..default()
                    })
                    .with_child(label(item.name(), 16.0, FAINT));
                    row.spawn(button("<", Action::Step(item, -1), px(36)));
                    row.spawn(Node {
                        width: px(130),
                        justify_content: JustifyContent::Center,
                        ..default()
                    })
                    .with_child((item, label(&item.value(&settings), 16.0, TEXT)));
                    row.spawn(button(">", Action::Step(item, 1), px(36)));
                });
            }
            panel
                .spawn(Node {
                    justify_content: JustifyContent::End,
                    margin: UiRect::top(px(8)),
                    ..default()
                })
                .with_child(button("Done", Action::Toggle, px(100)));
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_choice_comes_round_again_both_ways() {
        for item in Item::ALL {
            for by in [-1, 1] {
                let mut settings = Settings::default();
                let first = item.value(&settings);
                let mut seen = vec![first.clone()];
                loop {
                    item.step(&mut settings, by);
                    let value = item.value(&settings);
                    if value == first {
                        break;
                    }
                    assert!(!seen.contains(&value), "{item:?} is stuck at {value}");
                    seen.push(value);
                }
                assert!(seen.len() > 1, "{item:?} never changes");
            }
        }
    }

    #[test]
    fn changing_one_thing_makes_the_quality_custom() {
        let mut settings = Settings::default();
        assert_eq!(Item::Preset.value(&settings), "Medium");
        Item::Shadows.step(&mut settings, 1);
        assert_eq!(Item::Preset.value(&settings), "Custom");
        Item::Preset.step(&mut settings, 1);
        assert_eq!(Item::Preset.value(&settings), "Medium");
    }

    #[test]
    fn clicks_change_settings_and_what_the_screen_says() {
        let mut app = App::new();
        app.insert_resource(Settings::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .add_plugins(MenuPlugin {
                open: false,
                save: false,
            });
        app.update();
        let world = app.world_mut();
        let mut buttons = world.query::<(Entity, &Action)>();
        let find = |wanted: fn(&Action) -> bool, world: &World| {
            let found = buttons.iter(world).find(|(_, action)| wanted(action));
            found.unwrap().0
        };
        let mut find = find;
        let toggle = find(|a| matches!(a, Action::Toggle), world);
        let more = find(|a| matches!(a, Action::Step(Item::Resolution, 1)), world);

        world.trigger(Activate { entity: toggle });
        assert!(world.resource::<Menu>().open);
        world.trigger(Activate { entity: more });
        assert_eq!(world.resource::<Settings>().quality.resolution, 90);
        app.update();
        let mut values = app.world_mut().query::<(&Item, &Text)>();
        let shown = values
            .iter(app.world())
            .find(|(item, _)| **item == Item::Resolution);
        assert_eq!(shown.unwrap().1.0, "90%");

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        app.update();
        assert!(!app.world().resource::<Menu>().open);
    }
}
