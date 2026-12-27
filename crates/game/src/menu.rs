//! Which menu is open, and the settings screen. Settings show at once and are saved when
//! it closes. The match waits while a menu is open.

use bevy::{input::InputSystems, prelude::*, ui_widgets::Activate};

use crate::{
    buildings::Placing,
    loading::Loading,
    look::{HEADING, Skin, TEXT, TITLE, button_of, label, label_in},
    matches::Lasting,
    powers::Aiming,
    selection::Selection,
    settings::{Level, Preset, Settings},
};

pub struct MenuPlugin {
    pub page: Page,
    /// Start with the settings screen open.
    pub settings: bool,
    /// Whether to keep changes for the next start.
    pub save: bool,
}

/// The menus besides the settings, which open over any of them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Page {
    /// Only the match.
    #[default]
    None,
    Title,
    NewMatch,
    /// What was saved. It has no match behind it at the title screen only.
    Load,
    Pause,
    Save,
}

#[derive(Resource)]
pub struct Menu {
    page: Page,
    /// Whether the settings are open.
    settings: bool,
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
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Opens or closes the settings.
    Settings,
    /// Makes a choice, by its place in the row.
    Choose(Item, usize),
}

const LEVELS: [Level; 3] = [Level::Off, Level::Low, Level::High];
/// In percent.
const RESOLUTIONS: [u32; 6] = [25, 50, 60, 75, 90, 100];
/// How far away soldiers have all their details, in metres.
const DETAIL: [u32; 4] = [15, 25, 40, 80];
/// Frames each second. 0 is for no limit.
const LIMITS: [u32; 5] = [30, 60, 90, 120, 0];

/// A run condition: no menu is open.
pub fn closed(menu: Res<Menu>) -> bool {
    !menu.is_open()
}

impl Plugin for MenuPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Menu {
            page: self.page,
            settings: self.settings,
            save: self.save,
            changed: false,
        })
        .add_observer(act)
        .add_systems(Startup, setup)
        .add_systems(Update, (show, mark_choices, pause))
        .add_systems(
            PreUpdate,
            press_keys
                .after(InputSystems)
                .run_if(resource_exists::<ButtonInput<KeyCode>>),
        );
    }
}

impl Item {
    /// The two columns of the screen.
    const COLUMNS: [[Self; 6]; 2] = [
        [
            Self::Preset,
            Self::Shadows,
            Self::Grass,
            Self::Trees,
            Self::Reflections,
            Self::SmoothEdges,
        ],
        [
            Self::Resolution,
            Self::Soldiers,
            Self::FullScreen,
            Self::VerticalSync,
            Self::FrameLimit,
            Self::FrameRate,
        ],
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Preset => "Preset",
            Self::Resolution => "Resolution",
            Self::Shadows => "Shadows",
            Self::Grass => "Grass",
            Self::Trees => "Trees",
            Self::Reflections => "Reflections",
            Self::Soldiers => "Soldiers in detail",
            Self::SmoothEdges => "Smooth edges",
            Self::FullScreen => "Full screen",
            Self::VerticalSync => "Vertical sync",
            Self::FrameLimit => "Frame limit",
            Self::FrameRate => "Show frame rate",
        }
    }

    fn choices(self) -> Vec<String> {
        let numbers = |all: &[u32], unit: &str| all.iter().map(|n| format!("{n}{unit}")).collect();
        match self {
            Self::Preset => Preset::ALL.map(|preset| format!("{preset:?}")).into(),
            Self::Shadows | Self::Grass => LEVELS.map(|level| format!("{level:?}")).into(),
            Self::Trees => vec!["Simple".into(), "Full".into()],
            Self::Resolution => numbers(&RESOLUTIONS, "%"),
            Self::Soldiers => numbers(&DETAIL, " m"),
            Self::FrameLimit => {
                let name = |limit| match limit {
                    0 => "None".into(),
                    limit => format!("{limit}"),
                };
                LIMITS.map(name).into()
            }
            Self::Reflections
            | Self::SmoothEdges
            | Self::FullScreen
            | Self::VerticalSync
            | Self::FrameRate => vec!["Off".into(), "On".into()],
        }
    }

    /// The place of the choice that is made. None if the settings are like none of them.
    fn chosen(self, settings: &Settings) -> Option<usize> {
        fn place<T: PartialEq>(all: &[T], current: T) -> Option<usize> {
            all.iter().position(|one| *one == current)
        }
        let quality = &settings.quality;
        let on = match self {
            Self::Preset => return Preset::ALL.iter().position(|p| p.quality() == *quality),
            Self::Resolution => return place(&RESOLUTIONS, quality.resolution),
            Self::Shadows => return place(&LEVELS, quality.shadows),
            Self::Grass => return place(&LEVELS, quality.grass),
            Self::Soldiers => return place(&DETAIL, quality.soldier_detail),
            Self::FrameLimit => return place(&LIMITS, settings.frame_limit),
            Self::Trees => quality.full_trees,
            Self::Reflections => quality.reflections,
            Self::SmoothEdges => quality.smooth_edges,
            Self::FullScreen => settings.full_screen,
            Self::VerticalSync => settings.vertical_sync,
            Self::FrameRate => settings.show_frame_rate,
        };
        Some(usize::from(on))
    }

    fn choose(self, settings: &mut Settings, place: usize) {
        let quality = &mut settings.quality;
        let on = place == 1;
        match self {
            Self::Preset => *quality = Preset::ALL[place].quality(),
            Self::Resolution => quality.resolution = RESOLUTIONS[place],
            Self::Shadows => quality.shadows = LEVELS[place],
            Self::Grass => quality.grass = LEVELS[place],
            Self::Soldiers => quality.soldier_detail = DETAIL[place],
            Self::FrameLimit => settings.frame_limit = LIMITS[place],
            Self::Trees => quality.full_trees = on,
            Self::Reflections => quality.reflections = on,
            Self::SmoothEdges => quality.smooth_edges = on,
            Self::FullScreen => settings.full_screen = on,
            Self::VerticalSync => settings.vertical_sync = on,
            Self::FrameRate => settings.show_frame_rate = on,
        }
    }
}

impl Page {
    /// Whether there is no match behind it.
    pub fn is_before_a_match(self) -> bool {
        matches!(self, Self::Title | Self::NewMatch)
    }
}

impl Menu {
    pub fn is_open(&self) -> bool {
        self.settings || self.page != Page::None
    }

    pub fn page(&self) -> Page {
        self.page
    }

    pub fn go(&mut self, page: Page) {
        self.page = page;
    }

    fn toggle_settings(&mut self, settings: &Settings) {
        self.settings = !self.settings;
        if !self.settings && self.changed && self.save {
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
        Ok(Action::Settings) => menu.toggle_settings(&settings),
        Ok(Action::Choose(item, place)) => {
            item.choose(&mut settings, *place);
            menu.changed = true;
        }
        Err(_) => {}
    }
}

fn press_keys(
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mut menu: ResMut<Menu>,
    settings: Res<Settings>,
    loading: Option<Res<Loading>>,
    selection: Option<Res<Selection>>,
    placing: Option<Res<Placing>>,
    aiming: Option<Res<Aiming>>,
) {
    let escape = keys.just_pressed(KeyCode::Escape);
    if !escape && !keys.just_pressed(KeyCode::F10) {
        return;
    }
    let in_match = loading
        .as_ref()
        .is_none_or(|loading| **loading == Loading::Done);
    let at_title = loading.is_some_and(|loading| *loading == Loading::Title);
    // Escape first ends whatever the player is doing.
    let is_busy = selection.is_some_and(|selection| !selection.is_empty())
        || placing.is_some_and(|placing| placing.kind().is_some())
        || aiming.is_some_and(|aiming| aiming.0.is_some());
    match menu.page {
        _ if menu.settings => menu.toggle_settings(&settings),
        Page::Pause => menu.go(Page::None),
        Page::Save => menu.go(Page::Pause),
        Page::Load if !at_title => menu.go(Page::Pause),
        Page::NewMatch | Page::Load if escape => menu.go(Page::Title),
        Page::Title | Page::NewMatch | Page::Load => return,
        Page::None if !in_match || escape && is_busy => return,
        Page::None => menu.go(Page::Pause),
    }
    // It has done enough: it mustn't clear the selection too.
    keys.clear_just_pressed(KeyCode::Escape);
}

fn show(menu: Res<Menu>, mut panel: Single<&mut Visibility, With<Panel>>) {
    panel.set_if_neq(if menu.settings {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    });
}

/// Everything in the match stands still while a menu is open.
fn pause(menu: Res<Menu>, time: Option<ResMut<Time<Virtual>>>) {
    let Some(mut time) = time.filter(|_| menu.is_changed()) else {
        return;
    };
    if menu.is_open() {
        time.pause();
    } else {
        time.unpause();
    }
}

fn skin(item: Item, place: usize, settings: &Settings) -> Skin {
    if item.chosen(settings) == Some(place) {
        Skin::Chosen
    } else {
        Skin::Stone
    }
}

fn mark_choices(
    settings: Res<Settings>,
    choices: Query<(Entity, &Action, &Skin)>,
    mut commands: Commands,
) {
    if !settings.is_changed() {
        return;
    }
    for (button, action, current) in &choices {
        if let Action::Choose(item, place) = *action {
            let wanted = skin(item, place, &settings);
            if *current != wanted {
                commands.entity(button).try_insert(wanted);
            }
        }
    }
}

fn setup(mut commands: Commands, settings: Res<Settings>) {
    let screen = (
        Panel,
        Lasting,
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            height: percent(100),
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            row_gap: px(22),
            ..default()
        },
        BackgroundColor(Color::srgba(0.035, 0.05, 0.05, 0.82)),
        GlobalZIndex(30),
        Visibility::Hidden,
    );
    let head = Node {
        width: px(1240),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::SpaceBetween,
        ..default()
    };
    let panel = (
        Node {
            width: px(1272),
            column_gap: px(56),
            padding: UiRect::axes(px(50), px(48)),
            ..default()
        },
        Skin::Slab,
    );
    let column = Node {
        flex_grow: 1.0,
        flex_basis: px(0),
        flex_direction: FlexDirection::Column,
        row_gap: px(14),
        ..default()
    };
    let middle = |width: Val, height: f32| Node {
        width,
        height: px(height),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    };
    commands.spawn(screen).with_children(|screen| {
        screen.spawn(head).with_children(|head| {
            head.spawn(label_in(TITLE, "Settings", 56.0, HEADING));
            head.spawn((
                Action::Settings,
                button_of(Skin::Stone, middle(px(130), 54.0)),
                children![label("Back", 21.0, TEXT)],
            ));
        });
        screen.spawn(panel).with_children(|panel| {
            for items in Item::COLUMNS {
                panel.spawn(column.clone()).with_children(|column| {
                    for item in items {
                        add_row(column, item, &settings);
                    }
                });
            }
        });
    });
}

fn add_row(column: &mut ChildSpawnerCommands, item: Item, settings: &Settings) {
    let row = Node {
        height: px(48),
        align_items: AlignItems::Center,
        column_gap: px(6),
        ..default()
    };
    column.spawn(row).with_children(|row| {
        let name = Node {
            width: px(164),
            flex_shrink: 0.0,
            ..default()
        };
        row.spawn(name).with_child(label(item.name(), 19.0, TEXT));
        for (place, choice) in item.choices().iter().enumerate() {
            let button = Node {
                flex_grow: 1.0,
                flex_basis: px(0),
                height: px(44),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..default()
            };
            row.spawn((
                Action::Choose(item, place),
                button_of(skin(item, place, settings), button),
                children![label(choice, 18.0, TEXT)],
            ));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> impl Iterator<Item = Item> {
        Item::COLUMNS.into_iter().flatten()
    }

    #[test]
    fn every_choice_can_be_made() {
        for item in all() {
            let choices = item.choices().len();
            assert!(choices > 1, "{item:?}");
            for place in 0..choices {
                let mut settings = Settings::default();
                item.choose(&mut settings, place);
                assert_eq!(item.chosen(&settings), Some(place), "{item:?}");
            }
        }
    }

    #[test]
    fn presets_only_have_what_can_be_chosen() {
        for preset in Preset::ALL {
            let settings = Settings {
                quality: preset.quality(),
                ..default()
            };
            for item in all() {
                assert!(item.chosen(&settings).is_some(), "{preset:?}: {item:?}");
            }
        }
    }

    #[test]
    fn no_preset_is_chosen_after_changing_one_thing() {
        let mut settings = Settings::default();
        assert_eq!(Item::Preset.chosen(&settings), Some(1));
        Item::Shadows.choose(&mut settings, 2);
        assert_eq!(Item::Preset.chosen(&settings), None);
        Item::Preset.choose(&mut settings, 1);
        assert_eq!(settings, Settings::default());
    }

    #[test]
    fn clicks_change_settings_and_what_the_screen_says() {
        let mut app = App::new();
        app.insert_resource(Settings::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<Time<Virtual>>()
            .add_plugins(MenuPlugin {
                page: Page::None,
                settings: false,
                save: false,
            });
        app.update();
        let world = app.world_mut();
        let mut buttons = world.query::<(Entity, &Action)>();
        let mut find = |wanted: Action, world: &World| {
            let found = buttons.iter(world).find(|(_, action)| **action == wanted);
            found.unwrap().0
        };
        let toggle = find(Action::Settings, world);
        let [before, after] = [3, 4].map(|at| find(Action::Choose(Item::Resolution, at), world));
        let skins = |app: &App| [before, after].map(|b| *app.world().get::<Skin>(b).unwrap());
        assert_eq!(skins(&app), [Skin::Chosen, Skin::Stone]);

        let world = app.world_mut();
        world.trigger(Activate { entity: toggle });
        assert!(world.resource::<Menu>().is_open());
        world.trigger(Activate { entity: after });
        assert_eq!(world.resource::<Settings>().quality.resolution, 90);
        app.update();
        assert_eq!(skins(&app), [Skin::Stone, Skin::Chosen]);
        let paused = |app: &App| app.world().resource::<Time<Virtual>>().is_paused();
        assert!(paused(&app));

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        app.update();
        assert!(!app.world().resource::<Menu>().is_open());
        assert!(!paused(&app));
    }
}
