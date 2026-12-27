//! Which menu is open, and the settings screen, with a tab for the picture and one for the
//! keys. Settings show at once and are saved when it closes. The match waits while a menu is open.

use bevy::{input::InputSystems, prelude::*, ui_widgets::Activate};

use crate::{
    buildings::Placing,
    keys::{self, Deed, Keys},
    loading::Loading,
    look::{BOLD, HEADING, Skin, TEXT, TITLE, button_of, label, label_in},
    matches::Lasting,
    pages::at,
    powers::Aiming,
    replay::keep_time,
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
    /// The matches that were played to their end.
    Replays,
    Pause,
    Save,
}

#[derive(Resource)]
pub struct Menu {
    page: Page,
    /// Whether the settings are open.
    settings: bool,
    tab: Tab,
    /// What the next key that is pressed will do.
    asks: Option<Deed>,
    save: bool,
    changed: bool,
}

/// What the settings are of.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub enum Tab {
    #[default]
    Graphics,
    Controls,
}

/// The name of the key of a deed.
#[derive(Component)]
struct KeyWord(Deed);

/// What else a key does.
#[derive(Component)]
struct Also(Deed);

#[derive(Component)]
struct Hint;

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
    Show(Tab),
    /// Makes a choice, by its place in the row.
    Choose(Item, usize),
    /// Waits for a new key.
    Ask(Deed),
    /// Makes all keys what they were at first.
    PutBack,
}

const LEVELS: [Level; 3] = [Level::Off, Level::Low, Level::High];
/// In percent.
const RESOLUTIONS: [u32; 6] = [25, 50, 60, 75, 90, 100];
/// How far away soldiers have all their details, in metres.
const DETAIL: [u32; 4] = [15, 25, 40, 80];
/// The colour of a key that does two things.
const WARNING: Color = Color::srgb(1.0, 0.70, 0.49);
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
            tab: Tab::default(),
            asks: None,
            save: self.save,
            changed: false,
        })
        .add_observer(act)
        .add_systems(Startup, setup)
        .add_systems(Update, (show, mark_choices, write_keys, keep_time))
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
        matches!(self, Self::Title | Self::NewMatch | Self::Replays)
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
        self.asks = None;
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
    let Ok(&action) = actions.get(click.entity) else {
        return;
    };
    menu.asks = None;
    match action {
        Action::Settings => menu.toggle_settings(&settings),
        Action::Show(tab) => menu.tab = tab,
        Action::Ask(deed) => menu.asks = Some(deed),
        Action::PutBack => {
            settings.keys = Keys::default();
            menu.changed = true;
        }
        Action::Choose(item, place) => {
            item.choose(&mut settings, place);
            menu.changed = true;
        }
    }
}

fn press_keys(
    mut keys: ResMut<ButtonInput<KeyCode>>,
    buttons: Option<Res<ButtonInput<MouseButton>>>,
    mut menu: ResMut<Menu>,
    mut settings: ResMut<Settings>,
    loading: Option<Res<Loading>>,
    selection: Option<Res<Selection>>,
    placing: Option<Res<Placing>>,
    aiming: Option<Res<Aiming>>,
) {
    if let Some(deed) = menu.asks {
        if let Some(key) = keys::pressed(&keys) {
            settings.keys.set(deed, key);
            menu.changed = true;
            menu.asks = None;
            // This time it does nothing else.
            keys.clear();
        } else if buttons.is_some_and(|buttons| buttons.just_pressed(MouseButton::Left)) {
            // Somewhere else, or it asks again.
            menu.asks = None;
        }
        return;
    }
    let escape = keys.just_pressed(KeyCode::Escape);
    if !escape && !settings.keys.just_down(&keys, Deed::Menu) {
        return;
    }
    let in_match = loading
        .as_ref()
        .is_none_or(|loading| **loading == Loading::Done);
    let at_title = loading.is_some_and(|loading| *loading == Loading::Title);
    // Escape first ends whatever the player is doing.
    let clears = settings.keys.key(Deed::Clear) == KeyCode::Escape;
    let is_busy = clears && selection.is_some_and(|selection| !selection.is_empty())
        || placing.is_some_and(|placing| placing.kind().is_some())
        || aiming.is_some_and(|aiming| aiming.0.is_some());
    match menu.page {
        _ if menu.settings => menu.toggle_settings(&settings),
        Page::Pause => menu.go(Page::None),
        Page::Save => menu.go(Page::Pause),
        Page::Load if !at_title => menu.go(Page::Pause),
        Page::NewMatch | Page::Load | Page::Replays if escape => menu.go(Page::Title),
        Page::Title | Page::NewMatch | Page::Load | Page::Replays => return,
        Page::None if !in_match || escape && is_busy => return,
        Page::None => menu.go(Page::Pause),
    }
    // It has done enough: it mustn't clear the selection too.
    keys.clear_just_pressed(KeyCode::Escape);
}

fn show(
    menu: Res<Menu>,
    mut panel: Single<&mut Visibility, With<Panel>>,
    mut tabs: Query<(&Tab, &mut Node)>,
) {
    for (tab, mut node) in &mut tabs {
        let display = if *tab == menu.tab {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != display {
            node.display = display;
        }
    }
    panel.set_if_neq(if menu.settings {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    });
}

fn skin(action: Action, menu: &Menu, settings: &Settings) -> Skin {
    let is_chosen = match action {
        Action::Show(tab) => menu.tab == tab,
        Action::Choose(item, place) => item.chosen(settings) == Some(place),
        Action::Ask(deed) => menu.asks == Some(deed),
        Action::Settings | Action::PutBack => false,
    };
    if is_chosen { Skin::Chosen } else { Skin::Stone }
}

fn mark_choices(
    menu: Res<Menu>,
    settings: Res<Settings>,
    choices: Query<(Entity, &Action, &Skin)>,
    mut commands: Commands,
) {
    if !settings.is_changed() && !menu.is_changed() {
        return;
    }
    for (button, action, current) in &choices {
        let wanted = skin(*action, &menu, &settings);
        if *current != wanted {
            commands.entity(button).try_insert(wanted);
        }
    }
}

/// Writes which key does what, and what is wrong with it.
fn write_keys(
    menu: Res<Menu>,
    settings: Res<Settings>,
    mut words: Query<(&KeyWord, &mut Text, &mut TextColor)>,
    mut notes: Query<(&Also, &mut Text, &mut Node), Without<KeyWord>>,
    hint: Single<&mut Text, (With<Hint>, Without<KeyWord>, Without<Also>)>,
) {
    if !settings.is_changed() && !menu.is_changed() {
        return;
    }
    let keys = &settings.keys;
    for (KeyWord(deed), mut text, mut color) in &mut words {
        let asks = menu.asks == Some(*deed);
        let word = if asks {
            "Press a key"
        } else {
            keys.name(*deed)
        };
        text.0 = word.into();
        color.0 = if keys.other(*deed).is_some() && !asks {
            WARNING
        } else {
            TEXT
        };
    }
    for (Also(deed), mut text, mut node) in &mut notes {
        let other = keys.other(*deed);
        node.display = match other {
            Some(_) => Display::Flex,
            None => Display::None,
        };
        text.0 = other.map_or(String::new(), |other| format!("Also: {other}"));
    }
    let is_clear = Deed::all().all(|deed| keys.other(deed).is_none());
    hint.into_inner().0 = if is_clear {
        "Click a key, then press the new one.".into()
    } else {
        "One key does two things. Change one of them.".into()
    };
}

/// How wide and high the settings are, with their title and what is below them.
const SIZE: Vec2 = Vec2::new(1272.0, 732.0);

fn setup(mut commands: Commands, menu: Res<Menu>, settings: Res<Settings>) {
    let screen = Node {
        position_type: PositionType::Absolute,
        width: percent(100),
        height: percent(100),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    };
    let board = Node {
        width: px(SIZE.x),
        height: px(SIZE.y),
        flex_shrink: 0.0,
        ..default()
    };
    let head = Node {
        align_items: AlignItems::Center,
        justify_content: JustifyContent::SpaceBetween,
        ..at(16.0, 0.0, SIZE.x - 32.0, 80.0)
    };
    let button = |action: Action, width: f32, height: f32| {
        let node = Node {
            min_width: px(width),
            height: px(height),
            padding: UiRect::horizontal(px(24)),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        };
        (action, button_of(skin(action, &menu, &settings), node))
    };
    let dark = BackgroundColor(Color::srgba(0.035, 0.05, 0.05, 0.82));
    commands
        .spawn((
            Panel,
            Lasting,
            screen,
            dark,
            GlobalZIndex(30),
            Visibility::Hidden,
        ))
        .with_children(|screen| {
            screen.spawn(board).with_children(|board| {
                board.spawn(head).with_children(|head| {
                    head.spawn(label_in(TITLE, "Settings", 56.0, HEADING));
                    head.spawn(button(Action::Settings, 130.0, 54.0))
                        .with_child(label("Back", 21.0, TEXT));
                });
                let tabs = Node {
                    column_gap: px(10),
                    ..at(0.0, 96.0, SIZE.x, 50.0)
                };
                board.spawn(tabs).with_children(|tabs| {
                    for (tab, name) in [(Tab::Graphics, "Graphics"), (Tab::Controls, "Controls")] {
                        tabs.spawn(button(Action::Show(tab), 140.0, 50.0))
                            .with_child(label_in(BOLD, name, 21.0, TEXT));
                    }
                });
                add_graphics(board, &menu, &settings);
                add_controls(board, &button);
                // In the panel, below the keys.
                let foot = Node {
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    ..at(50.0, SIZE.y - 96.0, SIZE.x - 100.0, 54.0)
                };
                let foot = (Tab::Controls, foot);
                board.spawn(foot).with_children(|foot| {
                    foot.spawn((Hint, label_in(BOLD, "", 19.0, TEXT)));
                    foot.spawn(button(Action::PutBack, 190.0, 54.0))
                        .with_child(label("Put all keys back", 21.0, TEXT));
                });
            });
        });
}

/// The panel of a tab, with columns beside each other.
fn tab(tab: Tab, gap: f32, height: f32) -> impl Bundle {
    let node = Node {
        column_gap: px(gap),
        padding: UiRect::axes(px(50), px(40)),
        ..at(0.0, 160.0, SIZE.x, height)
    };
    (tab, node, Skin::Slab)
}

fn column(gap: f32) -> Node {
    Node {
        flex_grow: 1.0,
        flex_basis: px(0),
        flex_direction: FlexDirection::Column,
        row_gap: px(gap),
        ..default()
    }
}

fn add_graphics(board: &mut ChildSpawnerCommands, menu: &Menu, settings: &Settings) {
    board
        .spawn(tab(Tab::Graphics, 56.0, 500.0))
        .with_children(|panel| {
            for items in Item::COLUMNS {
                panel.spawn(column(18.0)).with_children(|column| {
                    for item in items {
                        add_row(column, item, menu, settings);
                    }
                });
            }
        });
}

fn add_controls<B: Bundle>(
    board: &mut ChildSpawnerCommands,
    button: &impl Fn(Action, f32, f32) -> B,
) {
    board
        .spawn(tab(Tab::Controls, 40.0, SIZE.y - 160.0))
        .with_children(|panel| {
            for (name, deeds) in keys::GROUPS {
                panel.spawn(column(10.0)).with_children(|column| {
                    column.spawn(label_in(TITLE, name, 28.0, HEADING));
                    for &deed in deeds {
                        let row = Node {
                            height: px(46),
                            align_items: AlignItems::Center,
                            justify_content: JustifyContent::SpaceBetween,
                            ..default()
                        };
                        column.spawn(row).with_children(|row| {
                            let about = Node {
                                flex_direction: FlexDirection::Column,
                                ..default()
                            };
                            row.spawn(about).with_children(|about| {
                                about.spawn(label(deed.name(), 19.0, TEXT));
                                about.spawn((Also(deed), label("", 17.0, WARNING)));
                            });
                            row.spawn(button(Action::Ask(deed), 124.0, 46.0))
                                .with_child((KeyWord(deed), label_in(BOLD, "", 19.0, TEXT)));
                        });
                    }
                });
            }
        });
}

fn add_row(column: &mut ChildSpawnerCommands, item: Item, menu: &Menu, settings: &Settings) {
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
            let action = Action::Choose(item, place);
            row.spawn((
                action,
                button_of(skin(action, menu, settings), button),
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
