//! The page that lists what was saved, and the one that saves the match that is on.

use bevy::{
    input_focus::AutoFocus,
    prelude::*,
    text::{EditableText, TextCursorStyle, TextEdit},
    ui::InteractionDisabled,
    ui_widgets::{Activate, ControlOrientation, ScrollArea, Scrollbar, ScrollbarThumb, TextInput},
};
use cairnhold_sim::Place;

use crate::{
    look::{BOLD, FAINT, HEADING, Picture, Skin, TEXT, TITLE, button_of, cover, label, label_in},
    matches,
    menu::{Menu, Page},
    pages::{self, WHOLE, add_button, add_head, at},
    records::{self, AUTOSAVE, Entry, Kind, MOST_REPLAYS, Shelf, VERSION, clock},
    saving::{Keeper, day_and_time, read_picture},
};

/// How many letters a name may have.
const LONGEST: usize = 40;
/// How many saves are offered to save over.
const OFFERED: usize = 3;
/// Behind what is written, and on warnings.
const INK: Color = Color::srgb(0.027, 0.035, 0.031);
const EDGE: Color = Color::srgb(0.65, 0.50, 0.24);
const ALARM: Color = Color::srgb(0.89, 0.48, 0.20);
const WARNING: Color = Color::srgb(1.0, 0.70, 0.49);

pub struct LibraryPlugin;

/// What a button does with saved matches.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Goes on with the match that was left last.
    Continue,
    /// Shows more about one, by its place in the list.
    Pick(usize),
    Open,
    /// Asks first.
    Delete,
    DeleteForGood,
    KeepIt,
    /// Takes the name of a save, to put this match in its place.
    Over(usize),
    Save,
}

/// What the pages show.
#[derive(Resource)]
pub struct Library {
    kind: Kind,
    entries: Vec<Entry>,
    /// How often they were read.
    read: u32,
    chosen: usize,
    /// Whether the player is asked if the chosen one can go.
    asks: bool,
    /// What went wrong.
    trouble: Option<String>,
    /// The name of a save that was just made.
    pub saved: Option<String>,
}

impl Default for Library {
    fn default() -> Self {
        Self {
            kind: Kind::Save,
            entries: Vec::new(),
            read: 0,
            chosen: 0,
            asks: false,
            trouble: None,
            saved: None,
        }
    }
}

#[derive(Component)]
struct Rows;

#[derive(Component)]
struct Details;

#[derive(Component)]
struct Bar;

/// Where a name is written.
#[derive(Component)]
pub struct Field;

/// Says what saving under this name does.
#[derive(Component)]
struct Note;

/// The word on the button that saves.
#[derive(Component)]
struct Word;

/// What saving under a name would do.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Verdict {
    New,
    Replaces,
    /// It has no name.
    Nameless,
    /// The name is the game's own.
    Taken,
}

impl Plugin for LibraryPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Library>()
            .add_observer(act)
            .add_systems(
                Update,
                ((fill_rows, fill_details, show_bar), judge_name).after(pages::show),
            );
    }
}

impl Library {
    pub fn open(&mut self, shelf: &Shelf, kind: Kind) {
        self.kind = kind;
        self.entries = shelf.list(kind);
        self.read += 1;
        self.chosen = 0;
        self.asks = false;
    }

    fn picked(&self) -> Option<&Entry> {
        self.entries.get(self.chosen)
    }

    /// The saves that the player made, the newest first.
    fn own(&self) -> impl Iterator<Item = &Entry> {
        let is_own = |entry: &&Entry| entry.about.name != AUTOSAVE;
        self.entries.iter().filter(is_own)
    }

    fn judge(&self, name: &str) -> Verdict {
        match name {
            "" => Verdict::Nameless,
            AUTOSAVE => Verdict::Taken,
            _ if self.own().any(|entry| entry.about.name == name) => Verdict::Replaces,
            _ => Verdict::New,
        }
    }
}

fn written(field: &EditableText) -> String {
    field.value().to_string().trim().into()
}

fn act(
    click: On<Activate>,
    actions: Query<&Action>,
    mut library: ResMut<Library>,
    mut menu: ResMut<Menu>,
    mut keeper: Keeper,
    mut fields: Query<&mut EditableText, With<Field>>,
    mut commands: Commands,
) {
    let Ok(&action) = actions.get(click.entity) else {
        return;
    };
    match action {
        Action::Continue => {
            let entry = keeper.shelf().autosave();
            go_on(entry, Kind::Save, &mut library, &mut menu, &mut commands);
        }
        Action::Open => {
            let (entry, kind) = (library.picked().cloned(), library.kind);
            go_on(entry, kind, &mut library, &mut menu, &mut commands);
        }
        Action::Pick(place) => {
            library.chosen = place;
            library.asks = false;
            library.trouble = None;
        }
        Action::Delete => library.asks = true,
        Action::KeepIt => library.asks = false,
        Action::DeleteForGood => {
            let place = library.chosen;
            let gone = library
                .picked()
                .map_or(Ok(()), |entry| keeper.shelf().remove(entry));
            library.trouble = gone.err().map(|error| format!("It can't go: {error}"));
            let kind = library.kind;
            library.open(keeper.shelf(), kind);
            library.chosen = place.min(library.entries.len().saturating_sub(1));
        }
        Action::Over(place) => {
            let name = library.own().nth(place).map(|old| old.about.name.clone());
            for mut field in &mut fields {
                if let Some(name) = &name {
                    write_in(&mut field, name);
                }
            }
        }
        Action::Save => {
            let Some(name) = fields.iter().next().map(written) else {
                return;
            };
            if !matches!(library.judge(&name), Verdict::New | Verdict::Replaces) {
                return;
            }
            match keeper.save(&name) {
                Ok(_) => {
                    library.saved = Some(name);
                    menu.go(Page::Pause);
                }
                Err(error) => library.trouble = Some(format!("It can't be saved: {error}")),
            }
        }
    }
}

/// Starts to load a match that was kept. If it can't be read, the list says why.
pub fn go_on(
    entry: Option<Entry>,
    kind: Kind,
    library: &mut Library,
    menu: &mut Menu,
    commands: &mut Commands,
) {
    let Some(Entry { file, about }) = entry.filter(|entry| entry.about.fits()) else {
        return;
    };
    match records::read(&file) {
        Ok(course) => {
            menu.go(Page::None);
            commands.queue(move |world: &mut World| match kind {
                Kind::Save => {
                    matches::resume(world, about.terms, about.seed, course, about.ticks);
                }
                Kind::Replay => matches::watch(world, about, course),
            });
        }
        Err(error) => {
            library.trouble = Some(format!("It can't be read: {error}"));
            menu.go(match kind {
                Kind::Save => Page::Load,
                Kind::Replay => Page::Replays,
            });
        }
    }
}

/// The button that goes on with the match that was left last, if there is one.
pub fn add_continue(list: &mut ChildSpawnerCommands, last: &Entry) {
    let node = Node {
        width: percent(100),
        height: px(70),
        flex_direction: FlexDirection::Column,
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    };
    list.spawn((
        Action::Continue,
        button_of(Skin::Main, node),
        children![
            label_in(BOLD, "Continue", 23.0, TEXT),
            label(&last.about.place(), 17.0, TEXT)
        ],
    ));
}

/// The list on the left, and what is chosen on the right.
pub fn add_list(page: &mut ChildSpawnerCommands, title: &str, back: Page) {
    add_head(page, title, pages::Action::Go(back));
    let place = at(82.0, 146.0, 750.0, 628.0);
    let rows = Node {
        flex_direction: FlexDirection::Column,
        row_gap: px(10),
        overflow: Overflow::scroll_y(),
        ..place
    };
    let rows = page.spawn((Rows, ScrollArea, rows)).id();
    let bar = Scrollbar::new(rows, ControlOrientation::Vertical, 40.0);
    let thumb = ScrollbarThumb {
        border_radius: BorderRadius::all(px(4)),
        ..default()
    };
    page.spawn((
        Bar,
        bar,
        at(839.0, 146.0, 8.0, 628.0),
        BackgroundColor(INK.with_alpha(0.7)),
        Visibility::Hidden,
        children![(thumb, BackgroundColor(EDGE))],
    ));
    page.spawn((Details, at(854.0, 142.0, 508.0, 640.0)));
}

fn fill_rows(
    library: Res<Library>,
    rows: Option<Single<(Entity, Ref<Rows>)>>,
    buttons: Query<(Entity, &Action, &Skin)>,
    mut read: Local<u32>,
    mut commands: Commands,
) {
    let Some(rows) = rows else { return };
    let (list, is_new) = (rows.0, rows.1.is_added());
    if !is_new && !library.is_changed() {
        return;
    }
    let skin = |place| {
        if place == library.chosen {
            Skin::Chosen
        } else {
            Skin::Stone
        }
    };
    if !is_new && *read == library.read {
        for (button, action, now) in &buttons {
            if let Action::Pick(place) = *action
                && *now != skin(place)
            {
                commands.entity(button).try_insert(skin(place));
            }
        }
        return;
    }
    *read = library.read;
    let mut list = commands.entity(list);
    list.despawn_children().with_children(|list| {
        if library.entries.is_empty() && library.kind == Kind::Save {
            list.spawn(label("Nothing is saved yet.", 22.0, FAINT));
        }
        for (place, entry) in library.entries.iter().enumerate() {
            add_row(list, place, entry, skin(place));
        }
        if library.kind == Kind::Replay {
            let about = format!(
                "Every match you finish is kept here. The oldest goes after {MOST_REPLAYS}."
            );
            let below = Node {
                margin: UiRect::new(px(10), px(0), px(8), px(0)),
                ..default()
            };
            list.spawn((below, label(&about, 19.0, TEXT)));
        }
    });
}

fn add_row(list: &mut ChildSpawnerCommands, place: usize, entry: &Entry, skin: Skin) {
    let about = &entry.about;
    let row = Node {
        width: percent(100),
        height: px(96),
        flex_shrink: 0.0,
        padding: UiRect::axes(px(24), px(14)),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::SpaceBetween,
        column_gap: px(16),
        ..default()
    };
    let lines = |align_items| Node {
        flex_direction: FlexDirection::Column,
        align_items,
        ..default()
    };
    list.spawn((Action::Pick(place), button_of(skin, row)))
        .with_children(|row| {
            row.spawn(lines(AlignItems::Start)).with_children(|words| {
                words.spawn(label_in(BOLD, &about.name, 22.0, TEXT));
                words.spawn(label(&about.terms.sides(), 18.0, FAINT));
            });
            row.spawn(lines(AlignItems::End)).with_children(|words| {
                words.spawn(label_in(BOLD, &clock(about.ticks), 20.0, TEXT));
                words.spawn(label(&day_and_time(about.when), 18.0, FAINT));
            });
        });
}

/// The bar is only there if there is more than fits.
fn show_bar(
    rows: Option<Single<&ComputedNode, With<Rows>>>,
    bar: Option<Single<&mut Visibility, With<Bar>>>,
) {
    if let (Some(rows), Some(mut bar)) = (rows, bar) {
        bar.set_if_neq(if rows.content_size().y > rows.size().y + 1.0 {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

fn fill_details(
    library: Res<Library>,
    details: Option<Single<(Entity, Ref<Details>)>>,
    images: Option<ResMut<Assets<Image>>>,
    mut commands: Commands,
) {
    let Some(details) = details else { return };
    if !details.1.is_added() && !library.is_changed() {
        return;
    }
    let mut side = commands.entity(details.0);
    side.despawn_children();
    let Some(entry) = library.picked() else {
        return;
    };
    let picture = read_picture(&entry.picture());
    let picture = picture
        .zip(images)
        .map(|(picture, mut all)| all.add(picture));
    side.with_children(|side| add_details(side, entry, picture, &library));
}

fn add_details(
    side: &mut ChildSpawnerCommands,
    entry: &Entry,
    picture: Option<Handle<Image>>,
    library: &Library,
) {
    let about = &entry.about;
    let panel = Node {
        width: percent(100),
        padding: UiRect::axes(px(42), px(38)),
        flex_direction: FlexDirection::Column,
        row_gap: px(16),
        ..default()
    };
    side.spawn((panel, Skin::Slab)).with_children(|panel| {
        let frame = Node {
            width: percent(100),
            height: px(240),
            overflow: Overflow::clip(),
            ..default()
        };
        panel.spawn(frame).with_children(|frame| {
            match picture {
                Some(picture) => frame.spawn((cover(), ImageNode::new(picture))),
                // Better the land than nothing.
                None => frame.spawn((
                    cover(),
                    Picture::scene(match about.terms.place {
                        Place::Valley => "valley",
                        Place::Highland => "highland",
                    }),
                )),
            };
        });
        let lines = Node {
            flex_direction: FlexDirection::Column,
            ..default()
        };
        panel.spawn(lines.clone()).with_children(|lines| {
            lines.spawn(label_in(TITLE, &about.name, 30.0, TEXT));
            for line in [
                about.place(),
                about.terms.sides(),
                format!("Made in version {}", about.version),
            ] {
                lines.spawn(label(&line, 18.0, FAINT));
            }
        });
        if about.fits() {
            let word = match library.kind {
                Kind::Save => "Load match",
                Kind::Replay => "Watch",
            };
            add_button(panel, Action::Open, Skin::Main, word, WHOLE);
        } else {
            let why = format!(
                "It needs version {}, and this is {VERSION}. The rules have changed since.",
                about.version
            );
            add_warning(panel, "Can't be opened.", &why);
        }
        if let Some(trouble) = &library.trouble {
            add_warning(panel, "Something went wrong.", trouble);
        }
        if library.asks {
            let row = Node {
                column_gap: px(10),
                ..default()
            };
            panel.spawn(row).with_children(|row| {
                let gone = Action::DeleteForGood;
                add_button(row, gone, Skin::Danger, "Delete for good", WHOLE);
                add_button(row, Action::KeepIt, Skin::Stone, "Keep it", WHOLE);
            });
        } else {
            let word = match library.kind {
                Kind::Save => "Delete save",
                Kind::Replay => "Delete replay",
            };
            add_button(panel, Action::Delete, Skin::Stone, word, WHOLE);
        }
    });
}

fn add_warning(panel: &mut ChildSpawnerCommands, first: &str, rest: &str) {
    let note = Node {
        flex_direction: FlexDirection::Column,
        padding: UiRect::axes(px(14), px(12)),
        border: UiRect::all(px(2)),
        ..default()
    };
    panel.spawn((
        note,
        BackgroundColor(INK),
        BorderColor::all(ALARM),
        children![label_in(BOLD, first, 18.0, TEXT), label(rest, 18.0, TEXT)],
    ));
}

/// Puts a name in the field, with all of it selected so that typing replaces it.
fn write_in(field: &mut EditableText, name: &str) {
    field.editor_mut().set_text(name);
    field.queue_edit(TextEdit::SelectAll);
}

/// What is in the panel that saves the match.
pub fn add_save(panel: &mut ChildSpawnerCommands, library: &Library, name: &str) {
    panel.spawn(label_in(TITLE, "Save match", 44.0, HEADING));
    let lines = Node {
        width: percent(100),
        flex_direction: FlexDirection::Column,
        row_gap: px(8),
        ..default()
    };
    panel.spawn(lines.clone()).with_children(|lines| {
        lines.spawn(label_in(BOLD, "Name", 19.0, HEADING));
        let mut text = EditableText {
            max_characters: Some(LONGEST),
            ..default()
        };
        write_in(&mut text, name);
        let node = Node {
            width: percent(100),
            height: px(50),
            padding: UiRect::axes(px(16), px(11)),
            border: UiRect::all(px(2)),
            overflow: Overflow::clip(),
            ..default()
        };
        let cursor = TextCursorStyle {
            color: HEADING,
            selection_color: Color::srgb(0.16, 0.36, 0.37),
            unfocused_selection_color: Color::NONE,
            ..default()
        };
        lines.spawn((
            Field,
            node,
            (TextInput, text, cursor, AutoFocus),
            (TextLayout::no_wrap(), TextColor(TEXT)),
            TextFont::from_font_size(22.0),
            BackgroundColor(INK),
            BorderColor::all(EDGE),
        ));
    });
    if library.own().next().is_some() {
        panel.spawn(lines).with_children(|lines| {
            lines.spawn(label_in(BOLD, "Or save over one", 19.0, HEADING));
            for (place, old) in library.own().take(OFFERED).enumerate() {
                let row = Node {
                    width: percent(100),
                    height: px(54),
                    padding: UiRect::horizontal(px(21)),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    ..default()
                };
                lines.spawn((
                    Action::Over(place),
                    button_of(Skin::Stone, row),
                    children![
                        label(&old.about.name, 19.0, TEXT),
                        label(&day_and_time(old.about.when), 19.0, FAINT)
                    ],
                ));
            }
        });
    }
    let note = Node {
        width: percent(100),
        min_height: px(26),
        ..default()
    };
    panel
        .spawn(note)
        .with_child((Note, label("", 18.0, WARNING)));
    let row = Node {
        width: percent(100),
        column_gap: px(12),
        ..default()
    };
    panel.spawn(row).with_children(|row| {
        let middle = Node {
            width: percent(100),
            height: px(54),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        };
        row.spawn((
            Action::Save,
            button_of(Skin::Main, middle),
            children![(Word, label_in(BOLD, "Save", 21.0, TEXT))],
        ));
        let back = pages::Action::Go(Page::Pause);
        add_button(row, back, Skin::Stone, "Cancel", WHOLE);
    });
}

/// Says what saving under the name in the field would do.
fn judge_name(
    library: Res<Library>,
    menu: Res<Menu>,
    keys: Option<Res<ButtonInput<KeyCode>>>,
    fields: Query<&EditableText, With<Field>>,
    buttons: Query<(Entity, &Action, &Skin, Has<InteractionDisabled>)>,
    mut notes: Query<&mut Text, (With<Note>, Without<Word>)>,
    mut words: Query<&mut Text, With<Word>>,
    mut commands: Commands,
) {
    let Some(name) = fields.iter().next().map(written) else {
        return;
    };
    let verdict = library.judge(&name);
    let can_save = matches!(verdict, Verdict::New | Verdict::Replaces);
    let note = match (&library.trouble, verdict) {
        (Some(trouble), _) => trouble,
        (None, Verdict::New) => "",
        (None, Verdict::Replaces) => "This replaces the save with that name.",
        (None, Verdict::Nameless) => "It needs a name.",
        (None, Verdict::Taken) => "The game saves under that name by itself. Choose another.",
    };
    for mut text in &mut notes {
        if text.0 != note {
            text.0 = note.into();
        }
    }
    let word = if verdict == Verdict::Replaces {
        "Replace"
    } else {
        "Save"
    };
    for mut text in &mut words {
        if text.0 != word {
            text.0 = word.into();
        }
    }
    let enter = keys.is_some_and(|keys| keys.just_pressed(KeyCode::Enter));
    for (button, action, skin, is_disabled) in &buttons {
        match *action {
            Action::Over(place) => {
                let is_it = library.own().nth(place).map(|old| &old.about.name) == Some(&name);
                let wanted = if is_it { Skin::Chosen } else { Skin::Stone };
                if *skin != wanted {
                    commands.entity(button).try_insert(wanted);
                }
            }
            Action::Save => {
                if can_save && is_disabled {
                    commands.entity(button).try_remove::<InteractionDisabled>();
                } else if !can_save && !is_disabled {
                    commands.entity(button).try_insert(InteractionDisabled);
                }
                if enter && can_save && menu.page() == Page::Save {
                    commands.trigger(Activate { entity: button });
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{matches::Terms, records::About};

    #[test]
    fn a_name_says_what_saving_does() {
        let entry = |name: &str| Entry {
            file: "save.match".into(),
            about: About {
                version: VERSION.into(),
                name: name.into(),
                when: 0,
                terms: Terms::default(),
                seed: 0,
                ticks: 0,
                won: None,
            },
        };
        let library = Library {
            entries: vec![entry(AUTOSAVE), entry("Before the bridge")],
            ..default()
        };
        for (name, verdict) in [
            ("The valley, 14:20", Verdict::New),
            ("Before the bridge", Verdict::Replaces),
            ("", Verdict::Nameless),
            (AUTOSAVE, Verdict::Taken),
        ] {
            assert_eq!(library.judge(name), verdict, "{name}");
        }
        assert_eq!(library.own().count(), 1, "the game's own isn't offered");
    }
}
