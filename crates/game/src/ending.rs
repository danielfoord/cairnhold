//! What came of the match, and what both sides did in it.

use bevy::{prelude::*, ui_widgets::Activate};
use cairnhold_sim::{Ending, Player, PlayerId, Sim, TICKS_PER_SECOND};

use crate::{
    Match,
    buildings::{GOLD, WARNING},
    hud::number,
    loading::loaded,
    look::{BOLD, FAINT, HEADING, Picture, Skin, TEXT, TITLE, button_of, label, label_in},
    matches::{self, PerMatch, Terms},
    menu::{Menu, Page},
    selection::PLAYER,
};

pub struct EndingPlugin;

#[derive(Component)]
struct Screen;

/// What a button on the screen does.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Starts another match with the same choices.
    Again,
    /// Closes the screen, to look at the field.
    Look,
    Title,
}

impl Plugin for EndingPlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(act)
            .add_systems(Update, show.run_if(loaded));
    }
}

/// A run condition: the match goes on.
pub fn goes_on(current: Res<Match>) -> bool {
    current.0.ending().is_none()
}

fn title(ending: Ending) -> (&'static str, Color) {
    match ending {
        Ending::Won(PLAYER) => ("Victory", HEADING),
        Ending::Won(_) => ("Defeat", WARNING),
        Ending::Draw => ("Nobody is left", TEXT),
    }
}

fn length(sim: &Sim) -> String {
    let seconds = sim.tick() / u64::from(TICKS_PER_SECOND);
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

/// The lines of the table.
fn lines(player: &Player) -> [(&'static str, u32); 9] {
    let tally = player.tally();
    [
        ("Battalions trained", tally.trained),
        ("Enemy soldiers killed", tally.killed),
        ("Soldiers lost", tally.fallen),
        ("Buildings built", tally.built),
        ("Enemy buildings destroyed", tally.razed),
        ("Buildings lost", tally.lost),
        ("Money earned", tally.earned),
        ("Money spent", tally.spent),
        ("Money left", player.money),
    ]
}

fn show(
    mut commands: Commands,
    current: Res<Match>,
    terms: Option<Res<Terms>>,
    mut shown: PerMatch<bool>,
) {
    let shown = shown.get();
    let sim = &current.0;
    let Some(ending) = sim.ending().filter(|_| !*shown) else {
        return;
    };
    *shown = true;
    let enemy = PlayerId(1);
    let (Some(ours), Some(theirs)) = (sim.player(PLAYER), sim.player(enemy)) else {
        return;
    };
    let screen = (
        Screen,
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            height: percent(100),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        },
        BackgroundColor(Color::srgba(0.043, 0.055, 0.043, 0.56)),
        GlobalZIndex(25),
    );
    let panel = (
        Node {
            width: px(700),
            margin: UiRect::top(px(90)),
            flex_direction: FlexDirection::Column,
            row_gap: px(8),
            padding: UiRect::axes(px(52), px(38)),
            ..default()
        },
        Skin::Slab,
    );
    // It stands on the frame's upper edge.
    let crown = Node {
        position_type: PositionType::Absolute,
        width: px(336),
        height: px(160),
        left: px(182),
        top: px(-122),
        ..default()
    };
    let cell = |place: usize| Node {
        width: if place == 0 { percent(50) } else { percent(25) },
        justify_content: if place == 0 {
            JustifyContent::Start
        } else {
            JustifyContent::End
        },
        ..default()
    };
    let (word, color) = title(ending);
    let mut about = length(sim);
    if let Some(terms) = terms {
        about = format!("{}, {about}", terms.words());
    }
    commands.spawn(screen).with_children(|screen| {
        screen.spawn(panel).with_children(|panel| {
            panel.spawn((crown, Picture::frame("crown")));
            let middle = Node {
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                ..default()
            };
            panel.spawn(middle).with_children(|middle| {
                middle.spawn(label_in(TITLE, word, 54.0, color));
                middle.spawn(label(&about, 19.0, FAINT));
            });
            let headings = Node {
                border: UiRect::bottom(px(1)),
                padding: UiRect::bottom(px(3)),
                ..default()
            };
            let line = BorderColor::all(Color::srgb(0.49, 0.40, 0.22));
            panel.spawn((headings, line)).with_children(|row| {
                for (place, text) in ["", "You", "Enemy"].into_iter().enumerate() {
                    row.spawn(cell(place))
                        .with_child(label_in(BOLD, text, 18.0, GOLD));
                }
            });
            for ((name, own), (_, other)) in lines(ours).into_iter().zip(lines(theirs)) {
                panel.spawn(Node::default()).with_children(|row| {
                    row.spawn(cell(0)).with_child(label(name, 18.0, TEXT));
                    for (place, amount) in [(1, own), (2, other)] {
                        row.spawn(cell(place)).with_child(label_in(
                            BOLD,
                            &number(amount),
                            18.0,
                            TEXT,
                        ));
                    }
                });
            }
            let buttons = Node {
                column_gap: px(12),
                margin: UiRect::top(px(8)),
                ..default()
            };
            panel.spawn(buttons).with_children(|row| {
                for (action, skin, text) in [
                    (Action::Again, Skin::Main, "Play again"),
                    (Action::Look, Skin::Stone, "Look at the field"),
                    (Action::Title, Skin::Stone, "Title screen"),
                ] {
                    let button = Node {
                        width: percent(100),
                        height: px(54),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        ..default()
                    };
                    row.spawn((
                        action,
                        button_of(skin, button),
                        children![label(text, 21.0, TEXT)],
                    ));
                }
            });
        });
    });
}

fn act(
    click: On<Activate>,
    actions: Query<&Action>,
    screens: Query<Entity, With<Screen>>,
    terms: Option<Res<Terms>>,
    mut menu: ResMut<Menu>,
    mut commands: Commands,
) {
    match actions.get(click.entity) {
        Ok(Action::Look) => screens
            .iter()
            .for_each(|screen| commands.entity(screen).despawn()),
        Ok(Action::Again) => {
            let terms = terms.map(|terms| terms.clone()).unwrap_or_default();
            commands.queue(|world: &mut World| matches::begin(world, terms, matches::new_seed()));
        }
        Ok(Action::Title) => {
            commands.queue(matches::leave);
            menu.go(Page::Title);
        }
        Err(_) => {}
    }
}
