//! What came of the match, and what both sides did in it.

use bevy::{prelude::*, ui_widgets::Activate};
use cairnhold_sim::{Ending, Player, PlayerId, Sim, TICKS_PER_SECOND};

use crate::{
    Match,
    buildings::{GOLD, WARNING},
    loading::loaded,
    menu::{EDGE, FAINT, PANEL, TEXT, button_look, label},
    selection::PLAYER,
};

pub struct EndingPlugin;

#[derive(Component)]
struct Screen;

/// What a button on the screen does.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Closes the screen, to look at the field.
    Look,
    Quit,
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
        Ending::Won(PLAYER) => ("Victory", GOLD),
        Ending::Won(_) => ("Defeat", WARNING),
        Ending::Draw => ("Nobody is left", TEXT),
    }
}

fn length(sim: &Sim) -> String {
    let seconds = sim.tick() / u64::from(TICKS_PER_SECOND);
    format!("after {}:{:02}", seconds / 60, seconds % 60)
}

/// The lines of the table, under their headings.
fn lines(player: &Player) -> [(&'static str, [(&'static str, u32); 3]); 3] {
    let tally = player.tally();
    [
        (
            "Army",
            [
                ("Battalions trained", tally.trained),
                ("Enemy soldiers killed", tally.killed),
                ("Soldiers lost", tally.fallen),
            ],
        ),
        (
            "Buildings",
            [
                ("Built", tally.built),
                ("Enemy ones destroyed", tally.razed),
                ("Lost", tally.lost),
            ],
        ),
        (
            "Economy",
            [
                ("Money earned", tally.earned),
                ("Money spent", tally.spent),
                ("Money left", player.money),
            ],
        ),
    ]
}

fn show(mut commands: Commands, current: Res<Match>, mut shown: Local<bool>) {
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
        BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.45)),
        GlobalZIndex(25),
    );
    let panel = (
        Node {
            width: px(520),
            flex_direction: FlexDirection::Column,
            row_gap: px(5),
            padding: UiRect::all(px(24)),
            border: UiRect::all(px(1)),
            ..default()
        },
        BackgroundColor(PANEL),
        BorderColor::all(EDGE),
    );
    let row = |panel: &mut ChildSpawnerCommands, cells: [(&str, Color); 3]| {
        panel.spawn(Node::default()).with_children(|row| {
            for (place, (text, color)) in cells.into_iter().enumerate() {
                let (width, across) = match place {
                    0 => (percent(50), JustifyContent::Start),
                    _ => (percent(25), JustifyContent::End),
                };
                let cell = Node {
                    width,
                    justify_content: across,
                    ..default()
                };
                row.spawn(cell).with_child(label(text, 15.0, color));
            }
        });
    };
    let (word, color) = title(ending);
    commands.spawn(screen).with_children(|screen| {
        screen.spawn(panel).with_children(|panel| {
            panel.spawn(label(word, 34.0, color));
            panel.spawn(label(&length(sim), 15.0, FAINT));
            let (ours, theirs) = (lines(ours), lines(theirs));
            for ((heading, ours), (_, theirs)) in ours.into_iter().zip(theirs) {
                row(panel, [(heading, GOLD), ("You", FAINT), ("Enemy", FAINT)]);
                for ((name, own), (_, other)) in ours.into_iter().zip(theirs) {
                    let (own, other) = (own.to_string(), other.to_string());
                    row(panel, [(name, TEXT), (&own, TEXT), (&other, TEXT)]);
                }
            }
            let buttons = Node {
                column_gap: px(10),
                margin: UiRect::top(px(12)),
                ..default()
            };
            panel.spawn(buttons).with_children(|row| {
                for (action, text) in [(Action::Look, "Look at the field"), (Action::Quit, "Quit")]
                {
                    row.spawn((
                        action,
                        button_look(percent(50), JustifyContent::Center),
                        children![label(text, 15.0, TEXT)],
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
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
) {
    match actions.get(click.entity) {
        Ok(Action::Look) => screens
            .iter()
            .for_each(|screen| commands.entity(screen).despawn()),
        Ok(Action::Quit) => {
            exit.write(AppExit::Success);
        }
        Err(_) => {}
    }
}
