//! How the interface looks: its fonts, colours, frames and buttons. Everything else puts
//! them together. The pictures come from `art/interface`.

use bevy::{
    asset::uuid_handle,
    picking::hover::Hovered,
    prelude::*,
    sprite::{BorderRect, SliceScaleMode, TextureSlicer},
    text::{FontFeatureTag, FontFeatures},
    ui::{InteractionDisabled, Pressed, VisualBox},
    ui_widgets::Button,
};

use crate::loading::Awaited;

/// For titles and names, 20 pixels or larger.
pub const TITLE: Handle<Font> = uuid_handle!("0c9a4b1e-7a53-4b43-9f6e-3f0f1a6b5d01");
/// For numbers that matter.
pub const BOLD: Handle<Font> = uuid_handle!("0c9a4b1e-7a53-4b43-9f6e-3f0f1a6b5d02");

pub const TEXT: Color = Color::srgb(0.96, 0.92, 0.82);
pub const FAINT: Color = Color::srgb(0.70, 0.71, 0.67);
/// For titles.
pub const HEADING: Color = Color::srgb(1.0, 0.85, 0.54);

pub struct LookPlugin;

/// What a part of the interface is made of. It stretches to any size, but its corners
/// don't.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum Skin {
    /// The frame of a whole screen.
    Slab,
    /// The same with a thinner edge, for panels around the match.
    Panel,
    Stone,
    /// The button of the choice that is made.
    Chosen,
    /// The one button to notice.
    Main,
}

impl Skin {
    #[cfg(test)]
    const ALL: [Self; 5] = [
        Self::Slab,
        Self::Panel,
        Self::Stone,
        Self::Chosen,
        Self::Main,
    ];

    /// The picture's name, how many of its pixels a corner takes, and how large the
    /// corner is shown.
    fn picture(self) -> (&'static str, f32, f32) {
        match self {
            Self::Slab => ("slab", 88.0, 32.0),
            Self::Panel => ("slab", 88.0, 18.0),
            Self::Stone => ("stone-dark", 32.0, 9.0),
            Self::Chosen => ("stone-teal", 32.0, 9.0),
            Self::Main => ("stone-fire", 32.0, 9.0),
        }
    }

    fn path(self) -> String {
        format!("interface/{}.png", self.picture().0)
    }
}

impl Plugin for LookPlugin {
    fn build(&self, app: &mut App) {
        let mut fonts = app.world_mut().resource_mut::<Assets<Font>>();
        // Text without a font of its own has the first one.
        for (handle, data) in [
            (
                Handle::default(),
                &include_bytes!("../../../art/brand/fonts/AlegreyaSans-Medium.ttf")[..],
            ),
            (
                BOLD,
                include_bytes!("../../../art/brand/fonts/AlegreyaSans-Bold.ttf"),
            ),
            (
                TITLE,
                include_bytes!("../../../art/brand/fonts/AlmendraSC-Regular.ttf"),
            ),
        ] {
            let added = fonts.insert(&handle, Font::from_bytes(data.to_vec()));
            debug_assert!(added.is_ok(), "these handles always have room");
        }
        app.add_observer(dress).add_systems(Update, light_buttons);
    }
}

/// Puts the picture on whatever gets a skin.
fn dress(
    added: On<Insert<Skin>>,
    skins: Query<&Skin>,
    assets: Res<AssetServer>,
    mut awaited: Option<ResMut<Awaited>>,
    mut commands: Commands,
) {
    let Ok(skin) = skins.get(added.entity) else {
        return;
    };
    let (_, corner, shown) = skin.picture();
    let image: Handle<Image> = assets.load(skin.path());
    if let Some(awaited) = &mut awaited {
        let file = image.clone().untyped();
        if !awaited.0.contains(&file) {
            awaited.0.push(file);
        }
    }
    commands.entity(added.entity).insert(ImageNode {
        image,
        image_mode: NodeImageMode::Sliced(TextureSlicer {
            border: BorderRect::all(corner),
            center_scale_mode: SliceScaleMode::Stretch,
            sides_scale_mode: SliceScaleMode::Stretch,
            max_corner_scale: shown / corner,
        }),
        visual_box: VisualBox::BorderBox,
        ..default()
    });
}

/// How bright a button is.
fn light(hovered: bool, pressed: bool, disabled: bool) -> Color {
    if disabled {
        Color::linear_rgba(0.35, 0.35, 0.35, 0.8)
    } else if pressed {
        Color::linear_rgb(0.55, 0.55, 0.55)
    } else if hovered {
        Color::linear_rgb(1.9, 1.9, 1.9)
    } else {
        Color::WHITE
    }
}

fn light_buttons(
    mut buttons: Query<
        (
            &Hovered,
            Has<Pressed>,
            Has<InteractionDisabled>,
            &mut ImageNode,
        ),
        (With<Button>, With<Skin>),
    >,
) {
    for (hovered, pressed, disabled, mut image) in &mut buttons {
        let wanted = light(hovered.get(), pressed, disabled);
        if image.color != wanted {
            image.color = wanted;
        }
    }
}

pub fn label(text: &str, size: f32, color: Color) -> impl Bundle {
    label_in(Handle::default(), text, size, color)
}

/// A label in another font.
pub fn label_in(font: Handle<Font>, text: &str, size: f32, color: Color) -> impl Bundle {
    // Numbers as tall as capitals, and all as wide, so that they don't jump about.
    let figures = FontFeatures::from([
        FontFeatureTag::LINING_FIGURES,
        FontFeatureTag::TABULAR_FIGURES,
    ]);
    (
        Text::new(text),
        TextFont {
            font: font.into(),
            font_features: figures,
            ..TextFont::from_font_size(size)
        },
        TextColor(color),
        TextShadow {
            offset: Vec2::splat(1.0),
            color: Color::srgba(0.0, 0.0, 0.0, 0.85),
        },
    )
}

/// A button without what is on it.
pub fn button_look(width: Val, across: JustifyContent) -> impl Bundle {
    button_in(Node {
        width,
        height: px(30),
        padding: UiRect::horizontal(px(10)),
        align_items: AlignItems::Center,
        justify_content: across,
        ..default()
    })
}

/// A button of any shape.
pub fn button_in(node: Node) -> impl Bundle {
    button_of(Skin::Stone, node)
}

pub fn button_of(skin: Skin, node: Node) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        Node {
            border: UiRect::all(px(1)),
            ..node
        },
        skin,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The width and height of a PNG.
    fn size_of(file: &[u8]) -> [u32; 2] {
        [16, 20].map(|at| u32::from_be_bytes(file[at..at + 4].try_into().unwrap()))
    }

    #[test]
    fn every_skin_has_a_picture_with_room_for_its_corners() {
        for skin in Skin::ALL {
            let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/");
            let file = std::fs::read(format!("{folder}{}", skin.path()));
            let size = size_of(&file.unwrap_or_else(|error| panic!("{skin:?}: {error}")));
            let corners = skin.picture().1 as u32 * 2;
            assert!(
                size.iter().all(|&side| side > corners),
                "{skin:?}: {size:?}"
            );
        }
    }

    #[test]
    fn a_button_shows_what_is_done_with_it() {
        let states = [
            light(false, false, false),
            light(true, false, false),
            light(true, true, false),
            light(false, false, true),
        ];
        for (i, state) in states.iter().enumerate() {
            assert!(!states[..i].contains(state), "{state:?} is there twice");
        }
        assert_eq!(light(true, true, true), light(false, false, true));
    }

    #[test]
    fn a_disabled_button_looks_like_one() {
        let mut app = App::new();
        app.add_systems(Update, light_buttons);
        let button = app
            .world_mut()
            .spawn((button_in(Node::default()), ImageNode::default()))
            .id();
        let color = |app: &App| app.world().get::<ImageNode>(button).unwrap().color;
        app.update();
        assert_eq!(color(&app), light(false, false, false));
        app.world_mut().entity_mut(button).insert(Pressed);
        app.update();
        assert_eq!(color(&app), light(false, true, false));
        app.world_mut()
            .entity_mut(button)
            .insert(InteractionDisabled);
        app.update();
        assert_eq!(color(&app), light(false, false, true));
    }
}
