//! How the interface looks: its fonts, colours, frames and buttons. Everything else puts
//! them together. The pictures come from `art/interface`.

use bevy::{
    asset::uuid_handle,
    image::{ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    picking::hover::Hovered,
    prelude::*,
    sprite::{BorderRect, SliceScaleMode, TextureSlicer},
    text::{FontFeatureTag, FontFeatures},
    ui::{InteractionDisabled, Pressed, VisualBox},
    ui_widgets::Button,
};

use cairnhold_sim::Faction;

use crate::{loading::Awaited, mipmaps};

/// For titles and names, 20 pixels or larger.
pub const TITLE: Handle<Font> = uuid_handle!("0c9a4b1e-7a53-4b43-9f6e-3f0f1a6b5d01");
/// For numbers that matter.
pub const BOLD: Handle<Font> = uuid_handle!("0c9a4b1e-7a53-4b43-9f6e-3f0f1a6b5d02");

pub const TEXT: Color = Color::srgb(0.96, 0.92, 0.82);
pub const FAINT: Color = Color::srgb(0.70, 0.71, 0.67);
/// For titles.
pub const HEADING: Color = Color::srgb(1.0, 0.85, 0.54);

pub struct LookPlugin;

/// The side whose frames the interface has. The Valemark's if left out.
#[derive(Resource)]
pub struct Style(pub Faction);

/// What the names of a side's own pictures end with.
fn ending(style: Option<&Style>) -> &'static str {
    match style {
        Some(Style(Faction::HollowCourt)) => "-court",
        _ => "",
    }
}

/// What a part of the interface is made of. It stretches to any size, but its corners
/// don't.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum Skin {
    /// The frame of a whole screen.
    Slab,
    /// The same of a certain side, whoever plays.
    SlabOf(Faction),
    /// Only its edge, for around a picture.
    RimOf(Faction),
    /// Behind what is said about the thing under the pointer.
    Tip,
    Stone,
    /// The button of the choice that is made.
    Chosen,
    /// The one button to notice.
    Main,
    /// For what can't be undone.
    Danger,
}

impl Skin {
    #[cfg(test)]
    const ALL: [Self; 8] = [
        Self::Slab,
        Self::SlabOf(Faction::HollowCourt),
        Self::RimOf(Faction::HollowCourt),
        Self::Tip,
        Self::Stone,
        Self::Chosen,
        Self::Main,
        Self::Danger,
    ];

    /// The picture's name, how many of its pixels a corner takes, and how large the
    /// corner is shown.
    fn picture(self) -> (&'static str, f32, f32) {
        match self {
            Self::Slab | Self::SlabOf(_) => ("slab", 88.0, 32.0),
            Self::RimOf(_) => ("rim", 88.0, 32.0),
            Self::Tip => ("tip", 60.0, 24.0),
            Self::Stone => ("stone-dark", 32.0, 9.0),
            Self::Chosen => ("stone-teal", 32.0, 9.0),
            Self::Main => ("stone-fire", 32.0, 9.0),
            Self::Danger => ("stone-red", 32.0, 9.0),
        }
    }

    fn path(self, style: Option<&Style>) -> String {
        let side = match self {
            Self::Slab | Self::Tip => ending(style),
            Self::SlabOf(side) | Self::RimOf(side) => ending(Some(&Style(side))),
            Self::Stone | Self::Chosen | Self::Main | Self::Danger => "",
        };
        format!("interface/{}{side}.png", self.picture().0)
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
        app.init_resource::<Unread>()
            .add_observer(dress)
            .add_observer(hang)
            .add_systems(
                Update,
                (light_buttons, light_pictures, add_sizes, change_style),
            );
    }
}

/// Puts the picture on whatever gets a skin.
fn dress(
    added: On<Insert<Skin>>,
    skins: Query<&Skin>,
    assets: Res<AssetServer>,
    style: Option<Res<Style>>,
    mut awaited: Option<ResMut<Awaited>>,
    mut commands: Commands,
) {
    let Ok(skin) = skins.get(added.entity) else {
        return;
    };
    let (_, corner, shown) = skin.picture();
    let image: Handle<Image> = assets.load(skin.path(style.as_deref()));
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// Each side has its own.
    Frame,
    Icon,
    /// With parts to see through.
    Sign,
    Scene,
}

/// A picture that fills its node.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct Picture {
    name: String,
    kind: Kind,
    /// Multiplies its colours.
    shade: Color,
}

impl Picture {
    fn of(name: &str, kind: Kind) -> Self {
        Self {
            name: name.into(),
            kind,
            shade: Color::WHITE,
        }
    }

    pub fn logo() -> Self {
        Self::sign("logo")
    }

    /// A picture that is the same for both sides.
    pub fn sign(name: &str) -> Self {
        Self::of(name, Kind::Sign)
    }

    /// The same without anything to see through.
    pub fn scene(name: &str) -> Self {
        Self::of(name, Kind::Scene)
    }

    pub fn frame(name: &str) -> Self {
        Self::of(name, Kind::Frame)
    }

    /// The small picture of a unit, a building, an order or a power.
    pub fn icon(name: &str) -> Self {
        Self::of(name, Kind::Icon)
    }

    fn path(&self, style: Option<&Style>) -> String {
        let name = &self.name;
        match self.kind {
            Kind::Frame => format!("interface/{name}{}.png", ending(style)),
            Kind::Icon => format!("interface/icons/{name}.jpg"),
            Kind::Sign => format!("interface/{name}.png"),
            Kind::Scene => format!("interface/{name}.jpg"),
        }
    }

    /// For what can't be used now.
    pub fn dimmed(self) -> Self {
        Self {
            shade: Color::srgb(0.42, 0.44, 0.46),
            ..self
        }
    }
}

/// Pictures that have no smaller sizes yet.
#[derive(Resource, Default)]
struct Unread(Vec<Handle<Image>>);

/// Every icon, kept from the start so that none appears late.
#[derive(Resource)]
struct Icons(#[expect(dead_code, reason = "only keeps them")] Vec<Handle<Image>>);

/// Reads the icons for all of these before the match shows.
pub fn keep_icons<'a>(
    names: impl Iterator<Item = &'a str>,
    assets: &AssetServer,
    awaited: &mut Awaited,
    commands: &mut Commands,
) {
    let icons: Vec<Handle<Image>> = names
        .map(|name| assets.load(Picture::icon(name).path(None)))
        .collect();
    awaited
        .0
        .extend(icons.iter().map(|icon| icon.clone().untyped()));
    commands.queue(|world: &mut World| {
        // Once for all matches.
        if !world.contains_resource::<Icons>() {
            world
                .resource_mut::<Unread>()
                .0
                .extend(icons.iter().cloned());
            world.insert_resource(Icons(icons));
        }
    });
}

/// Shows the picture on whatever gets one.
fn hang(
    added: On<Insert<Picture>>,
    pictures: Query<&Picture>,
    assets: Res<AssetServer>,
    style: Option<Res<Style>>,
    mut awaited: Option<ResMut<Awaited>>,
    mut unread: ResMut<Unread>,
    mut commands: Commands,
) {
    let Ok(picture) = pictures.get(added.entity) else {
        return;
    };
    let path = picture.path(style.as_deref());
    let is_new = assets.get_handle::<Image>(&path).is_none();
    let image: Handle<Image> = assets.load(path);
    if is_new {
        unread.0.push(image.clone());
        if let Some(awaited) = &mut awaited {
            awaited.0.push(image.clone().untyped());
        }
    }
    commands.entity(added.entity).insert(ImageNode {
        image,
        color: picture.shade,
        image_mode: NodeImageMode::Stretch,
        visual_box: VisualBox::BorderBox,
        ..default()
    });
}

/// The frames that stay from match to match follow the player's side.
fn change_style(style: Option<Res<Style>>, skins: Query<(Entity, &Skin)>, mut commands: Commands) {
    if style.is_some_and(|style| style.is_changed()) {
        for (part, skin) in &skins {
            if matches!(skin, Skin::Slab | Skin::Tip) {
                // The page it is on may close in this same frame.
                commands.entity(part).try_insert(*skin);
            }
        }
    }
}

/// Pictures are larger than they show, except in the largest windows. Smaller sizes keep
/// their edges smooth.
fn add_sizes(mut unread: ResMut<Unread>, mut images: ResMut<Assets<Image>>) {
    unread.0.retain(|handle| {
        let Some(mut image) = images.get_mut(handle) else {
            return true;
        };
        mipmaps::add(&mut image, 1);
        // The size nearest to the shown one, as a mix of two is blurred.
        image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            mipmap_filter: ImageFilterMode::Nearest,
            ..ImageSamplerDescriptor::linear()
        });
        false
    });
}

/// The colours of a bar: its upper edge, its upper half and its lower half.
pub type Metal = [Color; 3];
pub const HEALTHY: Metal = [
    Color::srgb(0.71, 0.93, 0.37),
    Color::srgb(0.37, 0.68, 0.13),
    Color::srgb(0.27, 0.54, 0.08),
];
pub const HURT: Metal = [
    Color::srgb(1.0, 0.84, 0.40),
    Color::srgb(0.85, 0.60, 0.11),
    Color::srgb(0.67, 0.45, 0.06),
];
pub const LEARNED: Metal = [
    Color::srgb(0.83, 0.66, 1.0),
    Color::srgb(0.54, 0.33, 0.85),
    Color::srgb(0.42, 0.22, 0.71),
];
pub const WORK: Metal = [
    Color::srgb(1.0, 0.82, 0.54),
    Color::srgb(0.91, 0.53, 0.18),
    Color::srgb(0.72, 0.37, 0.07),
];

/// How a bar of this metal is lit.
pub fn metal([edge, upper, lower]: Metal) -> BackgroundGradient {
    LinearGradient::to_bottom(vec![
        ColorStop::percent(edge, 0.0),
        ColorStop::percent(upper, 48.0),
        ColorStop::percent(lower, 52.0),
        ColorStop::percent(upper, 100.0),
    ])
    .into()
}

/// A bar that `filled` keeps as wide as it should be.
pub fn gauge(
    parent: &mut ChildSpawnerCommands,
    filled: impl Bundle,
    look: Metal,
    place: Node,
) -> Entity {
    let mut bar = parent.spawn((
        Node {
            overflow: Overflow::clip(),
            ..place
        },
        BackgroundColor(Color::srgb(0.035, 0.042, 0.044)),
        Outline::new(px(1), Val::ZERO, Color::BLACK),
    ));
    bar.with_child((
        filled,
        Node {
            // From the left, wherever the bar has its text.
            position_type: PositionType::Absolute,
            left: px(0),
            height: percent(100),
            border: UiRect::right(px(1)),
            ..default()
        },
        BorderColor::all(Color::srgba(1.0, 1.0, 1.0, 0.6)),
        metal(look),
    ));
    bar.id()
}

/// The lit edge that lies over a small picture.
pub fn rim() -> impl Bundle {
    lit_rim(1.0)
}

/// The same for a large picture, on which the light of a small one would be glaring.
pub fn soft_rim() -> impl Bundle {
    lit_rim(0.2)
}

fn lit_rim(strength: f32) -> impl Bundle {
    (
        cover(),
        BorderColor {
            top: Color::srgba(1.0, 1.0, 1.0, 0.36),
            ..BorderColor::all(Color::srgba(1.0, 1.0, 1.0, 0.13))
        },
        BackgroundGradient::from(LinearGradient::to_bottom(vec![
            ColorStop::percent(Color::NONE, 68.0),
            ColorStop::percent(Color::srgba(0.0, 0.0, 0.0, 0.55), 100.0),
        ])),
        Shine(strength),
        BackgroundColor(Color::NONE),
        Pickable::IGNORE,
    )
}

/// All of the node that it is in.
pub fn cover() -> Node {
    Node {
        position_type: PositionType::Absolute,
        width: percent(100),
        height: percent(100),
        border: UiRect::all(px(1)),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    }
}

/// A square on its corner with a number in it.
pub fn diamond(parent: &mut ChildSpawnerCommands, place: Node, light: Color, number: impl Bundle) {
    let dark = light.darker(0.35);
    parent
        .spawn((
            Node {
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..place
            },
            Pickable::IGNORE,
        ))
        .with_children(|place| {
            place.spawn((
                cover(),
                UiTransform::from_rotation(Rot2::degrees(45.0)),
                BackgroundGradient::from(LinearGradient::to_right(vec![
                    ColorStop::auto(light),
                    ColorStop::auto(dark),
                ])),
                Outline::new(px(2), Val::ZERO, Color::srgb(0.85, 0.66, 0.29)),
            ));
            place.spawn(number);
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

/// The light over a picture on a button.
#[derive(Component)]
struct Shine(f32);

fn shine(hovered: bool, pressed: bool, disabled: bool) -> Color {
    if disabled {
        Color::NONE
    } else if pressed {
        Color::srgba(0.0, 0.0, 0.0, 0.35)
    } else if hovered {
        Color::srgba(1.0, 0.95, 0.8, 0.12)
    } else {
        Color::NONE
    }
}

fn light_pictures(
    buttons: Query<(&Hovered, Has<Pressed>, Has<InteractionDisabled>), With<Button>>,
    mut rims: Query<(&ChildOf, &Shine, &mut BackgroundColor)>,
) {
    for (parent, strength, mut color) in &mut rims {
        let Ok((hovered, pressed, disabled)) = buttons.get(parent.parent()) else {
            continue;
        };
        let light = shine(hovered.get(), pressed, disabled);
        let wanted = light.with_alpha(light.alpha() * strength.0);
        if color.0 != wanted {
            color.0 = wanted;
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

/// A button that is a picture. Its `rim` lights up under the pointer.
pub fn picture_button(node: Node) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        node,
        BackgroundColor(Color::BLACK),
        Outline::new(px(1), Val::ZERO, Color::BLACK),
    )
}

/// A button of any shape.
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

    fn asset(path: &str) -> Vec<u8> {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/");
        std::fs::read(format!("{folder}{path}")).unwrap_or_else(|error| panic!("{path}: {error}"))
    }

    #[test]
    fn every_skin_has_a_picture_with_room_for_its_corners() {
        for skin in Skin::ALL {
            for side in [Faction::Valemark, Faction::HollowCourt] {
                let size = size_of(&asset(&skin.path(Some(&Style(side)))));
                let corners = skin.picture().1 as u32 * 2;
                assert!(
                    size.iter().all(|&side| side > corners),
                    "{skin:?}: {size:?}"
                );
            }
        }
    }

    #[test]
    fn both_sides_have_frames_of_the_same_shape() {
        for name in ["core", "map", "purse", "clock", "crown"] {
            let size = |side| size_of(&asset(&Picture::frame(name).path(Some(&Style(side)))));
            let sizes = [Faction::Valemark, Faction::HollowCourt].map(size);
            assert_eq!(sizes[0], sizes[1], "{name}");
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
    fn a_picture_lights_up_under_the_pointer() {
        let mut app = App::new();
        app.add_systems(Update, light_pictures);
        let world = app.world_mut();
        let button = world.spawn(picture_button(Node::default())).id();
        let rim = world.spawn((rim(), ChildOf(button))).id();
        let color = |app: &App| app.world().get::<BackgroundColor>(rim).unwrap().0;
        app.update();
        assert_eq!(color(&app), Color::NONE);
        app.world_mut().entity_mut(button).insert(Hovered(true));
        app.update();
        let hovered = color(&app);
        assert!(hovered.alpha() > 0.0);
        app.world_mut().entity_mut(button).insert(Pressed);
        app.update();
        assert_ne!(color(&app), hovered);
        app.world_mut()
            .entity_mut(button)
            .insert(InteractionDisabled);
        app.update();
        assert_eq!(color(&app), Color::NONE);
    }

    #[test]
    fn a_disabled_button_looks_like_one() {
        let mut app = App::new();
        app.add_systems(Update, light_buttons);
        let button = app
            .world_mut()
            .spawn((
                button_of(Skin::Stone, Node::default()),
                ImageNode::default(),
            ))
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
