//! The small map. Clicks on it move the view, and right clicks send the selection.

use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    ui::RelativeCursorPosition,
};
use cairnhold_sim::{CELL_SIZE, Cell, Destination, Ground, Map, PlayerId, River, View};

use crate::{
    Match,
    camera::Goal,
    fog::{cells, darkness},
    hud::Solid,
    loading::{MakeWorld, loaded},
    look::Picture,
    menu::closed,
    replay::watching,
    selection::{PLAYER, Selection},
    terrain::{drawn_height, point},
};

/// Pixels to a metre in the pictures of the ground and of what stands on it.
const FINE: i32 = 2;
/// Pictures a second.
const RATE: f32 = 20.0;
const OURS: [u8; 4] = [115, 255, 230, 255];
const THEIRS: [u8; 4] = [255, 82, 56, 255];
const NOBODYS: [u8; 4] = [236, 214, 150, 255];
const GOLD: [u8; 4] = [255, 196, 40, 255];
const CHOSEN: [u8; 4] = [255, 255, 255, 255];
const DARK: [u8; 4] = [8, 12, 12, 220];
const SIGHT: [u8; 4] = [255, 244, 214, 200];

pub struct MinimapPlugin;

/// Where clicks count.
#[derive(Component)]
pub struct Surface;

#[derive(Resource)]
struct Pictures {
    fog: Handle<Image>,
    marks: Handle<Image>,
    again: Timer,
}

impl Plugin for MinimapPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(MakeWorld, setup.run_if(not(watching)))
            .add_systems(
                Update,
                (use_map.run_if(closed), draw).run_if(
                    resource_exists::<Pictures>
                        .and_then(loaded)
                        .and_then(not(watching)),
                ),
            );
    }
}

fn picture(size: UVec2, data: Vec<u8>) -> Image {
    Image::new(
        Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

const ICE: Vec3 = Vec3::new(0.78, 0.88, 0.93);

fn color(ground: Ground) -> Vec3 {
    match ground {
        Ground::Grass => Vec3::new(0.42, 0.47, 0.23),
        Ground::Rock => Vec3::new(0.55, 0.52, 0.47),
        Ground::Water => Vec3::new(0.19, 0.34, 0.42),
        Ground::Ford => Vec3::new(0.40, 0.52, 0.50),
        Ground::Forest => Vec3::new(0.17, 0.27, 0.15),
    }
}

/// The ground from above, lit from the northwest.
fn ground_picture(map: &Map) -> Vec<u8> {
    let (width, height) = (
        map.width() * CELL_SIZE * FINE,
        map.height() * CELL_SIZE * FINE,
    );
    let at_cell = |x: i32, y: i32| {
        let cell = Cell::new(x.clamp(0, map.width() - 1), y.clamp(0, map.height() - 1));
        color(map.ground(cell))
    };
    let side = (CELL_SIZE * FINE) as f32;
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height {
        for column in 0..width {
            let metres = (Vec2::new(column as f32, (height - 1 - row) as f32) + 0.5) / FINE as f32;
            // Between the middles of four cells.
            let within = metres * FINE as f32 / side - 0.5;
            let (corner, share) = (within.floor(), within - within.floor());
            let (x, y) = (corner.x as i32, corner.y as i32);
            let south = at_cell(x, y).lerp(at_cell(x + 1, y), share.x);
            let north = at_cell(x, y + 1).lerp(at_cell(x + 1, y + 1), share.x);
            let slope = drawn_height(map, metres.x, metres.y)
                - drawn_height(map, metres.x - 1.0, metres.y + 1.0);
            let light = (1.0 + slope * 0.35).clamp(0.6, 1.4);
            let color = south.lerp(north, share.y) * light;
            data.extend(color.to_array().map(|part| (part.min(1.0) * 255.0) as u8));
            data.push(255);
        }
    }
    data
}

fn fog_picture(map: &Map, view: View) -> Vec<u8> {
    let mut data = vec![0; (map.width() * map.height() * 4) as usize];
    for cell in cells(map) {
        let row = map.height() - 1 - cell.y;
        let at = ((row * map.width() + cell.x) * 4) as usize;
        let dark = darkness(view, cell);
        // Where the river isn't as in the picture of the ground.
        let other = match (map.river(), map.ground(cell)) {
            (River::Ice, Ground::Water | Ground::Ford) => Some(ICE),
            (River::Flood, Ground::Ford) => Some(color(Ground::Water)),
            _ => None,
        };
        let shade = Vec3::new(4.0, 6.0, 8.0) / 255.0;
        let (color, alpha) = match other {
            Some(other) => (other.lerp(shade, dark), 0.9 + 0.1 * dark),
            None => (shade, dark),
        };
        let pixel = color.extend(alpha).to_array();
        data[at..at + 4].copy_from_slice(&pixel.map(|part| (part * 255.0) as u8));
    }
    data
}

/// A clear picture to draw on, in metres.
struct Canvas {
    size: IVec2,
    data: Vec<u8>,
}

impl Canvas {
    fn new(map: &Map) -> Self {
        let size = IVec2::new(map.width(), map.height()) * CELL_SIZE * FINE;
        Self {
            size,
            data: vec![0; (size.x * size.y * 4) as usize],
        }
    }

    fn dot(&mut self, at: IVec2, color: [u8; 4]) {
        if at.cmpge(IVec2::ZERO).all() && at.cmplt(self.size).all() {
            let start = ((at.y * self.size.x + at.x) * 4) as usize;
            self.data[start..start + 4].copy_from_slice(&color);
        }
    }

    /// The pixel for a place in metres east and north.
    fn pixel(&self, at: Vec2) -> IVec2 {
        let at = (at * FINE as f32).as_ivec2();
        IVec2::new(at.x, self.size.y - 1 - at.y)
    }

    fn rectangle(&mut self, middle: Vec2, half: Vec2, color: [u8; 4]) {
        let (from, to) = (self.pixel(middle - half), self.pixel(middle + half));
        for y in to.y..=from.y {
            for x in from.x..=to.x {
                self.dot(IVec2::new(x, y), color);
            }
        }
    }

    fn disc(&mut self, middle: Vec2, radius: f32, color: [u8; 4]) {
        let (middle, reach) = (self.pixel(middle), radius.ceil() as i32);
        for y in -reach..=reach {
            for x in -reach..=reach {
                if ((x * x + y * y) as f32) <= radius * radius {
                    self.dot(middle + IVec2::new(x, y), color);
                }
            }
        }
    }

    fn line(&mut self, from: Vec2, to: Vec2, color: [u8; 4]) {
        let steps = (from.distance(to) * FINE as f32).ceil().max(1.0) as i32;
        for step in 0..=steps {
            let at = self.pixel(from.lerp(to, step as f32 / steps as f32));
            for beside in [IVec2::ZERO, IVec2::X, IVec2::Y] {
                self.dot(at + beside, color);
            }
        }
    }
}

fn marks(map: &Map, view: View, selection: &Selection, sight: Option<[Vec2; 4]>) -> Vec<u8> {
    let mut canvas = Canvas::new(map);
    let metres = |at: cairnhold_sim::Vec2| Vec2::new(at.x.to_f32(), at.y.to_f32());
    let side = |owner: PlayerId, chosen: bool| match owner {
        _ if chosen => CHOSEN,
        PLAYER => OURS,
        PlayerId::NOBODY => NOBODYS,
        _ => THEIRS,
    };
    for building in view.buildings() {
        let extent = building.site().extent(building.stats().size);
        let half = Vec2::new(extent.0 as f32, extent.1 as f32) * CELL_SIZE as f32 / 2.0;
        let chosen = selection.building() == Some(building.id());
        let middle = metres(building.position());
        let color = side(building.owner(), chosen);
        if building.stats().wall {
            canvas.rectangle(middle, half * 0.9, color);
            continue;
        }
        canvas.rectangle(middle, half, DARK);
        canvas.rectangle(middle, half - 1.0, color);
    }
    for battalion in view.battalions() {
        let chosen = selection.battalions().contains(&battalion.id());
        let middle = metres(battalion.position());
        canvas.disc(middle, 6.5, DARK);
        canvas.disc(middle, 4.6, side(battalion.owner(), chosen));
    }
    for chest in view.chests() {
        canvas.disc(metres(chest.at), 2.5, GOLD);
    }
    if let Some(corners) = sight {
        for (i, &from) in corners.iter().enumerate() {
            canvas.line(from, corners[(i + 1) % 4], SIGHT);
        }
    }
    canvas.data
}

fn setup(mut commands: Commands, current: Res<Match>, mut images: ResMut<Assets<Image>>) {
    let (map, view) = (current.0.map(), current.view());
    let coarse = UVec2::new(map.width() as u32, map.height() as u32);
    let fine = coarse * (CELL_SIZE * FINE) as u32;
    let ground = images.add(picture(fine, ground_picture(map)));
    let fog = images.add(picture(coarse, fog_picture(map, view)));
    let marks = images.add(picture(fine, marks(map, view, &Selection::default(), None)));
    let full = Node {
        position_type: PositionType::Absolute,
        width: percent(100),
        height: percent(100),
        ..default()
    };
    let frame = Node {
        width: px(210),
        height: px(210),
        left: px(0),
        bottom: px(0),
        position_type: PositionType::Absolute,
        ..default()
    };
    // The opening in the frame. The whole map fits in it, whatever its shape.
    const OPENING: f32 = 174.0;
    let shape = Vec2::new(map.width() as f32, map.height() as f32);
    let shape = shape / shape.max_element() * OPENING;
    let opening = Node {
        position_type: PositionType::Absolute,
        left: px(9),
        bottom: px(9),
        width: px(OPENING),
        height: px(OPENING),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    };
    let picture = (full.clone(), Picture::frame("map"));
    commands
        .spawn((Solid, frame, GlobalZIndex(20)))
        .with_children(|frame| {
            frame.spawn((picture, Pickable::IGNORE));
            frame.spawn(opening).with_children(|opening| {
                opening
                    .spawn((
                        Surface,
                        RelativeCursorPosition::default(),
                        Node {
                            width: px(shape.x),
                            height: px(shape.y),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                    ))
                    .with_children(|surface| {
                        for image in [&ground, &fog, &marks] {
                            surface.spawn((ImageNode::new(image.clone()), full.clone()));
                        }
                    });
            });
        });
    commands.insert_resource(Pictures {
        fog,
        marks,
        again: Timer::from_seconds(1.0 / RATE, TimerMode::Repeating),
    });
}

/// Where the corners of the window are on level ground.
fn sight(camera: &Camera, eye: &GlobalTransform) -> Option<[Vec2; 4]> {
    let size = camera.logical_viewport_size()?;
    let corner = |x: f32, y: f32| {
        let ray = camera.viewport_to_world(eye, size * Vec2::new(x, y)).ok()?;
        // Not beyond the horizon.
        let down = (-ray.direction.y).max(0.05);
        let at = ray.get_point(ray.origin.y / down);
        Some(Vec2::new(at.x, -at.z))
    };
    Some([
        corner(0.0, 0.0)?,
        corner(1.0, 0.0)?,
        corner(1.0, 1.0)?,
        corner(0.0, 1.0)?,
    ])
}

fn draw(
    time: Res<Time>,
    current: Res<Match>,
    selection: Res<Selection>,
    camera: Single<(&Camera, &GlobalTransform), With<Camera3d>>,
    mut pictures: ResMut<Pictures>,
    mut images: ResMut<Assets<Image>>,
) {
    if !pictures.again.tick(time.delta()).just_finished() {
        return;
    }
    let (map, view) = (current.0.map(), current.view());
    let sight = sight(camera.0, camera.1);
    if let Some(mut image) = images.get_mut(&pictures.fog) {
        image.data = Some(fog_picture(map, view));
    }
    if let Some(mut image) = images.get_mut(&pictures.marks) {
        image.data = Some(marks(map, view, &selection, sight));
    }
}

/// The place in metres under a point on the small map. The middle of it is (0, 0),
/// and its corners are half away.
fn place(map: &Map, on_map: Vec2) -> Vec2 {
    let size = Vec2::new(map.size().x.to_f32(), map.size().y.to_f32());
    (Vec2::new(on_map.x, -on_map.y) + 0.5).clamp(Vec2::ZERO, Vec2::ONE) * size
}

fn use_map(
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    surface: Single<&RelativeCursorPosition, With<Surface>>,
    selection: Res<Selection>,
    mut goal: ResMut<Goal>,
    mut current: ResMut<Match>,
    mut held: Local<bool>,
) {
    if buttons.just_pressed(MouseButton::Left) {
        *held = surface.cursor_over;
    }
    let Some(at) = surface.normalized else { return };
    let at = place(current.0.map(), at);
    if *held && buttons.pressed(MouseButton::Left) {
        goal.look_at(at, current.0.map());
    }
    if surface.cursor_over && buttons.just_pressed(MouseButton::Right) {
        let to = Destination {
            at: point(at.x, at.y),
            facing: None,
        };
        let fighting = keys.any_pressed([KeyCode::AltLeft, KeyCode::AltRight]);
        if let Some(command) = selection.go(to, fighting) {
            current.0.order(PLAYER, command);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn north_is_up() {
        let map = Map::river_valley(0);
        let size = Vec2::new(map.size().x.to_f32(), map.size().y.to_f32());
        assert_eq!(place(&map, Vec2::ZERO), size / 2.0);
        assert_eq!(place(&map, Vec2::new(-0.5, -0.5)), Vec2::new(0.0, size.y));
        assert_eq!(place(&map, Vec2::new(0.5, 0.5)), Vec2::new(size.x, 0.0));
        // A drag can leave the small map.
        assert_eq!(
            place(&map, Vec2::new(3.0, 0.0)),
            Vec2::new(size.x, size.y / 2.0)
        );
    }

    #[test]
    fn shows_only_what_the_player_sees() {
        let mut sim = crate::first_match();
        let count = |sim: &cairnhold_sim::Sim, color: [u8; 4]| {
            let drawn = marks(sim.map(), sim.view(PLAYER), &Selection::default(), None);
            drawn.chunks(4).filter(|&pixel| pixel == color).count()
        };
        let (ours, theirs) = (count(&sim, OURS), count(&sim, THEIRS));
        assert!(ours > 0);
        sim.reveal_map(PLAYER);
        assert_eq!(count(&sim, OURS), ours);
        assert!(count(&sim, THEIRS) > theirs);
    }

    #[test]
    fn marks_are_where_things_stand() {
        let sim = crate::first_match();
        let building = &sim.buildings()[0];
        let at = Vec2::new(
            building.position().x.to_f32(),
            building.position().y.to_f32(),
        );
        let drawn = marks(sim.map(), sim.view(PLAYER), &Selection::default(), None);
        let pixel = Canvas::new(sim.map()).pixel(at);
        let start = ((pixel.y * sim.map().width() * CELL_SIZE * FINE + pixel.x) * 4) as usize;
        assert_eq!(drawn[start..start + 4], OURS);
    }
}
