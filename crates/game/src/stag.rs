//! The Rootstag: a model with a skeleton. `art/rootstag/derive.py` makes the file
//! from the high-detail model, and `art/rootstag/rig.py` has its animations.

use std::time::Duration;

use bevy::{
    gltf::{Gltf, GltfAssetLabel},
    prelude::*,
    world_serialization::WorldInstanceReady,
};

use crate::{
    loading::{Awaited, MakeWorld, world_made},
    settings::Settings,
    soldiers::{Drawn, Fallen, MoveSoldiers},
};

const FILE: &str = "models/rootstag.glb";

/// Metres covered in one cycle, as in `rig.py`. The hooves would slide otherwise.
const STRIDE: f32 = 5.2;
const WALK: f32 = 1.3;
/// Metres per second above which they gallop, and below which they stand.
const GALLOPING: f32 = 3.0;
const STANDING: f32 = 0.3;

/// How bright the fire inside can be. It cools through these after death.
const FIRES: [f32; 8] = [18.0, 11.0, 7.0, 4.0, 2.0, 0.9, 0.3, 0.0];
/// Which one they start with, and with better antlers.
const PLAIN: usize = 2;
const UPGRADED: usize = 0;
/// Seconds between one and the next.
const COOLING: f32 = 0.6;

/// In the order of the file, which goes by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Clip {
    Die,
    Gallop,
    GoreLeft,
    GoreRight,
    Idle,
    Paw,
    Rear,
    Tumble,
    Walk,
}

const CLIPS: [Clip; 9] = [
    Clip::Die,
    Clip::Gallop,
    Clip::GoreLeft,
    Clip::GoreRight,
    Clip::Idle,
    Clip::Paw,
    Clip::Rear,
    Clip::Tumble,
    Clip::Walk,
];

impl Clip {
    /// Seconds to blend into it from another.
    fn blend(self) -> f32 {
        match self {
            Clip::Die | Clip::Tumble => 0.10,
            Clip::GoreLeft | Clip::GoreRight | Clip::Rear => 0.14,
            Clip::Gallop | Clip::Walk => 0.22,
            Clip::Idle | Clip::Paw => 0.35,
        }
    }

    /// For a blow: how long it takes, and when it lands. As in `rig.py`.
    fn blow(self) -> Option<(f32, f32)> {
        match self {
            Clip::GoreLeft | Clip::GoreRight => Some((1.3, 0.44)),
            Clip::Rear => Some((1.6, 0.72)),
            _ => None,
        }
    }

    fn repeats(self) -> bool {
        matches!(self, Clip::Idle | Clip::Gallop | Clip::Walk)
    }
}

pub struct StagPlugin;

impl Plugin for StagPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Stags>()
            .add_systems(MakeWorld, load)
            .add_systems(
                Update,
                (act, die, show)
                    .chain()
                    .after(MoveSoldiers)
                    .run_if(world_made),
            )
            .add_observer(wake);
    }
}

/// What all Rootstags share.
#[derive(Resource, Default)]
pub struct Stags {
    scene: Handle<WorldAsset>,
    /// Close by, then far away.
    meshes: [Handle<Mesh>; 2],
    graph: Handle<AnimationGraph>,
    /// In the order of `CLIPS`.
    nodes: Vec<AnimationNodeIndex>,
    /// For each of `FIRES`, close by and far away.
    materials: Vec<[Handle<StandardMaterial>; 2]>,
}

impl Stags {
    /// What to add to a soldier who is one.
    pub fn body(&self) -> impl Bundle + use<> {
        (WorldAssetRoot(self.scene.clone()), Stag::default())
    }
}

/// One Rootstag. Its parts are unknown until the model has been put together.
#[derive(Component, Default)]
pub struct Stag {
    parts: Option<Parts>,
    clip: Option<Clip>,
    /// Seconds since the clip began.
    since: f32,
    /// How many blows and rests so far, to vary them.
    count: u32,
    speed: f32,
    fire: usize,
}

#[derive(Clone, Copy)]
struct Parts {
    player: Entity,
    /// Close by, then far away.
    meshes: [Entity; 2],
}

/// Where the textures are in the file.
struct Textures {
    fire: usize,
    color: usize,
    rough: usize,
    normal: Option<usize>,
}

const NEAR: Textures = Textures {
    fire: 3,
    normal: Some(4),
    color: 5,
    rough: 6,
};
const FAR: Textures = Textures {
    fire: 0,
    color: 1,
    rough: 2,
    normal: None,
};
/// Where the meshes are, close by and far away.
const MESHES: [usize; 2] = [1, 0];

fn load(
    mut stags: ResMut<Stags>,
    mut awaited: ResMut<Awaited>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    assets: Res<AssetServer>,
) {
    awaited.0.push(assets.load::<Gltf>(FILE).untyped());
    let mut graph = AnimationGraph::new();
    let clips =
        (0..CLIPS.len()).map(|i| assets.load(GltfAssetLabel::Animation(i).from_asset(FILE)));
    let nodes = graph.add_clips(clips, 1.0, graph.root).collect();
    *stags = Stags {
        scene: assets.load(GltfAssetLabel::Scene(0).from_asset(FILE)),
        meshes: MESHES.map(|mesh| {
            assets.load(GltfAssetLabel::Primitive { mesh, primitive: 0 }.from_asset(FILE))
        }),
        graph: graphs.add(graph),
        nodes,
        materials: FIRES
            .iter()
            .map(|&fire| [NEAR, FAR].map(|textures| materials.add(skin(&assets, &textures, fire))))
            .collect(),
    };
}

fn skin(assets: &AssetServer, textures: &Textures, fire: f32) -> StandardMaterial {
    let texture = |i: usize| assets.load(GltfAssetLabel::Texture(i).from_asset(FILE));
    StandardMaterial {
        base_color_texture: Some(texture(textures.color)),
        normal_map_texture: textures.normal.map(texture),
        metallic_roughness_texture: Some(texture(textures.rough)),
        perceptual_roughness: 1.0,
        emissive: LinearRgba::rgb(fire, fire, fire),
        emissive_texture: Some(texture(textures.fire)),
        // Thin parts such as ribs show their insides.
        cull_mode: None,
        double_sided: true,
        ..default()
    }
}

/// Finds the parts of a model that has just been put together.
fn wake(
    ready: On<WorldInstanceReady>,
    mut commands: Commands,
    shared: Res<Stags>,
    mut stags: Query<&mut Stag>,
    children: Query<&Children>,
    players: Query<(), With<AnimationPlayer>>,
    meshes: Query<&Mesh3d>,
) {
    let Ok(mut stag) = stags.get_mut(ready.entity) else {
        return;
    };
    let parts: Vec<Entity> = children.iter_descendants(ready.entity).collect();
    let player = parts.iter().copied().find(|&part| players.contains(part));
    let [near, far] = [0, 1].map(|i| {
        let is_it = |&part: &Entity| meshes.get(part).is_ok_and(|m| m.0 == shared.meshes[i]);
        parts.iter().copied().find(is_it)
    });
    let (Some(player), Some(near), Some(far)) = (player, near, far) else {
        error!("{FILE} doesn't have the parts of a Rootstag");
        return;
    };
    commands.entity(player).insert((
        AnimationGraphHandle(shared.graph.clone()),
        AnimationTransitions::new(),
    ));
    stag.parts = Some(Parts {
        player,
        meshes: [near, far],
    });
    // Not known yet, so that `show` sets the materials.
    stag.fire = usize::MAX;
}

type Players<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut AnimationPlayer,
        &'static mut AnimationTransitions,
    ),
>;

impl Stag {
    /// Goes over to another clip, `from` seconds into it.
    fn play(&mut self, clip: Clip, from: f32, shared: &Stags, players: &mut Players) {
        let Some(parts) = self.parts else { return };
        let Ok((mut player, mut transitions)) = players.get_mut(parts.player) else {
            return;
        };
        let blend = if self.clip.is_some() {
            clip.blend()
        } else {
            0.0
        };
        let node = shared.nodes[clip as usize];
        let playing = transitions.play(&mut player, node, Duration::from_secs_f32(blend));
        playing.seek_to(from);
        if clip.repeats() {
            playing.repeat();
        }
        self.clip = Some(clip);
        self.since = from;
    }
}

/// A number from the soldier's and a count, for variety.
fn dice(id: u32, count: u32) -> u32 {
    (id.wrapping_mul(2_654_435_769) ^ count.wrapping_mul(0x9E37_79B1)).wrapping_mul(0x85EB_CA6B)
        >> 16
}

fn next_blow(id: u32, count: u32) -> Clip {
    match dice(id, count) % 5 {
        0 | 1 => Clip::GoreLeft,
        2 | 3 => Clip::GoreRight,
        _ => Clip::Rear,
    }
}

/// What to do now, and how far into it to start. `None` to carry on.
fn choose(
    clip: Option<Clip>,
    since: f32,
    count: u32,
    drawn: &Drawn,
    speed: f32,
) -> Option<(Clip, f32)> {
    let blow = clip.and_then(Clip::blow);
    let gait = if speed > GALLOPING {
        Clip::Gallop
    } else if speed > STANDING {
        Clip::Walk
    } else {
        Clip::Idle
    };
    if gait != Clip::Gallop {
        if let Some((length, lands)) = blow {
            // Another can start once this one has landed and mostly ended.
            if since < lands + (length - lands) * 0.6 {
                return None;
            }
        }
        // Wind up in time to land when the simulation strikes.
        let next = next_blow(drawn.id, count);
        let (_, lands) = next.blow()?;
        if drawn
            .next_blow
            .is_some_and(|wait| wait <= lands && wait > 0.0)
        {
            return Some((next, lands - drawn.next_blow?));
        }
        // The first blow comes without warning.
        if drawn.struck < 0.1 && blow.is_none() {
            return Some((next, lands - 0.12));
        }
        if blow.is_some_and(|(length, _)| since < length) {
            return None;
        }
    }
    match (clip, gait) {
        (Some(Clip::Idle), Clip::Idle) if since > 4.0 => {
            // One rest in three is a restless one.
            let restless = drawn.next_blow.is_none() && dice(drawn.id, count).is_multiple_of(3);
            Some((if restless { Clip::Paw } else { Clip::Idle }, 0.0))
        }
        (Some(Clip::Paw), Clip::Idle) if since < 3.2 => None,
        (Some(clip), gait) if clip == gait => None,
        (_, gait) => Some((gait, 0.0)),
    }
}

fn act(
    time: Res<Time>,
    shared: Res<Stags>,
    mut stags: Query<(&mut Stag, &Drawn)>,
    mut players: Players,
) {
    for (mut stag, drawn) in &mut stags {
        if stag.parts.is_none() {
            continue;
        }
        let seconds = time.delta_secs();
        stag.since += seconds;
        // Evens out the steps of the simulation.
        let share = 1.0 - (-12.0 * seconds).exp();
        stag.speed += (drawn.speed - stag.speed) * share;
        if stag.clip.is_none() {
            // Not all in step.
            let from = (dice(drawn.id, 0) % 400) as f32 / 100.0;
            stag.play(Clip::Idle, from, &shared, &mut players);
        }
        let chosen = choose(stag.clip, stag.since, stag.count, drawn, stag.speed);
        if let Some((clip, from)) = chosen {
            if stag.clip == Some(clip) && clip.repeats() {
                stag.since = 0.0;
            } else {
                stag.play(clip, from, &shared, &mut players);
            }
            stag.count += 1;
        }
        // Hooves keep to the ground they cover.
        let (clip, stride) = match stag.clip {
            Some(clip @ Clip::Gallop) => (clip, STRIDE),
            Some(clip @ Clip::Walk) => (clip, WALK),
            _ => continue,
        };
        let playing = stag
            .parts
            .and_then(|parts| players.get_mut(parts.player).ok());
        if let Some((mut player, _)) = playing
            && let Some(playing) = player.animation_mut(shared.nodes[clip as usize])
        {
            playing.set_speed(stag.speed / stride);
        }
    }
}

fn die(shared: Res<Stags>, mut stags: Query<&mut Stag, Added<Fallen>>, mut players: Players) {
    for mut stag in &mut stags {
        let clip = if stag.speed > GALLOPING {
            Clip::Tumble
        } else {
            Clip::Die
        };
        stag.play(clip, 0.0, &shared, &mut players);
    }
}

/// Shows the mesh for the distance, and the fire for the state it is in.
fn show(
    shared: Res<Stags>,
    settings: Res<Settings>,
    camera: Single<&Transform, With<Camera3d>>,
    mut stags: Query<(&mut Stag, &Transform, Option<&Drawn>, Option<&Fallen>)>,
    mut meshes: Query<(&mut Visibility, &mut MeshMaterial3d<StandardMaterial>)>,
) {
    let detailed = settings.quality.soldier_detail as f32;
    for (mut stag, transform, drawn, fallen) in &mut stags {
        let Some(parts) = stag.parts else { continue };
        let is_far = camera.translation.distance(transform.translation) > detailed;
        let fire = match (drawn, fallen) {
            (Some(drawn), _) if drawn.gear.weapon => UPGRADED,
            (Some(_), _) => PLAIN,
            (None, Some(fallen)) => {
                let cooled = PLAIN + (fallen.seconds / COOLING) as usize;
                cooled.min(FIRES.len() - 1)
            }
            (None, None) => continue,
        };
        for (i, part) in parts.meshes.into_iter().enumerate() {
            let Ok((mut visibility, mut material)) = meshes.get_mut(part) else {
                continue;
            };
            let wanted = if (i == 1) == is_far {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
            visibility.set_if_neq(wanted);
            if stag.fire != fire {
                material.0 = shared.materials[fire][i].clone();
            }
        }
        if stag.fire != fire {
            stag.fire = fire;
        }
    }
}

#[cfg(test)]
mod tests {
    use cairnhold_sim::BattalionId;
    use serde_json::Value;

    use super::*;

    const RIG: &str = include_str!("../../../art/rootstag/rig.py");

    /// What the file says is in it.
    fn contents() -> Value {
        let path = format!("{}/assets/{FILE}", env!("CARGO_MANIFEST_DIR"));
        let bytes = std::fs::read(path).unwrap();
        let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&bytes[20..20 + length]).unwrap()
    }

    fn index(value: &Value) -> usize {
        value.as_u64().unwrap() as usize
    }

    #[test]
    fn everything_is_where_the_game_looks() {
        let file = contents();
        for (textures, mesh, name) in [(NEAR, MESHES[0], "Near"), (FAR, MESHES[1], "Far")] {
            assert_eq!(file["meshes"][mesh]["name"], name);
            for (texture, kind) in [
                (Some(textures.fire), "fire"),
                (Some(textures.color), "color"),
                (Some(textures.rough), "rough"),
                (textures.normal, "normal"),
            ] {
                let Some(texture) = texture else { continue };
                let image = index(&file["textures"][texture]["source"]);
                let expected = format!("Rootstag{name}_{kind}");
                assert_eq!(file["images"][image]["name"], expected);
            }
        }
    }

    #[test]
    fn clips_are_in_the_order_of_the_file_and_as_long() {
        let file = contents();
        let animations = file["animations"].as_array().unwrap();
        assert_eq!(animations.len(), CLIPS.len());
        for (i, (clip, animation)) in CLIPS.into_iter().zip(animations).enumerate() {
            assert_eq!(clip as usize, i);
            let name = animation["name"].as_str().unwrap().replace('_', "");
            assert_eq!(name, format!("{clip:?}").to_lowercase());
            let ends = animation["samplers"].as_array().unwrap().iter().map(|s| {
                let times = &file["accessors"][index(&s["input"])];
                times["max"][0].as_f64().unwrap() as f32
            });
            let length = ends.fold(0.0, f32::max);
            if let Some((expected, lands)) = clip.blow() {
                assert!((length - expected).abs() < 0.01, "{clip:?}: {length}");
                assert!(lands < length);
            }
        }
    }

    #[test]
    fn numbers_match_the_script_that_made_the_clips() {
        let blow = |clip: Clip| clip.blow().unwrap().1;
        let number = |n: f32| n.to_string().trim_start_matches('0').to_owned();
        for line in [
            format!("GALLOP, WALK = {}, {}", number(STRIDE), number(WALK)),
            format!(
                "REAR_HIT, GORE_HIT = {}, {}",
                number(blow(Clip::Rear)),
                number(blow(Clip::GoreLeft))
            ),
        ] {
            assert!(RIG.contains(&line), "rig.py doesn't have: {line}");
        }
    }

    #[test]
    fn far_away_has_under_half_the_triangles() {
        let file = contents();
        let [near, far] = MESHES.map(|mesh| {
            let indices = index(&file["meshes"][mesh]["primitives"][0]["indices"]);
            file["accessors"][indices]["count"].as_u64().unwrap() / 3
        });
        assert!(far * 2 < near, "{far} of {near}");
        assert!(near < 7_000, "{near}");
    }

    fn drawn(struck: f32, next_blow: Option<f32>) -> Drawn {
        Drawn::for_test(7, BattalionId(0), struck, next_blow)
    }

    #[test]
    fn a_blow_lands_when_the_simulation_strikes() {
        for count in 0..20 {
            let (_, lands) = next_blow(7, count).blow().unwrap();
            let idle = Some(Clip::Idle);
            // Not yet.
            let early = drawn(1.0, Some(lands + 0.1));
            assert_eq!(choose(idle, 1.0, count, &early, 0.0), None);
            // Late by a little: starts as far in.
            let now = drawn(1.0, Some(lands - 0.05));
            let (clip, from) = choose(idle, 1.0, count, &now, 0.0).unwrap();
            assert_eq!(clip, next_blow(7, count));
            assert!((lands - from - (lands - 0.05)).abs() < 1e-5);
        }
    }

    #[test]
    fn finishes_a_blow_before_resting() {
        let after = drawn(0.3, Some(1.9));
        let gore = Some(Clip::GoreLeft);
        assert_eq!(choose(gore, 0.74, 3, &after, 0.0), None);
        assert_eq!(choose(gore, 1.31, 3, &after, 0.0), Some((Clip::Idle, 0.0)));
    }

    #[test]
    fn goes_by_speed() {
        let calm = drawn(9.0, None);
        let choose = |clip, speed| choose(Some(clip), 1.0, 0, &calm, speed);
        assert_eq!(choose(Clip::Idle, 10.0), Some((Clip::Gallop, 0.0)));
        assert_eq!(choose(Clip::Gallop, 10.0), None);
        assert_eq!(choose(Clip::Gallop, 1.5), Some((Clip::Walk, 0.0)));
        assert_eq!(choose(Clip::Walk, 0.0), Some((Clip::Idle, 0.0)));
    }
}
