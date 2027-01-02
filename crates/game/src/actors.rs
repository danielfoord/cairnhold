//! Soldiers, builders and heroes from model files, with skeletons. For each, a `derive.py` in `art` makes the
//! file from the high-detail model, and a `rig.py` has its animations.

use std::time::Duration;

use bevy::{
    asset::RenderAssetUsages,
    gltf::{Gltf, GltfAssetLabel},
    prelude::*,
    tasks::ComputeTaskPool,
    world_serialization::WorldInstanceReady,
};
use cairnhold_sim::Effect;

use crate::{
    loading::{Awaited, MakeWorld, world_made},
    mipmaps,
    settings::Settings,
    soldiers::{Drawn, Fallen, Gear, MoveSoldiers},
};

/// Metres per second above which they gallop or run, and below which they stand.
const GALLOPING: f32 = 3.0;
const STANDING: f32 = 0.3;

/// How bright a Rootstag's fire can be. It cools through these after death.
const FIRES: [f32; 8] = [18.0, 11.0, 7.0, 4.0, 2.0, 0.9, 0.3, 0.0];
/// The same for burning arrows, which are cloth and pitch, and only show with that upgrade.
const EMBERS: [f32; 8] = [3.5, 3.5, 3.5, 3.0, 2.0, 0.9, 0.3, 0.0];
/// Which one they start with, and with better antlers.
const PLAIN: usize = 2;
const UPGRADED: usize = 0;
/// Seconds between one and the next.
const COOLING: f32 = 0.6;
/// The shorter side of a texture's smallest size, in pixels. In smaller ones, the parts of a
/// model would run into each other.
const SMALLEST: u32 = 128;
/// Seconds after a hero used an ability in which it can still begin to show.
const NEWS: f32 = 0.3;
/// Seconds after a blow that they stay ready for another.
const WARY: f32 = 3.0;
/// The count with which the dice choose how someone looks. No count of blows gets this far.
const LOOKING: u32 = u32::MAX;

/// Where a texture is more see-through than this, there is a hole.
const HOLE: f32 = 0.4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Clip {
    /// Raising the dead.
    Call,
    Die,
    /// Run down by a rider, and getting up again.
    Down,
    /// Giving orders with a raised sword.
    Drill,
    Gallop,
    GoreLeft,
    GoreRight,
    /// Taking hold of enemies with roots.
    Grasp,
    /// Blowing a great horn.
    Horn,
    Idle,
    Paw,
    /// Raising a building from the ground.
    Raise,
    /// Standing with an enemy in reach.
    Ready,
    Rear,
    Run,
    /// Drawing a bow or swinging a sling, letting go, and taking the next arrow or burr.
    Shoot,
    Stab,
    Strike,
    Sweep,
    Thrust,
    Tumble,
    Walk,
    /// Putting up a building or mending it.
    Work,
}

impl Clip {
    /// Seconds to blend into it from another.
    fn blend(self) -> f32 {
        match self {
            Clip::Die | Clip::Down | Clip::Tumble => 0.10,
            Clip::GoreLeft
            | Clip::GoreRight
            | Clip::Rear
            | Clip::Shoot
            | Clip::Stab
            | Clip::Strike
            | Clip::Sweep
            | Clip::Thrust => 0.14,
            // What they do has already happened.
            Clip::Call | Clip::Drill | Clip::Grasp | Clip::Horn | Clip::Raise => 0.18,
            Clip::Gallop | Clip::Run | Clip::Walk => 0.22,
            Clip::Ready | Clip::Work => 0.30,
            Clip::Idle | Clip::Paw => 0.35,
        }
    }

    fn repeats(self) -> bool {
        matches!(
            self,
            Clip::Idle | Clip::Ready | Clip::Gallop | Clip::Run | Clip::Walk | Clip::Work
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    Bridgeward,
    Burrcaster,
    Fordlance,
    Fordwright,
    Marshal,
    Mossbound,
    Reedguard,
    Regent,
    #[default]
    Rootstag,
    Rootwright,
    Thornhedge,
    Weirbow,
}

/// What the file of one kind has in it. The numbers are as in its `rig.py`.
struct Model {
    file: &'static str,
    /// How they go when they go fast.
    fast: Clip,
    /// Metres covered in one cycle of that, and of a walk. The feet would slide otherwise.
    stride: f32,
    walk: f32,
    /// In the order of the file, which goes by name.
    clips: &'static [Clip],
    /// Seconds that each blow takes, and when it lands. Builders have none.
    blows: &'static [(Clip, f32, f32)],
    /// One of these is drawn by lot for each blow. For a shot it is always `Clip::Shoot`.
    lots: &'static [Clip],
    /// What a hero does when they use an ability, and the seconds that it takes.
    casts: &'static [(Clip, f32)],
    /// What they can look like, so that a battalion isn't all alike. The file shows the first.
    looks: &'static [Look],
    near: Textures,
    far: Textures,
    /// How bright the parts that glow can be.
    fires: &'static [f32],
    /// How much of the metal in the texture to use.
    metal: f32,
    /// Whether the textures have holes, such as those between petals.
    holes: bool,
    /// Whether the red in `rough` says how much light gets to each place.
    shaded: bool,
}

/// Where the meshes are, close by and far away: plain, with better weapons, with better
/// armour, and with both.
type Look = [[usize; 2]; 4];

/// A look with a mesh for each of those, from the first one on, in the order of their names.
const fn geared(first: usize) -> Look {
    [
        [first + 4, first],
        [first + 7, first + 3],
        [first + 5, first + 1],
        [first + 6, first + 2],
    ]
}

/// Where the textures are in the file.
struct Textures {
    fire: Option<usize>,
    color: usize,
    rough: usize,
    normal: Option<usize>,
}

impl Textures {
    fn all(&self) -> impl Iterator<Item = usize> {
        [self.fire, Some(self.color), Some(self.rough), self.normal]
            .into_iter()
            .flatten()
    }
}

static MODELS: [Model; 12] = [
    Model {
        file: "models/bridgeward.glb",
        fast: Clip::Run,
        stride: 3.6,
        walk: 1.4,
        clips: &[
            Clip::Die,
            Clip::Down,
            Clip::Idle,
            Clip::Ready,
            Clip::Run,
            Clip::Stab,
            Clip::Strike,
            Clip::Tumble,
            Clip::Walk,
        ],
        blows: &[(Clip::Stab, 1.1, 0.45), (Clip::Strike, 1.1, 0.45)],
        lots: &[Clip::Stab, Clip::Strike],
        casts: &[],
        looks: &[geared(8), geared(0), geared(16), geared(24)],
        near: Textures {
            fire: None,
            normal: Some(2),
            color: 3,
            rough: 4,
        },
        far: Textures {
            fire: None,
            color: 0,
            rough: 1,
            normal: None,
        },
        fires: &[0.0],
        metal: 1.0,
        holes: false,
        shaded: false,
    },
    Model {
        file: "models/burrcaster.glb",
        fast: Clip::Run,
        stride: 2.9,
        walk: 1.2,
        clips: &[
            Clip::Die,
            Clip::Down,
            Clip::Idle,
            Clip::Ready,
            Clip::Run,
            Clip::Shoot,
            Clip::Strike,
            Clip::Tumble,
            Clip::Walk,
        ],
        blows: &[(Clip::Shoot, 2.2, 1.0), (Clip::Strike, 1.1, 0.45)],
        lots: &[Clip::Strike],
        casts: &[],
        looks: &[geared(16), geared(0), geared(24), geared(8)],
        near: Textures {
            fire: Some(3),
            normal: Some(4),
            color: 6,
            rough: 5,
        },
        far: Textures {
            fire: Some(0),
            color: 2,
            rough: 1,
            normal: None,
        },
        fires: &FIRES,
        metal: 0.0,
        holes: true,
        shaded: true,
    },
    Model {
        file: "models/fordlance.glb",
        fast: Clip::Gallop,
        stride: 5.2,
        walk: 1.5,
        clips: &[
            Clip::Die,
            Clip::Gallop,
            Clip::Idle,
            Clip::Paw,
            Clip::Ready,
            Clip::Rear,
            Clip::Stab,
            Clip::Thrust,
            Clip::Tumble,
            Clip::Walk,
        ],
        blows: &[
            (Clip::Rear, 1.6, 0.74),
            (Clip::Stab, 1.2, 0.46),
            (Clip::Thrust, 1.2, 0.46),
        ],
        lots: &[
            Clip::Thrust,
            Clip::Thrust,
            Clip::Stab,
            Clip::Stab,
            Clip::Rear,
        ],
        casts: &[],
        looks: &[geared(0)],
        near: Textures {
            fire: None,
            normal: Some(2),
            color: 3,
            rough: 4,
        },
        far: Textures {
            fire: None,
            color: 0,
            rough: 1,
            normal: None,
        },
        fires: &[0.0],
        metal: 1.0,
        holes: false,
        shaded: false,
    },
    Model {
        file: "models/fordwright.glb",
        fast: Clip::Run,
        stride: 3.4,
        walk: 1.4,
        clips: &[Clip::Die, Clip::Idle, Clip::Run, Clip::Walk, Clip::Work],
        blows: &[],
        lots: &[],
        casts: &[],
        looks: &[[[1, 0]; 4]],
        near: Textures {
            fire: None,
            normal: Some(2),
            color: 3,
            rough: 4,
        },
        far: Textures {
            fire: None,
            color: 0,
            rough: 1,
            normal: None,
        },
        fires: &[0.0],
        metal: 1.0,
        holes: false,
        shaded: false,
    },
    Model {
        file: "models/marshal.glb",
        fast: Clip::Run,
        stride: 3.4,
        walk: 1.45,
        clips: &[
            Clip::Die,
            Clip::Drill,
            Clip::Horn,
            Clip::Idle,
            Clip::Ready,
            Clip::Run,
            Clip::Strike,
            Clip::Sweep,
            Clip::Walk,
        ],
        blows: &[(Clip::Strike, 1.2, 0.5), (Clip::Sweep, 1.2, 0.5)],
        lots: &[Clip::Strike, Clip::Sweep],
        casts: &[(Clip::Drill, 2.0), (Clip::Horn, 2.4)],
        looks: &[[[1, 0]; 4]],
        near: Textures {
            fire: None,
            normal: Some(2),
            color: 4,
            rough: 3,
        },
        far: Textures {
            fire: None,
            color: 1,
            rough: 0,
            normal: None,
        },
        fires: &[0.0],
        metal: 1.0,
        holes: false,
        shaded: true,
    },
    Model {
        file: "models/mossbound.glb",
        fast: Clip::Run,
        stride: 3.0,
        walk: 1.2,
        clips: &[
            Clip::Die,
            Clip::Down,
            Clip::Idle,
            Clip::Ready,
            Clip::Run,
            Clip::Strike,
            Clip::Sweep,
            Clip::Tumble,
            Clip::Walk,
        ],
        blows: &[(Clip::Strike, 0.7, 0.3), (Clip::Sweep, 0.7, 0.3)],
        lots: &[Clip::Strike, Clip::Sweep],
        casts: &[],
        looks: &[geared(8), geared(0), geared(16), geared(24)],
        near: Textures {
            fire: Some(3),
            normal: Some(4),
            color: 5,
            rough: 6,
        },
        far: Textures {
            fire: Some(0),
            color: 1,
            rough: 2,
            normal: None,
        },
        fires: &FIRES,
        metal: 0.0,
        holes: false,
        shaded: false,
    },
    Model {
        file: "models/reedguard.glb",
        fast: Clip::Run,
        stride: 3.6,
        walk: 1.4,
        clips: &[
            Clip::Die,
            Clip::Down,
            Clip::Idle,
            Clip::Ready,
            Clip::Run,
            Clip::Stab,
            Clip::Thrust,
            Clip::Tumble,
            Clip::Walk,
        ],
        blows: &[(Clip::Stab, 1.1, 0.45), (Clip::Thrust, 1.1, 0.45)],
        lots: &[Clip::Thrust, Clip::Thrust, Clip::Stab],
        casts: &[],
        looks: &[geared(0), geared(8), geared(16), geared(24)],
        near: Textures {
            fire: None,
            normal: Some(2),
            color: 3,
            rough: 4,
        },
        far: Textures {
            fire: None,
            color: 0,
            rough: 1,
            normal: None,
        },
        fires: &[0.0],
        metal: 1.0,
        holes: false,
        shaded: false,
    },
    Model {
        file: "models/regent.glb",
        fast: Clip::Run,
        stride: 4.0,
        walk: 1.6,
        clips: &[
            Clip::Call,
            Clip::Die,
            Clip::Grasp,
            Clip::Idle,
            Clip::Raise,
            Clip::Ready,
            Clip::Run,
            Clip::Strike,
            Clip::Sweep,
            Clip::Walk,
        ],
        blows: &[(Clip::Strike, 1.1, 0.5), (Clip::Sweep, 1.1, 0.5)],
        lots: &[Clip::Strike, Clip::Sweep],
        casts: &[(Clip::Call, 2.2), (Clip::Grasp, 1.8), (Clip::Raise, 2.2)],
        looks: &[[[1, 0]; 4]],
        near: Textures {
            fire: Some(3),
            normal: Some(4),
            color: 5,
            rough: 6,
        },
        far: Textures {
            fire: Some(0),
            color: 1,
            rough: 2,
            normal: None,
        },
        fires: &FIRES,
        metal: 1.0,
        holes: false,
        shaded: false,
    },
    Model {
        file: "models/rootstag.glb",
        fast: Clip::Gallop,
        stride: 5.2,
        walk: 1.3,
        clips: &[
            Clip::Die,
            Clip::Gallop,
            Clip::GoreLeft,
            Clip::GoreRight,
            Clip::Idle,
            Clip::Paw,
            Clip::Rear,
            Clip::Tumble,
            Clip::Walk,
        ],
        blows: &[
            (Clip::Rear, 1.6, 0.72),
            (Clip::GoreLeft, 1.3, 0.44),
            (Clip::GoreRight, 1.3, 0.44),
        ],
        lots: &[
            Clip::GoreLeft,
            Clip::GoreLeft,
            Clip::GoreRight,
            Clip::GoreRight,
            Clip::Rear,
        ],
        casts: &[],
        // Better antlers only burn brighter.
        looks: &[[[1, 0]; 4]],
        near: Textures {
            fire: Some(3),
            normal: Some(4),
            color: 5,
            rough: 6,
        },
        far: Textures {
            fire: Some(0),
            color: 1,
            rough: 2,
            normal: None,
        },
        fires: &FIRES,
        metal: 0.0,
        holes: false,
        shaded: false,
    },
    Model {
        file: "models/rootwright.glb",
        fast: Clip::Run,
        stride: 3.0,
        walk: 1.2,
        clips: &[Clip::Die, Clip::Idle, Clip::Run, Clip::Walk, Clip::Work],
        blows: &[],
        lots: &[],
        casts: &[],
        looks: &[[[1, 0]; 4]],
        near: Textures {
            fire: Some(3),
            normal: Some(4),
            color: 5,
            rough: 6,
        },
        far: Textures {
            fire: Some(0),
            color: 1,
            rough: 2,
            normal: None,
        },
        fires: &FIRES,
        metal: 0.0,
        holes: false,
        shaded: false,
    },
    Model {
        file: "models/thornhedge.glb",
        fast: Clip::Run,
        stride: 3.0,
        walk: 1.2,
        clips: &[
            Clip::Die,
            Clip::Down,
            Clip::Idle,
            Clip::Ready,
            Clip::Run,
            Clip::Sweep,
            Clip::Thrust,
            Clip::Tumble,
            Clip::Walk,
        ],
        blows: &[(Clip::Sweep, 1.3, 0.55), (Clip::Thrust, 1.2, 0.5)],
        lots: &[Clip::Thrust, Clip::Thrust, Clip::Sweep],
        casts: &[],
        looks: &[geared(0), geared(8), geared(16), geared(24)],
        near: Textures {
            fire: Some(3),
            normal: Some(4),
            color: 5,
            rough: 6,
        },
        far: Textures {
            fire: Some(0),
            color: 1,
            rough: 2,
            normal: None,
        },
        fires: &FIRES,
        metal: 0.0,
        holes: true,
        shaded: false,
    },
    Model {
        file: "models/weirbow.glb",
        fast: Clip::Run,
        stride: 3.6,
        walk: 1.4,
        clips: &[
            Clip::Die,
            Clip::Down,
            Clip::Idle,
            Clip::Ready,
            Clip::Run,
            Clip::Shoot,
            Clip::Stab,
            Clip::Tumble,
            Clip::Walk,
        ],
        blows: &[(Clip::Shoot, 1.9, 0.95), (Clip::Stab, 1.1, 0.45)],
        lots: &[Clip::Stab],
        casts: &[],
        looks: &[geared(8), geared(16), geared(24), geared(0)],
        near: Textures {
            fire: Some(3),
            normal: Some(4),
            color: 5,
            rough: 6,
        },
        far: Textures {
            fire: Some(0),
            color: 1,
            rough: 2,
            normal: None,
        },
        fires: &EMBERS,
        metal: 1.0,
        holes: false,
        shaded: false,
    },
];

impl Kind {
    fn model(self) -> &'static Model {
        &MODELS[self as usize]
    }

    /// Whether the model shows how someone is run down and gets up again.
    pub fn gets_up(self) -> bool {
        self.model().has(Clip::Down)
    }
}

impl Model {
    /// For a blow: how long it takes, and when it lands.
    fn blow(&self, clip: Clip) -> Option<(f32, f32)> {
        let blow = self.blows.iter().find(|blow| blow.0 == clip)?;
        Some((blow.1, blow.2))
    }

    /// `None` for those who don't fight.
    fn next_blow(&self, id: u32, count: u32, shoots: bool) -> Option<Clip> {
        if shoots && self.has(Clip::Shoot) {
            return Some(Clip::Shoot);
        }
        let lot = dice(id, count) as usize;
        self.lots.get(lot % self.lots.len().max(1)).copied()
    }

    fn has(&self, clip: Clip) -> bool {
        self.clips.contains(&clip)
    }

    /// How long it takes to show the use of an ability.
    fn cast(&self, clip: Clip) -> Option<f32> {
        let cast = self.casts.iter().find(|cast| cast.0 == clip)?;
        Some(cast.1)
    }

    /// Where a clip is in the file.
    fn place(&self, clip: Clip) -> Option<usize> {
        self.clips.iter().position(|&known| known == clip)
    }
}

/// How a hero uses an ability.
fn gesture(effect: Effect) -> Option<Clip> {
    match effect {
        Effect::Call { .. } => Some(Clip::Call),
        Effect::Drill { .. } => Some(Clip::Drill),
        Effect::Grasp { .. } => Some(Clip::Grasp),
        Effect::Horn { .. } => Some(Clip::Horn),
        Effect::Raise { .. } => Some(Clip::Raise),
        _ => None,
    }
}

/// Which mesh of a look shows this.
fn version(gear: Gear) -> usize {
    usize::from(gear.weapon) + 2 * usize::from(gear.armour)
}

pub struct ActorsPlugin;

impl Plugin for ActorsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Actors>()
            .init_resource::<Unread>()
            .add_systems(Startup, read)
            // Once for all matches.
            .add_systems(MakeWorld, load.run_if(run_once))
            .add_systems(Update, add_sizes)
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

/// What all of one kind share.
#[derive(Default)]
struct Shared {
    scene: Handle<WorldAsset>,
    /// As in `Model`.
    looks: Vec<[[Handle<Mesh>; 2]; 4]>,
    graph: Handle<AnimationGraph>,
    /// In the order of the model's clips.
    nodes: Vec<AnimationNodeIndex>,
    /// For each of the model's fires, close by and far away.
    materials: Vec<[Handle<StandardMaterial>; 2]>,
}

/// In the order of `Kind`.
#[derive(Resource, Default)]
pub struct Actors([Shared; MODELS.len()]);

impl Actors {
    /// What to add to a soldier who is one. Their number decides which look they have.
    pub fn body(&self, kind: Kind, id: u32) -> impl Bundle + use<> {
        let actor = Actor {
            kind,
            look: dice(id, LOOKING) as usize % kind.model().looks.len(),
            ..default()
        };
        (WorldAssetRoot(self.0[kind as usize].scene.clone()), actor)
    }
}

/// Textures of the models that haven't been read yet.
#[derive(Resource, Default)]
struct Unread(Vec<Handle<Image>>);

/// One of them, with their mount if they have one. The parts are unknown until the model has been put together.
#[derive(Component, Default)]
pub struct Actor {
    kind: Kind,
    /// Which of the model's looks they have.
    look: usize,
    parts: Option<Parts>,
    clip: Option<Clip>,
    /// Seconds since the clip began.
    since: f32,
    /// How many blows and rests so far, to vary them.
    count: u32,
    speed: f32,
    /// The fire and the version of the mesh that show now.
    shown: Option<(usize, usize)>,
}

#[derive(Clone, Copy)]
struct Parts {
    player: Entity,
    /// Close by, then far away.
    meshes: [Entity; 2],
}

/// Reads the model files, for `load` to find what is in them. Asking for a part of a file
/// that hasn't been read makes Bevy read all of it again, for each part.
fn read(mut awaited: ResMut<Awaited>, assets: Res<AssetServer>) {
    let files = MODELS.iter().map(|model| assets.load::<Gltf>(model.file));
    awaited.0.extend(files.map(Handle::untyped));
}

fn load(
    mut actors: ResMut<Actors>,
    mut unread: ResMut<Unread>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    assets: Res<AssetServer>,
) {
    actors.0 = MODELS.each_ref().map(|model| {
        let file = model.file;
        let textures = model.near.all().chain(model.far.all());
        unread
            .0
            .extend(textures.map(|i| assets.load(GltfAssetLabel::Texture(i).from_asset(file))));
        let mut graph = AnimationGraph::new();
        let clips = (0..model.clips.len())
            .map(|i| assets.load(GltfAssetLabel::Animation(i).from_asset(file)));
        let nodes = graph.add_clips(clips, 1.0, graph.root).collect();
        let mesh =
            |mesh| assets.load(GltfAssetLabel::Primitive { mesh, primitive: 0 }.from_asset(file));
        let mut skins = |fire| {
            [&model.near, &model.far]
                .map(|textures| materials.add(skin(&assets, model, textures, fire)))
        };
        Shared {
            scene: assets.load(GltfAssetLabel::Scene(0).from_asset(file)),
            looks: (model.looks.iter())
                .map(|look| look.map(|pair| pair.map(mesh)))
                .collect(),
            graph: graphs.add(graph),
            nodes,
            materials: model.fires.iter().map(|&fire| skins(fire)).collect(),
        }
    });
}

fn skin(assets: &AssetServer, model: &Model, textures: &Textures, fire: f32) -> StandardMaterial {
    let texture = |i: usize| assets.load(GltfAssetLabel::Texture(i).from_asset(model.file));
    StandardMaterial {
        base_color_texture: Some(texture(textures.color)),
        normal_map_texture: textures.normal.map(texture),
        metallic_roughness_texture: Some(texture(textures.rough)),
        occlusion_texture: model.shaded.then(|| texture(textures.rough)),
        perceptual_roughness: 1.0,
        metallic: model.metal,
        emissive: LinearRgba::rgb(fire, fire, fire),
        emissive_texture: textures.fire.map(texture),
        // Ribs show their insides, and cloth has one side.
        cull_mode: None,
        double_sided: true,
        alpha_mode: if model.holes {
            AlphaMode::Mask(HOLE)
        } else {
            AlphaMode::Opaque
        },
        ..default()
    }
}

/// Adds smaller sizes to textures that have just been read, before they go to the graphics
/// card. The files have only the full size.
fn add_sizes(mut unread: ResMut<Unread>, mut images: ResMut<Assets<Image>>) {
    let mut read = Vec::new();
    unread.0.retain(|handle| {
        let Some(mut image) = images.get_mut(handle) else {
            return true;
        };
        read.push((handle.id(), std::mem::take(&mut *image)));
        false
    });
    if read.is_empty() {
        return;
    }
    ComputeTaskPool::get().scope(|scope| {
        for (_, image) in &mut read {
            scope.spawn(async move { mipmaps::add(image, SMALLEST) });
        }
    });
    for (id, mut image) in read {
        // Nothing else reads them, so only the graphics card needs to keep them.
        image.asset_usage = RenderAssetUsages::RENDER_WORLD;
        if let Some(mut place) = images.get_mut(id) {
            *place = image;
        }
    }
}

/// Finds the parts of a model that has just been put together.
fn wake(
    ready: On<WorldInstanceReady>,
    mut commands: Commands,
    shared: Res<Actors>,
    mut actors: Query<&mut Actor>,
    children: Query<&Children>,
    players: Query<(), With<AnimationPlayer>>,
    meshes: Query<&Mesh3d>,
) {
    let Ok(mut actor) = actors.get_mut(ready.entity) else {
        return;
    };
    let shared = &shared.0[actor.kind as usize];
    let parts: Vec<Entity> = children.iter_descendants(ready.entity).collect();
    let player = parts.iter().copied().find(|&part| players.contains(part));
    let [near, far] = [0, 1].map(|i| {
        let is_it = |&part: &Entity| meshes.get(part).is_ok_and(|m| m.0 == shared.looks[0][0][i]);
        parts.iter().copied().find(is_it)
    });
    let (Some(player), Some(near), Some(far)) = (player, near, far) else {
        error!("{} lacks a skeleton or a mesh", actor.kind.model().file);
        return;
    };
    commands.entity(player).insert((
        AnimationGraphHandle(shared.graph.clone()),
        AnimationTransitions::new(),
    ));
    actor.parts = Some(Parts {
        player,
        meshes: [near, far],
    });
    actor.shown = None;
}

type Players<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut AnimationPlayer,
        &'static mut AnimationTransitions,
    ),
>;

impl Actor {
    /// Goes over to another clip, `from` seconds into it.
    fn play(&mut self, clip: Clip, from: f32, shared: &Actors, players: &mut Players) {
        let Some(parts) = self.parts else { return };
        let Ok((mut player, mut transitions)) = players.get_mut(parts.player) else {
            return;
        };
        let blend = if self.clip.is_some() {
            clip.blend()
        } else {
            0.0
        };
        let Some(place) = self.kind.model().place(clip) else {
            return;
        };
        let node = shared.0[self.kind as usize].nodes[place];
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

/// What to do now, and how far into it to start. `None` to carry on.
fn choose(
    model: &Model,
    clip: Option<Clip>,
    since: f32,
    count: u32,
    drawn: &Drawn,
    speed: f32,
) -> Option<(Clip, f32)> {
    if drawn.down && model.has(Clip::Down) {
        return (clip != Some(Clip::Down)).then_some((Clip::Down, 0.0));
    }
    let used = drawn.used.filter(|&(_, ago)| ago < NEWS);
    let used = used.and_then(|(effect, ago)| Some((gesture(effect)?, ago)));
    if let Some((cast, ago)) = used.filter(|&(cast, _)| model.has(cast) && clip != Some(cast)) {
        return Some((cast, ago));
    }
    if let Some(length) = clip.and_then(|clip| model.cast(clip)) {
        // Someone on their way leaves the end out.
        let share = if speed > STANDING { 0.5 } else { 1.0 };
        if since < length * share {
            return None;
        }
    }
    let blow = clip.and_then(|clip| model.blow(clip));
    // They stay ready for a while after a blow, so as not to put up their arms between two.
    let fighting = drawn.next_blow.is_some()
        || drawn.braced
        || drawn.struck < WARY && (blow.is_some() || clip == Some(Clip::Ready));
    let gait = if speed > GALLOPING {
        model.fast
    } else if speed > STANDING {
        Clip::Walk
    } else if drawn.next_blow.is_some() && model.has(Clip::Work) {
        // A builder's blows are those of their hammer.
        Clip::Work
    } else if fighting && model.has(Clip::Ready) {
        Clip::Ready
    } else {
        Clip::Idle
    };
    let next = model.next_blow(drawn.id, count, drawn.shoots);
    if let Some(next) = next.filter(|_| gait != model.fast) {
        if let Some((length, lands)) = blow {
            // Another can start once this one has landed and mostly ended.
            if since < lands + (length - lands) * 0.6 {
                return None;
            }
        }
        // Wind up in time to land when the simulation strikes.
        let (_, lands) = model.blow(next)?;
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
            let restless = model.has(Clip::Paw)
                && drawn.next_blow.is_none()
                && dice(drawn.id, count).is_multiple_of(3);
            Some((if restless { Clip::Paw } else { Clip::Idle }, 0.0))
        }
        (Some(Clip::Paw), Clip::Idle) if since < 3.2 => None,
        (Some(clip), gait) if clip == gait => None,
        (_, gait) => Some((gait, 0.0)),
    }
}

fn act(
    time: Res<Time>,
    shared: Res<Actors>,
    mut actors: Query<(&mut Actor, &Drawn)>,
    mut players: Players,
) {
    for (mut actor, drawn) in &mut actors {
        let model = actor.kind.model();
        if actor.parts.is_none() {
            continue;
        }
        let seconds = time.delta_secs();
        actor.since += seconds;
        // Evens out the steps of the simulation.
        let share = 1.0 - (-12.0 * seconds).exp();
        actor.speed += (drawn.speed - actor.speed) * share;
        if actor.clip.is_none() {
            // Not all in step.
            let from = (dice(drawn.id, 0) % 400) as f32 / 100.0;
            actor.play(Clip::Idle, from, &shared, &mut players);
        }
        let chosen = choose(
            model,
            actor.clip,
            actor.since,
            actor.count,
            drawn,
            actor.speed,
        );
        if let Some((clip, from)) = chosen {
            if actor.clip == Some(clip) && clip.repeats() {
                actor.since = 0.0;
            } else {
                actor.play(clip, from, &shared, &mut players);
            }
            actor.count += 1;
        }
        // Feet keep to the ground they cover.
        let (clip, stride) = match actor.clip {
            Some(clip) if clip == model.fast => (clip, model.stride),
            Some(clip @ Clip::Walk) => (clip, model.walk),
            _ => continue,
        };
        let playing = actor
            .parts
            .and_then(|parts| players.get_mut(parts.player).ok());
        if let Some((mut player, _)) = playing
            && let Some(place) = model.place(clip)
            && let Some(playing) = player.animation_mut(shared.0[actor.kind as usize].nodes[place])
        {
            playing.set_speed(actor.speed / (stride * drawn.size));
        }
    }
}

fn die(shared: Res<Actors>, mut actors: Query<&mut Actor, Added<Fallen>>, mut players: Players) {
    for mut actor in &mut actors {
        let tumbles = actor.speed > GALLOPING && actor.kind.model().has(Clip::Tumble);
        let clip = if tumbles { Clip::Tumble } else { Clip::Die };
        actor.play(clip, 0.0, &shared, &mut players);
    }
}

/// Shows the mesh for the distance and the gear, and the fire for the state it is in.
fn show(
    shared: Res<Actors>,
    settings: Res<Settings>,
    camera: Single<&Transform, With<Camera3d>>,
    mut actors: Query<(&mut Actor, &Transform, Option<&Drawn>, Option<&Fallen>)>,
    mut meshes: Query<(
        &mut Visibility,
        &mut Mesh3d,
        &mut MeshMaterial3d<StandardMaterial>,
    )>,
) {
    let detailed = settings.quality.soldier_detail as f32;
    for (mut actor, transform, drawn, fallen) in &mut actors {
        let Some(parts) = actor.parts else { continue };
        let is_far = camera.translation.distance(transform.translation) > detailed;
        let last = actor.shown;
        let (fire, version) = match (drawn, fallen) {
            (Some(drawn), _) => {
                let fire = if drawn.gear.weapon { UPGRADED } else { PLAIN };
                (fire, version(drawn.gear))
            }
            (None, Some(fallen)) => {
                let cooled = PLAIN + (fallen.seconds / COOLING) as usize;
                (cooled, last.map_or(0, |(_, version)| version))
            }
            (None, None) => continue,
        };
        let shared = &shared.0[actor.kind as usize];
        let now = (fire.min(shared.materials.len() - 1), version);
        for (i, part) in parts.meshes.into_iter().enumerate() {
            let Ok((mut visibility, mut mesh, mut material)) = meshes.get_mut(part) else {
                continue;
            };
            let wanted = if (i == 1) == is_far {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
            visibility.set_if_neq(wanted);
            if last != Some(now) {
                material.0 = shared.materials[now.0][i].clone();
                let looks = &shared.looks[actor.look][version][i];
                if mesh.0 != *looks {
                    mesh.0 = looks.clone();
                }
            }
        }
        if last != Some(now) {
            actor.shown = Some(now);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use bevy::{
        diagnostic::DiagnosticsStore,
        gltf::GltfPlugin,
        mesh::MeshPlugin,
        render::render_resource::{Extent3d, TextureDimension, TextureFormat},
        world_serialization::WorldSerializationPlugin,
    };

    use cairnhold_sim::{BattalionId, Fx, GameData};
    use serde_json::Value;

    use super::*;

    const KINDS: [Kind; MODELS.len()] = [
        Kind::Bridgeward,
        Kind::Burrcaster,
        Kind::Fordlance,
        Kind::Fordwright,
        Kind::Marshal,
        Kind::Mossbound,
        Kind::Reedguard,
        Kind::Regent,
        Kind::Rootstag,
        Kind::Rootwright,
        Kind::Thornhedge,
        Kind::Weirbow,
    ];

    /// What the file says is in it.
    fn contents(kind: Kind) -> Value {
        let path = format!(
            "{}/assets/{}",
            env!("CARGO_MANIFEST_DIR"),
            kind.model().file
        );
        let bytes = std::fs::read(path).unwrap();
        let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&bytes[20..20 + length]).unwrap()
    }

    fn index(value: &Value) -> usize {
        value.as_u64().unwrap() as usize
    }

    #[test]
    fn textures_are_where_the_game_looks() {
        for kind in KINDS {
            let (file, model) = (contents(kind), kind.model());
            let rough = if model.shaded { "orm" } else { "rough" };
            for (textures, name) in [(&model.near, "Near"), (&model.far, "Far")] {
                for (texture, look) in [
                    (textures.fire, "fire"),
                    (Some(textures.color), "color"),
                    (Some(textures.rough), rough),
                    (textures.normal, "normal"),
                ] {
                    let Some(texture) = texture else { continue };
                    let image = index(&file["textures"][texture]["source"]);
                    let expected = format!("{kind:?}{name}_{look}");
                    assert_eq!(file["images"][image]["name"], expected);
                }
            }
        }
    }

    #[test]
    fn each_file_is_read_once() {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            ImagePlugin::default(),
            MeshPlugin,
            AnimationPlugin,
            WorldSerializationPlugin,
            GltfPlugin::default(),
        ))
        .init_asset::<StandardMaterial>()
        .init_resource::<Actors>()
        .init_resource::<Awaited>()
        .init_resource::<Unread>()
        .init_schedule(MakeWorld)
        .add_systems(Startup, read)
        .add_systems(MakeWorld, load);
        app.finish();
        app.update();
        let assets = app.world().resource::<AssetServer>().clone();
        let files = app.world().resource::<Awaited>().0.clone();
        let started = Instant::now();
        while !files.iter().all(|file| assets.is_loaded(file)) {
            assert!(
                started.elapsed() < Duration::from_secs(60),
                "takes too long"
            );
            std::thread::sleep(Duration::from_millis(5));
            app.update();
        }
        app.world_mut().run_schedule(MakeWorld);
        app.update();
        let counts = app.world().resource::<DiagnosticsStore>();
        let reads = counts.get_measurement(&AssetServer::STARTED_LOAD_COUNT);
        assert_eq!(reads.unwrap().value as usize, MODELS.len());
        // Everything asked for was in them.
        let actors = app.world().resource::<Actors>();
        for shared in &actors.0 {
            assert!(assets.is_loaded(&shared.scene));
            let mut meshes = shared.looks.iter().flatten().flatten();
            assert!(meshes.all(|mesh| assets.is_loaded(mesh)));
        }
        let textures = &app.world().resource::<Unread>().0;
        assert!(textures.iter().all(|texture| assets.is_loaded(texture)));
    }

    #[test]
    fn textures_get_smaller_sizes_once_they_are_read() {
        ComputeTaskPool::get_or_init(Default::default);
        let mut images = Assets::<Image>::default();
        let size = Extent3d {
            width: 512,
            height: 512,
            depth_or_array_layers: 1,
        };
        let read = images.add(Image::new_fill(
            size,
            TextureDimension::D2,
            &[90, 90, 90, 255],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        ));
        let missing = images.reserve_handle();
        let mut app = App::new();
        app.insert_resource(images)
            .insert_resource(Unread(vec![read.clone(), missing.clone()]))
            .add_systems(Update, add_sizes);
        app.update();
        app.update();
        let image = app.world().resource::<Assets<Image>>().get(&read).unwrap();
        // 512, 256 and 128 pixels, and only once.
        assert_eq!(image.texture_descriptor.mip_level_count, 3);
        assert_eq!(image.asset_usage, RenderAssetUsages::RENDER_WORLD);
        assert_eq!(app.world().resource::<Unread>().0, [missing]);
    }

    #[test]
    fn textures_with_holes_are_cut_out() {
        for kind in KINDS {
            let file = contents(kind);
            for material in file["materials"].as_array().unwrap() {
                let cut = material["alphaMode"] == "MASK";
                assert_eq!(cut, kind.model().holes, "{kind:?}");
                if cut {
                    let from = material["alphaCutoff"].as_f64().unwrap() as f32;
                    assert_eq!(from, HOLE, "{kind:?}");
                }
            }
        }
    }

    #[test]
    fn meshes_show_the_gear() {
        for kind in KINDS {
            let file = contents(kind);
            let named = |mesh: usize| file["meshes"][mesh]["name"].as_str().unwrap();
            for (weapon, armour, gear) in [
                (false, false, ""),
                (true, false, "Weapon"),
                (false, true, "Armour"),
                (true, true, "Both"),
            ] {
                let (gear, looks): (_, &[_]) = match kind {
                    Kind::Bridgeward => (gear, &["Key", "Horn", "Rope", "Scarf"]),
                    Kind::Burrcaster => (gear, &["Hood", "Creel", "Knot", "Garland"]),
                    Kind::Fordlance => (gear, &[""]),
                    Kind::Mossbound => (gear, &["Bound", "Blind", "Crowned", "Veiled"]),
                    Kind::Reedguard => (gear, &["Badge", "Band", "Patch", "Rush"]),
                    Kind::Thornhedge => (gear, &["Gate", "Nest", "Ribs", "Shut"]),
                    Kind::Weirbow => (gear, &["Corks", "Duck", "Net", "Coil"]),
                    _ => ("", &[""]),
                };
                assert_eq!(kind.model().looks.len(), looks.len());
                for (look, name) in kind.model().looks.iter().zip(looks) {
                    let [near, far] = look[version(Gear { weapon, armour })];
                    assert_eq!(named(near), format!("{name}Near{gear}"));
                    assert_eq!(named(far), format!("{name}Far{gear}"));
                }
            }
        }
    }

    #[test]
    fn a_model_starts_with_only_the_plain_meshes() {
        for kind in KINDS {
            let file = contents(kind);
            let nodes = file["nodes"].as_array().unwrap();
            let mut shown: Vec<usize> = nodes
                .iter()
                .filter_map(|node| node["children"].as_array())
                .flatten()
                .filter_map(|child| nodes[index(child)]["mesh"].as_u64())
                .map(|mesh| mesh as usize)
                .collect();
            let mut plain = kind.model().looks[0][0];
            shown.sort_unstable();
            plain.sort_unstable();
            assert_eq!(shown, plain, "{kind:?}");
        }
    }

    #[test]
    fn clips_are_in_the_order_of_the_file_and_as_long() {
        for kind in KINDS {
            let (file, model) = (contents(kind), kind.model());
            let animations = file["animations"].as_array().unwrap();
            assert_eq!(animations.len(), model.clips.len());
            for (&clip, animation) in model.clips.iter().zip(animations) {
                let name = animation["name"].as_str().unwrap().replace('_', "");
                assert_eq!(name, format!("{clip:?}").to_lowercase());
                let ends = animation["samplers"].as_array().unwrap().iter().map(|s| {
                    let times = &file["accessors"][index(&s["input"])];
                    times["max"][0].as_f64().unwrap() as f32
                });
                let length = ends.fold(0.0, f32::max);
                if let Some((expected, lands)) = model.blow(clip) {
                    assert!(
                        (length - expected).abs() < 0.01,
                        "{kind:?} {clip:?}: {length}"
                    );
                    assert!(lands < length);
                }
                if let Some(expected) = model.cast(clip) {
                    assert!(
                        (length - expected).abs() < 0.01,
                        "{kind:?} {clip:?}: {length}"
                    );
                }
            }
            for &clip in model.lots {
                assert!(model.place(clip).is_some() && model.blow(clip).is_some());
            }
        }
    }

    #[test]
    fn numbers_match_the_scripts_that_made_the_clips() {
        let number = |n: f32| n.to_string().trim_start_matches('0').to_owned();
        for (kind, script, blow, name) in [
            (
                Kind::Fordlance,
                include_str!("../../../art/fordlance/rig.py"),
                Clip::Thrust,
                "THRUST_HIT",
            ),
            (
                Kind::Rootstag,
                include_str!("../../../art/rootstag/rig.py"),
                Clip::GoreLeft,
                "GORE_HIT",
            ),
        ] {
            let model = kind.model();
            let lands = |clip: Clip| number(model.blow(clip).unwrap().1);
            let (stride, walk) = (number(model.stride), number(model.walk));
            for line in [
                format!("GALLOP, WALK = {stride}, {walk}"),
                format!("REAR_HIT, {name} = {}, {}", lands(Clip::Rear), lands(blow)),
            ] {
                assert!(script.contains(&line), "{kind:?}'s rig.py lacks: {line}");
            }
        }
        for (kind, script) in [
            (
                Kind::Bridgeward,
                include_str!("../../../art/bridgeward/rig.py"),
            ),
            (
                Kind::Burrcaster,
                include_str!("../../../art/burrcaster/rig.py"),
            ),
            (
                Kind::Fordwright,
                include_str!("../../../art/fordwright/rig.py"),
            ),
            (Kind::Marshal, include_str!("../../../art/marshal/rig.py")),
            (
                Kind::Mossbound,
                include_str!("../../../art/mossbound/rig.py"),
            ),
            (
                Kind::Reedguard,
                include_str!("../../../art/reedguard/rig.py"),
            ),
            (Kind::Regent, include_str!("../../../art/regent/rig.py")),
            (
                Kind::Rootwright,
                include_str!("../../../art/rootwright/rig.py"),
            ),
            (
                Kind::Thornhedge,
                include_str!("../../../art/thornhedge/rig.py"),
            ),
            (Kind::Weirbow, include_str!("../../../art/weirbow/rig.py")),
        ] {
            let model = kind.model();
            let line = format!("RUN, WALK = {:?}, {:?}", model.stride, model.walk);
            assert!(script.contains(&line), "{kind:?}'s rig.py lacks: {line}");
        }
        for (kind, script) in [
            (
                Kind::Bridgeward,
                include_str!("../../../art/bridgeward/rig.py"),
            ),
            (
                Kind::Burrcaster,
                include_str!("../../../art/burrcaster/rig.py"),
            ),
            (Kind::Marshal, include_str!("../../../art/marshal/rig.py")),
            (
                Kind::Mossbound,
                include_str!("../../../art/mossbound/rig.py"),
            ),
            (
                Kind::Reedguard,
                include_str!("../../../art/reedguard/rig.py"),
            ),
            (Kind::Regent, include_str!("../../../art/regent/rig.py")),
            (
                Kind::Thornhedge,
                include_str!("../../../art/thornhedge/rig.py"),
            ),
            (Kind::Weirbow, include_str!("../../../art/weirbow/rig.py")),
        ] {
            for &(clip, length, lands) in kind.model().blows {
                let name = format!("{clip:?}").to_uppercase();
                let line = format!("{name}, {name}_HIT = {length:?}, {lands:?}");
                assert!(script.contains(&line), "{kind:?}'s rig.py lacks: {line}");
            }
        }
    }

    #[test]
    fn far_away_has_under_half_the_triangles() {
        for kind in KINDS {
            let file = contents(kind);
            for &pair in kind.model().looks.iter().flatten() {
                let [near, far] = pair.map(|mesh| {
                    let indices = index(&file["meshes"][mesh]["primitives"][0]["indices"]);
                    file["accessors"][indices]["count"].as_u64().unwrap() / 3
                });
                assert!(far * 2 < near, "{kind:?}: {far} of {near}");
                // There are only ever a few builders, and one of each hero, but hundreds on foot.
                // Thornhedge are few to a battalion, and all stems.
                let most = match kind {
                    Kind::Bridgeward
                    | Kind::Burrcaster
                    | Kind::Mossbound
                    | Kind::Reedguard
                    | Kind::Weirbow => 4_000,
                    Kind::Marshal | Kind::Regent => 16_000,
                    Kind::Fordwright | Kind::Rootwright | Kind::Thornhedge => 12_000,
                    Kind::Fordlance | Kind::Rootstag => 10_000,
                };
                assert!(near <= most, "{kind:?}: {near}");
            }
        }
    }

    fn drawn(struck: f32, next_blow: Option<f32>) -> Drawn {
        Drawn::for_test(7, BattalionId(0), struck, next_blow)
    }

    #[test]
    fn a_blow_lands_when_the_simulation_strikes() {
        for model in MODELS.iter().filter(|model| !model.lots.is_empty()) {
            for count in 0..20 {
                let blow = model.next_blow(7, count, false).unwrap();
                let (_, lands) = model.blow(blow).unwrap();
                // Not yet.
                let early = drawn(1.0, Some(lands + 0.1));
                let chosen = choose(model, Some(Clip::Idle), 1.0, count, &early, 0.0);
                assert!(chosen.is_none_or(|(clip, _)| clip == Clip::Ready));
                // Late by a little: starts as far in.
                let now = drawn(1.0, Some(lands - 0.05));
                let (clip, from) = choose(model, Some(Clip::Idle), 1.0, count, &now, 0.0).unwrap();
                assert_eq!(clip, blow);
                assert!((lands - from - (lands - 0.05)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn an_archer_shoots_from_afar_and_stabs_up_close() {
        let model = Kind::Weirbow.model();
        let (length, lands) = model.blow(Clip::Shoot).unwrap();
        let mut archer = drawn(1.0, Some(lands - 0.05));
        archer.shoots = true;
        let choose = |clip, since, archer: &Drawn| choose(model, Some(clip), since, 0, archer, 0.0);
        // The arrow leaves the bow when the simulation shoots.
        let (clip, from) = choose(Clip::Ready, 1.0, &archer).unwrap();
        assert_eq!(clip, Clip::Shoot);
        assert!((from - 0.05).abs() < 1e-5);
        // The next arrow is on the string before the next shot, however soon that comes.
        let data = GameData::builtin().unwrap();
        let ranged = data.battalions["weirbow"].ranged.unwrap();
        let every = ranged.every.to_f32();
        assert!(length < every, "{length} s, but a shot each {every} s");
        archer.next_blow = Some(lands - 0.01);
        let (clip, _) = choose(Clip::Shoot, every - 0.01, &archer).unwrap();
        assert_eq!(clip, Clip::Shoot);
        // Between two shots the arrow stays on the string.
        archer.next_blow = Some(lands + 0.3);
        assert_eq!(
            choose(Clip::Shoot, length, &archer),
            Some((Clip::Ready, 0.0))
        );
        // There is no time for that once someone is upon them.
        archer.shoots = false;
        archer.next_blow = Some(0.2);
        assert_eq!(choose(Clip::Ready, 1.0, &archer).unwrap().0, Clip::Stab);
        // Others never shoot.
        assert_ne!(
            Kind::Bridgeward.model().next_blow(7, 0, true),
            Some(Clip::Shoot)
        );
    }

    #[test]
    fn a_slinger_throws_from_afar_and_strikes_up_close() {
        let model = Kind::Burrcaster.model();
        let (length, lands) = model.blow(Clip::Shoot).unwrap();
        let mut slinger = drawn(1.0, Some(lands - 0.05));
        slinger.shoots = true;
        let choose =
            |clip, since, slinger: &Drawn| choose(model, Some(clip), since, 0, slinger, 0.0);
        // The burr leaves the sling when the simulation shoots.
        let (clip, from) = choose(Clip::Ready, 1.0, &slinger).unwrap();
        assert_eq!(clip, Clip::Shoot);
        assert!((from - 0.05).abs() < 1e-5);
        // The next burr is in the sling before the next throw.
        let data = GameData::builtin().unwrap();
        let stats = &data.battalions["burrcaster"];
        let every = stats.ranged.unwrap().every.to_f32();
        assert!(length < every, "{length} s, but a throw each {every} s");
        // Up close they swing it at whoever is there.
        slinger.shoots = false;
        slinger.next_blow = Some(0.2);
        assert_eq!(choose(Clip::Ready, 1.0, &slinger).unwrap().0, Clip::Strike);
    }

    #[test]
    fn someone_run_down_falls_and_gets_up() {
        let model = Kind::Mossbound.model();
        let mut under = drawn(1.0, Some(0.2));
        under.down = true;
        let choose = |clip, since, drawn: &Drawn| choose(model, Some(clip), since, 0, drawn, 0.0);
        // Whatever they were doing, and only once.
        for clip in [Clip::Idle, Clip::Run, Clip::Strike] {
            assert_eq!(choose(clip, 0.1, &under), Some((Clip::Down, 0.0)));
        }
        assert_eq!(choose(Clip::Down, 0.5, &under), None);
        // Back on their feet, they fight on.
        let up = drawn(1.0, Some(0.6));
        assert_eq!(choose(Clip::Down, 1.0, &up), Some((Clip::Ready, 0.0)));
        // Those without the clip carry on.
        let stag = Kind::Rootstag.model();
        assert_ne!(
            super::choose(stag, Some(Clip::Idle), 1.0, 0, &under, 0.0).map(|(clip, _)| clip),
            Some(Clip::Down)
        );
    }

    #[test]
    fn a_battalion_has_every_look() {
        let actors = Actors::default();
        let mut world = World::new();
        // Soldiers of a battalion have numbers in a row.
        for first in [0, 20, 1_000] {
            let mut seen = [0; 4];
            for id in first..first + 20 {
                let soldier = world.spawn(actors.body(Kind::Mossbound, id)).id();
                seen[world.get::<Actor>(soldier).unwrap().look] += 1;
            }
            assert!(seen.iter().all(|&count| count >= 2), "{seen:?}");
        }
    }

    #[test]
    fn finishes_a_blow_before_resting() {
        let after = drawn(0.3, Some(1.9));
        for (kind, blow, rest) in [
            (Kind::Rootstag, Clip::GoreLeft, Clip::Idle),
            (Kind::Fordlance, Clip::Thrust, Clip::Ready),
        ] {
            let choose = |since| choose(kind.model(), Some(blow), since, 3, &after, 0.0);
            assert_eq!(choose(0.72), None);
            assert_eq!(choose(1.31), Some((rest, 0.0)));
        }
    }

    #[test]
    fn pikes_stay_down_while_riders_are_near() {
        let model = Kind::Reedguard.model();
        let mut soldier = drawn(100.0, None);
        soldier.braced = true;
        let choose =
            |clip, soldier: &Drawn, speed| choose(model, Some(clip), 9.0, 0, soldier, speed);
        assert_eq!(choose(Clip::Idle, &soldier, 0.0), Some((Clip::Ready, 0.0)));
        assert_eq!(choose(Clip::Ready, &soldier, 0.0), None);
        soldier.braced = false;
        assert_eq!(choose(Clip::Ready, &soldier, 0.0), Some((Clip::Idle, 0.0)));
    }

    #[test]
    fn a_lance_stays_down_between_blows_and_goes_up_after_the_fight() {
        let model = Kind::Fordlance.model();
        let choose = |clip, drawn: &Drawn| choose(model, Some(clip), 5.0, 0, drawn, 0.0);
        let between = drawn(1.0, None);
        assert_eq!(choose(Clip::Ready, &between), None);
        let after = drawn(WARY + 0.1, None);
        assert_eq!(choose(Clip::Ready, &after), Some((Clip::Idle, 0.0)));
        let met = drawn(9.0, Some(1.4));
        assert_eq!(choose(Clip::Idle, &met), Some((Clip::Ready, 0.0)));
        // Someone who has just arrived hasn't fought.
        assert_ne!(choose(Clip::Idle, &between), Some((Clip::Ready, 0.0)));
    }

    #[test]
    fn goes_by_speed() {
        let calm = drawn(9.0, None);
        for model in &MODELS {
            let choose = |clip, speed| choose(model, Some(clip), 1.0, 0, &calm, speed);
            assert_eq!(choose(Clip::Idle, 10.0), Some((model.fast, 0.0)));
            assert_eq!(choose(model.fast, 10.0), None);
            assert_eq!(choose(model.fast, 1.5), Some((Clip::Walk, 0.0)));
            assert_eq!(choose(Clip::Walk, 0.0), Some((Clip::Idle, 0.0)));
        }
    }

    #[test]
    fn a_builder_hammers_while_at_work_and_only_there() {
        let calm = drawn(0.5, None);
        for kind in [Kind::Fordwright, Kind::Rootwright] {
            let choose =
                |clip, speed, drawn: &Drawn| choose(kind.model(), Some(clip), 5.0, 0, drawn, speed);
            // At any time between two blows, and as one lands.
            for (struck, wait) in [(0.0, 1.0), (0.5, 0.5), (0.95, 0.05)] {
                let busy = drawn(struck, Some(wait));
                assert_eq!(choose(Clip::Idle, 0.0, &busy), Some((Clip::Work, 0.0)));
                assert_eq!(choose(Clip::Work, 0.0, &busy), None);
            }
            assert_eq!(choose(Clip::Work, 0.0, &calm), Some((Clip::Idle, 0.0)));
            assert_eq!(choose(Clip::Work, 6.0, &calm), Some((Clip::Run, 0.0)));
        }
    }

    #[test]
    fn a_hero_shows_the_ability_they_used() {
        let (range, damage, seconds) = (Fx::ZERO, Fx::ZERO, Fx::ZERO);
        let grasp = Effect::Grasp {
            range,
            damage,
            seconds,
        };
        let used = |ago| {
            let mut drawn = drawn(9.0, None);
            drawn.used = Some((grasp, ago));
            drawn
        };
        let choose = |clip, since, speed, drawn: &Drawn| {
            choose(Kind::Regent.model(), Some(clip), since, 0, drawn, speed)
        };
        // Whatever they are doing, and as far into it as it is late.
        for clip in [Clip::Idle, Clip::Run, Clip::Strike, Clip::Call] {
            assert_eq!(
                choose(clip, 0.1, 0.0, &used(0.05)),
                Some((Clip::Grasp, 0.05))
            );
        }
        // To the end, but only half of it on the way somewhere.
        assert_eq!(choose(Clip::Grasp, 0.1, 0.0, &used(0.1)), None);
        assert_eq!(choose(Clip::Grasp, 1.7, 0.0, &used(1.7)), None);
        assert_eq!(
            choose(Clip::Grasp, 1.9, 0.0, &used(1.9)),
            Some((Clip::Idle, 0.0))
        );
        assert_eq!(choose(Clip::Grasp, 0.8, 5.5, &used(0.8)), None);
        assert_eq!(
            choose(Clip::Grasp, 1.0, 5.5, &used(1.0)),
            Some((Clip::Run, 0.0))
        );
        // Those who come into sight later don't do it again.
        assert_eq!(
            choose(Clip::Walk, 1.0, 0.0, &used(2.0)),
            Some((Clip::Idle, 0.0))
        );
        // Nobody else has a way to show it.
        let rider = super::choose(
            Kind::Rootstag.model(),
            Some(Clip::Walk),
            1.0,
            0,
            &used(0.0),
            0.0,
        );
        assert_eq!(rider, Some((Clip::Idle, 0.0)));
    }

    #[test]
    fn each_ability_that_a_hero_uses_shows() {
        let data = GameData::builtin().unwrap();
        for (unit, kind) in [
            ("aldric_fenn", Kind::Marshal),
            ("antler_regent", Kind::Regent),
        ] {
            let hero = data.battalions[unit].hero.as_ref().unwrap();
            for ability in hero.abilities.iter().filter(|a| a.does.is_used()) {
                let clip = gesture(ability.does);
                let seconds = clip.and_then(|clip| kind.model().cast(clip));
                assert!(seconds.is_some(), "{unit}: {}", ability.name);
            }
        }
    }

    #[test]
    fn only_those_who_can_are_restless() {
        let calm = drawn(9.0, None);
        for model in &MODELS {
            for count in 0..20 {
                let chosen = choose(model, Some(Clip::Idle), 4.1, count, &calm, 0.0);
                assert!(chosen.is_some_and(|(clip, _)| model.has(clip)));
            }
        }
    }
}
