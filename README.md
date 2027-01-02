# Cairnhold

An original fantasy real-time strategy game, written in Rust with Bevy.

Five powers fight over a river country. The river can flood and freeze during a
match, opening and closing the routes across it, and each faction wants it in a
different state.

- **The Valemark:** a river kingdom of ivory stone and teal banners.
- **The Hollow Court:** an antlered host of moss and bone, risen from the old
  barrows.
- **The Saltborn Fleet:** raiders from the river mouth who live on their barges.
  Fast and fragile, and strongest when the river floods.
- **The Kilnfolk:** clay-and-fire builders from the highlands. Slow, with the
  best walls and siege engines.
- **The Rime Wardens:** nomads who follow the ice. Heavy beasts and cavalry,
  strongest when the river freezes.

The Valemark and the Hollow Court are being built first. The other three are
planned.

The world, factions, units, maps, art and music are made for this game.

Work is tracked in this repository's issues, one epic per milestone.

## Set up

You need [rustup](https://rustup.rs) and [Task](https://taskfile.dev/installation/)
(`brew install go-task` on a Mac). rustup installs the right Rust version by
itself, from `rust-toolchain.toml`.

On Linux, Bevy also needs some system libraries: see the install step in
`.github/workflows/ci.yml`.

```sh
git clone git@github.com:danielfoord/cairnhold.git
cd cairnhold
task run
```

This opens the title screen. New match has the sides, the map, how well the computer
player plays, and the house rules. It gets no help at any level, and only decides better.

To start a match at once, name anything about it: `task run -- --level hard`,
`--map highland` or `--side court`.

The first build compiles Bevy, which takes several minutes and about 2 GB of
disk. Later builds take seconds.

## Commands

- `task run`: start the game. `task run -- --screenshot shot.png` saves a
  picture of the window and quits.
  `--view 96,96,30,45` starts the camera at a place, in metres and degrees.
- `task headless -- data/scenarios/skirmish.ron --seed 3`: play a battle without a
  window and write the result as JSON. `--out FILE` writes it to a file.
- `task headless -- --skirmish 10`: have two computer players play for ten minutes, and
  show how they grow and who wins. `--seed 3` picks another valley.
- `task headless -- --matches 10`: play ten whole matches for each pairing of factions,
  and count who wins.
- `task headless -- --levels 3`: the same between the levels of computer players.
  Whole matches take `--map highland` too.
- `--morale` and `--floods`, for `task run --` and whole matches: battalions who lose too
  many run away for a while, and the river floods and freezes. BFME2 has neither, so
  matches don't either without these.
- `task bench`: measure frame and tick times with 1,000 marching soldiers.
- `task bench:all`: the same, with each graphics preset.
- `task run -- --quality low`: play with a graphics preset: `low`, `medium` or `high`.
- `task fmt`: format the code.
- `task ci`: run every check that GitHub Actions runs.

## Controls

The keys are those at first. Settings, Controls changes them.

- Pan: WASD, arrow keys, or the pointer at the window's edge
- Small map: click or drag to move the view, right click to send the selection
- Zoom: scroll
- Rotate: Q and E, or drag with the middle mouse button
- Select: click, or drag a box. Shift adds or takes out. Escape clears.
- Builders: B selects the next one with nothing to do. A match starts with two, and the
  fortress trains more. Right click a building with one selected to repair it, or to go
  on with it if its builder has left. Nobody can help another. After five seconds with
  nothing to do they repair what is near
- Repair a wall: click the damaged piece, then Repair
- Better halls: click one, then Raise to level 2. Some battalions and research need it
- Sell: click a building, then Sell, for half its price. One that isn't finished gives all
  of it back
- Attack: right click an enemy or an enemy building
- Move: right click. Drag to choose which way to face.
- Menu: F10, Escape when nothing is selected, or the button in the corner. The match waits,
  and the settings are there
- Saves: in the same menu. The game also saves by itself each minute, and when you leave or
  close it. Continue on the title screen goes on from there. A save holds your orders, and
  loading one plays the match again up to that point, so it only works in the version that
  made it. Saves are in `saves`, beside the settings
- Replays: the last 50 matches that were played to their end are on the title screen, and in
  `replays`, beside the settings. While watching, Space stops and goes on, and a click on
  the bar goes to that time
- Attack-move: right click with Alt, to fight whatever is on the way
- Stances: Z to hold, X to defend, C to pursue
- V changes between blades and bows, for those who carry both
- Build: select a builder, pick from the list at the bottom right, then click. They walk
  there, and the building goes up while they are at it. R turns the building, Shift places
  another, and Escape or a right click cancels. Walls, gates and stairs need no builder.
- Walls: pick Wall from the same list, then drag from one end to the other
- Gates: pick Gate, then click a wall. Click a gate to lock it
- The river, in matches with `--floods`: the line at the top tells when the fords flood
  and when the river freezes. Get off the ice before it breaks
- Soldiers on walls: build Stairs against the wall, then right click its top
- Train: click a building, then pick from the list at the bottom right. Right click
  the ground or a battalion to say where new ones go.
- Upgrades: research them in a Hammer Mill, then select battalions and buy them at the
  bottom right
- Powers: P opens the list. Click one to choose it, click it again to aim, then click
  the ground
- Toll Posts: keep a battalion beside one until the ring is full. It pays its owner
- Groups: Ctrl or Cmd with a number saves one, the number selects it

## Layout

- `crates/sim`: the rules of the game. Deterministic, and doesn't use Bevy.
- `crates/ai`: computer players. They see and command what a player does.
- `crates/game`: the window: rendering, input and interface.
- `crates/headless`: plays battles from `data/scenarios` without a window.
- `crates/game/assets`: models and pictures that the game loads.
- `art`: Blender scripts that make them.

## Models

The Bridgeward, the Reedguard, the Weirbow, the Fordlance, the Fordwright, the Marshal,
the Antler Regent, the Mossbound, the Thornhedge, the Burrcaster, the Rootstag and the
Rootwright come from high-detail Blender models of one to three and a half million triangles, also used for
promotional pictures. Those files are the source of truth. They aren't here, because they
are over GitHub's size limit: ask the repository owner for them. `build.py` in each one's
folder in `art` made its first version, with no outside assets, and `render.py` takes its
pictures. What the scripts share is in `art` itself.

New models are made with the two prompts in [art/prompts.md](art/prompts.md).

Each `rig.py` has a skeleton and its animations, for any level of detail. The game plays
walks, runs and gallops by the metres covered, and starts a blow early enough to land
when the simulation strikes. Those numbers are in `crates/game/src/actors.rs` too, and a
test compares them.

After changing a model or an animation, make the game's version again with Blender 5.3
on a Mac, here for the Fordlance:

```sh
blender -b fordlance.blend -P art/fordlance/derive.py -- \
  "$PWD/crates/game/assets/models/fordlance.glb"
```

The Marshal and the Burrcaster are made by two scripts each, and nothing else. `source.py`
builds the whole high-detail model, and `export.py` the game's version from that, with what
they share in `art/marshal/lower.py`. Here for the Marshal:

```sh
blender -b -P art/marshal/source.py -- marshal.blend
blender -b marshal.blend -P art/marshal/export.py -- \
  "$PWD/crates/game/assets/models/marshal.glb"
```

Both bodies and faces, with the Marshal's eyes and teeth, start from the base mesh of
[MPFB 2](https://static.makehumancommunity.org/mpfb.html) 2.0.18, the MakeHuman add-on for
Blender, which `source.py` needs. The base mesh and its shapes are in the public domain
([CC0](https://creativecommons.org/publicdomain/zero/1.0/)). The add-on itself is GPL 3 and
isn't part of this game. Everything else about them was made for it: armour, helm, feathers,
hair, cloth, horn, sword, leaves, burrs, basket, sling, bark, textures and animations.

## Interface

`crates/game/src/look.rs` has the fonts, colours, frames and buttons that every screen is
made of. The frames were modelled and rendered in Blender for this game, with no outside
assets. Those renders are kept with the high-detail models; `art/interface/cut.py` makes
the small pictures in `crates/game/assets/interface` from them.

The pictures on buttons are renders of the game's own models and of tools and signs
modelled for them, over painted backgrounds. They are in `crates/game/assets/interface/icons`,
each named after what it is for.

To see the interface without opening a window:

```sh
task run -- --screenshot town.png --interface --size 3840x2160 --town
```

`--point 881,725` leaves the pointer over a button, `--click` presses one first, and
`--title`, `--settings`, `--loading` and `--ending` show those screens. `--records
FOLDER` keeps saves and replays elsewhere. `--side court` plays the Hollow Court.

The logo, colours, fonts and crests are in the [brand guide](art/brand/README.md).

Working rules are in [AGENTS.md](AGENTS.md).
