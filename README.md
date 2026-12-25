# Cairnhold

An original fantasy real-time strategy game, written in Rust with Bevy.

Two powers fight over a flooded river country: the Valemark, a kingdom of
ivory stone and teal banners, and the Hollow Court, an antlered host of moss
and bone risen from the old barrows. Rivers flood and freeze during a match,
opening and closing the routes between them.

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

The first build compiles Bevy, which takes several minutes and about 2 GB of
disk. Later builds take seconds.

## Commands

- `task run`: start the game. `task run -- --screenshot shot.png` saves a
  picture of the window and quits.
  `--view 96,96,30,45` starts the camera at a place, in metres and degrees.
- `task headless`: run a match in the terminal.
  `task headless -- --seed 3 --ticks 100` sets the seed and length.
- `task bench`: measure frame and tick times with 1,000 marching soldiers.
- `task fmt`: format the code.
- `task ci`: run every check that GitHub Actions runs.

## Controls

- Pan: WASD, arrow keys, or the pointer at the window's edge
- Zoom: scroll
- Rotate: Q and E, or drag with the middle mouse button
- Select: click, or drag a box. Shift adds or takes out. Escape clears.
- Move: right click. Drag to choose which way to face.
- Groups: Ctrl or Cmd with a number saves one, the number selects it

## Layout

- `crates/sim`: the rules of the game. Deterministic, and doesn't use Bevy.
- `crates/game`: the window: rendering, input and interface.
- `crates/headless`: runs matches without a window.

Working rules are in [AGENTS.md](AGENTS.md).
