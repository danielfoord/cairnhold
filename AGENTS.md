# Working on Cairnhold

For people and coding agents. Setup and commands are in [README.md](README.md).

## Original work only

Cairnhold shares a genre with other strategy games, not their content. Names,
units, stats, abilities, maps, models, interface, sound and music are made for
this game. Don't copy any of them, or their data, from another game, book or
film. Record the source and licence of any asset you didn't make.

## The simulation

`crates/sim` must give the same state for the same seed and commands, on every
machine. Replays and multiplayer depend on it. In that crate:

- No Bevy, rendering, input, files or clock.
- No floating-point numbers in state. Use fixed-point.
- No randomness except the match's own seeded generator.
- No iteration over `HashMap` or `HashSet`: the order varies.

`crates/game` reads the simulation and sends it commands. It never changes
simulation state directly.

## Changes

- Work is tracked in GitHub issues: one epic per milestone, tasks as
  sub-issues. Move an issue to In Progress on the board when you start it.
- One pull request per task, from a branch in its own worktree.
- Titles follow Conventional Commits: `feat(sim): add battalion morale`. Put
  `Closes #N` in the body, not the title.
- Run `CI=true task ci` before pushing. Add new checks to `Taskfile.yml`, not to
  the workflow.
- Show that the change works: name the tests for rules, add screenshots for
  anything visible.
- The repository owner merges. Agents never merge or turn on auto-merge.

Worktrees can share one build directory, which saves 2 GB each:
`export CARGO_TARGET_DIR=/path/to/shared/target`.
