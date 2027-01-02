# Prompts for new models

New models are made with these two prompts, in this order. The prompts are kept word for
word. Fill in what is in brackets.

## 1. Source model script (quality first, no triangle budget)

> Write a Blender [version] Python script that builds a high-detail human source model from an MPFB base mesh: [age, sex, build, ethnicity]. Keep modifiers live and unapplied: Multires for sculpt detail, with the base level as clean, animation-ready quads. Use non-overlapping UVs, with separate head, body, eye, teeth and hair objects. Organise into collections named SOURCE_HIGH, GAME_LOW, HAIR and RIG. Use real-world scale in metres, with an A-pose. Make the script safe to re-run.

## 2. Game export script (never touches the source)

> Write a second script that duplicates SOURCE_HIGH into GAME_LOW without modifying the original. Reduce to [X]k triangles, bake normal, AO and thickness from high to low using a cage, and pack ORM. Generate LODs, limit to 4 bone influences, and export as GLB. Report triangle counts and any non-manifold geometry or unweighted vertices.

## What to fill in

- `[version]`: 5.3, as in [README.md](../README.md#models).
- `[X]`: the limit for that kind of unit in the test `far_away_has_under_half_the_triangles`
  in `crates/game/src/actors.rs`. So far 4 for foot soldiers, 10 to 12 for riders, builders
  and large soldiers, and 16 for heroes.
- `[age, sex, build, ethnicity]`: from the look that the repository owner chose.
