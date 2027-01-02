# Balance

The numbers in `data/battalions.ron` and `data/damage.ron` are those of units in
*The Battle for Middle-earth II*, version 1.06. Names, looks and everything else are ours.

| Unit | Numbers from |
| --- | --- |
| Bridgeward | Gondor Soldiers |
| Reedguard | Tower Guard |
| Weirbow | Gondor Archers |
| Fordlance | Gondor Knights |
| Mossbound | Goblin Warriors |
| Thornhedge | Half-troll Marauders |
| Burrcaster | Goblin Archers |
| Rootstag | Spider Riders |
| Oak Ram | Isengard Battering Ram |
| Spanbreaker | Gondor Trebuchet |
| Stonebough | Mountain Giant |
| Marshal Aldric Fenn | Boromir |
| The Antler Regent | Goblin King |

## Source

The rules files of version 1.06, the last official patch, as kept in
[ValheruGR/BFME2](https://github.com/ValheruGR/BFME2) (`1.06/data/ini`, commit
`b19965c`). A file that the patch doesn't have is the one in `1.00`. Seven files of
1.00 are the same in
[a second copy](https://github.com/MetaIdea/sage-ini-xml-source-code). There was no
second copy of 1.06 to compare with.

`crates/sim/tests/source.rs` has the source's numbers for every battalion, hero, most
buildings and all armour, and fails if ours differ. Change it only when the source says so.

## How they were converted

- 10 of its units of distance are 1 metre. Speeds follow from that.
- Seconds between blows are its delay before a blow plus the longer of the swing and the
  delay after it. Of a random reload we take the middle.
- Slash, specialist, pierce, crush, cavalry, ranged cavalry and siege damage are our
  Blade, Pike, Arrow, Crush, Rider, RiderArrow and Siege. Each unit has its own armour, as there.
- "Crush revenge", what a rider takes for riding someone down, is `revenge`.
- Shots hit the soldier they were aimed at, as there.
- Rocks harm all enemies within 2 m, and walls within 10 m, or 7 m for a Stonebough's.
  Theirs hit walls and what stands on them a second time, which ours don't.
- Flames do a quarter of their damage to all but buildings.
- Mossbound do 55% to buildings. Better blades do 200% to soldiers on foot, and 150% or,
  for pikes, 75% to heroes. Those of riders do 200% to buildings instead.
- Rootstags start with blades, and change to bows and back when told to.
- Mossbound can put poison on their blades for 20 seconds, once a minute: 6 a second for
  15 seconds after a blow, or 30 with better blades, and a reach of 3 m.
- Burrcasters can shoot one volley of poison at an enemy, every 45 seconds, from up to
  50 m: their usual damage, but no flames, and 4 a second for 7.5 seconds. They take aim
  for a second and do nothing else for two. That the 50 m are between the middles of the
  battalions is how we read it.
- Rootstags with Thorn Venom leave 6 a second for 7.5 seconds in those they strike and in
  their friends within 1.15 m. Their blades then don't do more to buildings, even with
  Flint Edges. It looks like a mistake there, and we keep it.
- The health of a ram and a trebuchet is shared out among the crew: 10 and 4 of them.

- From behind, blades and pikes do 50% more (`FlankingBonus`), and armour lets 33%, 50% or
  75% more through (`FlankedPenalty`). Bows have only the second. Riders who run someone
  down from behind do 200% more, or 350% for Rootstags, instead of 50%. "Behind" is the quarter
  at the back, or the half for Reedguard (`FrontAngle`). The sides take no more.
- 100 Mossbound and Burrcasters of one player within 16 m of a battalion of them do 150%
  damage and walk at 125% speed, and so do others of these within 16 m of that battalion
  (`LargeGroupBonusUpdate`). It is looked at once a second.

## What is ours

- With fewer of its crew left, an engine is slower. When the last falls, it is lost.
- The Valemark has rams, though the men there have none, and builds them and
  Spanbreakers at the Hammer Mill.
- Morale and rout. It has nothing like them, so matches only have them with `--morale`.
- The time a charge takes to build up doesn't use its numbers yet.
- The files don't say how the two numbers for blows from behind go together. We multiply
  them. We leave out `FlankedDelay`, as we don't know what it does.
- A group sent somewhere stands in rows, three or more battalions wide. How theirs line up
  is not in the files.
- Melee reach of units without pikes is 2 m instead of 1.15 m, because our
  soldiers don't press as close together.
- A volley of poison can't be aimed at a building, which poison doesn't harm.
- Rocks do half at the edge of their range, and knock down those within 2 m.
- What those run down do back is of the same kind as their blows.

Theirs also have these, and ours don't yet:

- Other formations, such as the porcupine.

`task headless -- --matchups 20` fights every pair and whole armies of the same
cost.

## Buildings

Cost, build time and health come from these buildings in the same files:

| Ours | From | Cost | Seconds | Health |
| --- | --- | ---: | ---: | ---: |
| Bridgehold | Men fortress | 5000 | 120 | 7500 |
| Millstead | Gondor farm | 300 | 22 | 2000 |
| Muster Hall | Gondor barracks | 300 | 30 | 3000 |
| Weir Range | Gondor archery range | 300 | 30 | 3000 |
| Ford Stables | Gondor stable | 600 | 45 | 3000 |
| Hammer Mill | Gondor forge | 1500 | 90 | 1500 |
| Heartwood | Goblin fortress | 5000 | 120 | 7500 |
| Rootdelve | Goblin mine shaft | 300 | 15 | 1000 |
| Moss Warren | Goblin cave | 400 | 30 | 1500 |
| Thorn Hollow | Goblin fissure | 400 | 30 | 1500 |
| Stag Ring | Goblin spider pit | 600 | 35 | 1500 |
| Ember Hoard | Goblin treasure trove | 1000 | 45 | 1500 |

Players start with 1,500. A Millstead or a Rootdelve claims the land within 30 m and
pays 25 every 6 seconds if it gets all of it, or less in proportion. Other buildings
claim 5 m. A fortress pays 25 every 6 seconds too, whatever its land is like.

Farms pay less when a player has more than three. All of them get this percentage
(`ResourceModifierValues`; that it is for all of them and not for each new one is how we
read it, as the total then always grows):

| Farms | 1 to 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 or more |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Percent | 100 | 95 | 90 | 85 | 80 | 75 | 71 | 68 | 66 |

All of these are theirs. Nothing is built within 3 m of the edge of the map, as there,
except walls, which could otherwise not close anything off.

## Builders

A Fordwright is the men's Porter and a Rootwright that of the goblins. They have the same
numbers: 500, 30 seconds, no command points, 500 health, 6 m a second and 10 m of sight.
Their armour is `PorterArmor`, a player with a tithe gets 125 for one, and who brings one
down learns 10. They have no weapon and gain no ranks.

- A match starts with two for each player, 13 m and 20 m in front of the fortress, or 12 m
  and 21.5 m for the goblins (`StartingUnitOffset`; that it is the front is how we read
  it). The fortress trains more.
- Repairs add 2% a second and are free. After 5 seconds with nothing to do, a builder
  repairs the nearest damaged building within 15 m.
- Riders can't run one down, as a Porter's `CrushableLevel` isn't below their
  `CrusherLevel`.

How they work isn't in those files. It is from the code that the publisher released for
the same engine, in Command & Conquer Generals: Zero Hour (`DozerAIUpdate.cpp` and
`ActionManager.cpp`). BFME2 may have changed some of it:

- A building is paid for and stands there, with 1 health, as soon as it is ordered. It goes
  up, and gains its health, only while a builder is at it.
- One builder works on a building at a time. Others don't make it faster, and can only go
  on with it once the first has left or fallen.
- A builder with nothing to do repairs, but doesn't go on with what isn't finished.
- Stopping a building before it is finished gives all of its price back.
- A builder walks out of a building that is put where they stand.

Ours alone:

- Of several selected builders the nearest free one goes.
- They work from 2 m away.
- They can't take a Toll Post. We found no way for theirs to capture anything.

## Sight

How far everyone sees is their range for clearing the shroud, which hills and trees
don't block:

| | Metres |
| --- | ---: |
| Bridgeward, Reedguard, Weirbow | 40 |
| Burrcaster | 45 |
| Fordlance, Mossbound, Thornhedge, Rootstag | 30 |
| Fortresses | 80 |
| Millstead, Rootdelve | 30 |
| Other buildings | 16 |
| Fordwright, Rootwright | 10 |

New buildings can only be placed in sight, as in the code of that engine.

## Upgrades

Research costs 1,000 and takes 30 seconds. After that an upgrade costs 300 for each
Valemark battalion, or 250 for each of the Hollow Court, and takes 10 seconds. What
they do is theirs too:

| Ours | From | Does |
| --- | --- | --- |
| River Steel, Flint Edges | Forged blades | Damage of Bridgeward 90, Reedguard 115, Fordlance 70, Mossbound 40, Thornhedge 200, Rootstag 200 |
| Pitch Arrows, Ember Burrs | Fire arrows | Flame damage on top of each shot: Weirbow 32, Burrcaster 20, Rootstag 30 |
| Ford Plate, Ironbark | Heavy armour | Each unit's heavy armour, as `Heavy...` in `data/damage.ron`. Rootstags have none, as there |
| Thorn Venom | Venom sacs | Poison, as above, for Rootstags. 200 and 30 seconds for each battalion |

Ours alone: a workshop researches one thing at a time, faster with its rank. Stopping
gives the whole price back.

## Command points

Each player may use 100 command points, 100 more for each fortress and 50 more for
each farm, 25 more for each of a farm's two ranks, and never more than 1,000. That is their limit for two players. A
battalion takes 60, but Mossbound 40, Thornhedge 64, Rootstag 72 and Fordlance 80.

## Training

| Unit | Seconds | Trained at |
| --- | ---: | --- |
| Bridgeward, Reedguard | 20 | Muster Hall |
| Weirbow | 20 | Weir Range |
| Fordlance | 25 | Ford Stables |
| Mossbound | 30 | Moss Warren |
| Burrcaster | 30 | Moss Warren |
| Thornhedge | 30 | Thorn Hollow |
| Rootstag | 30 | Stag Ring |

Up to nine can wait in a building, and cancelling gives the whole price back. Both
of those are ours: the files don't say what theirs are.

## Ranks

What each soldier who falls teaches the battalion that struck last, and what ranks take
and add for each soldier. See `data/ranks.ron`.

| | Worth, by rank | Experience for ranks 2 to 5 | Each rank adds |
| --- | --- | --- | --- |
| Valemark on foot | 3, 4, 5, 6, 7 | 50, 100, 150, 200 | 20 health, 10 damage |
| Fordlance | 8, 9, 10, 11, 12 | 95, 210, 315, 420 | 20 health, 10 damage |
| Mossbound | 2, 4, 5, 6, 7 | 50, 100, 150, 200 | 20 health, 5 damage |
| Thornhedge, Burrcaster | 3, 4, 5, 6, 7 | 50, 100, 150, 200 | 20 health, 5 damage |
| Rootstag | 5, 6, 7, 8, 9 | 95, 210, 315, 420 | 20 health, 10 damage |
| Stonebough | 30, 40, 50, 60, 70 | 70, 140, 210, 280 | 50 health, 30 damage, 20 for the last |

- A ram is worth 15 and a trebuchet 10, shared out among the crew. They have no ranks.
- A fortress is worth 150, a hall 50, 60 or 70 by its level, a farm 40, 50 or 60, a
  piece of wall 10 and a lair 30.
- Battalions that a power or a hero calls learn nothing and teach nothing.
- Soldiers who fall are replaced one every 5 seconds within 20 m of a fortress. There it
  has to buy that first, for a price that we don't have.
- A rank's damage goes to blows and shots, not to running people down.

## Heroes

| | Cost | Seconds | Health | Damage | Every | Command points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marshal Aldric Fenn | 1100 | 50 | 3200 | 175 | 1.8 s | 40 |
| The Antler Regent | 1100 | 40 | 2200 | 190 | 1.2 s | 40 |

- Hero weapons do 120% to pikes, 200% to other units, less to those with better armour,
  and nothing to walls. Both heroes have the same armour, `Champion`.
- There are ten levels. Each adds 10 damage, or 20 at the last, and 60 to 100 health. See
  `data/ranks.ron`.
- After 15 seconds without harm, 30 health heals each second.
- Leaders help within 20 m. The marshal gives 50% more damage. The regent takes a quarter
  off the damage taken and gives 25% more experience. Theirs takes 25 points off the
  armour's percentages instead, which would make some upgraded soldiers immune here.
- A fallen hero comes back at a fortress with all levels. It costs 50% of the price up to
  level 4, 65% up to 7 and 80% from 8 on, and takes 60, 120 and 180 seconds for the
  marshal, or 40, 80 and 120 for the regent.

Marshal Aldric Fenn's abilities, after Boromir's:

| Level | Ability | What it does | Ready again after |
| ---: | --- | --- | ---: |
| 2 | River Horn | Enemies within 10 m cower for 5 s | 90 s |
| 5 | Hold the Line | A leader's help, as above | |
| 7 | Drill | Battalions within 15 m gain 50 experience | 180 s |

Ours alone: the horn lasts 10 s for enemies in the river, and battalions that the marshal leads
lose no morale while they are told to hold, in matches that have it. Drill is centred on the marshal, where the source
picks a place up to 20 m away.

The Antler Regent's abilities, after the Goblin King's:

| Level | Ability | What it does | Ready again after |
| ---: | --- | --- | ---: |
| 2 | Raise Barrow | A barrow with 200 health. Those within 20 m take half the damage | 120 s |
| 3 | Grave Strength | 1% more damage for each soldier who fell within 20 m, up to 50% | |
| 4 | Rootbound | A leader's help, as above | |
| 6 | Grasping Roots | 20 damage to each soldier of the nearest battalion within 10 m | 60 s |
| 10 | Call the Buried | Battalions of Mossbound rise for 60 s | 180 s |

Ours alone: Grave Strength takes the place of a mount. Grasping Roots hits a whole
battalion and holds it for 3 s, where the source poisons one enemy. The dead who are
called replace a summoned beast: one battalion for each 20 who fell within 20 m, up to 3.

## Powers

Fighting earns points, and points buy powers for the whole side. See `data/powers.ron`.

| Points | Valemark | After | Hollow Court | After |
| ---: | --- | --- | --- | --- |
| 5 | Clear Springs | Heal | Moss Tide | Tainted Land |
| 5 | | | Crow Eyes | Cave Bats |
| 5 | Rallying Bells | Rallying Call | | |
| 5 | Masons' Oath | Rebuild | | |
| 10 | Arrow Rain | Arrow Volley | Barrow Tithe | Scavenger |
| 10 | | | Burr Storm | Arrow Volley |
| 15 | Ford Riders | Rohan Allies | Stag Herd | a summons of that rank |
| 25 | Broken Weir | Earthquake | Sinkhole | Earthquake |

- The prices, the times between uses, the ranges and the damage are from there. Soldiers
  take a quarter of an earthquake.
- The bells give 50% more damage for 60 seconds.
- A point takes 60 experience. Both sides start with 5 points.
- Clear Springs give half of their health back to those within 20 m, and Masons' Oath
  4,000 health to buildings within 10 m. Moss halves the damage taken within 25 m for 5
  minutes.
- The tithe pays a bounty for each enemy who falls: 4 for a soldier, 10 for a rider, 250
  for a giant, 75 to 250 for a hall and 1,250 for a fortress. They are in `data/`.
- Five battalions of riders come, for 120 seconds. An earthquake does half to fortresses.

Not found in the files, so ours: the warning before a strike lands (4 and 6 seconds), and
the range and time of Crow Eyes (30 m, 30 s). Clear Springs there also bring some of the
fallen back, and the bells follow those who heard them. Stag Herd has Ford Riders' numbers.

## The valley

As large as the source's map for two players, Fords of Isen II, and as open:

| | Theirs | Ours |
| --- | ---: | ---: |
| Size | 375 m by 313 m | 376 m by 312 m |
| From one fortress to the other | 287 m | 289 m |
| From a fortress to the nearest lair | 134 m | 136 m |
| From a fortress to the nearest place to take | 197 m | 190 m |

The land itself is ours. It is the same from both starts, and flat and open around them.

## The highland

As large as the source's map in the mountains for two players, Withered Heath:

| | Theirs | Ours |
| --- | ---: | ---: |
| Size | 400 m by 550 m | 400 m by 550 m |
| From one fortress to the other | 398 m | 397 m |
| From a fortress to the nearest lair | 105 m | 107 m |
| From a fortress to the next lair | 223 m | 223 m |
| From a fortress to the nearest outpost | 116 m | 120 m |

It has no river. Cliffs that nobody can climb stand between its terraces, and three passes
lead from one start to the other: one through the middle and one along each side, past the
outposts and lairs. Theirs also has two signal fires, which we don't have.

## Outposts and lairs

| Here | After | Numbers |
| --- | --- | --- |
| Toll Post | Outpost | 1500 health, 60 money every 10 seconds, 25 more command points, 40 seconds to go up again |
| Reaver Camp | Spider lair | 2000 health, 7 guards, one replaced every 45 seconds, 4 chests of 50 |
| Fen Reavers | Spiderlings of a lair | 300 health, 100 damage, sight of 17.5 m |

Ours alone: a Toll Post is taken by being alone within 10 m of it for 10 seconds, the
guards' speed, armour and time between blows, that they never run, and that a fallen
camp stays gone. There it comes back if nobody builds near it.

## Walls

A piece of the Valemark's wall is 2 m long. It costs 15 and takes 25 seconds, however
many are placed at once, and has 3,500 health. That is half the price of theirs, a
segment of the men's wall, which is 4 m long. The Hollow Court has no walls, as the
goblins have none.

A gate costs 300, takes 25 seconds and has 2,200 health and the armour of a wall, like
the gate of the men's wall.

Soldiers on a wall get their `WallBonus`: 20% less damage taken, 20% more dealt, 10%
more range and 15% more sight.

Ours alone:

- Theirs start from hubs, which cost 130 each and which a builder puts up. Ours need
  neither.
- Stairs cost and take as much as the 4 m of wall they stand against.
- The river stays calm unless a match has `--floods`. Then it is calm for 180 seconds, in flood for 45, calm for 180 and frozen for 60,
  over and over. Players see each change coming, and it counts as near 30 seconds
  before.
- When the ice breaks, soldiers over deep water are lost. When a flood comes, soldiers
  in a ford lose half of a soldier's full health and are washed ashore.
- Walls and gates leave rubble, which soldiers walk over at full speed. A new wall can
  be built on it.
- When a wall falls, those on it lose half of a soldier's full health and are down for
  2 seconds.

## The camera

From `gamedata.ini`, the same in 1.00 and 1.06:

- It is 12 m to 30 m above the ground it looks at (`DefaultCameraMinHeight` 120,
  `DefaultCameraMaxHeight` 300).
- It looks down 37.5 degrees from the horizon at every zoom (`DefaultCameraPitchAngle`).
  A comment there measures the angle from straight down instead. We follow the code that EA
  published for the engine's earlier game, which measures it from the horizon.
- A match starts zoomed all the way out, and the lens sees 50 degrees across a 4:3 screen.
  Both are from that code too, as the files don't say. Wider screens see more at the sides.

Ours alone: how fast it zooms, turns and scrolls.

## The end of a match

A player is out when their last fortress and hall that trains battalions has fallen, or
when they give up. The last one left wins. Which buildings count is the source's
`VictoryConditionStructureObjectFilter`: not farms, the forge, the treasure trove, walls
and outposts. The files also list units that count, without saying when. That buildings
alone decide is from
[Wikipedia](https://en.wikipedia.org/wiki/The_Lord_of_the_Rings:_The_Battle_for_Middle-earth_II),
which says that players win by eliminating all structures that produce units.

## Buildings under attack

`data/damage.ron` has six kinds of armour for them:

| | Theirs | Blade | Pike | Arrow | Crush | Rider | Siege |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hall (all that train, except Moss Warren) | `UnitProductionStructureArmor` | 35% | 75% | 1% | 1% | 100% | 150% |
| Farm (Millstead, Toll Post) | `FarmArmor` | 75% | 30% | 1% | 1% | 75% | 150% |
| Shelter (Rootdelve, Moss Warren, barrow) | `StructureArmor` | 75% | 30% | 1% | 1% | 45% | 150% |
| Lair | `MonsterLair` | 50% | 50% | 50% | 1% | 50% | 150% |
| Fortress | `FortressArmor` | 20% | 12% | 1% | 1% | 20% | 200% |
| Wall | `MenWallArmor` | 0% | 0% | 0% | 100% | 0% | 200% |

So only engines and giants bring a wall down. The armour that their outpost names isn't in
the files, so a Toll Post has a farm's.

Halls get better when their next level is bought. It takes the place of research while it
goes on. Each adds 1,500 health.

| | Level 2 | Level 3 | Speed |
| --- | --- | --- | --- |
| Muster Hall, Moss Warren | 150, 30 s | 250, 30 s | 110%, 125% |
| Weir Range | 500, 30 s | 650, 30 s: Pitch Arrows | 110%, 125% |
| Ford Stables | 500, 30 s | 350, 60 s | 110%, 125% |
| Hammer Mill | 1000, 30 s: Ford Plate | 500, 60 s | 120%, 112% |
| Thorn Hollow | 300, 30 s: Thornhedge | 1500, 60 s: Stonebough | 110%, 125% |
| Stag Ring | 500, 30 s: Rootstag | 500, 60 s: Thorn Venom | 110%, 125% |
| Ember Hoard | 500, 30 s: Flint Edges | 1000, 60 s: Ember Burrs | 110%, 125% |

- A Millstead and a Rootdelve get better by themselves once they have earned 1,500 and
  3,000, and pay 125% and then 150%. A Rootdelve then takes half the damage.
- A Hammer Mill gets slower at level 3. It looks like a mistake there, and we keep it.
- A building heals 0.3% of its health a second once nothing has harmed it for 3 seconds.
  Repairs are the work of builders. Only walls, gates and stairs repair themselves, when
  told to.
- Selling a building gives half its price back. What was in training is lost, which is
  ours: the files don't say.

The ground under a building may rise 1 m, as there.

Ours alone, for buildings:

- Sizes are near theirs, rounded to cells of 2 m. The source has no size for the
  farm, the fortresses, the barracks, the archery range, the cave, the fissure or
  the spider pit.
- Nobody can build where it would cut some open ground off from the rest.
- Water and rock can't be claimed. Where two buildings want the same land, the older
  one has it.
