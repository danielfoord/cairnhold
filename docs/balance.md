# Balance

The numbers in `data/battalions.ron` and `data/damage.ron` are those of units in
*The Battle for Middle-earth II*. Names, looks and everything else are ours.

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
| Marshal Ysolde Fenn | Boromir |
| The Antler Regent | Goblin King |

## Source

The rules files in the oldest commit of
[RotWK Patch 2.02](https://gitlab.com/forlongthefat/rotwk-unofficial-202)
(`source/data/ini`), a fan patch for the expansion, Rise of the Witch-king. Its
authors kept the values they changed in comments, marked `;;.;;`, `;;,;;` or
"RotWK originally". Where there is such a mark, we use the value from before the
patch. So these are the expansion's numbers as far as the comments show. They
haven't been compared with the files of BFME2 itself.

## How they were converted

- 10 of its units of distance are 1 metre. Speeds follow from that.
- Seconds between blows are its delay before a blow plus the delay after it.
- Slash, specialist, pierce, crush, cavalry and siege damage are our Blade, Pike,
  Arrow, Crush, Rider and Siege. Each unit has its own armour, as there.
- "Crush revenge", what a rider takes for riding someone down, is `revenge`.
- Shots hit the soldier they were aimed at, as there.
- Rocks harm all enemies within 10 m, down to half at the edge. Soldiers take a quarter
  of the damage, and those within 2 m are knocked down.
- The health of a ram and a trebuchet is shared out among the crew: 10 and 4 of them.

## What is ours

- With fewer of its crew left, an engine is slower. When the last falls, it is lost.
- The Valemark has rams, though the men there have none, and builds them and
  Spanbreakers at the Hammer Mill. Stoneboughs come from the Ember Hoard.
- Morale and rout. It has nothing like them, and they end fights sooner.
- Spider Riders also carry bows. Rootstags don't.
- Damage from the side and behind, the time a charge takes to build up, veterancy
  and reinforcement don't use its numbers yet.
- Melee reach of units without pikes is 2 m instead of 1.15 m, because our
  soldiers don't press as close together. Archers' damage hand to hand is a
  placeholder.

`task headless -- --matchups 20` fights every pair and whole armies of the same
cost.

## Buildings

Cost, build time and health come from these buildings in the same files:

| Ours | From | Cost | Seconds | Health |
| --- | --- | ---: | ---: | ---: |
| Bridgehold | Men fortress | 5000 | 120 | 7500 |
| Millstead | Gondor farm | 300 | 15 | 2000 |
| Muster Hall | Gondor barracks | 300 | 30 | 3000 |
| Weir Range | Gondor archery range | 300 | 30 | 3000 |
| Ford Stables | Gondor stable | 600 | 30 | 3000 |
| Hammer Mill | Gondor forge | 1000 | 60 | 1500 |
| Heartwood | Goblin fortress | 5000 | 120 | 7500 |
| Rootdelve | Goblin mine shaft | 300 | 15 | 2000 |
| Moss Warren | Goblin cave | 400 | 30 | 1500 |
| Thorn Hollow | Goblin fissure | 600 | 30 | 1500 |
| Stag Ring | Goblin spider pit | 600 | 30 | 1500 |
| Ember Hoard | Goblin treasure trove | 1000 | 45 | 1500 |

Players start with 1,500. A Millstead or a Rootdelve claims the land within 30 m and
pays 25 every 6 seconds if it gets all of it, or less in proportion. Other buildings
claim 5 m. All of these are theirs too.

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

Ours alone: new buildings can only be placed in sight, because no builder has to walk
there.

## Upgrades

Research costs 1,000 and takes 30 seconds. After that an upgrade costs 300 for each
Valemark battalion, or 250 for each of the Hollow Court, and takes 10 seconds. What
they do is theirs too:

| Ours | From | Does |
| --- | --- | --- |
| River Steel, Flint Edges | Forged blades | Damage of Bridgeward 80, Reedguard 100, Fordlance 120, Mossbound 35, Thornhedge 175, Rootstag 240 |
| Pitch Arrows, Ember Burrs | Fire arrows | 25 flame damage on top of each shot |
| Ford Plate, Ironbark | Heavy armour | Each unit's heavy armour, as `Heavy...` in `data/damage.ron`. Rootstags have none, as there |

Ours alone: a workshop researches one thing at a time, faster with its rank. Stopping
gives the whole price back.

## Command points

Each player may use 100 command points, 100 more for each fortress and 50 more for
each farm, and never more than 1,000. That is their limit for two players. A
battalion takes 60, and Thornhedge takes 48. The patch changed several of these, and
the numbers here are the ones it calls original.

## Training

| Unit | Seconds | Trained at |
| --- | ---: | --- |
| Bridgeward, Reedguard | 20 | Muster Hall |
| Weirbow | 20 | Weir Range |
| Fordlance | 25 | Ford Stables |
| Mossbound | 33 | Moss Warren |
| Burrcaster | 30 | Moss Warren |
| Thornhedge | 30 | Thorn Hollow |
| Rootstag | 30 | Stag Ring |

Up to nine can wait in a building, and cancelling gives the whole price back. Both
of those are ours: the files don't say what theirs are.

## Heroes

| | Cost | Seconds | Health | Damage | Every | Command points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marshal Ysolde Fenn | 1250 | 30 | 2800 | 300 | 1.5 s | 50 |
| The Antler Regent | 1800 | 30 | 3000 | 300 | 1.2 s | 25 |

- Hero weapons do 200% to most units, 100% to those with better armour, 50% to buildings
  and 10% to walls. The heroes' own armour is `Champion` and `Sovereign`.
- There are ten levels. Each adds 5% health, and 3 to 5% damage on top of the last. The
  experience they take is doubled, because a battalion of soldiers is worth 49 there and
  100 here.
- After 15 seconds without harm, 30 health heals each second.
- A leader's help reaches 20 m: 50% more damage, half the damage taken, and twice the
  experience. Theirs takes 50 points off the armour's percentages instead, which would
  make upgraded soldiers immune to arrows here.
- A fallen hero comes back at a fortress in 60 seconds with all levels.

Marshal Ysolde Fenn's abilities, after Boromir's:

| Level | Ability | What it does | Ready again after |
| ---: | --- | --- | ---: |
| 2 | River Horn | Enemies within 10 m cower for 5 s | 90 s |
| 5 | Hold the Line | A leader's help, as above | |
| 7 | Drill | Battalions within 15 m gain 100 experience (50 there) | 180 s |

Ours alone: the horn lasts 10 s for enemies in the river, and battalions that the marshal leads
lose no morale while they are told to hold. Drill is centred on the marshal, where the source
picks a place up to 20 m away.

The Antler Regent's abilities, after the Goblin King's:

| Level | Ability | What it does | Ready again after |
| ---: | --- | --- | ---: |
| 2 | Raise Barrow | A barrow with 200 health that helps like a leader, within 20 m | 120 s |
| 3 | Grave Strength | 1% more damage for each soldier who fell within 20 m, up to 50% | |
| 4 | Rootbound | A leader's help, as above | |
| 6 | Grasping Roots | 20 damage to each soldier of the nearest battalion within 10 m | 60 s |
| 10 | Call the Buried | Battalions of Mossbound rise for 60 s | 180 s |

Ours alone: Grave Strength takes the place of a mount. Grasping Roots hits a whole
battalion and holds it for 3 s, where the source poisons one enemy. The dead who are
called replace a summoned beast: one battalion for each 20 who fell within 20 m, up to 3.

Ours alone: coming back costs 50% of the price at level 1 and rises evenly to 125% at
level 10. Boromir costs 50% there and the Goblin King 125%, whatever their level.

## Powers

Fighting earns points, and points buy powers for the whole side. See `data/powers.ron`.

| Points | Valemark | After | Hollow Court | After |
| ---: | --- | --- | --- | --- |
| 5 | Clear Springs | Heal | Moss Tide | Tainted Land |
| 5 | | | Crow Eyes | Cave Bats |
| 10 | Rallying Bells | Rallying Call | Barrow Tithe | Scavenger |
| 10 | Masons' Oath | Rebuild | | |
| 10 | Arrow Rain | Arrow Volley | Burr Storm | Arrow Volley |
| 15 | Ford Riders | Rohan Allies | Stag Herd | a summons of that rank |
| 25 | Broken Weir | Earthquake | Sinkhole | Earthquake |

- The prices of the four ranks, the times between uses (3, 6, 9 and 12 minutes), the
  ranges and the damage are from there.
- A point takes 60 experience there, where a battalion of soldiers is worth 49. Here a
  battalion is worth 100, so a point takes 122. Both sides start with 5 points.
- Called riders stay for 120 seconds, like the allies there.

Ours alone: the warning before a strike lands (4 and 6 seconds), how much is healed and
mended (half), the range and time of Crow Eyes (30 m, 30 s), how long the bells help
(30 s), the tithe (10% of a battalion's price), how many riders come (2), and that the
bells and the moss help as a leader does.

## Outposts and lairs

| Here | After | Numbers |
| --- | --- | --- |
| Toll Post | Outpost | 1000 health, 60 money every 10 seconds, 25 more command points, 40 seconds to go up again |
| Reaver Camp | Spider lair | 2000 health, 7 guards, one replaced every 30 seconds, 4 chests of 50 |
| Fen Reavers | Spiderlings of a lair | 300 health, 100 damage, sight of 17.5 m |

Ours alone: a Toll Post is taken by being alone within 10 m of it for 10 seconds, the
guards' speed, armour and time between blows, that they never run, and that a fallen
camp stays gone. There it comes back if nobody builds near it.

## Walls

A piece of the Valemark's wall is 2 m long. It costs 25 and takes 20 seconds, however
many are placed at once, and has 1,500 health. That is half the price of theirs, a
segment of the men's wall, which is 4 m long. The Hollow Court has no walls, as the
goblins have none.

A gate costs 500, takes 25 seconds and has 1,500 health and the armour of a wall, like
the gate of the men's wall.

Soldiers on a wall get their `WallBonus`: 20% less damage taken, 20% more dealt, 10%
more range and 15% more sight.

Ours alone:

- Theirs start from hubs, which cost 200 each, and ours don't need any.
- Stairs cost and take as much as the 4 m of wall they stand against.
- The river is calm for 180 seconds, in flood for 45, calm for 180 and frozen for 60,
  over and over. Players see each change coming, and it counts as near 30 seconds
  before.
- When the ice breaks, soldiers over deep water are lost. When a flood comes, soldiers
  in a ford lose half of a soldier's full health and are washed ashore.
- Walls and gates leave rubble, which soldiers walk over at full speed. A new wall can
  be built on it.
- When a wall falls, those on it lose half of a soldier's full health and are down for
  2 seconds.

## Buildings under attack

`data/damage.ron` has six kinds of armour for them:

| | Theirs | Blade | Pike | Arrow | Crush | Rider | Siege |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hall (all that train, except two) | `FactoryArmor` | 20% | 20% | 10% | 1% | 20% | 100% |
| Workshop (Hammer Mill, Ember Hoard) | `TechnologyArmor` | 20% | 20% | 10% | 1% | 10% | 100% |
| Farm (Millstead, Moss Warren) | `ResourceArmor` | 50% | 50% | 10% | 1% | 50% | 150% |
| Shelter (Rootdelve, Thorn Hollow) | `StructureArmor` | 40% | 40% | 20% | 1% | 40% | 150% |
| Fortress | `FortressArmor` | 10% | 10% | 5% | 1% | 10% | 100% |
| Wall | `MenWallArmor` | 10% | 10% | 1% | 10% | 10% | 100% |

Comments there that only say "originally" or "changed from" aren't the patch's marks, so
we use the values in force.

Experience needed for each rank, added health, and faster training or higher income
are theirs too, in `data/buildings.ron`. The files give no higher income for the mine
shaft, so Rootdelve gets the farm's.

Ours alone:

- Buildings gain experience from the money they earn or the price of what they train.
  In those files training gives none (`GiveNoXP`), and ranks have a price instead. So
  the thresholds may not suit: a Muster Hall gets its first rank after one battalion,
  a Moss Warren only after spending 2,400.
- Repairs take at most the build time and cost at most half the price.
- A building starts with a tenth of its health and gains the rest as it goes up.

Ours alone, for buildings:

- Sizes are near theirs, rounded to cells of 2 m. The source has no size for the
  farm, the fortresses, the barracks, the archery range, the cave, the fissure or
  the spider pit.
- The ground under a building may rise 2 m. Theirs is 1 m, which left only a tenth
  of our open ground for a fortress.
- Nobody can build within 30 m of an enemy's building, or where it would cut some
  open ground off from the rest.
- Buildings go up by themselves. In BFME2 a builder has to walk there.
- Water and rock can't be claimed. Where two buildings want the same land, the older
  one has it.
