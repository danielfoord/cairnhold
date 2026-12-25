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

## What is ours

- Morale and rout. It has nothing like them, and they end fights sooner.
- Spider Riders also carry bows. Rootstags don't.
- Damage from the side and behind, the time a charge takes to build up, veterancy
  and reinforcement don't use its numbers yet.
- Melee reach of units without pikes is 2 m instead of 1.15 m, because our
  soldiers don't press as close together. Archers' damage hand to hand, and all
  damage to buildings except siege, are placeholders.

`task headless -- --matchups 20` fights every pair and whole armies of the same
cost.
