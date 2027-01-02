//! Our numbers against those of BFME2 1.06, written down here as they are in its files
//! and not as they are in our data. See docs/balance.md.
//!
//! Distances are in the source's units, 10 to the metre, and times in milliseconds.

use std::collections::BTreeSet;

use cairnhold_sim::{
    Against, Armour, Attack, BattalionStats, DamageTable, DamageType, Faction, Fx, GameData, Rank,
};

/// Damage, range, speed, and time between shots with half of a random reload.
type Shot = (i32, i32, i32, i32);

struct Source {
    unit: &'static str,
    cost: u32,
    seconds: i32,
    points: u32,
    soldiers: u32,
    /// Of each soldier. An engine's is shared out among its crew.
    health: i32,
    speed: i32,
    sight: i32,
    armour: Armour,
    /// Damage and milliseconds: what comes before a blow, and the longer of the swing and
    /// the wait after it.
    blow: (i32, DamageType, i32),
    /// Percent of a blow that soldiers on foot, heroes and buildings take.
    against: (u32, u32, u32),
    /// Damage with better blades, and what those three take of it.
    better: Option<(i32, (u32, u32, u32))>,
    trample: Option<i32>,
    revenge: i32,
    shot: Option<Shot>,
    /// Flame damage of burning arrows.
    fire: Option<i32>,
}

const EVEN: (u32, u32, u32) = (100, 100, 100);

const NOTHING: Source = Source {
    unit: "",
    cost: 0,
    seconds: 0,
    points: 60,
    soldiers: 1,
    health: 0,
    speed: 0,
    sight: 300,
    armour: Armour::Soldier,
    blow: (0, DamageType::Blade, 0),
    against: EVEN,
    better: None,
    trample: None,
    revenge: 0,
    shot: None,
    fire: None,
};

/// Men's and the goblins' Porter, who has no weapon.
const PORTER: Source = Source {
    cost: 500,
    seconds: 30,
    points: 0,
    health: 500,
    speed: 60,
    sight: 100,
    armour: Armour::Builder,
    // Ours is how often they swing the hammer.
    blow: (0, DamageType::Blade, 1000),
    ..NOTHING
};

const SOURCE: [Source; 15] = [
    Source {
        unit: "fordwright",
        ..PORTER
    },
    Source {
        unit: "rootwright",
        ..PORTER
    },
    // Gondor Soldiers
    Source {
        unit: "bridgeward",
        cost: 200,
        seconds: 20,
        soldiers: 15,
        health: 200,
        speed: 55,
        sight: 400,
        blow: (40, DamageType::Blade, 500 + 1000),
        better: Some((90, (200, 150, 100))),
        revenge: 20,
        ..NOTHING
    },
    // Tower Guard
    Source {
        unit: "reedguard",
        cost: 400,
        seconds: 20,
        soldiers: 15,
        health: 320,
        speed: 40,
        sight: 400,
        armour: Armour::Pikeman,
        blow: (50, DamageType::Pike, 500 + 1000),
        better: Some((115, (200, 75, 100))),
        revenge: 400,
        ..NOTHING
    },
    // Gondor Archers
    Source {
        unit: "weirbow",
        cost: 200,
        seconds: 20,
        soldiers: 15,
        health: 100,
        speed: 50,
        sight: 400,
        armour: Armour::Archer,
        blow: (5, DamageType::Arrow, 666 + 1700),
        revenge: 5,
        shot: Some((25, 300, 321, 200 + 1750)),
        fire: Some(32),
        ..NOTHING
    },
    // Gondor Knights
    Source {
        unit: "fordlance",
        cost: 550,
        seconds: 25,
        points: 80,
        soldiers: 10,
        health: 600,
        speed: 90,
        armour: Armour::Rider,
        blow: (35, DamageType::Rider, 500 + 1000),
        better: Some((70, (100, 100, 200))),
        trample: Some(60),
        ..NOTHING
    },
    // Goblin Warriors
    Source {
        unit: "mossbound",
        cost: 75,
        seconds: 30,
        points: 40,
        soldiers: 20,
        health: 50,
        speed: 70,
        armour: Armour::Swarm,
        blow: (12, DamageType::Blade, 522 + 245),
        against: (100, 100, 55),
        better: Some((40, (200, 150, 100))),
        revenge: 20,
        ..NOTHING
    },
    // Half-troll Marauders
    Source {
        unit: "thornhedge",
        cost: 500,
        seconds: 30,
        points: 64,
        soldiers: 8,
        health: 600,
        speed: 67,
        armour: Armour::Brute,
        blow: (100, DamageType::Pike, 600 + 1400),
        better: Some((200, (200, 75, 100))),
        revenge: 250,
        ..NOTHING
    },
    // Goblin Archers
    Source {
        unit: "burrcaster",
        cost: 350,
        seconds: 30,
        soldiers: 20,
        health: 80,
        speed: 48,
        sight: 450,
        armour: Armour::SwarmArcher,
        blow: (4, DamageType::Blade, 666 + 1700),
        revenge: 6,
        shot: Some((20, 275, 300, 1000 + 1425)),
        fire: Some(20),
        ..NOTHING
    },
    // Spider Riders
    Source {
        unit: "rootstag",
        cost: 600,
        seconds: 30,
        points: 72,
        soldiers: 6,
        health: 700,
        speed: 95,
        armour: Armour::BeastRider,
        blow: (120, DamageType::Rider, 700 + 1500),
        better: Some((200, (100, 100, 200))),
        trample: Some(80),
        shot: Some((40, 400, 321, 567 + 1625)),
        fire: Some(30),
        ..NOTHING
    },
    // Battering Ram
    Source {
        unit: "oak_ram",
        cost: 450,
        seconds: 30,
        points: 25,
        soldiers: 10,
        health: 2000 / 10,
        speed: 32,
        sight: 250,
        armour: Armour::Ram,
        blow: (1000, DamageType::Siege, 1300 + 3000),
        ..NOTHING
    },
    // Trebuchet, which has no blows. Ours are a placeholder that never lands.
    Source {
        unit: "spanbreaker",
        cost: 700,
        seconds: 30,
        points: 25,
        soldiers: 4,
        health: 2000 / 4,
        speed: 37,
        sight: 400,
        armour: Armour::Thrower,
        blow: (1, DamageType::Blade, 1200 + 8000),
        shot: Some((390, 500, 321, 1200 + 8000)),
        ..NOTHING
    },
    // Mountain Giant
    Source {
        unit: "stonebough",
        cost: 1300,
        seconds: 45,
        points: 75,
        health: 4000,
        speed: 55,
        sight: 500,
        armour: Armour::Giant,
        blow: (600, DamageType::Siege, 1400 + 1600),
        shot: Some((400, 500, 200, 1200 + 6000)),
        ..NOTHING
    },
    // Boromir
    Source {
        unit: "aldric_fenn",
        cost: 1100,
        seconds: 50,
        points: 40,
        health: 3200,
        speed: 50,
        armour: Armour::Champion,
        blow: (175, DamageType::Hero, 733 + 1100),
        ..NOTHING
    },
    // Goblin King
    Source {
        unit: "antler_regent",
        cost: 1100,
        seconds: 40,
        points: 40,
        health: 2200,
        speed: 55,
        armour: Armour::Champion,
        blow: (190, DamageType::Hero, 200 + 1000),
        ..NOTHING
    },
];

fn times(value: Fx, by: i32) -> i32 {
    (value * Fx::from_int(by) + Fx::HALF).floor()
}

fn three(against: Against) -> (u32, u32, u32) {
    (against.foot, against.heroes, against.buildings)
}

#[test]
fn battalions_have_the_numbers_of_the_source() {
    let data = GameData::builtin().unwrap();
    for source in SOURCE {
        let unit = source.unit;
        let stats: &BattalionStats = &data.battalions[unit];
        assert_eq!(stats.cost, source.cost, "{unit}: cost");
        assert_eq!(times(stats.train_time, 1), source.seconds, "{unit}: time");
        assert_eq!(stats.command_points, source.points, "{unit}: points");
        assert_eq!(stats.soldiers, source.soldiers, "{unit}: soldiers");
        assert_eq!(times(stats.health, 1), source.health, "{unit}: health");
        assert_eq!(times(stats.speed, 10), source.speed, "{unit}: speed");
        assert_eq!(times(stats.sight, 10), source.sight, "{unit}: sight");
        assert_eq!(stats.armour, source.armour, "{unit}: armour");

        let blow = (
            times(stats.attack.damage, 1),
            stats.attack.kind,
            times(stats.attack_every, 1000),
        );
        assert_eq!(blow, source.blow, "{unit}: blows");
        assert_eq!(three(stats.against), source.against, "{unit}: against");
        let gains = stats.upgrades.values();
        let better = gains
            .clone()
            .find_map(|gain| Some((times(gain.attack?, 1), three(gain.against))));
        assert_eq!(better, source.better, "{unit}: better blades");
        let trample = stats.trample.map(|t| (times(t.damage, 1), t.kind));
        let theirs = source.trample.map(|damage| (damage, DamageType::Crush));
        assert_eq!(trample, theirs, "{unit}: trample");
        assert_eq!(times(stats.revenge, 1), source.revenge, "{unit}: revenge");

        let fire = gains.clone().find_map(|gain| gain.fire);
        assert_eq!(fire.map(|f| times(f, 1)), source.fire, "{unit}: fire");
        let shot = stats.ranged.or(stats.stowed).map(|ranged| {
            (
                times(ranged.attack.damage, 1),
                times(ranged.range, 10),
                times(ranged.speed, 10),
                times(ranged.every, 1000),
            )
        });
        assert_eq!(shot, source.shot, "{unit}: shots");
        assert_eq!(stats.stowed.is_some(), unit == "rootstag", "{unit}: bows");
        assert_eq!(stats.poison, None, "{unit}: poison");
    }
}

#[test]
fn no_battalion_is_left_out() {
    let data = GameData::builtin().unwrap();
    let ours = data.battalions.iter();
    let ours = ours.filter(|(_, stats)| stats.faction != Faction::Neutral);
    let ours: BTreeSet<&str> = ours.map(|(unit, _)| unit.as_str()).collect();
    let theirs: BTreeSet<&str> = SOURCE.iter().map(|source| source.unit).collect();
    assert_eq!(ours, theirs);
}

/// Hero, experience for each level, damage and health at the last, and what coming back
/// costs and takes at levels 1, 5 and 8.
type Hero = (&'static str, [i32; 10], i32, i32, [(u32, i32); 3]);

const HEROES: [Hero; 2] = [
    (
        "aldric_fenn",
        [0, 40, 80, 120, 450, 780, 1110, 1390, 1670, 1950],
        175 + 8 * 10 + 20,
        3200 + 60 + 60 + 80 + 6 * 100,
        [(550, 60), (715, 120), (880, 180)],
    ),
    (
        "antler_regent",
        [0, 50, 100, 150, 400, 650, 900, 1450, 2000, 2550],
        190 + 8 * 10 + 20,
        2200 + 60 + 60 + 80 + 6 * 100,
        [(550, 40), (715, 80), (880, 120)],
    ),
];

#[test]
fn heroes_have_the_levels_of_the_source() {
    let data = GameData::builtin().unwrap();
    for (unit, experience, damage, health, returns) in HEROES {
        let stats = &data.battalions[unit];
        let hero = stats.hero.as_ref().unwrap();
        let levels = &stats.levels;
        let ours: Vec<i32> = levels.iter().map(|l| times(l.experience, 1)).collect();
        assert_eq!(ours, experience, "{unit}: experience");
        let sum =
            |gain: fn(&Rank) -> Fx| times(levels.iter().map(gain).fold(Fx::ZERO, |a, b| a + b), 1);
        let last = times(stats.attack.damage, 1) + sum(|l| l.damage);
        assert_eq!(last, damage, "{unit}: damage");
        let last = times(stats.health, 1) + sum(|l| l.health);
        assert_eq!(last, health, "{unit}: health");
        let back = hero.returns.iter();
        let back: Vec<_> = back
            .map(|r| (r.level, stats.cost * r.cost / 100, times(r.seconds, 1)))
            .collect();
        let [a, b, c] = returns;
        let theirs = [(1, a.0, a.1), (5, b.0, b.1), (8, c.0, c.1)];
        assert_eq!(back, theirs, "{unit}: coming back");
    }
}

/// Building, cost, seconds, health and armour.
const BUILDINGS: [(&str, u32, i32, i32, Armour); 14] = [
    // Half of a segment, which is 4 m long.
    ("wall", 30 / 2, 25, 3500, Armour::Wall),
    ("gate", 300, 25, 2200, Armour::Wall),
    ("bridgehold", 5000, 120, 7500, Armour::Fortress),
    ("millstead", 300, 22, 2000, Armour::Farm),
    ("muster_hall", 300, 30, 3000, Armour::Hall),
    ("weir_range", 300, 30, 3000, Armour::Hall),
    ("ford_stables", 600, 45, 3000, Armour::Hall),
    ("hammer_mill", 1500, 90, 1500, Armour::Hall),
    ("heartwood", 5000, 120, 7500, Armour::Fortress),
    ("rootdelve", 300, 15, 1000, Armour::Shelter),
    ("moss_warren", 400, 30, 1500, Armour::Shelter),
    ("thorn_hollow", 400, 30, 1500, Armour::Hall),
    ("stag_ring", 600, 35, 1500, Armour::Hall),
    ("ember_hoard", 1000, 45, 1500, Armour::Hall),
];

#[test]
fn buildings_have_the_numbers_of_the_source() {
    let data = GameData::builtin().unwrap();
    for (kind, cost, seconds, health, armour) in BUILDINGS {
        let stats = &data.buildings[kind];
        let ours = (
            stats.cost,
            times(stats.build_time, 1),
            times(stats.health, 1),
            stats.armour,
        );
        assert_eq!(ours, (cost, seconds, health, armour), "{kind}");
    }
}

/// What each armour of the source lets through, in percent: SLASH, SPECIALIST, PIERCE,
/// CRUSH, CAVALRY, CAVALRY_RANGED, SIEGE, FLAME and HERO. A type it doesn't name is its
/// DEFAULT.
const ARMOURS: [(Armour, &str, [i32; 9]); 26] = [
    (
        Armour::Soldier,
        "SoldierArmor",
        [100, 50, 125, 125, 150, 125, 100, 100, 200],
    ),
    (
        Armour::Pikeman,
        "TowerGuardArmor",
        [200, 100, 125, 10, 20, 20, 100, 100, 120],
    ),
    (
        Armour::Archer,
        "ArcherArmor",
        [150, 100, 100, 300, 200, 100, 150, 100, 200],
    ),
    (
        Armour::Rider,
        "KnightArmor",
        [40, 200, 40, 60, 100, 150, 100, 100, 200],
    ),
    (
        Armour::Swarm,
        "GoblinFighterArmor",
        [150, 50, 125, 125, 150, 150, 100, 100, 200],
    ),
    (
        Armour::Brute,
        "WildMarauderArmor",
        [250, 175, 180, 10, 20, 50, 100, 100, 120],
    ),
    (
        Armour::SwarmArcher,
        "GoblinArcherArmor",
        [150, 100, 100, 60, 200, 100, 150, 100, 200],
    ),
    (
        Armour::BeastRider,
        "WildSpiderRiderArmor",
        [40, 150, 50, 30, 80, 150, 100, 60, 200],
    ),
    (
        Armour::HeavySoldier,
        "SoldierHeavyArmor",
        [50, 20, 20, 65, 120, 80, 50, 20, 100],
    ),
    (
        Armour::HeavyPikeman,
        "TowerGuardHeavyArmor",
        [80, 50, 65, 5, 10, 10, 50, 50, 80],
    ),
    (
        Armour::HeavyArcher,
        "ArcherHeavyArmor",
        [75, 50, 50, 150, 100, 50, 70, 50, 100],
    ),
    (
        Armour::HeavyRider,
        "KnightHeavyArmor",
        [25, 100, 25, 40, 50, 75, 50, 50, 100],
    ),
    (
        Armour::HeavySwarm,
        "WildFighterScavengedArmor",
        [50, 20, 30, 65, 120, 50, 50, 30, 100],
    ),
    (
        Armour::HeavyBrute,
        "WildMarauderHeavyArmor",
        [115, 100, 100, 5, 10, 30, 50, 75, 80],
    ),
    (
        Armour::HeavySwarmArcher,
        "WildArcherScavengedArmor",
        [75, 50, 50, 45, 100, 50, 50, 50, 100],
    ),
    (
        Armour::Ram,
        "BatteringRamArmor",
        [100, 25, 5, 40, 200, 5, 30, 30, 125],
    ),
    (
        Armour::Thrower,
        "SiegeEngineArmor",
        [100, 25, 5, 40, 200, 5, 75, 30, 200],
    ),
    (
        Armour::Giant,
        "MountainGiantArmor",
        [65, 200, 17, 1, 40, 25, 100, 150, 200],
    ),
    (
        Armour::Hall,
        "UnitProductionStructureArmor",
        [35, 75, 1, 1, 100, 2, 150, 50, 50],
    ),
    (
        Armour::Farm,
        "FarmArmor",
        [75, 30, 1, 1, 75, 1, 150, 100, 75],
    ),
    (
        Armour::Shelter,
        "StructureArmor",
        [75, 30, 1, 1, 45, 2, 150, 33, 50],
    ),
    (
        Armour::Lair,
        "MonsterLair",
        [50, 50, 50, 1, 50, 50, 150, 50, 50],
    ),
    (
        Armour::Fortress,
        "FortressArmor",
        [20, 12, 1, 1, 20, 1, 200, 5, 50],
    ),
    (
        Armour::Wall,
        "MenWallArmor",
        [0, 0, 0, 100, 0, 0, 200, 0, 0],
    ),
    (
        Armour::Champion,
        "HeroArmor",
        [40, 15, 18, 50, 30, 18, 50, 25, 50],
    ),
    (
        Armour::Builder,
        "PorterArmor",
        [50, 50, 33, 50, 33, 50, 50, 1, 50],
    ),
];

#[test]
fn armour_lets_through_what_the_source_says() {
    let table = DamageTable::builtin().unwrap();
    let kinds = [
        DamageType::Blade,
        DamageType::Pike,
        DamageType::Arrow,
        DamageType::Crush,
        DamageType::Rider,
        DamageType::RiderArrow,
        DamageType::Siege,
        DamageType::Flame,
        DamageType::Hero,
    ];
    for (armour, name, percents) in ARMOURS {
        for (kind, percent) in kinds.into_iter().zip(percents) {
            let damage = Fx::from_int(100);
            let dealt = table.dealt(Attack { damage, kind }, armour);
            assert_eq!(times(dealt, 1), percent, "{kind:?} on {name}");
        }
    }
    assert_eq!(ARMOURS.len(), Armour::ALL.len());
}

/// What pays, how much and how often, from the source's money and command point values.
#[test]
fn income_is_that_of_the_source() {
    let data = GameData::builtin().unwrap();
    assert_eq!(data.rules.starting_money, 1500);
    let farms = [100, 100, 100, 95, 90, 85, 80, 75, 71, 68, 66];
    assert_eq!(data.rules.farms, farms);
    let theirs = [
        ("bridgehold", 25, 6, 5, 100),
        ("heartwood", 25, 6, 5, 100),
        ("millstead", 25, 6, 30, 50),
        ("rootdelve", 25, 6, 30, 50),
        ("toll_post", 60, 10, 5, 25),
    ];
    for (kind, amount, every, claims, points) in theirs {
        let stats = &data.buildings[kind];
        let income = stats.income.unwrap();
        assert_eq!(
            (income.amount, income.every),
            (amount, Fx::from_int(every)),
            "{kind}"
        );
        assert_eq!(stats.claims, Fx::from_int(claims), "{kind}");
        assert_eq!(stats.command_points, points, "{kind}");
    }
    let paying = data.buildings.values().filter(|b| b.income.is_some());
    assert_eq!(paying.count(), theirs.len(), "nothing else pays");
    for farm in ["millstead", "rootdelve"] {
        let ranks = data.buildings[farm].ranks.iter();
        let ranks: Vec<_> = ranks
            .map(|r| (r.experience, r.health, r.income, r.command_points))
            .collect();
        assert_eq!(
            ranks,
            [(1500, 500, 125, 25), (3000, 1000, 150, 25)],
            "{farm}"
        );
    }
}

/// A battalion, and for each rank the experience it takes, what each soldier is worth to
/// an enemy, and the health and damage added.
type Ranks = (&'static str, &'static [(i32, i32, i32, i32)]);

const TROOP: [(i32, i32, i32, i32); 5] = [
    (0, 3, 0, 0),
    (50, 4, 20, 10),
    (100, 5, 20, 10),
    (150, 6, 20, 10),
    (200, 7, 20, 10),
];
const EVIL_TROOP: [(i32, i32, i32, i32); 5] = [
    (0, 3, 0, 0),
    (50, 4, 20, 5),
    (100, 5, 20, 5),
    (150, 6, 20, 5),
    (200, 7, 20, 5),
];
const RANKS: [Ranks; 9] = [
    ("bridgeward", &TROOP),
    ("reedguard", &TROOP),
    ("weirbow", &TROOP),
    (
        "fordlance",
        &[
            (0, 8, 0, 0),
            (95, 9, 20, 10),
            (210, 10, 20, 10),
            (315, 11, 20, 10),
            (420, 12, 20, 10),
        ],
    ),
    (
        "mossbound",
        &[
            (0, 2, 0, 0),
            (50, 4, 20, 5),
            (100, 5, 20, 5),
            (150, 6, 20, 5),
            (200, 7, 20, 5),
        ],
    ),
    ("thornhedge", &EVIL_TROOP),
    ("burrcaster", &EVIL_TROOP),
    (
        "rootstag",
        &[
            (0, 5, 0, 0),
            (95, 6, 20, 10),
            (210, 7, 20, 10),
            (315, 8, 20, 10),
            (420, 9, 20, 10),
        ],
    ),
    (
        "stonebough",
        &[
            (0, 30, 0, 0),
            (70, 40, 50, 30),
            (140, 50, 50, 30),
            (210, 60, 50, 30),
            (280, 70, 50, 20),
        ],
    ),
];

#[test]
fn ranks_are_those_of_the_source() {
    let data = GameData::builtin().unwrap();
    assert_eq!(data.rules.point_every, 60);
    for (unit, theirs) in RANKS {
        let ours = data.battalions[unit].levels.iter();
        let ours: Vec<_> = ours
            .map(|l| {
                let [e, a, h, d] = [l.experience, l.award, l.health, l.damage].map(|n| times(n, 1));
                (e, a, h, d)
            })
            .collect();
        assert_eq!(ours, theirs, "{unit}");
    }
    // A whole engine is worth 15 and 10, a builder 10, and they never learn.
    for (unit, worth) in [
        ("oak_ram", 15),
        ("spanbreaker", 10),
        ("fordwright", 10),
        ("rootwright", 10),
    ] {
        let stats = &data.battalions[unit];
        assert_eq!(stats.levels.len(), 1);
        let whole = stats.levels[0].award * Fx::from_int(stats.soldiers as i32);
        assert_eq!(whole, Fx::from_int(worth), "{unit}");
    }
}

/// A hall, the price and seconds of its levels 2 and 3, and how fast it is then.
type Levels = (&'static str, [(u32, i32, u32); 2]);

const LEVELS: [Levels; 8] = [
    ("muster_hall", [(150, 30, 110), (250, 30, 125)]),
    ("weir_range", [(500, 30, 110), (650, 30, 125)]),
    ("ford_stables", [(500, 30, 110), (350, 60, 125)]),
    ("hammer_mill", [(1000, 30, 120), (500, 60, 112)]),
    ("moss_warren", [(150, 30, 110), (250, 30, 125)]),
    ("thorn_hollow", [(300, 30, 110), (1500, 60, 125)]),
    ("stag_ring", [(500, 30, 110), (500, 60, 125)]),
    ("ember_hoard", [(500, 30, 110), (1000, 60, 125)]),
];

/// What needs a level, and which.
const NEEDS: [(&str, &str, usize); 8] = [
    ("weir_range", "pitch_arrows", 3),
    ("hammer_mill", "ford_plate", 2),
    ("thorn_hollow", "thornhedge", 2),
    ("thorn_hollow", "stonebough", 3),
    ("stag_ring", "rootstag", 2),
    ("stag_ring", "thorn_venom", 3),
    ("ember_hoard", "flint_edges", 2),
    ("ember_hoard", "ember_burrs", 3),
];

#[test]
fn halls_have_the_levels_of_the_source() {
    let data = GameData::builtin().unwrap();
    for (hall, theirs) in LEVELS {
        let ranks = data.buildings[hall].ranks.iter();
        let ours: Vec<_> = ranks
            .map(|r| ((r.cost, times(r.time, 1), r.speed), (r.health, r.award)))
            .collect();
        let [second, third] = theirs;
        assert_eq!(ours, [(second, (1500, 60)), (third, (1500, 70))], "{hall}");
        assert_eq!(data.buildings[hall].award, 50, "{hall}");
    }
    let needs = data.buildings.iter().flat_map(|(hall, stats)| {
        let needs = stats.needs.iter();
        needs.map(|(thing, level)| (hall.as_str(), thing.as_str(), *level))
    });
    let (needs, theirs): (BTreeSet<_>, BTreeSet<_>) = (needs.collect(), NEEDS.into());
    assert_eq!(needs, theirs);
}

/// What each soldier, or building, pays to those who take a tithe.
const BOUNTIES: [(&str, u32); 25] = [
    ("bridgeward", 4),
    ("reedguard", 5),
    ("weirbow", 4),
    ("fordlance", 10),
    ("mossbound", 1),
    ("thornhedge", 14),
    ("burrcaster", 3),
    ("rootstag", 20),
    ("stonebough", 250),
    ("fordwright", 125),
    ("rootwright", 125),
    ("aldric_fenn", 175),
    ("antler_regent", 625),
    ("bridgehold", 1250),
    ("heartwood", 1250),
    ("millstead", 62),
    ("rootdelve", 75),
    ("muster_hall", 75),
    ("weir_range", 75),
    ("ford_stables", 125),
    ("hammer_mill", 250),
    ("moss_warren", 100),
    ("thorn_hollow", 175),
    ("stag_ring", 150),
    ("ember_hoard", 250),
];

#[test]
fn bounties_are_those_of_the_source() {
    let data = GameData::builtin().unwrap();
    for (kind, bounty) in BOUNTIES {
        let battalion = data.battalions.get(kind).map(|b| b.bounty);
        let ours = battalion.or(data.buildings.get(kind).map(|b| b.bounty));
        assert_eq!(ours, Some(bounty), "{kind}");
    }
}

#[test]
fn blows_from_behind_do_what_the_source_says() {
    let data = GameData::builtin().unwrap();
    // The `FlankingBonus` of their blades and pikes. Bows, heroes and engines have none.
    for (unit, stats) in &data.battalions {
        let has_bonus = [
            "bridgeward",
            "reedguard",
            "fordlance",
            "mossbound",
            "thornhedge",
            "rootstag",
        ];
        let expected = if has_bonus.contains(&unit.as_str()) {
            50
        } else {
            0
        };
        assert_eq!(stats.from_behind, expected, "{unit}");
        // `KnightCrush` and `SpiderRiderCrush`.
        let trample = match unit.as_str() {
            "fordlance" => 200,
            "rootstag" => 350,
            _ => 0,
        };
        assert_eq!(stats.trample_behind, trample, "{unit}");
        // A `FrontAngle` of 180 instead of 270 degrees.
        assert_eq!(stats.wide_back, unit == "reedguard", "{unit}");
    }
    // The `FlankedPenalty` of each armour.
    for (armour, penalty) in [
        (Armour::Soldier, 33),
        (Armour::HeavySoldier, 50),
        (Armour::Pikeman, 50),
        (Armour::HeavyPikeman, 75),
        (Armour::Archer, 50),
        (Armour::HeavyArcher, 50),
        (Armour::Rider, 50),
        (Armour::HeavyRider, 50),
        (Armour::Swarm, 33),
        (Armour::HeavySwarm, 50),
        (Armour::Brute, 50),
        (Armour::HeavyBrute, 75),
        (Armour::SwarmArcher, 50),
        (Armour::HeavySwarmArcher, 50),
        (Armour::BeastRider, 50),
        (Armour::Champion, 0),
        (Armour::Builder, 0),
        (Armour::Ram, 0),
        (Armour::Thrower, 0),
        (Armour::Giant, 0),
        (Armour::Fortress, 0),
    ] {
        assert_eq!(armour.from_behind(), penalty, "{armour:?}");
    }
}

#[test]
fn swarms_are_those_of_the_source() {
    // `LargeGroupBonusUpdate` of the goblins' hordes, and `MordorLargeGroupBonus`.
    let data = GameData::builtin().unwrap();
    for (unit, stats) in &data.battalions {
        let swarm = stats
            .swarm
            .map(|s| (s.count, times(s.range, 10), s.damage, s.speed));
        let can = ["mossbound", "burrcaster"].contains(&unit.as_str());
        assert_eq!(swarm, can.then_some((100, 160, 150, 125)), "{unit}");
    }
}

#[test]
fn poisons_have_the_numbers_of_the_source() {
    let data = GameData::builtin().unwrap();
    let of = |p: cairnhold_sim::Poison| {
        let spread = times(p.spread, 100);
        (times(p.damage, 1), times(p.seconds, 1000), spread)
    };
    // `GoblinArcherPoisonArrowsBowWarhead` and `SpecialAbilityPoisonArrows`.
    let archers = data.battalions["burrcaster"].volley.unwrap();
    assert_eq!(of(archers.poison), (4, 7500, 0));
    let ours = [archers.range, archers.aim, archers.lasts, archers.reload];
    assert_eq!(ours.map(|n| times(n, 10)), [500, 10, 20, 450]);
    // `WildSpiderRiderVenomSword`.
    let gain = &data.battalions["rootstag"].upgrades["thorn_venom"];
    let (damage, milliseconds, spread) = of(gain.poison.unwrap());
    assert_eq!((damage, milliseconds), (6, 7500));
    assert!((114..=115).contains(&spread), "{spread}");
    // `Upgrade_WildSpiderVenomSackScience` and `Upgrade_WildSpiderVenomSacks`.
    let venom = &data.upgrades["thorn_venom"];
    let (research, each) = (times(venom.research_time, 1), times(venom.time, 1));
    assert_eq!(
        (venom.research_cost, research, venom.cost, each),
        (1000, 30, 200, 30)
    );
    let others = data.battalions.iter().filter(|(_, b)| b.volley.is_some());
    assert_eq!(others.count(), 1);
}
