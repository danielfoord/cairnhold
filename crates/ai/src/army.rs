//! Where battalions go: when to gather, attack, defend and run.

use std::collections::{BTreeMap, BTreeSet};

use cairnhold_sim::{
    Battalion, BattalionId, Building, BuildingId, Cell, Command, Destination, Fx, Ground, PlayerId,
    River, TICKS_PER_SECOND, Vec2, View, Visibility,
};

use crate::{Ai, economy::Household, gifts};

/// Metres in front of the fortress where battalions gather.
pub(crate) const MUSTER: Fx = Fx::from_int(24);
/// Battalions side by side there, and metres from one to the next.
const ROW: i32 = 5;
const ROOM: Fx = Fx::from_int(14);
/// The same for those who swarm, who are stronger close together.
const CLOSE: Fx = Fx::from_int(8);

/// Strength that follows an army in the field, together. Fewer wait at home.
const COMPANY: i64 = 800;
/// Strength that it needs in addition after each attack that failed.
const MORE: i64 = 600;
/// Strength that is enough for a lair, and battalions with which it gives up.
const FOR_A_LAIR: i64 = 600;
const TOO_FEW: usize = 2;
/// Seconds that it stays at home after a retreat.
const REST: u32 = 45;
/// Metres from a building within which enemies threaten it.
const THREAT: Fx = Fx::from_int(50);
/// Metres around the army in which it compares itself with the enemy.
const AROUND: Fx = Fx::from_int(45);
/// Metres from a target at which the army stops marching and starts tearing it down.
const AT_TARGET: Fx = Fx::from_int(35);
/// Metres that one may be ahead of the rest on a march.
const AHEAD: Fx = Fx::from_int(22);
/// Metres between the places it visits when it looks for the last buildings.
const SEARCH: i32 = 24;
/// Seconds before the river changes within which nobody sets out across it.
const RIVER: u32 = 25;

/// What the army is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum Mission {
    #[default]
    Gather,
    /// To clear a lair.
    Hunt(BuildingId),
    Attack,
}

/// What a battalion was last told.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Errand {
    Go(Vec2),
    Fight(Vec2),
    Raze(BuildingId),
}

/// What the player remembers of their army.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Army {
    pub mission: Mission,
    /// The strength that the next attack needs.
    needs: i64,
    /// The tick before which it doesn't set out again after a retreat.
    rests_until: u64,
    errands: BTreeMap<BattalionId, Errand>,
    /// Those who set out. The others are at home until they are enough to follow.
    abroad: BTreeSet<BattalionId>,
    /// Those sent to take outposts.
    parties: BTreeMap<BattalionId, BuildingId>,
    /// When it last saw each of the places where it looks for the enemy.
    seen: BTreeMap<(i32, i32), u64>,
}

/// How much a battalion counts for in a fight: about its price, if it is whole.
pub(crate) fn strength(battalion: &Battalion) -> i64 {
    let stats = battalion.stats();
    let price = i64::from(stats.cost.clamp(80, 1500));
    let left = battalion.soldiers().len() as i64;
    let rank = 10 + battalion.rank() as i64;
    let many = battalion
        .swarming()
        .map_or(100, |swarm| i64::from(swarm.damage));
    price * left * rank * many / (i64::from(stats.soldiers) * 1000)
}

pub(crate) fn total<'a>(battalions: impl Iterator<Item = &'a Battalion>) -> i64 {
    battalions.map(strength).sum()
}

pub(crate) fn distance(a: Vec2, b: Vec2) -> Fx {
    (a - b).length()
}

fn middle_of(battalions: &[&Battalion]) -> Option<Vec2> {
    let count = Fx::from_int(battalions.len() as i32);
    let first = battalions.first()?.position();
    let sum = battalions.iter().fold(Vec2::ZERO, |sum, b| {
        // From the first one, as the sum of large numbers could overflow.
        sum + (b.position() - first) * (Fx::ONE / count)
    });
    Some(first + sum)
}

/// Whether it is worn out and should rest near the fortress.
fn is_spent(battalion: &Battalion) -> bool {
    if battalion.is_hero() {
        return gifts::is_below(battalion, 40);
    }
    let left = battalion.soldiers().len() * 100;
    left < battalion.stats().soldiers as usize * 35 && !battalion.stats().crewed
}

/// Whether an army should rather run.
fn is_hopeless(ours: i64, theirs: i64) -> bool {
    theirs * 10 > ours * 15
}

/// Who and what the player sees, without builders, for one round of decisions.
pub(crate) struct Field<'a> {
    pub view: View<'a>,
    pub own: Vec<&'a Battalion>,
    pub enemies: Vec<&'a Battalion>,
    /// The enemy's, as far as the player knows.
    pub targets: Vec<&'a Building>,
}

impl<'a> Field<'a> {
    fn of(view: View<'a>) -> Self {
        let me = view.player();
        let is_enemy = |owner: PlayerId| owner != me && owner != PlayerId::NOBODY;
        let fighters = || view.battalions().filter(|b| !b.is_builder());
        Self {
            view,
            own: fighters().filter(|b| b.owner() == me).collect(),
            enemies: fighters().filter(|b| is_enemy(b.owner())).collect(),
            targets: view.buildings().filter(|b| is_enemy(b.owner())).collect(),
        }
    }

    pub fn enemies_near(&self, at: Vec2, range: Fx) -> impl Iterator<Item = &'a Battalion> + '_ {
        let near = move |b: &&&'a Battalion| distance(b.position(), at) <= range;
        self.enemies.iter().filter(near).copied()
    }

    /// Where a battalion on the river goes if the river is about to change, or whether
    /// a way there crosses it.
    fn is_wet(&self, at: Vec2) -> bool {
        let cell = Cell::containing(at);
        let map = self.view.map();
        map.contains(cell) && matches!(map.ground(cell), Ground::Water | Ground::Ford)
    }

    /// Whether the river soon closes to those who walk on it.
    fn river_closes(&self) -> bool {
        let river = self.view.river();
        let closes = river.now == River::Ice || river.next == River::Flood;
        closes && river.left < RIVER * TICKS_PER_SECOND
    }

    fn crosses(&self, from: Vec2, to: Vec2) -> bool {
        const PARTS: i32 = 16;
        (0..=PARTS).any(|i| self.is_wet(from + (to - from) * Fx::ratio(i, PARTS)))
    }

    /// The nearest dry ground.
    fn bank(&self, from: Vec2) -> Option<Vec2> {
        let map = self.view.map();
        let here = Cell::containing(from);
        let around = (-14..=14).flat_map(|y| (-14..=14).map(move |x| (x, y)));
        let cells = around.map(|(x, y)| Cell::new(here.x + x, here.y + y));
        let dry = cells.filter(|&cell| map.contains(cell) && map.passable(cell));
        let dry = dry.filter(|&cell| map.ground(cell) == Ground::Grass);
        dry.map(Cell::center)
            .min_by_key(|&at| (distance(at, from), at.x, at.y))
    }
}

impl Ai {
    pub(crate) fn run_army(&mut self, view: View, orders: &mut Vec<Command>) {
        let field = Field::of(view);
        let alive: BTreeSet<_> = field.own.iter().map(|b| b.id()).collect();
        self.army.errands.retain(|id, _| alive.contains(id));
        self.army.parties.retain(|id, _| alive.contains(id));
        self.army.abroad.retain(|id| alive.contains(id));

        let mut wanted: BTreeMap<BattalionId, Errand> = BTreeMap::new();
        let mut free: Vec<&Battalion> = Vec::new();
        for &battalion in &field.own {
            if battalion.is_routed() {
                continue;
            }
            let at = battalion.position();
            if field.is_wet(at) && field.river_closes() {
                if let Some(bank) = field.bank(at) {
                    wanted.insert(battalion.id(), Errand::Go(bank));
                }
                continue;
            }
            free.push(battalion);
        }
        let home = Household::of(view);
        let home = home.map(|house| (house.home.position(), house.home.site().facing()));
        let habits = self.skill.habits();
        if let Some((home, facing)) = home {
            self.rest(
                &field,
                home + facing * Fx::from_int(12),
                &mut free,
                &mut wanted,
            );
            self.take_outposts(&field, home, &mut free, &mut wanted);
            pick_up(&field, &mut free, &mut wanted);
            self.defend(&field, home, &mut free, &mut wanted);
        }
        self.look_around(&field);
        let (mut out, mut waiting) = self.muster(&free);
        self.choose_mission(&field, &out);
        if self.army.mission == Mission::Gather {
            self.army.abroad.clear();
            (out, waiting) = (free.clone(), Vec::new());
        } else if self.army.abroad.is_empty() {
            self.army.abroad = out.iter().map(|b| b.id()).collect();
        }
        gather(&field, home, &waiting, &mut wanted);
        match self.army.mission {
            Mission::Gather => gather(&field, home, &out, &mut wanted),
            Mission::Hunt(lair) => march(&field, &out, view.building(lair), None, &mut wanted),
            Mission::Attack => self.attack(&field, home, &out, &mut wanted),
        }
        self.tell(&field, wanted, orders);
        if habits.uses_powers {
            let middle = middle_of(&free);
            let search = middle.and_then(|middle| self.search(&field, middle, home));
            gifts::use_abilities(&field, orders);
            gifts::use_weapons(&field, orders);
            gifts::use_powers(&field, search, orders);
        }
    }

    /// Those who are with the army, and those who wait at home until they are enough to
    /// follow it. All are with it before it sets out.
    fn muster<'a>(&mut self, free: &[&'a Battalion]) -> (Vec<&'a Battalion>, Vec<&'a Battalion>) {
        let abroad = &mut self.army.abroad;
        if abroad.is_empty() {
            return (free.to_vec(), Vec::new());
        }
        let is_new = |b: &&Battalion| !abroad.contains(&b.id());
        let new = total(free.iter().copied().filter(is_new));
        if new >= COMPANY {
            abroad.extend(free.iter().map(|b| b.id()));
        }
        free.iter().partition(|b| abroad.contains(&b.id()))
    }

    /// Sends worn-out battalions to where they get new soldiers, unless they are in the
    /// middle of a fight at home.
    fn rest(
        &self,
        field: &Field,
        at: Vec2,
        free: &mut Vec<&Battalion>,
        wanted: &mut BTreeMap<BattalionId, Errand>,
    ) {
        if field.enemies_near(at, THREAT).next().is_some() {
            return;
        }
        free.retain(|battalion| {
            let resting = self.army.errands.get(&battalion.id()) == Some(&Errand::Go(at));
            let whole = battalion.stats().soldiers as usize;
            // Once there, it stays until most are back.
            let is_back = if battalion.is_hero() {
                !gifts::is_below(battalion, 80)
            } else {
                battalion.soldiers().len() * 5 >= whole * 4
            };
            let tired = is_spent(battalion) || resting && !is_back;
            let rests = tired && (battalion.is_hero() || self.skill.habits().rests);
            if rests {
                wanted.insert(battalion.id(), Errand::Go(at));
            }
            !rests
        });
    }

    /// Has one or two battalions take outposts, the nearest first.
    fn take_outposts(
        &mut self,
        field: &Field,
        home: Vec2,
        free: &mut Vec<&Battalion>,
        wanted: &mut BTreeMap<BattalionId, Errand>,
    ) {
        let me = field.view.player();
        let known = field.view.buildings();
        let mut posts: Vec<_> = known
            .filter(|b| b.stats().outpost.is_some() && b.owner() != me && b.is_finished())
            .collect();
        posts.sort_by_key(|b| (distance(b.position(), home), b.id()));
        self.army
            .parties
            .retain(|_, post| posts.iter().any(|b| b.id() == *post));
        let most = match free.len() {
            0..=2 => 0,
            3..=6 => 1,
            _ => 2,
        };
        for post in &posts {
            let at = post.position();
            let sent = self.army.parties.values().any(|id| *id == post.id());
            let guarded = total(field.enemies_near(at, AROUND)) > 400;
            if sent || guarded || self.army.parties.len() >= most {
                continue;
            }
            let able = free.iter().filter(|b| {
                let taken = self.army.parties.contains_key(&b.id());
                !taken && !b.stats().crewed && !b.is_hero()
            });
            if let Some(party) = able.min_by_key(|b| (distance(b.position(), at), b.id())) {
                self.army.parties.insert(party.id(), post.id());
            }
        }
        free.retain(|battalion| {
            let Some(id) = self.army.parties.get(&battalion.id()) else {
                return true;
            };
            if let Some(post) = posts.iter().find(|b| b.id() == *id) {
                wanted.insert(battalion.id(), Errand::Fight(post.position()));
            }
            false
        });
    }

    /// Meets enemies who come near the player's buildings.
    fn defend(
        &mut self,
        field: &Field,
        home: Vec2,
        free: &mut Vec<&Battalion>,
        wanted: &mut BTreeMap<BattalionId, Errand>,
    ) {
        let me = field.view.player();
        let own = field.view.buildings().filter(|b| b.owner() == me);
        let own: Vec<Vec2> = own
            .filter(|b| b.stats().outpost.is_none())
            .map(|b| b.position())
            .collect();
        let near = |b: &&&Battalion| own.iter().any(|&at| distance(at, b.position()) <= THREAT);
        let threats: Vec<_> = field.enemies.iter().filter(near).copied().collect();
        if threats.is_empty() {
            return;
        }
        let danger = total(threats.iter().copied());
        let ours = total(free.iter().copied());
        // A farm isn't worth the army. The fortress is.
        let at_home = |b: &&Battalion| distance(b.position(), home) <= THREAT;
        let weighs = self.skill.habits().weighs;
        if weighs && is_hopeless(ours, danger) && !threats.iter().any(at_home) {
            self.retreat(field.view.tick(), ours);
            return;
        }
        // An army in the field only turns back for a real attack.
        let away = self.army.mission == Mission::Attack;
        let far = |b: &Battalion| own.iter().all(|&at| distance(at, b.position()) > THREAT);
        let serious = danger * 2 > ours;
        let swarm = free.iter().copied().filter(|b| b.stats().swarm.is_some());
        let swarm = middle_of(&swarm.collect::<Vec<_>>());
        free.retain(|battalion| {
            if away && far(battalion) && !serious {
                return true;
            }
            // A swarm stays together, so all of it goes for the same one.
            let at = match swarm {
                Some(middle) if battalion.stats().swarm.is_some() => middle,
                _ => battalion.position(),
            };
            let nearest = threats
                .iter()
                .min_by_key(|b| (distance(b.position(), at), b.id()));
            if let Some(threat) = nearest {
                wanted.insert(battalion.id(), Errand::Fight(threat.position()));
            }
            false
        });
    }

    /// Goes home, to come back with more.
    fn retreat(&mut self, now: u64, strength: i64) {
        let army = &mut self.army;
        if army.mission == Mission::Attack {
            army.needs = strength.max(army.needs) + MORE;
        }
        army.mission = Mission::Gather;
        army.rests_until = now + u64::from(REST * TICKS_PER_SECOND);
    }

    fn choose_mission(&mut self, field: &Field, free: &[&Battalion]) {
        let now = field.view.tick();
        let Some(middle) = middle_of(free) else {
            self.army.mission = Mission::Gather;
            return;
        };
        let fighters = free.iter().filter(|b| !b.stats().crewed).count();
        let whole = total(free.iter().copied().filter(|b| !b.stats().crewed));
        let near = free.iter().copied();
        let ours = total(near.filter(|b| distance(b.position(), middle) <= AROUND));
        let habits = self.skill.habits();
        let theirs = total(field.enemies_near(middle, AROUND));
        let hopeless = habits.weighs && is_hopeless(ours, theirs);
        let least = match self.army.mission {
            Mission::Gather => 0,
            Mission::Hunt(_) => TOO_FEW,
            Mission::Attack => 2,
        };
        if self.army.mission != Mission::Gather && (hopeless || fighters < least) {
            self.retreat(now, whole);
            return;
        }
        let army = &mut self.army;
        if let Mission::Hunt(lair) = army.mission
            && field.view.building(lair).is_none()
        {
            army.mission = Mission::Gather;
        }
        if army.mission == Mission::Attack || hopeless || now < army.rests_until {
            return;
        }
        army.needs = army.needs.max(habits.first_attack);
        let points = field.view.command_points();
        let full = points.used + 60 > points.allowed && whole >= habits.first_attack;
        if whole >= army.needs || full {
            army.mission = Mission::Attack;
        } else if army.mission == Mission::Gather && whole >= FOR_A_LAIR {
            let far = |b: &&Building| distance(b.position(), middle);
            let lairs = field.view.buildings().filter(|b| b.stats().lair.is_some());
            let near = lairs.filter(|b| far(b) <= Fx::from_int(90));
            let near = near.filter(|b| !field.crosses(middle, b.position()));
            if let Some(lair) = near.min_by_key(|b| (far(b), b.id())) {
                army.mission = Mission::Hunt(lair.id());
            }
        }
    }

    fn attack(
        &self,
        field: &Field,
        home: Option<(Vec2, Vec2)>,
        free: &[&Battalion],
        wanted: &mut BTreeMap<BattalionId, Errand>,
    ) {
        let Some(middle) = middle_of(free) else {
            return;
        };
        let has_engines = free.iter().any(|b| b.stats().crewed || b.stats().grounded);
        let worth = |b: &&&Building| {
            let stats = b.stats();
            // Fortresses take long, so what is around them comes first.
            let later = match (stats.haven, has_engines) {
                (true, false) => 60,
                (true, true) => 25,
                (false, _) if stats.outpost.is_some() => 40,
                _ => 0,
            };
            (distance(b.position(), middle) + Fx::from_int(later), b.id())
        };
        let real = field.targets.iter().filter(|b| !b.stats().is_barrier());
        let target = real.min_by_key(worth).copied();
        let place = target.is_none().then(|| self.search(field, middle, home));
        march(field, free, target, place.flatten(), wanted);
    }

    /// Notes which places the player sees now.
    fn look_around(&mut self, field: &Field) {
        for place in places(field.view) {
            let cell = Cell::containing(Vec2::from_ints(place.0, place.1));
            if field.view.visibility(cell) == Visibility::Visible {
                self.army.seen.insert(place, field.view.tick());
            }
        }
    }

    /// Where the enemy could be: at a start, then wherever nobody has looked for longest.
    fn search(&self, field: &Field, from: Vec2, home: Option<(Vec2, Vec2)>) -> Option<Vec2> {
        let view = field.view;
        let hidden = |at| view.visibility(Cell::containing(at)) == Visibility::Hidden;
        let ours = |at| home.is_some_and(|(home, _)| distance(home, at) <= Fx::from_int(40));
        let start = view.starts().find(|&at| hidden(at) && !ours(at));
        start.or_else(|| {
            places(view)
                .map(|place| {
                    let at = Vec2::from_ints(place.0, place.1);
                    let seen = self.army.seen.get(&place).copied().unwrap_or(0);
                    // Minutes, so that near places come first among those of one age.
                    let minutes = seen / u64::from(60 * TICKS_PER_SECOND);
                    (minutes, distance(at, from), place)
                })
                .min()
                .map(|(_, _, (x, y))| Vec2::from_ints(x, y))
        })
    }

    /// Gives orders to those whose errand is new, or who stopped before they were done.
    fn tell(
        &mut self,
        field: &Field,
        wanted: BTreeMap<BattalionId, Errand>,
        orders: &mut Vec<Command>,
    ) {
        let mut groups: Vec<(Errand, Vec<BattalionId>)> = Vec::new();
        for battalion in &field.own {
            let id = battalion.id();
            let Some(&errand) = wanted.get(&id) else {
                continue;
            };
            let at = battalion.position();
            let is_idle = battalion.destination().is_none()
                && battalion.target().is_none()
                && battalion.besieged().is_none();
            let known = self.army.errands.get(&id).copied();
            let same = match (known, errand) {
                // An enemy who moves a little is no reason to start again.
                (Some(Errand::Fight(old)), Errand::Fight(new)) => {
                    distance(old, new) < Fx::from_int(8)
                }
                (old, new) => old == Some(new),
            };
            let is_there = match errand {
                Errand::Go(to) | Errand::Fight(to) => distance(at, to) < ROOM * Fx::HALF,
                Errand::Raze(_) => false,
            };
            if same && (!is_idle || is_there) {
                continue;
            }
            if let Errand::Go(to) | Errand::Fight(to) = errand
                && !field.is_wet(at)
                && field.river_closes()
                && field.crosses(at, to)
            {
                continue;
            }
            self.army.errands.insert(id, errand);
            match groups.iter_mut().find(|(other, _)| *other == errand) {
                Some((_, ids)) => ids.push(id),
                None => groups.push((errand, vec![id])),
            }
        }
        for (errand, battalions) in groups {
            let to = |at| Destination { at, facing: None };
            orders.push(match errand {
                Errand::Go(at) => Command::Move {
                    battalions,
                    to: to(at),
                },
                Errand::Fight(at) => Command::AttackMove {
                    battalions,
                    to: to(at),
                },
                Errand::Raze(building) => Command::AttackBuilding {
                    battalions,
                    building,
                },
            });
        }
    }
}

/// Sends the nearest battalion for each chest that isn't far.
fn pick_up(field: &Field, free: &mut Vec<&Battalion>, wanted: &mut BTreeMap<BattalionId, Errand>) {
    for chest in field.view.chests() {
        let far = |b: &&Battalion| distance(b.position(), chest.at);
        let near = free.iter().copied().filter(|b| !b.stats().crewed);
        let near = near.filter(|b| far(b) <= Fx::from_int(40) && b.target().is_none());
        if let Some(finder) = near.min_by_key(|b| (far(b), b.id())) {
            wanted.insert(finder.id(), Errand::Go(chest.at));
            free.retain(|b| b.id() != finder.id());
        }
    }
}

/// Has battalions stand in rows in front of the fortress.
fn gather(
    field: &Field,
    home: Option<(Vec2, Vec2)>,
    free: &[&Battalion],
    wanted: &mut BTreeMap<BattalionId, Errand>,
) {
    let Some((home, facing)) = home else { return };
    let (swarm, others): (Vec<&Battalion>, Vec<&Battalion>) =
        free.iter().partition(|b| b.stats().swarm.is_some());
    // The swarm next to the fortress, and the others in front of it.
    let deep = (swarm.len() as i32 + ROW - 1) / ROW;
    let behind = MUSTER + CLOSE * Fx::from_int(deep);
    let places = swarm.iter().enumerate().map(|place| (place, CLOSE, MUSTER));
    let others = others.iter().enumerate();
    let places = places.chain(others.map(|place| (place, ROOM, behind)));
    for ((index, battalion), room, front) in places {
        // From the middle outwards: 0, 1, -1, 2, -2.
        let (row, place) = (index as i32 / ROW, index as i32 % ROW);
        let side = (place + 1) / 2 * if place % 2 == 0 { -1 } else { 1 };
        let across = facing.right() * (room * Fx::from_int(side));
        let at = home + across + facing * (front + room * Fx::from_int(row));
        let at = field.view.map().nearest_open_point(at);
        wanted.insert(battalion.id(), Errand::Go(at));
    }
}

/// Goes to a building together and tears it down, or goes to a place.
fn march(
    field: &Field,
    free: &[&Battalion],
    target: Option<&Building>,
    place: Option<Vec2>,
    wanted: &mut BTreeMap<BattalionId, Errand>,
) {
    let Some(middle) = middle_of(free) else {
        return;
    };
    let Some(to) = target.map(|b| b.position()).or(place) else {
        return;
    };
    let me = field.view.player();
    let mut target = target;
    let mut to = to;
    // If walls are in the way, the nearest piece has to go first.
    let passage = field.view.map().for_player(me);
    let door = target.map_or(to, |b| b.site().door(b.stats().size));
    if !passage.connects(middle, door) && !field.crosses(middle, door) {
        let walls = field.targets.iter().filter(|b| b.stats().is_barrier());
        let near = |b: &&&Building| (distance(b.position(), middle), b.id());
        if let Some(wall) = walls.min_by_key(near) {
            target = Some(wall);
            to = wall.position();
        }
    }
    let far = |b: &Battalion| distance(b.position(), to);
    let count = Fx::from_int(free.len() as i32);
    let usual = free.iter().fold(Fx::ZERO, |sum, b| sum + far(b) / count);
    for battalion in free {
        let near = far(battalion);
        let errand = match target {
            Some(building) if near <= AT_TARGET => {
                // Archers are for soldiers, and stay out of the crowd at the walls.
                let shoots = battalion.stats().ranged.is_some() && !battalion.stats().grounded;
                let company = field.enemies_near(battalion.position(), AROUND).next();
                match company.filter(|_| shoots) {
                    Some(enemy) => Errand::Fight(enemy.position()),
                    None => Errand::Raze(building.id()),
                }
            }
            // Those who are ahead wait for the rest.
            _ if near + AHEAD < usual && near > AT_TARGET => Errand::Go(battalion.position()),
            _ => Errand::Fight(to),
        };
        if let Errand::Go(_) = errand
            && (battalion.target().is_some() || battalion.destination().is_none())
        {
            continue;
        }
        wanted.insert(battalion.id(), errand);
    }
}

/// Places all over the map, near enough together to see everything from them.
fn places(view: View<'_>) -> impl Iterator<Item = (i32, i32)> + '_ {
    let map = view.map();
    let size = map.size();
    let steps = |length: Fx| (SEARCH / 2..length.floor()).step_by(SEARCH as usize);
    let all = steps(size.y).flat_map(move |y| steps(size.x).map(move |x| (x, y)));
    all.filter(move |&(x, y)| map.passable(Cell::containing(Vec2::from_ints(x, y))))
}
