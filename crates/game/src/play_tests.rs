//! Plays with a pointer, in a window that isn't shown: real layout, hovering and clicks.

use bevy::{
    input::{
        ButtonState,
        keyboard::{Key, KeyboardInput, NativeKey},
        mouse::{MouseButtonInput, MouseScrollUnit, MouseWheel},
        touch::TouchPhase,
    },
    prelude::*,
    render::{
        RenderPlugin,
        settings::{RenderCreation, WgpuSettings},
    },
    ui::UiGlobalTransform,
    ui_widgets::Button,
    window::{CursorMoved, PrimaryWindow, WindowEvent},
    winit::WinitPlugin,
};
use cairnhold_ai::Skill;
use cairnhold_sim::{BattalionId, BuildingId, Faction, Place, PlayerId, Rally, Sim, Stance};

use crate::{
    Match,
    buildings::{BuildingsPlugin, IdleButton},
    camera::{CameraPlugin, Goal},
    ending::{self, EndingPlugin},
    hud::{HudPlugin, Measure, Middle, Name, SMALLEST, Solid, TipBox},
    library::{self, LibraryPlugin},
    loading::{self, Loading, MakeWorld},
    look::{LookPlugin, Picture},
    matches::{self, MatchesPlugin, Terms},
    menu::{self, Menu, MenuPlugin, Page},
    minimap::{MinimapPlugin, Surface},
    pages::{self, PagesPlugin},
    powers::{Act, Aiming, PowerButton, PowersPlugin, Toggle},
    records::{AUTOSAVE, Kind, Tape, tests::Folder},
    replay::{self, ReplayPlugin, Watching},
    saving::SavingPlugin,
    selection::{PLAYER, Selection, SelectionPlugin},
    settings::{Settings, SettingsPlugin},
    soldiers::Drawn,
    training::{Action, TrainingPlugin},
    walls::DrawnWall,
};

struct Game(App);

impl Game {
    fn new(sim: Sim, size: Vec2) -> Self {
        let mut app = App::new();
        let window = Window {
            resolution: size.as_uvec2().into(),
            ..default()
        };
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(window),
                    ..default()
                })
                .set(RenderPlugin {
                    render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                        backends: None,
                        ..default()
                    })),
                    ..default()
                })
                .disable::<bevy::log::LogPlugin>()
                .disable::<WinitPlugin>(),
        );
        app.init_schedule(MakeWorld)
            .init_resource::<Loading>()
            .insert_resource(Match::new(sim))
            .add_plugins((
                SettingsPlugin {
                    settings: Settings::default(),
                },
                (LookPlugin, MatchesPlugin, PagesPlugin),
                (SavingPlugin, LibraryPlugin, ReplayPlugin),
                BuildingsPlugin { placing: None },
                CameraPlugin { start: None },
                SelectionPlugin {
                    all: false,
                    building: None,
                },
                TrainingPlugin,
                MenuPlugin {
                    page: Page::None,
                    settings: false,
                    save: false,
                },
                HudPlugin,
                EndingPlugin,
                PowersPlugin,
                MinimapPlugin,
            ));
        app.finish();
        app.cleanup();
        app.update();
        app.world_mut().run_schedule(MakeWorld);
        app.insert_resource(Loading::Done);
        let mut game = Self(app);
        game.wait();
        game
    }

    /// Until the interface has settled.
    fn wait(&mut self) {
        for _ in 0..4 {
            self.0.update();
        }
    }

    fn window(&mut self) -> (Entity, Vec2) {
        let world = self.0.world_mut();
        let mut windows = world.query_filtered::<(Entity, &Window), With<PrimaryWindow>>();
        let (entity, window) = windows.single(world).unwrap();
        (entity, window.size())
    }

    fn point(&mut self, position: Vec2) {
        let (window, _) = self.window();
        let world = self.0.world_mut();
        let mut found = world.get_mut::<Window>(window).unwrap();
        found.set_cursor_position(Some(position));
        let moved = CursorMoved {
            window,
            position,
            delta: None,
        };
        world.write_message(WindowEvent::from(moved.clone()));
        world.write_message(moved);
        self.wait();
    }

    fn click(&mut self, at: Vec2, button: MouseButton) {
        self.drag(at, at, button);
    }

    fn drag(&mut self, from: Vec2, to: Vec2, button: MouseButton) {
        self.point(from);
        let (window, _) = self.window();
        for state in [ButtonState::Pressed, ButtonState::Released] {
            if state == ButtonState::Released && from != to {
                self.point(to);
            }
            let input = MouseButtonInput {
                button,
                state,
                window,
            };
            let world = self.0.world_mut();
            world.write_message(WindowEvent::from(input));
            world.write_message(input);
            self.wait();
        }
        let world = self.0.world_mut();
        let is_over = world.resource::<Match>().0.ending().is_some();
        let is_recorded = world.contains_resource::<Tape>();
        if is_recorded || world.contains_resource::<Watching>() {
            if !is_over {
                world.run_system_cached(crate::step_match).unwrap();
            }
        } else {
            world.resource_mut::<Match>().0.step();
        }
        self.wait();
    }

    /// Where the parts of the interface with this component are, if they show.
    fn places<C: Component>(&mut self) -> Vec<(Entity, Rect)> {
        let world = self.0.world_mut();
        let mut nodes = world.query_filtered::<(
            Entity,
            &ComputedNode,
            &UiGlobalTransform,
            &InheritedVisibility,
        ), With<C>>();
        nodes
            .iter(world)
            .filter(|(_, node, _, shown)| shown.get() && node.size().min_element() > 0.0)
            .map(|(entity, node, place, _)| {
                (
                    entity,
                    Rect::from_center_size(place.translation, node.size()),
                )
            })
            .collect()
    }

    fn button(&mut self, wanted: &Action) -> Vec2 {
        let buttons = self.places::<Button>();
        let world = self.0.world();
        let found = buttons
            .iter()
            .find(|(button, _)| world.get::<Action>(*button) == Some(wanted));
        found.unwrap_or_else(|| panic!("no {wanted:?}")).1.center()
    }

    /// Clicks the button that does this.
    fn press<A: Component + PartialEq + std::fmt::Debug>(&mut self, wanted: &A) {
        let all = self.places::<A>();
        let world = self.0.world();
        let is_it = |place: &&(Entity, Rect)| world.get::<A>(place.0) == Some(wanted);
        let found = all.iter().find(is_it);
        let at = found
            .unwrap_or_else(|| panic!("no button for {wanted:?}"))
            .1;
        self.click(at.center(), MouseButton::Left);
    }

    fn hit(&mut self, key: KeyCode) {
        self.strike(key, Key::Unidentified(NativeKey::Unidentified));
    }

    fn write(&mut self, text: &str) {
        for letter in text.chars() {
            self.strike(KeyCode::F24, Key::Character(letter.to_string().into()));
        }
    }

    fn strike(&mut self, key: KeyCode, logical_key: Key) {
        let (window, _) = self.window();
        for state in [ButtonState::Pressed, ButtonState::Released] {
            let input = KeyboardInput {
                key_code: key,
                logical_key: logical_key.clone(),
                state,
                text: match &logical_key {
                    Key::Character(letter) if state == ButtonState::Pressed => Some(letter.clone()),
                    _ => None,
                },
                repeat: false,
                window,
            };
            self.0.world_mut().write_message(input);
            self.0.update();
        }
        self.wait();
    }

    fn scroll(&mut self, at: Vec2, lines: f32) {
        self.point(at);
        let (window, _) = self.window();
        let turned = MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: lines,
            window,
            phase: TouchPhase::Moved,
        };
        let world = self.0.world_mut();
        world.write_message(WindowEvent::from(turned));
        world.write_message(turned);
        self.wait();
    }

    fn page(&self) -> Page {
        self.0.world().resource::<Menu>().page()
    }

    /// Goes on until the open page shows, once its pictures have been read.
    fn turn_page(&mut self) {
        let start = std::time::Instant::now();
        while self.places::<pages::Action>().is_empty() {
            let waited = start.elapsed().as_secs();
            assert!(waited < 60, "{:?} doesn't show", self.page());
            std::thread::sleep(std::time::Duration::from_millis(5));
            self.0.update();
        }
        self.wait();
    }

    /// Goes on until the match that was just started can be played.
    fn load(&mut self) {
        assert_eq!(*self.0.world().resource::<Loading>(), Loading::Message);
        while !matches::catch_up(self.0.world_mut()) {}
        self.0.world_mut().run_schedule(MakeWorld);
        loading::finish(self.0.world_mut());
        self.wait();
    }

    fn select(&mut self, battalions: &[BattalionId], building: Option<BuildingId>) {
        let selection = match building {
            Some(building) => Selection::of_building(building),
            None => Selection::of(battalions.iter().copied()),
        };
        self.0.insert_resource(selection);
        self.wait();
    }

    fn sim(&self) -> &Sim {
        &self.0.world().resource::<Match>().0
    }
}

/// A match with a town, everything researched but one, and 20 battalions.
fn busy_match() -> (Sim, Vec<BattalionId>) {
    let mut sim = crate::first_match();
    crate::found_town(&mut sim);
    let stats = sim.data().battalions["bridgeward"].clone();
    let first = sim.battalions()[0].position();
    for _ in 0..18 {
        sim.spawn(PLAYER, &stats, first, cairnhold_sim::Vec2::from_ints(1, 0));
    }
    let own = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
    let own = own.map(|b| b.id()).collect();
    (sim, own)
}

fn own_building(sim: &Sim, kind: &str) -> BuildingId {
    let mut own = sim.buildings().iter().filter(|b| b.owner() == PLAYER);
    own.find(|b| b.kind() == kind).unwrap().id()
}

#[test]
fn everything_fits_in_small_and_large_windows() {
    for size in [
        SMALLEST,
        Vec2::new(1920.0, 1080.0),
        Vec2::new(3440.0, 1440.0),
    ] {
        let (mut sim, own) = busy_match();
        // Has every ability from the start.
        let mut hero = sim.data().battalions["aldric_fenn"].clone();
        let all = hero.hero.iter_mut().flat_map(|hero| &mut hero.abilities);
        all.for_each(|ability| ability.level = 1);
        let at = sim.battalions()[0].position();
        let hero = sim.spawn(PLAYER, &hero, at, cairnhold_sim::Vec2::from_ints(1, 0));
        let kinds = ["muster_hall", "hammer_mill", "bridgehold", "millstead"];
        let buildings = kinds.map(|kind| Some(own_building(&sim, kind)));
        let mut game = Game::new(sim, size);
        let window = Rect::from_corners(Vec2::ZERO, size).inflate(0.5);
        let inside = |outer: Rect, inner: Rect| outer.union(inner) == outer;
        let mut selections = vec![(vec![], None), (own[..2].to_vec(), None), (own, None)];
        selections.push((vec![hero], None));
        selections.extend(buildings.map(|building| (vec![], building)));
        for (battalions, building) in selections {
            game.select(&battalions, building);
            // The list of powers is open for some of them.
            let (_, toggle) = game.places::<Toggle>()[0];
            game.click(toggle.center(), MouseButton::Left);
            let case = format!("{} and {building:?} at {size}", battalions.len());
            let panels = game.places::<Solid>();
            assert!(panels.len() >= 3, "{case}: {}", panels.len());
            for (i, &(_, panel)) in panels.iter().enumerate() {
                assert!(inside(window, panel), "{case}: {panel:?} is cut off");
                for &(_, other) in &panels[..i] {
                    // Parts of the frame touch, and are rounded to whole pixels.
                    let shared = panel.inflate(-0.5).intersect(other.inflate(-0.5));
                    assert!(shared.is_empty(), "{case}: {panel:?}, {other:?}");
                }
            }
            for (text, place) in game.places::<Text>() {
                let world = game.0.world();
                let words = &world.get::<Text>(text).unwrap().0;
                let holder = holder(world, text).unwrap_or(window);
                assert!(
                    inside(holder.inflate(0.5), place),
                    "{case}: {words:?} at {place:?} sticks out of {holder:?}"
                );
            }
        }
    }
}

/// Checks that the words on each button are inside it, and the buttons in the window.
fn check_buttons<A: Component>(game: &mut Game, case: &str) {
    let window = Rect::from_corners(Vec2::ZERO, game.window().1).inflate(0.5);
    let buttons = game.places::<A>();
    assert!(!buttons.is_empty(), "{case}: no buttons");
    for (text, place) in game.places::<Text>() {
        let world = game.0.world();
        let parent = world.get::<ChildOf>(text).map(ChildOf::parent);
        if let Some((_, button)) = buttons.iter().find(|(b, _)| Some(*b) == parent) {
            let words = &world.get::<Text>(text).unwrap().0;
            let fits = button.inflate(0.5).union(place) == button.inflate(0.5);
            assert!(fits, "{case}: {words:?} at {place:?} in {button:?}");
            assert_eq!(window.union(*button), window, "{case}: {words:?}");
        }
    }
}

#[test]
fn the_settings_screen_fits_and_works_with_clicks() {
    for size in [SMALLEST, Vec2::new(3440.0, 1440.0)] {
        let mut game = Game::new(crate::first_match(), size);
        assert!(game.places::<menu::Action>().is_empty(), "closed at first");
        game.press(&pages::Action::Go(Page::Pause));
        game.press(&menu::Action::Settings);
        check_buttons::<menu::Action>(&mut game, &format!("{size}"));
        let find = |game: &mut Game, wanted: menu::Action| {
            let all = game.places::<menu::Action>();
            let world = game.0.world();
            let found = all
                .iter()
                .find(|(button, _)| world.get::<menu::Action>(*button) == Some(&wanted));
            found.unwrap().1.center()
        };
        let limit = find(&mut game, menu::Action::Choose(menu::Item::FrameLimit, 1));
        game.click(limit, MouseButton::Left);
        assert_eq!(game.0.world().resource::<Settings>().frame_limit, 60);
        assert!(game.0.world().resource::<Time<Virtual>>().is_paused());
    }
}

#[test]
fn another_key_can_be_chosen_for_everything() {
    use crate::keys::Deed;
    for size in [SMALLEST, Vec2::new(3440.0, 1440.0)] {
        let mut game = Game::new(crate::first_match(), size);
        let own = game.sim().battalions()[0].id();
        game.press(&pages::Action::Go(Page::Pause));
        game.press(&menu::Action::Settings);
        assert!(
            !words(&mut game).contains(&"Hold".into()),
            "not on this tab"
        );
        game.press(&menu::Action::Show(menu::Tab::Controls));
        check_buttons::<menu::Action>(&mut game, &format!("{size}"));
        assert!(
            !words(&mut game).contains(&"Preset".into()),
            "nor these here"
        );

        let key = |game: &Game, deed| {
            let settings = game.0.world().resource::<Settings>();
            settings.keys.name(deed)
        };
        // Even keys that otherwise press buttons or close the settings.
        let new = [
            KeyCode::Space,
            KeyCode::Enter,
            KeyCode::Escape,
            KeyCode::KeyK,
        ];
        for (new, name) in new.into_iter().zip(["Space", "Enter", "Escape", "K"]) {
            game.press(&menu::Action::Ask(Deed::Hold));
            assert!(words(&mut game).contains(&"Press a key".into()));
            check_buttons::<menu::Action>(&mut game, "asking");
            game.hit(new);
            assert_eq!(key(&game, Deed::Hold), name);
            assert!(!words(&mut game).contains(&"Press a key".into()), "{name}");
            let is_shared = words(&mut game).contains(&"Also: Clear selection".into());
            assert_eq!(is_shared, name == "Escape");
        }
        // A click elsewhere gives up.
        game.press(&menu::Action::Ask(Deed::Hold));
        game.click(Vec2::ONE, MouseButton::Left);
        game.hit(KeyCode::KeyJ);
        assert_eq!(key(&game, Deed::Hold), "K");
        // The widest words there are.
        for deed in Deed::all() {
            game.press(&menu::Action::Ask(deed));
            game.hit(KeyCode::Backspace);
        }
        check_buttons::<menu::Action>(&mut game, "all the same");
        game.press(&menu::Action::PutBack);
        assert!(Deed::all().all(|deed| key(&game, deed) != "Backspace"));

        for (deed, new) in [
            (Deed::Hold, KeyCode::KeyK),
            (Deed::Menu, KeyCode::F2),
            (Deed::Clear, KeyCode::Delete),
            (Deed::MoveAway, KeyCode::KeyI),
        ] {
            game.press(&menu::Action::Ask(deed));
            game.hit(new);
        }
        game.hit(KeyCode::Escape);
        game.hit(KeyCode::Escape);
        assert_eq!(game.page(), Page::None);
        let says = |game: &mut Game, part: &str| words(game).iter().any(|w| w.contains(part));
        assert!(says(&mut game, "I A S D or the window's edges"), "at once");

        // They do in the match what the settings say, and the old ones nothing.
        let stance = |game: &Game| game.sim().battalion(own).unwrap().stance();
        game.select(&[own], None);
        let before = stance(&game);
        assert_ne!(before, cairnhold_sim::Stance::Hold);
        for (key, wanted) in [
            (KeyCode::KeyZ, before),
            (KeyCode::KeyK, cairnhold_sim::Stance::Hold),
        ] {
            game.hit(key);
            game.wait();
            game.0.world_mut().resource_mut::<Match>().0.step();
            assert_eq!(stance(&game), wanted);
        }
        let marks = words(&mut game);
        assert!(marks.contains(&"K".into()) && !marks.contains(&"Z".into()));
        game.hit(KeyCode::F10);
        assert_eq!(game.page(), Page::None);
        game.hit(KeyCode::Delete);
        assert!(game.0.world().resource::<Selection>().is_empty());
        game.hit(KeyCode::F2);
        assert_eq!(game.page(), Page::Pause);
    }
}

#[test]
fn a_bar_empties_from_the_right() {
    let (mut sim, own) = busy_match();
    let enemy = sim.data().battalions["bridgeward"].clone();
    let at = sim.battalion(own[0]).unwrap().position();
    let north = cairnhold_sim::Vec2::from_ints(0, 1);
    sim.spawn(PlayerId(1), &enemy, at + north, north);
    let is_hurt = |sim: &Sim| {
        let (left, full) = crate::hud::health(sim.battalion(own[0]).unwrap());
        left < full * 0.9
    };
    for _ in 0..60 * 20 {
        if is_hurt(&sim) {
            break;
        }
        sim.step();
    }
    assert!(is_hurt(&sim));
    let mut game = Game::new(sim, SMALLEST);
    game.select(&own[..1], None);
    let mut hurt = 0;
    for (filled, place) in game.places::<Measure>() {
        let world = game.0.world();
        if world.get::<Text>(filled).is_some() {
            continue;
        }
        let bar = world.get::<ChildOf>(filled).unwrap().parent();
        let size = world.get::<ComputedNode>(bar).unwrap().size();
        let middle = world.get::<UiGlobalTransform>(bar).unwrap().translation;
        let bar = Rect::from_center_size(middle, size);
        assert!(
            (place.min.x - bar.min.x).abs() < 1.5,
            "{place:?} in {bar:?}"
        );
        hurt += u32::from(place.max.x < bar.max.x - 3.0);
    }
    assert!(hurt > 0, "no bar shows it");
}

#[test]
fn what_a_building_is_for_fits_beside_its_picture() {
    use cairnhold_sim::{Faction, Place};
    let mut sides = [Faction::Valemark, Faction::HollowCourt];
    for _ in 0..2 {
        let mut sim = Sim::skirmish_in(Place::Valley, 0, sides);
        sides.reverse();
        sim.grant(PLAYER, 50_000);
        let own = sim.buildings().iter().find(|b| b.owner() == PLAYER);
        let near = own.unwrap().position();
        let mut own = vec![own.unwrap().id()];
        for kind in sim.data().clone().buildings.keys() {
            if let Some(site) = sim.nearest_site(PLAYER, kind, near, 0) {
                own.extend(sim.found(PLAYER, kind, site));
            }
        }
        assert!(own.len() > 5, "{own:?}");
        let mut game = Game::new(sim, SMALLEST);
        for building in own {
            game.select(&[], Some(building));
            let name = game.sim().building(building).unwrap().stats().name.clone();
            let (_, middle) = game.places::<Middle>()[0];
            let middle = middle.inflate(0.5);
            for (text, place) in game.places::<Text>() {
                let words = &game.0.world().get::<Text>(text).unwrap().0;
                let fits = !middle.contains(place.center()) || middle.union(place) == middle;
                assert!(fits, "{name}: {words:?} at {place:?} in {middle:?}");
            }
        }
    }
}

/// The nearest part around a text that it must stay in.
fn holder(world: &World, text: Entity) -> Option<Rect> {
    let mut part = text;
    loop {
        part = world.get::<ChildOf>(part)?.parent();
        let place = world.entity(part);
        if place.contains::<Button>()
            || place.contains::<Solid>()
            || place.contains::<TipBox>()
            || place.contains::<Middle>()
            || place.contains::<Name>()
        {
            let size = place.get::<ComputedNode>()?.size();
            let middle = place.get::<UiGlobalTransform>()?.translation;
            return Some(Rect::from_center_size(middle, size));
        }
    }
}

#[test]
fn the_small_map_moves_the_view_and_the_selection() {
    for size in [SMALLEST, Vec2::new(1920.0, 1080.0)] {
        let sim = crate::first_match();
        let own = sim.battalions()[0].id();
        let mut game = Game::new(sim, size);
        game.select(&[own], None);
        let (_, map) = game.places::<Surface>()[0];
        // Three quarters of the way east and north.
        let at = map.min + map.size() * Vec2::new(0.75, 0.25);
        let near = |at: Vec2| at.distance(Vec2::new(282.0, 234.0)) < 2.0;

        game.click(at, MouseButton::Left);
        let goal = game.0.world().resource::<Goal>().at();
        assert!(near(goal), "{goal}");
        let chosen = game.0.world().resource::<Selection>().battalions();
        assert_eq!(*chosen, [own].into(), "the click is only for the map");

        game.click(at, MouseButton::Right);
        let to = game.sim().battalion(own).unwrap().destination().unwrap().at;
        let to = Vec2::new(to.x.to_f32(), to.y.to_f32());
        // Beside it if it can't be reached.
        assert!(to.distance(Vec2::new(282.0, 234.0)) < 20.0, "{to}");
    }
}

#[test]
fn clicks_on_buttons_give_orders() {
    let (mut sim, own) = busy_match();
    sim.grant(PLAYER, 10_000);
    let mill = own_building(&sim, "hammer_mill");
    let hall = own_building(&sim, "muster_hall");
    let mut game = Game::new(sim, SMALLEST);

    game.select(&own, None);
    let hold = game.button(&Action::Stance(Stance::Hold));
    game.click(hold, MouseButton::Left);
    let stances = own
        .iter()
        .map(|&id| game.sim().battalion(id).unwrap().stance());
    assert!(stances.into_iter().all(|stance| stance == Stance::Hold));

    game.select(&[], Some(mill));
    let research = game.button(&Action::Research(mill, "river_steel".into()));
    game.click(research, MouseButton::Left);
    let study = |game: &Game| game.sim().building(mill).unwrap().study().is_some();
    assert!(study(&game));
    let stop = game.button(&Action::StopResearch(mill));
    game.click(stop, MouseButton::Left);
    assert!(!study(&game));
    assert_eq!(
        game.0.world().resource::<Selection>().building(),
        Some(mill),
        "still selected"
    );

    game.select(&[], Some(hall));
    let (_, map) = game.places::<Surface>()[0];
    game.click(map.center(), MouseButton::Right);
    let rally = game.sim().building(hall).unwrap().rally();
    assert!(matches!(rally, Some(Rally::To(_))), "{rally:?}");
}

fn idle(game: &Game) -> Vec<BattalionId> {
    let idle = crate::selection::idle_builders(game.sim());
    idle.map(|b| b.id()).collect()
}

#[test]
fn a_button_finds_the_idle_builder_who_then_repairs_what_is_clicked() {
    let (mut sim, _) = busy_match();
    let hall = own_building(&sim, "muster_hall");
    let attack = cairnhold_sim::Attack {
        damage: cairnhold_sim::Fx::from_int(500),
        kind: cairnhold_sim::DamageType::Siege,
    };
    sim.hurt_building(hall, attack);
    let mut game = Game::new(sim, SMALLEST);
    let builders = idle(&game);
    assert_eq!(builders.len(), 1);
    let (_, button) = game.places::<IdleButton>()[0];
    game.click(button.center(), MouseButton::Left);
    let selected = game.0.world().resource::<Selection>().battalions().clone();
    assert!(selected.iter().eq(&builders));

    let works_on = |game: &Game| game.sim().battalion(builders[0]).unwrap().works_on();
    for y in 0..12 {
        for x in 0..14 {
            let at = Vec2::new(280.0 + x as f32 * 40.0, 120.0 + y as f32 * 32.0);
            game.click(at, MouseButton::Right);
            if works_on(&game) == Some(hall) {
                return;
            }
        }
    }
    panic!("nobody went to the hall");
}

#[test]
fn a_building_goes_where_it_is_put() {
    let mut game = Game::new(crate::first_match(), SMALLEST);
    let builders = idle(&game);
    game.select(&builders, None);
    let button = game.button(&Action::Build("millstead".into()));

    assert!(game.places::<TipBox>().is_empty(), "nothing to say yet");
    game.point(button);
    assert_eq!(game.places::<TipBox>().len(), 1);
    let world = game.0.world_mut();
    let mut texts = world.query::<&Text>();
    let mut texts = texts.iter(world);
    let shown = texts.any(|text| text.0.starts_with("Earns up to"));
    assert!(shown, "says what it is for");

    let count = |game: &Game| game.sim().buildings().len();
    let before = count(&game);
    game.click(button, MouseButton::Left);
    assert_eq!(count(&game), before, "not under the button");
    // The first open place, going along the middle of the window.
    for x in 0..12 {
        game.click(Vec2::new(300.0 + x as f32 * 40.0, 300.0), MouseButton::Left);
        if count(&game) > before {
            let built = game.sim().buildings().last().unwrap();
            assert_eq!((built.kind(), built.owner()), ("millstead", PLAYER));
            let builder = game.sim().battalion(builders[0]).unwrap();
            assert_eq!(builder.works_on(), Some(built.id()));
            return;
        }
    }
    panic!("nothing was built");
}

#[test]
fn a_wall_goes_up_along_a_drag() {
    let mut game = Game::new(crate::first_match(), SMALLEST);
    let builders = idle(&game);
    game.select(&builders, None);
    let button = game.button(&Action::Build("wall".into()));
    game.click(button, MouseButton::Left);

    let money = game.sim().money(PLAYER);
    let (from, to) = (Vec2::new(420.0, 330.0), Vec2::new(600.0, 260.0));
    game.drag(from, to, MouseButton::Left);
    let walls = game.sim().buildings().iter().filter(|b| b.stats().wall);
    let walls = walls.count() as u32;
    assert!(walls > 3, "{walls} pieces");
    assert_eq!(money - game.sim().money(PLAYER), walls * 15);
    let world = game.0.world_mut();
    let mut drawn = world.query::<&DrawnWall>();
    assert_eq!(drawn.iter(world).count() as u32, walls);
}

#[test]
fn a_click_locks_a_gate() {
    use cairnhold_sim::{Cell, Site};
    let mut sim = crate::first_match();
    let corner = Cell::new(137, 49);
    let gate = sim.found(PLAYER, "gate", Site { corner, turns: 0 });
    let gate = gate.unwrap();
    let mut game = Game::new(sim, SMALLEST);
    game.select(&[], Some(gate));
    for locked in [true, false] {
        let button = game.button(&Action::Gate(gate));
        game.click(button, MouseButton::Left);
        assert_eq!(game.sim().building(gate).unwrap().is_locked(), locked);
    }
}

#[test]
fn a_right_click_on_a_wall_sends_soldiers_onto_it() {
    use cairnhold_sim::{Cell, Site, WALL_TOP};
    let mut sim = crate::first_match();
    sim.found_wall(PLAYER, "wall", Cell::new(131, 49), Cell::new(145, 49));
    let corner = Cell::new(137, 47);
    sim.found(PLAYER, "stairs", Site { corner, turns: 0 })
        .unwrap();
    let own = sim.battalions()[0].id();
    let mut game = Game::new(sim, SMALLEST);
    game.select(&[own], None);
    let top = crate::walls::standing_height(game.sim().map(), 271.0, 99.0);
    let world = game.0.world_mut();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<Camera3d>>();
    let (camera, eye) = cameras.single(world).unwrap();
    let at = camera.world_to_viewport(eye, Vec3::new(271.0, top - 0.5, -99.0));
    game.click(at.unwrap(), MouseButton::Right);
    let to = game.sim().battalion(own).unwrap().destination().unwrap().at;
    assert_eq!(
        game.sim().map().climb(Cell::containing(to)),
        WALL_TOP,
        "{to:?}"
    );
}

#[test]
fn a_power_is_chosen_aimed_and_used() {
    let mut game = Game::new(crate::first_match(), SMALLEST);
    let power = |game: &mut Game, wanted: &str| {
        let buttons = game.places::<PowerButton>();
        let world = game.0.world();
        let found = buttons
            .iter()
            .find(|(button, _)| world.get::<PowerButton>(*button).unwrap().0 == wanted);
        found.map(|(_, place)| place.center())
    };
    assert_eq!(power(&mut game, "clear_springs"), None, "closed");
    let (_, toggle) = game.places::<Toggle>()[0];
    game.click(toggle.center(), MouseButton::Left);
    let springs = power(&mut game, "clear_springs").unwrap();
    // A click tells about it. Points are spent with the button beside that.
    game.click(springs, MouseButton::Left);
    assert!(!game.sim().has_power(PLAYER, "clear_springs"));
    let (_, act) = game.places::<Act>()[0];
    game.click(act.center(), MouseButton::Left);
    assert!(game.sim().has_power(PLAYER, "clear_springs"));
    assert_eq!(game.sim().points(PLAYER), 0);
    // Another click aims it, which closes the panel. A right click gives up.
    let aims = |game: &Game| game.0.world().resource::<Aiming>().0.is_some();
    game.click(springs, MouseButton::Left);
    assert!(aims(&game));
    assert!(game.places::<Act>().is_empty(), "still open");
    let ground = Vec2::new(640.0, 300.0);
    game.click(ground, MouseButton::Right);
    assert!(!aims(&game));
    let ready = |game: &Game| game.sim().power_ready_in(PLAYER, "clear_springs");
    assert_eq!(ready(&game), cairnhold_sim::Fx::ZERO);
    // It is at hand without the panel.
    let springs = power(&mut game, "clear_springs").unwrap();
    game.click(springs, MouseButton::Left);
    game.click(ground, MouseButton::Left);
    assert!(ready(&game) > cairnhold_sim::Fx::ZERO);
    assert!(!aims(&game));
}

#[test]
fn poison_is_aimed_at_an_enemy_with_a_click() {
    let mut sim = crate::first_match();
    let archers = sim.data().battalions["burrcaster"].clone();
    let north = cairnhold_sim::Vec2::from_ints(0, 1);
    let own = sim.battalions().iter().find(|b| b.owner() == PLAYER);
    let near = own.unwrap().position();
    let id = sim.spawn(PLAYER, &archers, near, north);
    let ahead = near + north * cairnhold_sim::Fx::from_int(20);
    let enemy = sim.data().battalions["bridgeward"].clone();
    let enemy = sim.spawn(PlayerId(1), &enemy, ahead, north);
    let mut game = Game::new(sim, SMALLEST);
    game.select(&[id], None);
    // Soldiers aren't drawn here, so one stands in for the enemy.
    let ground = Vec2::new(640.0, 300.0);
    let world = game.0.world_mut();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<Camera3d>>();
    let (camera, eye) = cameras.single(world).unwrap();
    let chest = camera
        .viewport_to_world(eye, ground)
        .unwrap()
        .get_point(40.0);
    let place = Transform::from_translation(chest - Vec3::Y);
    world.spawn((Drawn::for_test(0, enemy, 0.0, None), place));
    game.wait();

    let aims = |game: &Game| game.0.world().resource::<Aiming>().0.is_some();
    let button = game.button(&Action::Volley);
    game.click(button, MouseButton::Left);
    assert!(aims(&game));
    game.click(Vec2::new(300.0, 300.0), MouseButton::Left);
    assert!(aims(&game), "nobody is there");
    let can = |game: &Game| game.sim().battalion(id).unwrap().can_shoot_poison();
    assert_eq!(can(&game), Some(true));
    game.click(ground, MouseButton::Left);
    assert!(!aims(&game));
    assert_eq!(game.sim().battalion(id).unwrap().target(), Some(enemy));
    assert_eq!(can(&game), Some(false));
}

#[test]
fn an_outpost_is_taken_with_a_click() {
    let mut sim = crate::first_match();
    let size = sim.data().buildings["toll_post"].size;
    let own = sim.battalions().iter().find(|b| b.owner() == PLAYER);
    let battalion = own.unwrap().id();
    let near = own.unwrap().position();
    let site = sim.nearest_site(PlayerId::NOBODY, "toll_post", near, 0);
    let post = sim
        .found(PlayerId::NOBODY, "toll_post", site.unwrap())
        .unwrap();
    let middle = site.unwrap().middle(size);
    sim.reveal_map(PLAYER);
    let mut game = Game::new(sim, SMALLEST);
    game.select(&[battalion], None);
    // On the small map, as it may be out of view.
    let (_, map) = game.places::<Surface>()[0];
    let whole = game.sim().map().size();
    let part = Vec2::new(
        middle.x.to_f32() / whole.x.to_f32(),
        1.0 - middle.y.to_f32() / whole.y.to_f32(),
    );
    game.click(map.min + map.size() * part, MouseButton::Right);
    for _ in 0..30 * 20 {
        game.0.world_mut().resource_mut::<Match>().0.step();
    }
    assert_eq!(game.sim().building(post).unwrap().owner(), PLAYER);
}

#[test]
fn a_match_ends_with_a_summary() {
    for (who, word) in [(PlayerId(1), "Victory"), (PLAYER, "Defeat")] {
        let mut sim = crate::first_match();
        sim.order(who, cairnhold_sim::Command::Surrender);
        let mut game = Game::new(sim, SMALLEST);
        let words = |game: &mut Game| -> Vec<String> {
            let texts = game.places::<Text>();
            let world = game.0.world();
            let text = |(text, _): &(Entity, Rect)| world.get::<Text>(*text).unwrap().0.clone();
            texts.iter().map(text).collect()
        };
        assert!(game.places::<ending::Action>().is_empty(), "too early");
        game.0.world_mut().resource_mut::<Match>().0.step();
        game.wait();
        let shown = words(&mut game);
        for wanted in [word, "Battalions trained", "Money earned", "Soldiers lost"] {
            assert!(
                shown.iter().any(|text| text == wanted),
                "{wanted}: {shown:?}"
            );
        }
        let window = Rect::from_corners(Vec2::ZERO, SMALLEST);
        let buttons = game.places::<ending::Action>();
        assert_eq!(buttons.len(), 3);
        check_buttons::<ending::Action>(&mut game, word);
        for (_, place) in &buttons {
            assert_eq!(window.union(*place), window, "{place:?} is cut off");
        }
        let world = game.0.world();
        let is_look = |button: &&(Entity, Rect)| {
            world.get::<ending::Action>(button.0) == Some(&ending::Action::Look)
        };
        let look = buttons.iter().find(is_look).unwrap().1.center();
        game.click(look, MouseButton::Left);
        assert!(game.places::<ending::Action>().is_empty(), "still open");
        assert!(!words(&mut game).iter().any(|text| text == word));
    }
}

/// Each thing of the interface: its place and its words, in a fixed order.
fn everything(game: &mut Game) -> Vec<String> {
    let texts = game.places::<Text>();
    let world = game.0.world();
    let words = |text: Entity| world.get::<Text>(text).unwrap().0.clone();
    let mut all: Vec<String> = texts
        .iter()
        .map(|(text, place)| format!("{:?} {}", place, words(*text)))
        .collect();
    let pictures = game.places::<Picture>();
    let world = game.0.world();
    all.extend(pictures.iter().map(|(picture, place)| {
        let picture = world.get::<Picture>(*picture).unwrap();
        format!("{place:?} {picture:?}")
    }));
    all.sort();
    all
}

#[test]
fn a_match_is_chosen_played_and_left() {
    for size in [SMALLEST, Vec2::new(3440.0, 1440.0)] {
        let mut game = Game::new(Sim::new(0), size);
        crate::matches::leave(game.0.world_mut());
        game.0.world_mut().resource_mut::<Menu>().go(Page::Title);
        game.turn_page();
        check_buttons::<pages::Action>(&mut game, "title");
        game.press(&pages::Action::Go(Page::NewMatch));
        game.turn_page();
        check_buttons::<pages::Action>(&mut game, "new match");
        for choice in [
            pages::Action::Side(Faction::HollowCourt),
            pages::Action::Place(Place::Highland),
            pages::Action::Skill(Skill::Hard),
            pages::Action::Morale,
        ] {
            game.press(&choice);
        }
        game.press(&pages::Action::Begin);
        game.load();
        let sim = game.sim();
        assert_eq!(sim.player(PLAYER).unwrap().faction, Faction::HollowCourt);
        assert_eq!(sim.map().place(), Place::Highland);
        assert!(sim.house_rules().morale && !sim.house_rules().floods);
        assert_eq!(game.0.world().resource::<Terms>().skill, Skill::Hard);
        assert_eq!(game.page(), Page::None);
        assert!(!game.0.world().resource::<Time<Virtual>>().is_paused());

        game.press(&pages::Action::Go(Page::Pause));
        check_buttons::<pages::Action>(&mut game, "pause");
        assert!(game.0.world().resource::<Time<Virtual>>().is_paused());
        game.press(&pages::Action::Go(Page::Title));
        assert_eq!(*game.0.world().resource::<Loading>(), Loading::Title);
        game.turn_page();
        assert!(game.places::<Solid>().is_empty(), "parts of the match stay");
        assert!(!game.places::<pages::Action>().is_empty());
    }
}

#[test]
fn the_next_match_starts_like_the_first() {
    let begin = |game: &mut Game| {
        crate::matches::begin(game.0.world_mut(), Terms::default(), 5);
        game.load();
    };
    let mut game = Game::new(Sim::new(0), SMALLEST);
    begin(&mut game);
    let first = everything(&mut game);
    let camera = game.0.world().resource::<Goal>().at();
    // Leaves something behind of all that a player can do.
    let sim = game.sim();
    let own = sim.battalions().iter().find(|b| b.owner() == PLAYER);
    let own = own.unwrap().id();
    let hall = own_building(sim, "bridgehold");
    game.select(&[own], None);
    game.hit(KeyCode::KeyP);
    game.select(&[], Some(hall));
    game.wait();
    assert_ne!(everything(&mut game), first);
    let map = game.sim().map().clone();
    let world = game.0.world_mut();
    world.resource_mut::<Goal>().look_at(Vec2::ZERO, &map);
    world
        .resource_mut::<Match>()
        .0
        .order(PLAYER, cairnhold_sim::Command::Surrender);
    world.resource_mut::<Match>().0.step();
    game.wait();
    let again = ending::Action::Again;
    game.hit(KeyCode::KeyP);
    game.press(&again);
    game.load();
    assert_eq!(everything(&mut game), first);
    assert_eq!(game.0.world().resource::<Goal>().at(), camera);
    assert!(game.0.world().resource::<Selection>().is_empty());

    // The same building has to show again, though it was the last thing shown.
    let hall = own_building(game.sim(), "bridgehold");
    game.select(&[], Some(hall));
    game.wait();
    assert_ne!(everything(&mut game), first);
}

#[test]
fn escape_ends_what_is_done_before_it_opens_the_menu() {
    let mut game = Game::new(crate::first_match(), SMALLEST);
    let own = game.sim().battalions()[0].id();
    game.select(&[own], None);
    game.hit(KeyCode::Escape);
    assert!(game.0.world().resource::<Selection>().is_empty());
    assert_eq!(game.page(), Page::None);
    game.hit(KeyCode::Escape);
    assert_eq!(game.page(), Page::Pause);

    // F10 opens it at any time, and closing it leaves the selection alone.
    game.hit(KeyCode::Escape);
    game.select(&[own], None);
    game.hit(KeyCode::F10);
    assert_eq!(game.page(), Page::Pause);
    game.press(&menu::Action::Settings);
    game.hit(KeyCode::Escape);
    assert_eq!(game.page(), Page::Pause, "only the settings close");
    game.hit(KeyCode::Escape);
    assert_eq!(game.page(), Page::None);
    assert!(!game.0.world().resource::<Selection>().is_empty());
}

/// Plays on as the game does, with a tape. The player's army marches about.
fn play_on(game: &mut Game, ticks: u32) {
    for tick in 0..ticks {
        let world = game.0.world_mut();
        if tick % 40 == 0 {
            let sim = &mut world.resource_mut::<Match>().0;
            let own = sim.battalions().iter().filter(|b| b.owner() == PLAYER);
            let battalions = own.map(|b| b.id()).collect();
            let at = cairnhold_sim::Vec2::from_ints(90 + tick as i32 % 70, 110);
            let to = cairnhold_sim::Destination { at, facing: None };
            sim.order(PLAYER, cairnhold_sim::Command::Move { battalions, to });
        }
        world.run_system_cached(crate::step_match).unwrap();
    }
}

fn words(game: &mut Game) -> Vec<String> {
    let texts = game.places::<Text>();
    let world = game.0.world();
    let text = |(text, _): &(Entity, Rect)| world.get::<Text>(*text).unwrap().0.clone();
    texts.iter().map(text).collect()
}

/// In a match that has gone on for a while, with a folder for saves.
fn saved_game(folder: &Folder, size: Vec2) -> Game {
    let mut game = Game::new(Sim::new(0), size);
    game.0.insert_resource(folder.shelf());
    matches::begin(game.0.world_mut(), Terms::default(), 5);
    game.load();
    play_on(&mut game, 300);
    game
}

#[test]
fn a_match_that_is_left_can_be_continued() {
    let folder = Folder::new("continue");
    let mut game = saved_game(&folder, SMALLEST);
    game.press(&pages::Action::Go(Page::Pause));
    check_buttons::<pages::Action>(&mut game, "pause");
    let (tick, now) = (game.sim().tick(), game.sim().state_hash());
    game.press(&pages::Action::Go(Page::Title));
    let saves = folder.shelf().list(Kind::Save);
    assert_eq!(saves.len(), 1);
    assert_eq!(saves[0].about.name, AUTOSAVE);
    assert_eq!(saves[0].about.ticks, tick);

    game.turn_page();
    check_buttons::<pages::Action>(&mut game, "title");
    check_buttons::<library::Action>(&mut game, "title");
    game.press(&library::Action::Continue);
    assert_eq!(game.page(), Page::None);
    game.load();
    assert_eq!(game.sim().tick(), tick);
    assert_eq!(game.sim().state_hash(), now, "it goes on as it was");

    // Once it is over, there is nothing to continue.
    let sim = &mut game.0.world_mut().resource_mut::<Match>().0;
    sim.order(PlayerId(1), cairnhold_sim::Command::Surrender);
    play_on(&mut game, 1);
    game.wait();
    assert_eq!(folder.shelf().list(Kind::Save), []);
    matches::leave(game.0.world_mut());
    assert_eq!(folder.shelf().list(Kind::Save), [], "a match that is over");
}

#[test]
fn a_match_is_saved_under_a_name() {
    let folder = Folder::new("save");
    for size in [SMALLEST, Vec2::new(3440.0, 1440.0)] {
        let mut game = saved_game(&folder, size);
        let names = || {
            let saves = folder.shelf().list(Kind::Save);
            let mut names: Vec<_> = saves.into_iter().map(|save| save.about.name).collect();
            names.sort();
            names
        };
        game.press(&pages::Action::Go(Page::Pause));
        game.press(&pages::Action::Go(Page::Save));
        game.write("My");
        game.write(" save");
        check_buttons::<library::Action>(&mut game, "save");
        game.press(&library::Action::Save);
        assert_eq!(game.page(), Page::Pause);
        assert_eq!(
            names(),
            ["My save"],
            "typing replaces the name that is offered"
        );
        assert!(words(&mut game).contains(&"Saved as My save.".into()));

        game.press(&pages::Action::Go(Page::Save));
        assert!(!words(&mut game).contains(&"Replace".into()));
        game.press(&library::Action::Over(0));
        assert!(words(&mut game).contains(&"Replace".into()));
        check_buttons::<library::Action>(&mut game, "save over");
        game.hit(KeyCode::Enter);
        assert_eq!(names(), ["My save"], "it is replaced");

        game.press(&pages::Action::Go(Page::Save));
        game.write("Second");
        game.hit(KeyCode::Escape);
        assert_eq!(game.page(), Page::Pause);
        assert_eq!(names(), ["My save"], "Escape saves nothing");
    }
}

#[test]
fn saves_are_looked_through_loaded_and_deleted() {
    let folder = Folder::new("load");
    for size in [SMALLEST, Vec2::new(3440.0, 1440.0)] {
        let mut game = saved_game(&folder, size);
        let shelf = folder.shelf();
        let ticks = game.sim().tick();
        let state = game.sim().state_hash();
        for name in 0..9 {
            let name = format!("Save {name}");
            let saved = game.0.world_mut().run_system_cached_with(
                |In(name): In<String>, mut keeper: crate::saving::Keeper| keeper.save(&name),
                name,
            );
            saved.unwrap().unwrap();
        }
        let old = shelf.list(Kind::Save).pop().unwrap();
        let text = std::fs::read_to_string(&old.file).unwrap();
        let version = format!("version:\"{}\"", crate::records::VERSION);
        std::fs::write(&old.file, text.replace(&version, "version:\"0.0.9\"")).unwrap();

        game.press(&pages::Action::Go(Page::Pause));
        game.press(&pages::Action::Go(Page::Load));
        game.turn_page();
        check_buttons::<library::Action>(&mut game, "load");
        assert!(words(&mut game).contains(&"0:15".into()));

        // The last ones are further down.
        let entries = shelf.list(Kind::Save);
        let last = entries.len() - 1;
        let window = Rect::from_corners(Vec2::ZERO, size);
        let (mut rows, mut scrolled) = (game.places::<library::Action>(), 0);
        let is_last = |game: &Game, row: &(Entity, Rect)| {
            let action = game.0.world().get::<library::Action>(row.0);
            action == Some(&library::Action::Pick(last))
        };
        while let Some(row) = rows.iter().find(|row| is_last(&game, row))
            && row.1.max.y > window.max.y * 0.96
        {
            assert!(scrolled < 100, "it doesn't scroll");
            scrolled += 1;
            game.scroll(rows[0].1.center().with_y(size.y / 2.0), -1.0);
            rows = game.places::<library::Action>();
        }
        assert!(scrolled > 0);
        game.press(&library::Action::Pick(last));
        let shown = words(&mut game);
        assert!(shown.iter().any(|text| text.starts_with("Can't be opened")));
        let opens = |game: &mut Game| {
            let buttons = game.places::<library::Action>();
            let world = game.0.world();
            let action = |button: &(Entity, Rect)| *world.get::<library::Action>(button.0).unwrap();
            buttons
                .iter()
                .map(action)
                .any(|a| a == library::Action::Open)
        };
        assert!(!opens(&mut game), "from another version");

        game.press(&library::Action::Delete);
        check_buttons::<library::Action>(&mut game, "delete");
        game.press(&library::Action::KeepIt);
        assert_eq!(shelf.list(Kind::Save).len(), entries.len());
        game.press(&library::Action::Delete);
        game.press(&library::Action::DeleteForGood);
        assert_eq!(shelf.list(Kind::Save), entries[..last]);
        assert!(opens(&mut game), "the next one is chosen");

        game.press(&library::Action::Open);
        game.load();
        assert_eq!((game.sim().tick(), game.sim().state_hash()), (ticks, state));
        for entry in shelf.list(Kind::Save) {
            shelf.remove(&entry).unwrap();
        }
    }
}

#[test]
fn a_match_that_ends_can_be_watched_again() {
    #[derive(Resource)]
    struct Redrawn(u32);
    let folder = Folder::new("replay");
    for size in [SMALLEST, Vec2::new(3440.0, 1440.0)] {
        let mut game = saved_game(&folder, size);
        game.0
            .insert_resource(Redrawn(0))
            .add_systems(replay::Redraw, |mut times: ResMut<Redrawn>| times.0 += 1);
        play_on(&mut game, 1300);
        let half = (game.sim().tick(), game.sim().state_hash());
        play_on(&mut game, 500);
        // The player gives up, which is an order like any other.
        let sim = &mut game.0.world_mut().resource_mut::<Match>().0;
        sim.order(PLAYER, cairnhold_sim::Command::Surrender);
        play_on(&mut game, 1);
        game.wait();
        let end = (game.sim().tick(), game.sim().state_hash());
        let kept = folder.shelf().list(Kind::Replay);
        assert_eq!(kept[0].about.name, "Lost in the valley");
        assert_eq!(
            (kept[0].about.ticks, kept[0].about.won),
            (end.0, Some(false))
        );

        check_buttons::<ending::Action>(&mut game, "summary");
        assert_eq!(game.places::<ending::Action>().len(), 4);
        game.press(&ending::Action::Watch);
        game.load();
        assert_eq!(game.sim().tick(), 1, "a click plays one tick here");
        check_buttons::<replay::Action>(&mut game, "replay");
        assert_eq!(game.places::<replay::Action>().len(), 8);
        assert!(game.places::<Solid>().is_empty(), "nobody plays this");

        // Both sides show, and then only what one of them sees.
        let seen = |game: &Game| {
            let current = game.0.world().resource::<Match>();
            current
                .view()
                .buildings()
                .filter(|b| b.stats().haven)
                .count()
        };
        assert_eq!(seen(&game), 2);
        for eyes in [1, 2] {
            game.press(&replay::Action::See(eyes));
            assert_eq!(seen(&game), 1, "their own fortress");
        }
        game.press(&replay::Action::See(0));

        let time = |game: &Game| *game.0.world().resource::<Time<Virtual>>();
        game.press(&replay::Action::Speed(3));
        assert_eq!(time(&game).relative_speed(), 8.0);
        assert!(!time(&game).is_paused());
        game.press(&replay::Action::Play);
        assert!(time(&game).is_paused());

        // Along the line: to near the end, back to the middle, and on from there.
        // A drag may end over the field.
        let (_, line) = game.places::<replay::Line>()[0];
        let go = |game: &mut Game, from: f32, share: f32| {
            let [from, to] = [from, share].map(|share| line.min.x + line.width() * share);
            let y = line.max.y - 8.0;
            let end = if from == to { y } else { size.y * 0.4 };
            game.drag(Vec2::new(from, y), Vec2::new(to, end), MouseButton::Left);
            while game.0.world().resource::<Watching>().is_seeking() {
                game.0.update();
            }
            game.wait();
            game.sim().tick()
        };
        for (from, share) in [(0.9, 0.9), (0.6, 0.5), (0.25, 0.25)] {
            let (there, wanted) = (go(&mut game, from, share), share * end.0 as f32);
            assert!(
                (there as f32 - wanted).abs() < 25.0,
                "{there}, not {wanted}"
            );
        }
        while game.sim().tick() < half.0 {
            game.0
                .world_mut()
                .run_system_cached(crate::step_match)
                .unwrap();
        }
        assert_eq!(game.sim().state_hash(), half.1, "it goes as it went");
        let redrawn = game.0.world().resource::<Redrawn>().0;
        assert!(redrawn >= 5, "after each jump and look: {redrawn}");
        go(&mut game, 0.998, 0.998);
        assert_eq!((game.sim().tick(), game.sim().state_hash()), end);
        assert!(words(&mut game).contains(&"Again".into()));
        assert!(
            game.places::<ending::Action>().is_empty(),
            "no summary again"
        );
        assert_eq!(
            folder.shelf().list(Kind::Replay).len(),
            1,
            "it isn't kept twice"
        );

        game.press(&replay::Action::Play);
        assert!(game.sim().tick() < 100 && !time(&game).is_paused());

        game.hit(KeyCode::Escape);
        assert_eq!(game.page(), Page::Pause);
        check_buttons::<pages::Action>(&mut game, "pause of a replay");
        let leave = pages::Action::Go(Page::Replays);
        let (_, place) = *game.places::<pages::Action>().last().unwrap();
        assert!(place.max.y < size.y);
        game.0.world_mut().resource_mut::<Menu>().go(Page::None);
        game.wait();
        game.press(&leave);
        game.turn_page();
        assert_eq!(*game.0.world().resource::<Loading>(), Loading::Title);
        assert_eq!(time(&game).relative_speed(), 1.0);
        check_buttons::<library::Action>(&mut game, "replays");
        game.press(&library::Action::Delete);
        game.press(&library::Action::DeleteForGood);
        assert_eq!(folder.shelf().list(Kind::Replay), []);
        assert_eq!(folder.shelf().list(Kind::Save), [], "a replay isn't saved");
    }
}
