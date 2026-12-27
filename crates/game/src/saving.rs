//! Saves the match that is on: when the player asks, each minute, and when it is left. With
//! each goes a picture of the field.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, PoisonError},
    time::{SystemTime, UNIX_EPOCH},
};

use bevy::{
    asset::RenderAssetUsages,
    camera::RenderTarget,
    ecs::system::SystemParam,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    tasks::AsyncComputeTaskPool,
};
use cairnhold_sim::Place;
use jiff::{Timestamp, ZonedDateTime};

use crate::{
    Match,
    loading::{Loading, loaded},
    matches::{PerMatch, SetUp, Terms},
    menu::{Menu, Page},
    records::{self, AUTOSAVE, About, CHECK, Entry, Feed, Kind, Shelf, Tape},
    step_match,
};

/// The size of a picture of the field, twice as large as a list shows it.
const PICTURE: UVec2 = UVec2::new(848, 480);

pub struct SavingPlugin;

/// Pictures of the field, as they are taken and written.
#[derive(Resource, Default)]
struct Photos {
    /// The last one that was taken.
    last: Arc<Mutex<Option<Image>>>,
    /// Whether one is being taken.
    is_taken: bool,
    /// Files that the next one is for.
    wanted: Vec<PathBuf>,
}

/// Whatever it takes to save the match that is on.
#[derive(SystemParam)]
pub struct Keeper<'w> {
    shelf: Res<'w, Shelf>,
    current: Res<'w, Match>,
    terms: Option<Res<'w, Terms>>,
    tape: Option<Res<'w, Tape>>,
    feed: Option<Res<'w, Feed>>,
    photos: Option<ResMut<'w, Photos>>,
}

/// The match that has just ended, to watch it again.
#[derive(Resource, Default)]
pub struct Finished(pub Option<Entry>);

/// What came of a match, in a few words.
fn result(won: Option<bool>, place: Place) -> String {
    let word = match won {
        Some(true) => "Won",
        Some(false) => "Lost",
        None => "Nobody won",
    };
    let place = match place {
        Place::Valley => "in the valley",
        Place::Highland => "on the highland",
    };
    format!("{word} {place}")
}

impl Plugin for SavingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Photos>()
            .init_resource::<Finished>()
            .init_resource::<Shelf>()
            .add_systems(
                FixedUpdate,
                save_each_minute.after(step_match).run_if(loaded),
            )
            .add_systems(
                SetUp,
                |photos: Res<Photos>, mut finished: ResMut<Finished>| {
                    finished.0 = None;
                    // It shows another match.
                    *photos.last.lock().unwrap_or_else(PoisonError::into_inner) = None;
                },
            )
            .add_systems(Update, (look_before_the_menu, close))
            .add_systems(
                Last,
                autosave.run_if(on_message::<AppExit>.and_then(resource_equals(Loading::Done))),
            );
    }
}

impl Keeper<'_> {
    /// Whether the match can be gone on with later: it isn't over, isn't a replay, and all
    /// of it was recorded.
    pub fn can_save(&self) -> bool {
        self.shelf.0.is_some()
            && self.tape.is_some()
            && self.feed.is_none()
            && self.current.0.ending().is_none()
    }

    pub fn shelf(&self) -> &Shelf {
        &self.shelf
    }

    /// A name for a save, if the player has no better one.
    pub fn name(&self) -> String {
        self.about("")
            .map(|about| about.place())
            .unwrap_or_default()
    }

    fn about(&self, name: &str) -> Option<About> {
        let sim = &self.current.0;
        Some(About {
            version: records::VERSION.into(),
            name: name.into(),
            when: now(),
            terms: self.terms.as_deref()?.clone(),
            seed: self.tape.as_deref()?.seed,
            ticks: sim.tick(),
            won: records::won(sim),
        })
    }

    /// Saves the match under a name. Returns the file.
    pub fn save(&mut self, name: &str) -> Result<PathBuf, String> {
        let (Some(about), Some(tape)) = (self.about(name), &self.tape) else {
            return Err("this match isn't recorded".into());
        };
        let file = self.shelf.keep(Kind::Save, &about, &tape.course)?;
        if let Some(photos) = &mut self.photos {
            photos.put(file.with_extension("jpg"));
        }
        Ok(file)
    }
}

impl Photos {
    /// Writes the last picture to a file, or the one that is being taken.
    fn put(&mut self, file: PathBuf) {
        if self.is_taken {
            self.wanted.push(file);
            return;
        }
        // Not in the background, as the game may be about to close.
        write(&self.last, &[file]);
    }
}

fn write(picture: &Mutex<Option<Image>>, files: &[PathBuf]) {
    let picture = picture.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(picture) = picture.clone() else {
        return;
    };
    match picture.try_into_dynamic() {
        Ok(picture) => {
            let picture = picture.to_rgb8();
            for file in files {
                if let Err(error) = picture.save(file) {
                    warn!("can't write {}: {error}", file.display());
                }
            }
        }
        Err(error) => warn!("can't keep a picture of the match: {error}"),
    }
}

/// Reads a picture that was kept with a match.
pub fn read_picture(file: &Path) -> Option<Image> {
    use bevy::image::{CompressedImageFormats, ImageSampler, ImageType};
    let bytes = std::fs::read(file).ok()?;
    Image::from_buffer(
        &bytes,
        ImageType::Extension("jpg"),
        CompressedImageFormats::NONE,
        true,
        ImageSampler::linear(),
        RenderAssetUsages::RENDER_WORLD,
    )
    .ok()
}

/// Seconds since 1970.
fn now() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(0, |now| now.as_secs())
}

/// Saves the match for the title screen's first button.
pub fn autosave(mut keeper: Keeper) {
    if keeper.can_save()
        && let Err(error) = keeper.save(AUTOSAVE)
    {
        error!("can't save the match: {error}");
    }
}

fn save_each_minute(
    mut keeper: Keeper,
    cameras: Query<&RenderTarget, With<Camera3d>>,
    mut commands: Commands,
    mut last: PerMatch<u64>,
) {
    let tick = keeper.current.0.tick();
    let last = last.get();
    if !tick.is_multiple_of(CHECK) || tick == 0 || *last == tick || !keeper.can_save() {
        return;
    }
    *last = tick;
    if let Some(photos) = &mut keeper.photos {
        take(photos, &cameras, &mut commands);
    }
    if let Err(error) = keeper.save(AUTOSAVE) {
        error!("can't save the match: {error}");
    }
}

/// The game takes a picture when the menu opens, as the field is gone when it is needed.
fn look_before_the_menu(
    menu: Option<Res<Menu>>,
    keeper: Keeper,
    cameras: Query<&RenderTarget, With<Camera3d>>,
    mut commands: Commands,
    mut was: Local<Page>,
) {
    let page = menu.map_or(Page::None, |menu| menu.page());
    let opens = *was == Page::None && page == Page::Pause;
    *was = page;
    if opens
        && keeper.can_save()
        && let Some(mut photos) = keeper.photos
    {
        take(&mut photos, &cameras, &mut commands);
    }
}

/// Once a match is over, it is kept to watch again, and there is nothing to go on with.
pub fn close(
    keeper: Keeper,
    loading: Option<Res<Loading>>,
    cameras: Query<&RenderTarget, With<Camera3d>>,
    mut finished: ResMut<Finished>,
    mut commands: Commands,
    mut done: PerMatch<bool>,
) {
    let is_over = loading.is_some_and(|loading| *loading == Loading::Done)
        && keeper.tape.is_some()
        && keeper.feed.is_none()
        && keeper.current.0.ending().is_some();
    if !is_over || std::mem::replace(done.get(), true) || keeper.shelf.0.is_none() {
        return;
    }
    if let (Some(terms), Some(tape)) = (&keeper.terms, &keeper.tape)
        && let Some(about) = keeper.about(&result(records::won(&keeper.current.0), terms.place))
    {
        match keeper.shelf.keep(Kind::Replay, &about, &tape.course) {
            Ok(file) => {
                if let Some(mut photos) = keeper.photos {
                    take(&mut photos, &cameras, &mut commands);
                    photos.put(file.with_extension("jpg"));
                }
                finished.0 = Some(Entry { file, about });
            }
            Err(error) => error!("can't keep the match to watch again: {error}"),
        }
    }
    if let Some(save) = keeper.shelf.autosave()
        && let Err(error) = keeper.shelf.remove(&save)
    {
        warn!("can't remove the last autosave: {error}");
    }
}

/// Takes a picture of the field, without the interface.
fn take(
    photos: &mut Photos,
    cameras: &Query<&RenderTarget, With<Camera3d>>,
    commands: &mut Commands,
) {
    let Some(RenderTarget::Image(target)) = cameras.iter().next() else {
        return;
    };
    photos.is_taken = true;
    let picture = Screenshot::image(target.handle.clone());
    commands.spawn(picture).observe(develop);
}

fn develop(captured: On<ScreenshotCaptured>, mut photos: ResMut<Photos>) {
    photos.is_taken = false;
    let files = std::mem::take(&mut photos.wanted);
    let (large, last) = (captured.image.clone(), photos.last.clone());
    AsyncComputeTaskPool::get()
        .spawn(async move {
            if let Some(small) = shrink(large) {
                *last.lock().unwrap_or_else(PoisonError::into_inner) = Some(small);
                write(&last, &files);
            }
        })
        .detach();
}

/// The middle of a picture, in the shape and size that lists show.
fn shrink(large: Image) -> Option<Image> {
    let large = large.try_into_dynamic().ok()?;
    let (size, corner) = part(UVec2::new(large.width(), large.height()));
    let small = large
        .crop_imm(corner.x, corner.y, size.x, size.y)
        .thumbnail_exact(PICTURE.x, PICTURE.y);
    Some(Image::from_dynamic(
        small,
        true,
        RenderAssetUsages::MAIN_WORLD,
    ))
}

/// The size and corner of the largest part of a picture that has the shape of `PICTURE`.
fn part(whole: UVec2) -> (UVec2, UVec2) {
    let size = UVec2::new(
        whole.x.min(whole.y * PICTURE.x / PICTURE.y),
        whole.y.min(whole.x * PICTURE.y / PICTURE.x),
    );
    let size = size.max(UVec2::ONE);
    (size, (whole - size) / 2)
}

/// When something was kept, as one would say it now.
pub fn day_and_time(when: u64) -> String {
    say(when, &ZonedDateTime::now())
}

fn say(when: u64, now: &ZonedDateTime) -> String {
    let at = i64::try_from(when)
        .ok()
        .and_then(|when| Timestamp::from_second(when).ok())
        .unwrap_or(now.timestamp())
        .to_zoned_datetime(now.time_zone().clone());
    let is_day_before = now.date().yesterday().is_ok_and(|day| day == at.date());
    let day = if at.date() == now.date() {
        "Today".into()
    } else if is_day_before {
        "Yesterday".into()
    } else if at.year() == now.year() {
        at.strftime("%-d %B").to_string()
    } else {
        at.strftime("%-d %B %Y").to_string()
    };
    format!("{day}, {}", at.strftime("%H:%M"))
}

#[cfg(test)]
mod tests {
    use jiff::civil::date;

    use super::*;

    #[test]
    fn a_replay_is_named_after_what_came_of_it() {
        assert_eq!(result(Some(true), Place::Valley), "Won in the valley");
        assert_eq!(result(Some(false), Place::Highland), "Lost on the highland");
        assert_eq!(result(None, Place::Valley), "Nobody won in the valley");
    }

    #[test]
    fn days_are_named_as_one_would() {
        let at = |year, month, day, hour, minute| {
            let time = date(year, month, day).at(hour, minute, 0, 0);
            time.in_tz("Europe/London").unwrap()
        };
        let now = at(2027, 1, 1, 0, 30);
        for (then, words) in [
            (at(2027, 1, 1, 0, 5), "Today, 00:05"),
            // Less than an hour ago, but on the day before, and in another year.
            (at(2026, 12, 31, 23, 50), "Yesterday, 23:50"),
            (at(2026, 12, 30, 18, 30), "30 December 2026, 18:30"),
        ] {
            assert_eq!(say(then.timestamp().as_second() as u64, &now), words);
        }
        let summer = at(2026, 7, 4, 9, 7);
        let now = at(2026, 12, 27, 12, 0);
        let when = summer.timestamp().as_second() as u64;
        assert_eq!(say(when, &now), "4 July, 09:07", "in the time of that day");
    }

    #[test]
    fn a_picture_keeps_its_shape() {
        for whole in [(1280, 720), (3440, 1440), (1024, 768), (1, 1)] {
            let whole = UVec2::from(whole);
            let (size, corner) = part(whole);
            assert!((corner + size).cmple(whole).all(), "{whole}");
            if whole.x > 1 {
                let shape = size.as_vec2().x / size.as_vec2().y;
                assert!((shape - 848.0 / 480.0).abs() < 0.01, "{whole}: {shape}");
            }
        }
    }
}
