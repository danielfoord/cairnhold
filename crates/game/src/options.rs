//! Command-line options.

use std::path::PathBuf;

use bevy::math::{UVec2, Vec2};

use crate::settings::Preset;
use cairnhold_ai::Skill;
use cairnhold_sim::{Faction, HouseRules, Place};

pub const USAGE: &str = "\
usage: cairnhold-game [--title] [--screenshot FILE.png [--interface] [--click X,Y]... [--point X,Y]] [--view EAST,NORTH,DISTANCE,TURN] [--select-all] [--bench] [--quality low|medium|high] [--settings] [--loading] [--ending] [--fight] [--build KIND] [--town] [--select KIND] [--upgraded] [--reveal] [--skip SECONDS] [--size WIDTHxHEIGHT] [--level easy|medium|hard] [--map valley|highland] [--side valemark|court] [--morale] [--floods] [--records FOLDER]

Opens the title screen. With any option about a match, that match starts at once.

  --title       the title screen, whatever else is given
  --screenshot  save one picture without opening a window, then quit
  --interface   with --screenshot: the interface too, not only the match
  --click       with --interface: click there first, in pixels. More than one go in turn
  --point       with --interface: leave the pointer there, such as over a button
  --view        start the camera at a place, in metres, turned by degrees
  --select-all  start with all of your battalions selected
  --bench       measure 1,000 marching soldiers without a window, then quit
  --quality     graphics for this run only, instead of the saved settings
  --settings    start with the settings screen open
  --loading     with --interface: only what is shown while the match loads
  --ending      start with the match won, after --skip
  --fight       start with the two armies attacking each other
  --build       start with a kind of building ready to place, such as millstead
  --town        start with one of each building, and battalions in training
  --select      start with a kind of building selected, such as muster_hall
  --upgraded    start with every upgrade on every battalion
  --reveal      show the whole map, as --fight does
  --skip        start this many seconds into the match, such as 160 with --floods to see one come
  --size        the size of the window or picture, such as 1920x1080
  --level       how well the opponent plays. Medium if left out
  --map         where the match is played. The valley if left out
  --side        whom you play, except with --fight, --town and --upgraded. The Valemark if left out
  --morale      battalions who lose too many run away for a while
  --floods      the river floods and freezes
  --records     keep saved matches in this folder, instead of with the settings";

/// Where the camera starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub east: f32,
    pub north: f32,
    pub distance: f32,
    pub turn: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    pub title: bool,
    pub screenshot: Option<PathBuf>,
    pub interface: bool,
    pub clicks: Vec<Vec2>,
    pub point: Option<Vec2>,
    pub view: Option<View>,
    pub select_all: bool,
    pub bench: bool,
    pub quality: Option<Preset>,
    pub settings: bool,
    pub loading: bool,
    pub ending: bool,
    pub fight: bool,
    pub build: Option<String>,
    pub town: bool,
    pub select: Option<String>,
    pub upgraded: bool,
    pub reveal: bool,
    pub skip: u32,
    pub size: Option<UVec2>,
    pub level: Option<Skill>,
    pub place: Option<Place>,
    pub side: Option<Faction>,
    pub rules: HouseRules,
    pub records: Option<PathBuf>,
}

impl Options {
    /// Whether the match is set up to look at something, without an opponent who acts.
    pub fn is_scene(&self) -> bool {
        let in_valley = self.place.unwrap_or_default() == Place::Valley;
        self.bench || self.fight || self.town || self.upgraded || self.reveal && in_valley
    }

    /// Whether to open the title screen instead of a match.
    pub fn opens_title(&self) -> bool {
        // These don't say anything about a match.
        let others = Self {
            size: self.size,
            quality: self.quality,
            settings: self.settings,
            records: self.records.clone(),
            ..Self::default()
        };
        self.title || *self == others
    }

    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut options = Self::default();
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or(format!("{flag} needs a value"));
            match flag.as_str() {
                "--screenshot" => options.screenshot = Some(value()?.into()),
                "--title" => options.title = true,
                "--interface" => options.interface = true,
                "--click" => options.clicks.push(parse_point(&value()?)?),
                "--point" => options.point = Some(parse_point(&value()?)?),
                "--view" => options.view = Some(parse_view(&value()?)?),
                "--select-all" => options.select_all = true,
                "--bench" => options.bench = true,
                "--settings" => options.settings = true,
                "--loading" => options.loading = true,
                "--ending" => options.ending = true,
                "--fight" => options.fight = true,
                "--build" => options.build = Some(value()?),
                "--size" => options.size = Some(parse_size(&value()?)?),
                "--reveal" => options.reveal = true,
                "--skip" => {
                    let seconds = value()?;
                    options.skip = seconds.parse().map_err(|_| {
                        format!("--skip needs a whole number of seconds, got {seconds}")
                    })?;
                }
                "--upgraded" => options.upgraded = true,
                "--morale" => options.rules.morale = true,
                "--floods" => options.rules.floods = true,
                "--town" => options.town = true,
                "--records" => options.records = Some(value()?.into()),
                "--select" => options.select = Some(value()?),
                "--level" => {
                    let name = value()?;
                    let skill = Skill::parse(&name);
                    options.level = Some(skill.ok_or(format!("unknown level: {name}"))?);
                }
                "--map" => {
                    let name = value()?;
                    let place = Place::parse(&name);
                    options.place = Some(place.ok_or(format!("unknown map: {name}"))?);
                }
                "--side" => {
                    options.side = match value()?.as_str() {
                        "valemark" => Some(Faction::Valemark),
                        "court" => Some(Faction::HollowCourt),
                        other => return Err(format!("unknown side: {other}")),
                    }
                }
                "--quality" => {
                    let name = value()?;
                    let preset = Preset::parse(&name);
                    options.quality = Some(preset.ok_or(format!("unknown quality: {name}"))?);
                }
                _ => return Err(format!("unknown argument: {flag}")),
            }
        }
        if options.interface && options.screenshot.is_none() {
            return Err("--interface is only for --screenshot".into());
        }
        let acts = options.point.is_some() || !options.clicks.is_empty();
        if !options.interface && (acts || options.loading) {
            return Err("--click, --point and --loading are only for --interface".into());
        }
        let scene = options.bench || options.fight || options.town || options.upgraded;
        if scene && options.place.unwrap_or_default() != Place::Valley {
            let scenes = "--bench, --fight, --town and --upgraded";
            return Err(format!("{scenes} are only in the valley"));
        }
        Ok(options)
    }
}

fn parse_size(text: &str) -> Result<UVec2, String> {
    let sides = text.split_once('x');
    let sides = sides.and_then(|(x, y)| Some(UVec2::new(x.parse().ok()?, y.parse().ok()?)));
    sides
        .filter(|size| size.min_element() > 0)
        .ok_or(format!("--size needs a size such as 1920x1080, got {text}"))
}

fn parse_point(text: &str) -> Result<Vec2, String> {
    let numbers: Result<Vec<f32>, _> = text.split(',').map(str::parse).collect();
    match numbers.as_deref() {
        Ok(&[x, y]) if x.is_finite() && y.is_finite() => Ok(Vec2::new(x, y)),
        _ => Err(format!("a place needs two numbers, got {text}")),
    }
}

fn parse_view(text: &str) -> Result<View, String> {
    let numbers: Result<Vec<f32>, _> = text.split(',').map(str::parse).collect();
    match numbers.as_deref() {
        Ok(&[east, north, distance, turn]) if numbers.iter().flatten().all(|n| n.is_finite()) => {
            Ok(View {
                east,
                north,
                distance,
                turn,
            })
        }
        _ => Err(format!("--view needs four numbers, got {text}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options, String> {
        Options::parse(args.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn house_rules_have_to_be_asked_for() {
        let rules = |args: &[&str]| parse(args).unwrap().rules;
        assert_eq!(rules(&[]), HouseRules::default());
        let floods = HouseRules {
            floods: true,
            ..HouseRules::default()
        };
        assert_eq!(rules(&["--floods"]), floods);
        let both = HouseRules {
            morale: true,
            floods: true,
        };
        assert_eq!(rules(&["--morale", "--floods"]), both);
    }

    #[test]
    fn reads_options() {
        assert_eq!(parse(&[]), Ok(Options::default()));
        let options = parse(&["--screenshot", "a.png", "--view", "1,2,3.5,-4"]).unwrap();
        assert_eq!(options.screenshot, Some("a.png".into()));
        assert!(!options.select_all);
        assert!(!options.interface);
        let options = parse(&["--screenshot", "a.png", "--interface"]).unwrap();
        assert!(options.interface);
        let mut args = vec!["--screenshot", "a.png", "--interface", "--click", "1,2"];
        args.extend(["--click", "3,4", "--point", "5,6.5"]);
        let options = parse(&args).unwrap();
        assert_eq!(options.clicks, [Vec2::new(1.0, 2.0), Vec2::new(3.0, 4.0)]);
        assert_eq!(options.point, Some(Vec2::new(5.0, 6.5)));
        let size = parse(&["--size", "1920x1080"]).unwrap().size;
        assert_eq!(size, Some(UVec2::new(1920, 1080)));
        assert_eq!(parse(&["--skip", "160"]).unwrap().skip, 160);
        assert!(parse(&["--select-all"]).unwrap().select_all);
        let level = parse(&["--level", "hard"]).unwrap().level;
        assert_eq!(level, Some(Skill::Hard));
        assert!(parse(&["--level", "unfair"]).is_err());
        assert_eq!(parse(&[]).unwrap().place, None);
        let place = parse(&["--map", "highland"]).unwrap().place;
        assert_eq!(place, Some(Place::Highland));
        assert!(parse(&["--map", "moon"]).is_err());
        assert!(parse(&["--map", "highland", "--town"]).is_err());
        assert!(
            !parse(&["--map", "highland", "--reveal"])
                .unwrap()
                .is_scene()
        );
        let side = |name| parse(&["--side", name]).unwrap().side;
        assert_eq!(side("court"), Some(Faction::HollowCourt));
        assert_eq!(side("valemark"), Some(Faction::Valemark));
        assert!(parse(&["--side", "moon"]).is_err());
        let quality = parse(&["--quality", "low"]).unwrap().quality;
        assert_eq!(quality, Some(Preset::Low));
        let view = parse(&["--view", "1,2,3.5,-4"]).unwrap().view.unwrap();
        assert_eq!((view.east, view.turn), (1.0, -4.0));
    }

    #[test]
    fn the_title_opens_unless_a_match_is_asked_for() {
        for (args, wanted) in [
            (&[][..], true),
            (&["--quality", "low", "--size", "1920x1080"], true),
            (&["--settings"], true),
            (&["--title", "--screenshot", "a.png", "--interface"], true),
            (&["--screenshot", "a.png"], false),
            (&["--map", "valley"], false),
            (&["--side", "valemark"], false),
            (&["--level", "medium"], false),
            (&["--morale"], false),
            (&["--fight"], false),
            (&["--bench"], false),
        ] {
            assert_eq!(parse(args).unwrap().opens_title(), wanted, "{args:?}");
        }
    }

    #[test]
    fn rejects_bad_options() {
        for args in [
            &["--screenshot"][..],
            &["--picture", "a.png"],
            &["--build"],
            &["--interface"],
            &["--loading"],
            &["--screenshot", "a.png", "--point", "1,2"],
            &["--screenshot", "a.png", "--interface", "--point", "1"],
            &["--screenshot", "a.png", "--interface", "--click", "1,NaN"],
            &["--view", "1,2,3"],
            &["--quality", "best"],
            &["--view", "1,2,3,NaN"],
            &["--skip", "soon"],
            &["--size", "1920"],
            &["--size", "0x1080"],
        ] {
            assert!(parse(args).is_err(), "accepted {args:?}");
        }
    }
}
