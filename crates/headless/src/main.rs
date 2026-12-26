//! Plays a battle without a window and writes the result as JSON.

mod battle;
mod matchups;
mod skirmish;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use battle::Scenario;
use cairnhold_sim::{GameData, HouseRules, Place};
use skirmish::Setup;

const USAGE: &str = "usage: cairnhold-headless SCENARIO [--seed N] [--units FILE] [--out FILE]
       cairnhold-headless --matchups N [--units FILE] [--out FILE]
       cairnhold-headless --skirmish MINUTES [--map MAP] [--seed N] [--out FILE]
       cairnhold-headless --matches N [--map MAP] [--out FILE]
       cairnhold-headless --levels N [--map MAP] [--out FILE]

MAP is valley or highland. Whole matches also take --morale, with which battalions
who lose too many run away, and --floods, with which the river floods and freezes.";

#[derive(Debug, PartialEq, Eq)]
enum Task {
    Battle {
        scenario: PathBuf,
        seed: u64,
    },
    /// Duels between all units, this many for each pair.
    Matchups(u64),
    /// Whole matches between computer players, this many for each pairing.
    Matches(u64),
    /// The same between levels of computer players.
    Levels(u64),
    /// A match between two computer players.
    Skirmish {
        minutes: u64,
        seed: u64,
    },
}

#[derive(Debug, PartialEq, Eq)]
struct Options {
    task: Task,
    /// Where whole matches are played, and by which rules.
    setup: Setup,
    /// Battalion stats to use in place of the game's own.
    units: Option<PathBuf>,
    /// Written to the terminal if there is none.
    out: Option<PathBuf>,
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Options, String> {
    let (mut scenario, mut seed, mut out) = (None, 0, None);
    let (mut matchups, mut units) = (None, None);
    let (mut skirmish, mut matches, mut levels) = (None, None, None);
    let mut place = None;
    let mut rules = HouseRules::default();
    let number = |flag: &str, value: Option<String>| -> Result<u64, String> {
        let value = value.ok_or(format!("{flag} needs a number"))?;
        value
            .parse()
            .map_err(|_| format!("{flag} needs a number, got {value}"))
    };
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => seed = number(&arg, args.next())?,
            "--matchups" => matchups = Some(number(&arg, args.next())?),
            "--matches" => matches = Some(number(&arg, args.next())?),
            "--levels" => levels = Some(number(&arg, args.next())?),
            "--map" => {
                let name = args.next().ok_or("--map needs a name")?;
                place = Some(Place::parse(&name).ok_or(format!("unknown map: {name}"))?);
            }
            "--morale" => rules.morale = true,
            "--floods" => rules.floods = true,
            "--skirmish" => skirmish = Some(number(&arg, args.next())?),
            "--units" => units = Some(args.next().ok_or("--units needs a file")?.into()),
            "--out" => out = Some(args.next().ok_or("--out needs a file")?.into()),
            flag if flag.starts_with('-') => return Err(format!("unknown argument: {flag}")),
            _ if scenario.is_some() => return Err(format!("one scenario at a time, not {arg}")),
            _ => scenario = Some(arg.into()),
        }
    }
    let whole = skirmish.map(|minutes| Task::Skirmish { minutes, seed });
    if let Some(task) = whole
        .or(matches.map(Task::Matches))
        .or(levels.map(Task::Levels))
    {
        if scenario.is_some() || matchups.is_some() || units.is_some() {
            let problem = "goes without a scenario, --matchups or --units";
            return Err(format!("a whole match {problem}"));
        }
        if matches!(task, Task::Matches(0) | Task::Levels(0)) {
            return Err("--matches and --levels must be above 0".into());
        }
        let place = place.unwrap_or_default();
        return Ok(Options {
            task,
            setup: Setup { place, rules },
            units,
            out,
        });
    }
    if place.is_some() {
        return Err("--map is for whole matches".into());
    }
    if rules != HouseRules::default() {
        return Err("--morale and --floods are for whole matches".into());
    }
    let task = match (scenario, matchups) {
        (Some(scenario), None) => Task::Battle { scenario, seed },
        (None, Some(rounds)) if rounds > 0 => Task::Matchups(rounds),
        (None, Some(_)) => return Err("--matchups must be above 0".into()),
        (Some(_), Some(_)) => return Err("a scenario or matchups, not both".into()),
        (None, None) => return Err("which scenario?".into()),
    };
    Ok(Options {
        task,
        setup: Setup::default(),
        units,
        out,
    })
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
}

/// The result of a battle, as JSON.
fn battle(path: &Path, seed: u64, data: &GameData) -> Result<String, String> {
    let text = read(path)?;
    let name = path.file_stem().unwrap_or_default().to_string_lossy();
    let report = Scenario::parse(&text)
        .and_then(|scenario| scenario.play(&name, data, seed))
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let json = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    Ok(json + "\n")
}

fn run(options: &Options) -> Result<(), String> {
    let data = match &options.units {
        Some(path) => GameData::parse(&path.to_string_lossy(), &read(path)?),
        None => GameData::builtin(),
    }
    .map_err(|error| error.to_string())?;
    let text = match &options.task {
        Task::Battle { scenario, seed } => battle(scenario, *seed, &data)?,
        Task::Matches(rounds) => skirmish::matches(options.setup, *rounds),
        Task::Levels(rounds) => skirmish::levels(options.setup, *rounds),
        Task::Skirmish { minutes, seed } => skirmish::table(options.setup, *minutes, *seed),
        Task::Matchups(rounds) => matchups::table(&data, *rounds)?,
    };
    match &options.out {
        Some(out) => std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display())),
        None => {
            print!("{text}");
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let options = match parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = run(&options) {
        eprintln!("{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_all(args: &[&str]) -> Result<Options, String> {
        parse(args.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn reads_scenario_seed_and_output() {
        let options = parse_all(&["--out", "b.json", "a.ron", "--seed", "9"]);
        let expected = Options {
            setup: Setup::default(),
            task: Task::Battle {
                scenario: "a.ron".into(),
                seed: 9,
            },
            units: None,
            out: Some("b.json".into()),
        };
        assert_eq!(options, Ok(expected));
        let options = parse_all(&["--matchups", "5", "--units", "u.ron"]);
        let expected = Options {
            setup: Setup::default(),
            task: Task::Matchups(5),
            units: Some("u.ron".into()),
            out: None,
        };
        assert_eq!(options, Ok(expected));
    }

    #[test]
    fn whole_matches_can_be_in_the_highland() {
        for (args, place) in [
            (&["--matches", "2"][..], Place::Valley),
            (&["--matches", "2", "--map", "highland"], Place::Highland),
        ] {
            assert_eq!(parse_all(args).unwrap().setup.place, place);
        }
    }

    #[test]
    fn house_rules_have_to_be_asked_for() {
        for (args, morale, floods) in [
            (&["--matches", "2"][..], false, false),
            (&["--matches", "2", "--morale"], true, false),
            (&["--skirmish", "2", "--floods"], false, true),
        ] {
            let rules = HouseRules { morale, floods };
            assert_eq!(parse_all(args).unwrap().setup.rules, rules);
        }
    }

    #[test]
    fn rejects_bad_arguments() {
        for args in [
            &[][..],
            &["--speed"],
            &["a.ron", "--seed"],
            &["a.ron", "--seed", "many"],
            &["a.ron", "b.ron"],
            &["a.ron", "--matchups", "5"],
            &["--matchups", "0"],
            &["--matches", "2", "--map", "moon"],
            &["a.ron", "--map", "highland"],
            &["a.ron", "--morale"],
        ] {
            assert!(parse_all(args).is_err(), "accepted {args:?}");
        }
    }
}
