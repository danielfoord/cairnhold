//! Plays a battle without a window and writes the result as JSON.

mod battle;
mod matchups;
mod skirmish;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use battle::Scenario;
use cairnhold_sim::GameData;

const USAGE: &str = "usage: cairnhold-headless SCENARIO [--seed N] [--units FILE] [--out FILE]
       cairnhold-headless --matchups N [--units FILE] [--out FILE]
       cairnhold-headless --skirmish MINUTES [--seed N] [--out FILE]
       cairnhold-headless --matches N [--out FILE]
       cairnhold-headless --levels N [--out FILE]";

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
    /// Battalion stats to use in place of the game's own.
    units: Option<PathBuf>,
    /// Written to the terminal if there is none.
    out: Option<PathBuf>,
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Options, String> {
    let (mut scenario, mut seed, mut out) = (None, 0, None);
    let (mut matchups, mut units) = (None, None);
    let (mut skirmish, mut matches, mut levels) = (None, None, None);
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
        return Ok(Options { task, units, out });
    }
    let task = match (scenario, matchups) {
        (Some(scenario), None) => Task::Battle { scenario, seed },
        (None, Some(rounds)) if rounds > 0 => Task::Matchups(rounds),
        (None, Some(_)) => return Err("--matchups must be above 0".into()),
        (Some(_), Some(_)) => return Err("a scenario or matchups, not both".into()),
        (None, None) => return Err("which scenario?".into()),
    };
    Ok(Options { task, units, out })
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
        Task::Matches(rounds) => skirmish::matches(*rounds),
        Task::Levels(rounds) => skirmish::levels(*rounds),
        Task::Skirmish { minutes, seed } => skirmish::table(*minutes, *seed),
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
            task: Task::Matchups(5),
            units: Some("u.ron".into()),
            out: None,
        };
        assert_eq!(options, Ok(expected));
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
        ] {
            assert!(parse_all(args).is_err(), "accepted {args:?}");
        }
    }
}
