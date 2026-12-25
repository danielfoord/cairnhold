//! Plays a battle without a window and writes the result as JSON.

mod battle;

use std::path::PathBuf;
use std::process::ExitCode;

use battle::Scenario;
use cairnhold_sim::GameData;

const USAGE: &str = "usage: cairnhold-headless SCENARIO [--seed N] [--out FILE]";

#[derive(Debug, PartialEq, Eq)]
struct Options {
    scenario: PathBuf,
    seed: u64,
    /// Written to the terminal if there is none.
    out: Option<PathBuf>,
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Options, String> {
    let (mut scenario, mut seed, mut out) = (None, 0, None);
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => {
                let value = args.next().ok_or("--seed needs a number")?;
                seed = value
                    .parse()
                    .map_err(|_| format!("--seed needs a number, got {value}"))?;
            }
            "--out" => out = Some(args.next().ok_or("--out needs a file")?.into()),
            flag if flag.starts_with('-') => return Err(format!("unknown argument: {flag}")),
            _ if scenario.is_some() => return Err(format!("one scenario at a time, not {arg}")),
            _ => scenario = Some(arg.into()),
        }
    }
    Ok(Options {
        scenario: scenario.ok_or("which scenario?")?,
        seed,
        out,
    })
}

fn run(options: &Options) -> Result<(), String> {
    let path = options.scenario.display();
    let text = std::fs::read_to_string(&options.scenario).map_err(|e| format!("{path}: {e}"))?;
    let data = GameData::builtin().map_err(|error| error.to_string())?;
    let name = options.scenario.file_stem().unwrap_or_default();
    let report = Scenario::parse(&text)
        .and_then(|scenario| scenario.play(&name.to_string_lossy(), &data, options.seed))
        .map_err(|error| format!("{path}: {error}"))?;
    let json = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())? + "\n";
    match &options.out {
        Some(out) => std::fs::write(out, json).map_err(|e| format!("{}: {e}", out.display())),
        None => {
            print!("{json}");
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
            scenario: "a.ron".into(),
            seed: 9,
            out: Some("b.json".into()),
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
        ] {
            assert!(parse_all(args).is_err(), "accepted {args:?}");
        }
    }
}
