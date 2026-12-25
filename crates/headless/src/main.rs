//! Runs a match without a window.

use std::process::ExitCode;

use cairnhold_sim::{Sim, TICKS_PER_SECOND};

const USAGE: &str = "usage: cairnhold-headless [--seed N] [--ticks N]";

#[derive(Debug, PartialEq, Eq)]
struct Options {
    seed: u64,
    ticks: u64,
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Options, String> {
    let mut options = Options {
        seed: 0,
        ticks: u64::from(TICKS_PER_SECOND) * 60,
    };
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        let target = match flag.as_str() {
            "--seed" => &mut options.seed,
            "--ticks" => &mut options.ticks,
            _ => return Err(format!("unknown argument: {flag}")),
        };
        let value = args.next().ok_or(format!("{flag} needs a number"))?;
        *target = value
            .parse()
            .map_err(|_| format!("{flag} needs a number, got {value}"))?;
    }
    Ok(options)
}

fn main() -> ExitCode {
    let options = match parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let mut sim = Sim::new(options.seed);
    for _ in 0..options.ticks {
        sim.step();
    }
    println!(
        "seed {}: played {} ticks, state {:016x}",
        sim.seed(),
        sim.tick(),
        sim.state_hash()
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_all(args: &[&str]) -> Result<Options, String> {
        parse(args.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn reads_seed_and_ticks() {
        let options = parse_all(&["--ticks", "5", "--seed", "9"]);
        assert_eq!(options, Ok(Options { seed: 9, ticks: 5 }));
    }

    #[test]
    fn rejects_bad_arguments() {
        for args in [&["--speed"][..], &["--seed"], &["--ticks", "many"]] {
            assert!(parse_all(args).is_err(), "accepted {args:?}");
        }
    }
}
