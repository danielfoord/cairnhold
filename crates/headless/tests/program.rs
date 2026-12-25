//! Runs the program itself, as a person or script would.

use std::process::{Command, Output};

const SKIRMISH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/scenarios/skirmish.ron"
);

fn run(args: &[&str]) -> Output {
    let program = env!("CARGO_BIN_EXE_cairnhold-headless");
    Command::new(program).args(args).output().unwrap()
}

#[test]
fn two_runs_write_the_same_json() {
    let runs = [(); 2].map(|()| run(&[SKIRMISH, "--seed", "4"]));
    assert!(runs[0].status.success());
    assert_eq!(runs[0].stdout, runs[1].stdout);
    let report: serde_json::Value = serde_json::from_slice(&runs[0].stdout).unwrap();
    assert_eq!(report["scenario"], "skirmish");
    assert_eq!(report["seed"], 4);
    assert_eq!(report["armies"].as_array().unwrap().len(), 2);
}

#[test]
fn a_missing_scenario_is_an_error() {
    let output = run(&["nowhere.ron"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("nowhere.ron"));
}
