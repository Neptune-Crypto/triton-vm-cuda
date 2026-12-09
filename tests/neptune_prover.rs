//! The prover for neptune-core, as neptune-core's `neptune-prover` runs it:
//! needs a GPU.

use std::io::Write;
use std::process::Command;
use std::process::Output;
use std::process::Stdio;

use triton_vm::prelude::*;

/// What the program says to a job for proving that the given number, times
/// three, is what it is.
fn run(input: u64, max_log2_padded_height: Option<u8>, env_vars: &str) -> (Claim, Output) {
    let program = triton_program!(read_io 1 push 3 mul write_io 1 halt);
    let claim = Claim::about_program(&program)
        .with_input(vec![bfe!(input)])
        .with_output(vec![bfe!(3 * input)]);
    let max_log2_padded_height = match max_log2_padded_height {
        Some(max) => max.to_string(),
        None => "null".to_string(),
    };
    let job = format!(
        concat!(
            r#"{{"program":{},"claim":{},"non_determinism":{},"#,
            r#""max_log2_padded_height":{},"env_vars":{}}}"#,
        ),
        serde_json::to_string(&program).unwrap(),
        serde_json::to_string(&claim).unwrap(),
        serde_json::to_string(&NonDeterminism::default()).unwrap(),
        max_log2_padded_height,
        env_vars,
    );

    // one process at a time: each of them wants the GPU's memory
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let mut prover = Command::new(env!("CARGO_BIN_EXE_triton-vm-cuda-neptune-prover"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = prover.stdin.take().unwrap();
    stdin.write_all(job.as_bytes()).unwrap();
    drop(stdin);
    (claim, prover.wait_with_output().unwrap())
}

fn assert_proof(claim: &Claim, output: &Output) {
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{log}");
    let proof: Proof = bincode::deserialize(&output.stdout).unwrap();
    Stark::default().verify(claim, &proof).unwrap();
}

#[test]
fn all_jobs_are_taken_if_no_padded_height_names_a_proxy() {
    let (claim, output) = run(2, None, "{}");
    assert_proof(&claim, &output);

    let (claim, output) = run(2, None, r#"{"24":[["RAYON_NUM_THREADS","90"]]}"#);
    assert_proof(&claim, &output);
}

#[test]
fn jobs_are_taken_for_the_padded_heights_that_name_a_proxy() {
    // the execution's padded height is 2^8
    let env_vars = r#"{"8":[["NEPTUNE_PROVER_PROXY","this-program"]],"24":[["A","b"]]}"#;
    let (claim, output) = run(5, None, env_vars);
    assert_proof(&claim, &output);

    let env_vars = r#"{"9":[["NEPTUNE_PROVER_PROXY","this-program"]]}"#;
    let (_, output) = run(5, None, env_vars);
    assert_eq!(Some(3), output.status.code());
    assert!(output.stdout.is_empty());
}

#[test]
fn executions_beyond_the_limit_are_not_proven() {
    let (_, output) = run(7, Some(7), "{}");
    assert_eq!(Some(200 + 8), output.status.code());
    assert!(output.stdout.is_empty());

    let (claim, output) = run(7, Some(8), "{}");
    assert_proof(&claim, &output);
}
