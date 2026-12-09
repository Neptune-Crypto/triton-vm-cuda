//! Writes a job for neptune-core's `neptune-prover` to standard output, or
//! checks the proof for it that is read from standard input.
//!
//! ```text
//! neptune_job PROGRAM [INPUT,INPUT,…] [--max LOG2] [--env JSON] > job.json
//! neptune_job PROGRAM [INPUT,INPUT,…] --verify < proof
//! ```

use std::io::Read;

use triton_vm::prelude::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = std::fs::read_to_string(&args[1]).unwrap();
    let input: Vec<BFieldElement> = args
        .get(2)
        .filter(|input| !input.starts_with("--"))
        .map(|input| {
            input
                .split(',')
                .map(|x| bfe!(x.parse::<u64>().unwrap()))
                .collect()
        })
        .unwrap_or_default();
    let option = |name: &str| {
        let position = args.iter().position(|arg| arg == name)?;
        args.get(position + 1).cloned()
    };

    let program = Program::from_code(&code).unwrap();
    let public_input = PublicInput::new(input.clone());
    let output = VM::run(program.clone(), public_input, NonDeterminism::default()).unwrap();
    let claim = Claim::about_program(&program)
        .with_input(input)
        .with_output(output);

    if args.iter().any(|arg| arg == "--verify") {
        let mut proof = vec![];
        std::io::stdin().read_to_end(&mut proof).unwrap();
        let proof: Proof = bincode::deserialize(&proof).unwrap();
        Stark::default().verify(&claim, &proof).unwrap();
        let log2_padded_height = proof.padded_height().unwrap().ilog2();
        eprintln!("the proof of padded height 2^{log2_padded_height} is valid");
        return;
    }

    println!(
        concat!(
            r#"{{"program":{},"claim":{},"non_determinism":{},"#,
            r#""max_log2_padded_height":{},"env_vars":{}}}"#,
        ),
        serde_json::to_string(&program).unwrap(),
        serde_json::to_string(&claim).unwrap(),
        serde_json::to_string(&NonDeterminism::default()).unwrap(),
        option("--max").unwrap_or_else(|| "null".to_string()),
        option("--env").unwrap_or_else(|| "{}".to_string()),
    );
}
