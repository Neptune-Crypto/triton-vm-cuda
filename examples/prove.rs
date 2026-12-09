//! Proves the execution of a program, optionally comparing the proof to the
//! CPU prover's.
//!
//! Usage: prove <program.tasm> <public input, comma-separated> [--compare]

use std::time::Instant;

use triton_vm::config::CacheDecision;
use triton_vm::prelude::*;
use triton_vm::stark::Prover;
use triton_vm_cuda::prover::GpuProver;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = std::fs::read_to_string(&args[1]).unwrap();
    let input: Vec<BFieldElement> = args
        .get(2)
        .map(|input| {
            input
                .split(',')
                .map(|x| bfe!(x.parse::<u64>().unwrap()))
                .collect()
        })
        .unwrap_or_default();
    let compare = args.iter().any(|arg| arg == "--compare");

    let program = Program::from_code(&code).unwrap();
    // The GPU starts while the program runs, unless that is not wanted.
    if !args.iter().any(|arg| arg == "--cold") {
        // Its memory is reserved, too: however much the proof will need.
        drop(triton_vm_cuda::device::prewarm(usize::MAX));
    }
    let start = Instant::now();
    let t = Instant::now();
    let (aet, output) = VM::trace_execution(
        program.clone(),
        input.clone().into(),
        NonDeterminism::default(),
    )
    .unwrap();
    println!(
        "trace execution: {:?}, padded height 2^{}",
        t.elapsed(),
        aet.padded_height().ilog2()
    );
    let claim = Claim::about_program(&program)
        .with_input(input)
        .with_output(output);

    let stark = Stark::default();
    let seed = [42; 32];
    let t = Instant::now();
    let prover = GpuProver {
        parameters: stark,
        randomness_seed: seed,
    };
    let proof = prover.prove(&claim, &aet).unwrap();
    println!("GPU prover: {:?}", t.elapsed());
    // `--repeat N` proves N more times, as a process that stays would.
    let repeats = args
        .iter()
        .position(|arg| arg == "--repeat")
        .map_or(0, |i| args[i + 1].parse::<usize>().unwrap());
    for _ in 0..repeats {
        drop(triton_vm_cuda::profiler::report());
        let t = Instant::now();
        let again = prover.prove(&claim, &aet).unwrap();
        println!("GPU prover: {:?}", t.elapsed());
        assert!(again == proof, "proofs differ between runs");
    }
    println!("trace execution and GPU prover: {:?}", start.elapsed());
    print!("{}", triton_vm_cuda::profiler::report());

    if compare {
        triton_vm::config::overwrite_lde_trace_caching_to(CacheDecision::NoCache);
        let t = Instant::now();
        let cpu_proof = Prover::new(stark)
            .set_randomness_seed_which_may_break_zero_knowledge(seed)
            .prove(&claim, &aet)
            .unwrap();
        println!("CPU prover (no cache): {:?}", t.elapsed());
        assert!(proof == cpu_proof, "proofs differ");
        println!("proofs are identical");
    }
    let t = Instant::now();
    stark.verify(&claim, &proof).unwrap();
    println!("verified in {:?}", t.elapsed());
}
