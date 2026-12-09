//! Asks the prover that stays, `triton-vm-cuda-prover`, for a proof.
//!
//! ```text
//! request_proof PROGRAM [INPUT,INPUT,…] [--socket SOCKET] [--compare]
//! ```
//!
//! With `--compare`, the proof is produced with a fixed seed, and the CPU's
//! prover has to arrive at the same proof.

use std::path::PathBuf;
use std::time::Instant;

use triton_vm::config::CacheDecision;
use triton_vm::prelude::*;
use triton_vm::stark::Prover;
use triton_vm_cuda::service;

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
    let socket = args
        .iter()
        .position(|arg| arg == "--socket")
        .map_or_else(service::default_socket_path, |i| {
            PathBuf::from(&args[i + 1])
        });
    let compare = args.iter().any(|arg| arg == "--compare");

    let program = Program::from_code(&code).unwrap();
    let mut request = service::Request::new(program.clone(), input.clone(), Default::default());
    let seed = [42; 32];
    if compare {
        request.randomness_seed = Some(seed);
    }

    let t = Instant::now();
    let service::Proven { claim, proof } = service::prove(&socket, &request).unwrap().unwrap();
    println!(
        "proof of padded height 2^{} after {:?}",
        proof.padded_height().unwrap().ilog2(),
        t.elapsed()
    );

    let stark = request.parameters;
    if compare {
        let (aet, _) =
            VM::trace_execution(program, input.into(), NonDeterminism::default()).unwrap();
        triton_vm::config::overwrite_lde_trace_caching_to(CacheDecision::NoCache);
        let cpu_proof = Prover::new(stark)
            .set_randomness_seed_which_may_break_zero_knowledge(seed)
            .prove(&claim, &aet)
            .unwrap();
        assert!(proof == cpu_proof, "proofs differ");
        println!("proofs are identical");
    }
    let t = Instant::now();
    stark.verify(&claim, &proof).unwrap();
    println!("verified in {:?}", t.elapsed());
}
