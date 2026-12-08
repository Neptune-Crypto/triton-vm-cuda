//! Proves some of Triton VM's example programs on the GPU and on the CPU,
//! with the same randomness, and checks that the proofs are identical.

use triton_vm::config::CacheDecision;
use triton_vm::example_programs::*;
use triton_vm::prelude::*;
use triton_vm::stark::Prover;
use triton_vm_cuda::prover::GpuProver;

fn main() {
    let programs: Vec<(&str, Program, Vec<u64>)> = vec![
        ("fibonacci(100)", FIBONACCI_SEQUENCE.clone(), vec![100]),
        ("fibonacci(3000)", FIBONACCI_SEQUENCE.clone(), vec![3000]),
        ("gcd", GREATEST_COMMON_DIVISOR.clone(), vec![42, 56]),
        (
            "many u32 instructions",
            PROGRAM_WITH_MANY_U32_INSTRUCTIONS.clone(),
            vec![],
        ),
        (
            "mmr peaks",
            CALCULATE_NEW_MMR_PEAKS_FROM_APPEND_WITH_SAFE_LISTS.clone(),
            vec![],
        ),
    ];
    // exercises the instructions that the auxiliary table's extension
    // treats specially
    let many_instructions = Program::from_code(
        "
        read_io 3 write_io 2 pop 1
        push 5 push 6 push 7 push 100 write_mem 3 pop 1
        push 8 push 110 write_mem 1 pop 1
        push 102 read_mem 3 pop 1 pop 3
        push 10 push 3 lt pop 1
        push 10 push 3 and pop 1
        push 10 push 3 xor pop 1
        push 3 push 10 pow pop 1
        push 10 log_2_floor pop 1
        push 3 push 10 div_mod pop 2
        push 12345 pop_count pop 1
        push 123456789012 split pop 2
        push 1 push 2 push 3 push 4 push 5 push 6 push 7 push 8 push 9 push 10 hash pop 5
        sponge_init
        push 1 push 2 push 3 push 4 push 5 push 6 push 7 push 8 push 9 push 10 sponge_absorb
        push 0 push 0 push 0 push 0 push 100 sponge_absorb_mem pop 5
        sponge_squeeze pop 5 pop 5
        push 0 push 0 push 0 push 100 push 110 xx_dot_step pop 5
        push 0 push 0 push 0 push 100 push 110 xb_dot_step pop 5
        push 200 push 0 push 3 push 1 push 2 push 3 push 4 push 5 merkle_step_mem pop 5 pop 3
        push 6 push 1 push 2 push 3 push 4 push 5 merkle_step pop 5 pop 1
        push 5 push 1 push 2 push 3 push 4 push 5 merkle_step pop 5 pop 1
        divine 2 pop 2
        halt
        ",
    )
    .unwrap();
    let mut programs = programs;
    programs.push(("many instructions", many_instructions, vec![11, 12, 13]));

    triton_vm::config::overwrite_lde_trace_caching_to(CacheDecision::NoCache);
    for (name, program, input) in programs {
        let input: Vec<BFieldElement> = input.into_iter().map(BFieldElement::new).collect();
        let non_determinism = NonDeterminism::new(bfe_vec![21, 22]).with_digests(vec![
            Digest::default(),
            Digest::new(bfe_array![1, 2, 3, 4, 5]),
        ]);
        let execution = VM::trace_execution(program.clone(), input.clone().into(), non_determinism);
        let (aet, output) = match execution {
            Ok(execution) => execution,
            Err(error) => {
                println!("{name}: cannot execute ({error}), skipped");
                continue;
            }
        };
        let claim = Claim::about_program(&program)
            .with_input(input)
            .with_output(output);
        let stark = Stark::default();
        let seed = [7; 32];
        let gpu_prover = GpuProver {
            parameters: stark,
            randomness_seed: seed,
        };
        let gpu_proof = gpu_prover.prove(&claim, &aet).unwrap();
        triton_vm_cuda::profiler::report();
        let cpu_proof = Prover::new(stark)
            .set_randomness_seed_which_may_break_zero_knowledge(seed)
            .prove(&claim, &aet)
            .unwrap();
        stark.verify(&claim, &gpu_proof).unwrap();
        let verdict = if gpu_proof == cpu_proof {
            "identical"
        } else {
            "DIFFERENT"
        };
        println!(
            "{name}: padded height 2^{}, proofs are {verdict}",
            aet.padded_height().ilog2()
        );
    }
}
