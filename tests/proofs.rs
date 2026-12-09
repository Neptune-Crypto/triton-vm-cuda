//! The GPU's proofs are those of Triton VM's prover: for the same seed,
//! the two provers produce the same proof. Needs a GPU.

use triton_vm::example_programs::*;
use triton_vm::prelude::*;
use triton_vm::stark::Prover;
use triton_vm_cuda::prover::GpuProver;

const SPIN: &str = include_str!("../programs/spin.tasm");
const SPIN_SMALL: &str = include_str!("../programs/spin_small.tasm");

/// Proves the execution on the GPU and on the CPU, with the same
/// randomness. Returns the binary logarithm of the padded height.
fn assert_same_proof(program: Program, input: &[u64], non_determinism: NonDeterminism) -> u32 {
    let input = input.iter().map(|&x| bfe!(x)).collect::<Vec<_>>();
    let (aet, output) =
        VM::trace_execution(program.clone(), input.clone().into(), non_determinism).unwrap();
    let claim = Claim::about_program(&program)
        .with_input(input)
        .with_output(output);

    let stark = Stark::default();
    let seed = [42; 32];
    let gpu_prover = GpuProver {
        parameters: stark,
        randomness_seed: seed,
    };
    let gpu_proof = gpu_prover.prove(&claim, &aet).unwrap();
    stark.verify(&claim, &gpu_proof).unwrap();

    let cpu_proof = Prover::new(stark)
        .set_randomness_seed_which_may_break_zero_knowledge(seed)
        .prove(&claim, &aet)
        .unwrap();
    assert!(gpu_proof == cpu_proof, "the proofs differ");

    aet.padded_height().ilog2()
}

fn spin_small(log2_num_iterations: u64) -> u32 {
    let program = Program::from_code(SPIN_SMALL).unwrap();
    assert_same_proof(program, &[log2_num_iterations], NonDeterminism::default())
}

#[test]
fn proofs_of_short_executions_are_the_same() {
    assert_eq!(
        8,
        assert_same_proof(triton_program!(halt), &[], NonDeterminism::default())
    );
    assert_eq!(9, spin_small(0));
    assert_eq!(10, spin_small(2));
    assert_eq!(11, spin_small(4));
}

#[test]
fn proofs_of_longer_executions_are_the_same() {
    assert_eq!(13, spin_small(6));
    assert_eq!(15, spin_small(8));
    // from here on, columns are transformed within the GPU's cache
    assert_eq!(16, spin_small(10));
    assert_eq!(18, spin_small(12));
}

#[test]
fn proofs_of_example_programs_are_the_same() {
    let fibonacci = || FIBONACCI_SEQUENCE.clone();
    let no_secrets = NonDeterminism::default;
    assert_same_proof(fibonacci(), &[100], no_secrets());
    assert_same_proof(fibonacci(), &[3000], no_secrets());
    assert_same_proof(GREATEST_COMMON_DIVISOR.clone(), &[42, 56], no_secrets());
    assert_same_proof(
        PROGRAM_WITH_MANY_U32_INSTRUCTIONS.clone(),
        &[],
        no_secrets(),
    );
    let mmr = CALCULATE_NEW_MMR_PEAKS_FROM_APPEND_WITH_SAFE_LISTS.clone();
    assert_same_proof(mmr, &[], no_secrets());
}

/// Every table gets its share, and so do the instructions that the
/// auxiliary table's extension treats specially.
#[test]
fn proof_of_program_with_many_kinds_of_instructions_is_the_same() {
    let program = Program::from_code(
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
    let non_determinism = NonDeterminism::new(bfe_vec![21, 22]).with_digests(vec![
        Digest::default(),
        Digest::new(bfe_array![1, 2, 3, 4, 5]),
    ]);
    assert_same_proof(program, &[11, 12, 13], non_determinism);
}

/// Secret input, an initial RAM, and digests for `merkle_step`.
#[test]
fn proof_of_program_with_non_determinism_is_the_same() {
    let program = triton_program!(
        // a secret token, plus a word of the initial RAM
        divine 1 push 17 read_mem 1 pop 1 add write_io 1
        // two steps up a Merkle tree, from leaf 5
        push 5 push 1 push 2 push 3 push 4 push 5
        merkle_step merkle_step
        write_io 5 pop 1
        halt
    );
    let digest = |i: u64| Digest::new([i, i + 1, i + 2, i + 3, i + 4].map(BFieldElement::new));
    let non_determinism = NonDeterminism::new(vec![bfe!(1000)])
        .with_digests(vec![digest(10), digest(20)])
        .with_ram([(bfe!(17), bfe!(337))]);
    assert_same_proof(program, &[], non_determinism);
}

/// The size that the prover is tuned for. Takes a while on the CPU.
#[test]
#[ignore = "the CPU's proof takes a while"]
fn proofs_of_executions_of_two_million_rows_are_the_same() {
    let program = Program::from_code(SPIN).unwrap();
    assert_eq!(
        21,
        assert_same_proof(program, &[21], NonDeterminism::default())
    );
}
