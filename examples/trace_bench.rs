//! Times `VM::run` and `VM::trace_execution` for a program and its input.
//!
//! Usage: trace_bench <program.tasm> <input> [repetitions]

use std::time::Duration;
use std::time::Instant;

use triton_vm::prelude::*;

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let code = std::fs::read_to_string(&args[1]).unwrap();
    let input = args[2]
        .split(',')
        .map(|x| bfe!(x.parse::<u64>().unwrap()))
        .collect::<Vec<_>>();
    let repetitions = args.get(3).map_or(7, |r| r.parse().unwrap());
    let program = Program::from_code(&code).unwrap();

    let mut run = Duration::MAX;
    let mut trace = Duration::MAX;
    let mut checksum = bfe!(0);
    for _ in 0..repetitions {
        let start = Instant::now();
        let output = VM::run(
            program.clone(),
            input.clone().into(),
            NonDeterminism::default(),
        )
        .unwrap();
        run = run.min(start.elapsed());
        drop(output);

        let start = Instant::now();
        let (aet, _) = VM::trace_execution(
            program.clone(),
            input.clone().into(),
            NonDeterminism::default(),
        )
        .unwrap();
        trace = trace.min(start.elapsed());

        // a fingerprint of everything that was recorded
        checksum = aet
            .processor_trace
            .iter()
            .chain(&aet.op_stack_underflow_trace)
            .chain(&aet.ram_trace)
            .chain(&aet.program_hash_trace)
            .chain(&aet.hash_trace)
            .chain(&aet.sponge_trace)
            .enumerate()
            .fold(bfe!(0), |sum, (i, &element)| {
                sum + element * bfe!(i as u64 + 1)
            });
        checksum += aet
            .u32_entries
            .iter()
            .map(|(entry, &count)| entry.left_operand + entry.right_operand * bfe!(count))
            .sum::<BFieldElement>();
        checksum += aet
            .cascade_table_lookup_multiplicities
            .iter()
            .enumerate()
            .map(|(i, (&limb, &count))| bfe!(limb) * bfe!(count) * bfe!(i as u64 + 1))
            .sum::<BFieldElement>();
        checksum += aet
            .instruction_multiplicities
            .iter()
            .chain(&aet.lookup_table_lookup_multiplicities.map(|m| m as u32))
            .enumerate()
            .map(|(i, &count)| bfe!(count) * bfe!(i as u64 + 1))
            .sum::<BFieldElement>();
    }
    println!("run {run:?}, trace execution {trace:?}, checksum {checksum}");
}
