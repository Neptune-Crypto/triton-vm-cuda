//! Times the CPU-side creation of the master main table.
//!
//! Usage: create_bench <program.tasm> <public input, comma-separated> [reps]

use std::time::Instant;

use triton_vm::prelude::*;
use triton_vm::stark::ProverDomains;
use triton_vm::table::master_table::MasterMainTable;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = std::fs::read_to_string(&args[1]).unwrap();
    let input: Vec<BFieldElement> = args[2]
        .split(',')
        .map(|x| bfe!(x.parse::<u64>().unwrap()))
        .collect();
    let reps: usize = args.get(3).map_or(3, |s| s.parse().unwrap());
    let program = Program::from_code(&code).unwrap();
    let (aet, _) = VM::trace_execution(program, input.into(), NonDeterminism::default()).unwrap();
    let stark = Stark::default();
    let padded_height = aet.padded_height();
    let fri = stark.fri(padded_height).unwrap();
    let domains = ProverDomains::derive(
        padded_height,
        stark.num_trace_randomizers,
        fri.domain,
        stark.max_degree(padded_height),
    );
    for _ in 0..reps {
        let t = Instant::now();
        let mut table = MasterMainTable::new_without_derived_columns(
            &aet,
            domains,
            stark.num_trace_randomizers,
            [0; 32],
        );
        let created = t.elapsed();
        let t = Instant::now();
        table.pad_original_tables();
        let padded = t.elapsed();
        let t = Instant::now();
        drop(table);
        println!("create {created:?}, pad {padded:?}, drop {:?}", t.elapsed());
    }
}
