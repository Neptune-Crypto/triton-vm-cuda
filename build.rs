//! Generates the tape for evaluating Triton VM's AIR constraints and compiles
//! the CUDA kernels into a shared library.

use std::path::Path;
use std::process::Command;

use constraint_builder::Constraints;
use constraint_builder::substitutions::Substitutions;
use constraint_circuit::BinOp;
use constraint_circuit::CircuitExpression;
use constraint_circuit::ConstraintCircuit;
use constraint_circuit::ConstraintCircuitMonad;
use constraint_circuit::InputIndicator;

#[path = "build_extension.rs"]
mod extension;
#[path = "build_tape.rs"]
mod tape;

/// The tape that computes, for one row, the inner products of the four
/// constraint sections with their weights. Sections that are not included
/// contribute nothing.
fn air_tape_of(constraints: &Constraints, includes: [bool; 4]) -> tape::Tape {
    fn section<II: InputIndicator + tape::TapeInput>(
        builder: &mut tape::TapeBuilder,
        constraints: &[ConstraintCircuit<II>],
        index: usize,
        first_weight: &mut usize,
        is_included: bool,
    ) {
        if !is_included {
            *first_weight += constraints.len();
            return;
        }
        // Same order as the Rust backend: constraints that evaluate to base
        // field elements come first.
        let (main_constraints, aux_constraints): (Vec<_>, Vec<_>) = constraints
            .iter()
            .partition(|constraint| constraint.evaluates_to_base_element());
        for constraint in main_constraints.into_iter().chain(aux_constraints) {
            let value = builder.evaluate(constraint);
            builder.accumulate(value, *first_weight);
            *first_weight += 1;
        }
        builder.end_section(index, true);
    }

    let mut builder = tape::TapeBuilder::default();
    let mut first_weight = 0;
    let [init, cons, tran, term] = includes;
    section(
        &mut builder,
        &constraints.init(),
        0,
        &mut first_weight,
        init,
    );
    section(
        &mut builder,
        &constraints.cons(),
        1,
        &mut first_weight,
        cons,
    );
    section(
        &mut builder,
        &constraints.tran(),
        2,
        &mut first_weight,
        tran,
    );
    section(
        &mut builder,
        &constraints.term(),
        3,
        &mut first_weight,
        term,
    );
    // Reordering the operations for longer runs of the same opcode is
    // possible, see `TapeBuilder::schedule`, but does not pay off: values
    // then live longer, and the machine's memory traffic outweighs the
    // cheaper dispatch.
    let window = std::env::var("TVM_TAPE_WINDOW")
        .ok()
        .and_then(|w| w.parse().ok())
        .unwrap_or(0);
    println!("cargo::rerun-if-env-changed=TVM_TAPE_WINDOW");
    builder.schedule(window);
    builder.finish()
}

/// The tapes that fill the columns of the degree-lowering table, one per
/// section, with whether the section's rules need two rows.
fn degree_lowering_tapes(substitutions: &Substitutions) -> Vec<(tape::Tape, bool)> {
    fn section<II: InputIndicator + tape::TapeInput>(
        rules: &[ConstraintCircuitMonad<II>],
    ) -> tape::Tape {
        let mut builder = tape::TapeBuilder::default();
        for rule in rules {
            // A rule is `new_column - expression`.
            let rule = rule.circuit.borrow();
            let CircuitExpression::BinOp(BinOp::Add, new_column, expression) = &rule.expression
            else {
                panic!("substitution rule must be a subtraction");
            };
            let CircuitExpression::Input(new_column) = &new_column.borrow().expression else {
                panic!("substitution rule must define a column");
            };
            let (_, column, width) = new_column.load();
            let expression = expression.borrow();
            let CircuitExpression::BinOp(BinOp::Mul, minus_one, expression) =
                &expression.expression
            else {
                panic!("substitution rule must be a subtraction");
            };
            assert!(minus_one.borrow().is_neg_one());
            let value = builder.evaluate(&expression.borrow());
            // Later rules read the new column from the table.
            builder.store(value, column, width);
            // Every rule is a circuit of its own.
            builder.forget_nodes();
        }
        builder.finish()
    }

    vec![
        (section(&substitutions.init), false),
        (section(&substitutions.cons), false),
        (section(&substitutions.tran), true),
        (section(&substitutions.term), false),
    ]
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=build_tape.rs");
    println!("cargo::rerun-if-changed=build_extension.rs");
    println!("cargo::rerun-if-changed=cuda");
    println!("cargo::rerun-if-env-changed=CUDA_HOME");

    let out_dir = std::env::var("OUT_DIR").unwrap();

    let mut constraints = Constraints::all();
    let degree_lowering_info = Constraints::default_degree_lowering_info();
    let substitutions =
        constraints.lower_to_target_degree_through_substitutions(degree_lowering_info);
    let degree_lowering_tapes = [
        ("MAIN", degree_lowering_tapes(&substitutions.main)),
        ("AUX", degree_lowering_tapes(&substitutions.aux)),
    ];
    let constraints = constraints.combine_with_substitution_induced_constraints(substitutions);

    let air_tape = air_tape_of(&constraints, [true; 4]);
    // The constraints that hold in the first or the last row only, and the
    // highest degree of the others; see `quotient::LastCoset`.
    let air_edge_tape = air_tape_of(&constraints, [true, false, false, true]);
    let inner_degree = constraints
        .cons()
        .iter()
        .map(|constraint| constraint.degree())
        .chain(
            constraints
                .tran()
                .iter()
                .map(|constraint| constraint.degree()),
        )
        .max()
        .unwrap();
    println!(
        "cargo::warning=AIR tape: {} operations in {} runs, {} constants, {} words of memory",
        air_tape.num_ops,
        air_tape.num_runs,
        air_tape.constants.len(),
        air_tape.num_words,
    );
    let num_constraints = constraints.init.len()
        + constraints.cons.len()
        + constraints.tran.len()
        + constraints.term.len();
    let tapes = format!(
        "pub const AIR_NUM_CONSTRAINTS: usize = {num_constraints};\n\
         pub const AIR_TAPE: &[u64] = &{:?};\npub const AIR_TAPE_CONSTANTS: &[u64] = &{:?};\n\
         pub const AIR_TAPE_NUM_WORDS: usize = {};\n\
         pub const AIR_EDGE_TAPE: &[u64] = &{:?};\n\
         pub const AIR_EDGE_TAPE_CONSTANTS: &[u64] = &{:?};\n\
         pub const AIR_INNER_DEGREE: usize = {inner_degree};\n",
        air_tape.ops,
        air_tape.constants,
        air_tape.num_words,
        air_edge_tape.ops,
        air_edge_tape.constants,
    );
    assert!(air_edge_tape.num_words <= air_tape.num_words);
    let mut tapes = tapes;
    tapes += &format!(
        "/// See `instruction_table` in build_extension.rs.\n\
         pub const INSTRUCTION_TABLE: &[u64] = &{:?};\n",
        extension::instruction_table(),
    );
    std::fs::write(
        Path::new(&out_dir).join("extension_constants.cuh"),
        extension::constants_header(),
    )
    .unwrap();

    // The auxiliary table's rules read few of the main table's columns:
    // those are kept in a table of their own.
    let mut degree_lowering_tapes = degree_lowering_tapes;
    let aux_sections = &mut degree_lowering_tapes[1].1;
    let mut main_columns = aux_sections
        .iter()
        .flat_map(|(tape, _)| tape.ops.iter())
        .flat_map(|&op| tape::main_table_operands(op))
        .map(|(_, column)| column)
        .collect::<Vec<_>>();
    // The kernels that extend the main table read the original tables'
    // columns by their index.
    main_columns.extend(0..air::table::U32_TABLE_END as u64);
    main_columns.sort_unstable();
    main_columns.dedup();
    for (tape, _) in aux_sections.iter_mut() {
        for op in tape.ops.iter_mut() {
            for (shift, column) in tape::main_table_operands(*op) {
                let position = main_columns.binary_search(&column).unwrap() as u64;
                *op = (*op & !(tape::TABLE_OPERAND_COLUMN_MASK << shift)) | (position << shift);
            }
        }
    }
    tapes += &format!(
        "/// The main table's columns that the auxiliary table's rules read: they refer to\n\
         /// them by their position in this list.\n\
         pub const DEGREE_LOWERING_AUX_MAIN_COLUMNS: &[usize] = &{main_columns:?};\n"
    );

    // The machines' memories are as large as their tapes need them to be.
    let fill_tape_num_words = degree_lowering_tapes
        .iter()
        .flat_map(|(_, sections)| sections.iter().map(|(tape, _)| tape.num_words))
        .max()
        .unwrap();
    std::fs::write(
        Path::new(&out_dir).join("tape_sizes.cuh"),
        format!(
            "#define AIR_TAPE_NUM_WORDS {}\n#define FILL_TAPE_NUM_WORDS {}\n",
            air_tape.num_words.max(1),
            fill_tape_num_words.max(1),
        ),
    )
    .unwrap();

    for (name, sections) in degree_lowering_tapes {
        let num_words = sections
            .iter()
            .map(|(tape, _)| tape.num_words)
            .max()
            .unwrap();
        let num_ops = sections.iter().map(|(tape, _)| tape.num_ops).sum::<usize>();
        let num_columns = sections
            .iter()
            .map(|(tape, _)| tape.num_stores)
            .sum::<usize>();
        println!("cargo::warning=degree lowering {name}: {num_ops} operations, {num_words} words");
        let sections = sections
            .iter()
            .map(|(tape, is_dual_row)| {
                format!("(&{:?}, &{:?}, {is_dual_row})", tape.ops, tape.constants)
            })
            .collect::<Vec<_>>()
            .join(", ");
        tapes += &format!(
            "/// Per section: operations, constants, and whether rows are looked at in pairs.\n\
             pub const DEGREE_LOWERING_{name}_TAPES: &[(&[u64], &[u64], bool)] = &[{sections}];\n\
             pub const DEGREE_LOWERING_{name}_NUM_WORDS: usize = {num_words};\n\
             pub const DEGREE_LOWERING_{name}_NUM_COLUMNS: usize = {num_columns};\n"
        );
    }
    std::fs::write(Path::new(&out_dir).join("tapes.rs"), tapes).unwrap();

    let cuda_home = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
    let nvcc = || {
        let mut nvcc = Command::new(format!("{cuda_home}/bin/nvcc"));
        nvcc.args(["-O3", "-arch=native", "-Xcompiler", "-fPIC", "-Icuda"]);
        nvcc.arg(format!("-I{out_dir}"));
        nvcc
    };
    let run = |mut command: Command| {
        let status = command.status().expect("nvcc must be runnable");
        assert!(status.success(), "nvcc failed");
    };

    // An optimized Tip5 implementation that is not part of this repository
    // is used if it is present: the one that TVM_TIP5_CUDA points to, or
    // else a copy in the directory `private`, which git ignores, or else the
    // one in a neighboring repository.
    println!("cargo::rerun-if-env-changed=TVM_TIP5_CUDA");
    println!("cargo::rerun-if-changed=private");
    let tip5 = std::env::var("TVM_TIP5_CUDA").unwrap_or_else(|_| {
        let candidates = [
            "private/pow_solver.cu",
            "../neptune-core/neptune-guesser/cuda/pow_solver.cu",
        ];
        let existing = candidates.into_iter().find(|path| Path::new(path).exists());
        existing.unwrap_or_default().into()
    });
    let kernels_object = format!("{out_dir}/kernels.o");
    let mut command = nvcc();
    if !tip5.is_empty() && Path::new(&tip5).exists() {
        let tip5 = std::fs::canonicalize(&tip5).unwrap();
        println!("cargo::rerun-if-changed={}", tip5.display());
        command.arg(format!("-DTVM_TIP5_INCLUDE=\"{}\"", tip5.display()));
    }
    command.args(["-c", "cuda/kernels.cu", "-o", &kernels_object]);
    run(command);

    let mut command = nvcc();
    command.args(["-shared", &kernels_object, "-o"]);
    command.arg(format!("{out_dir}/libtvmcuda.so"));
    run(command);

    println!("cargo::rustc-link-search=native={out_dir}");
    println!("cargo::rustc-link-lib=dylib=tvmcuda");
    println!("cargo::rustc-link-arg=-Wl,-rpath,{out_dir}");
}
