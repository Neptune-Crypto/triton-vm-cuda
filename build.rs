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

/// On how many cosets of the trace domain the quotient needs the given
/// constraint, less one; see `quotient::Derivation`. A constraint of degree
/// `d` is a polynomial of about `d·n` coefficients for a trace domain of
/// length `n`. The constraints of the first and of the last row are divided
/// by a zerofier of degree 1, the others by one of degree about `n`.
fn coset_class<II: InputIndicator>(constraint: &ConstraintCircuit<II>, section: usize) -> usize {
    let degree = usize::try_from(constraint.degree()).unwrap_or(0);
    let is_edge = section == 0 || section == 3;
    let num_cosets = if is_edge {
        degree
    } else {
        degree.saturating_sub(1)
    };
    assert!(
        num_cosets <= NUM_COSET_CLASSES,
        "constraint of degree {degree}"
    );
    num_cosets.max(1) - 1
}

/// The number of cosets of the trace domain in the quotient domain that the
/// degrees of the constraints call for.
const NUM_COSET_CLASSES: usize = 4;

/// The tape that computes, for one row, the inner products of the four
/// constraint sections with their weights, for the constraints of at least
/// the given class; see [`coset_class`].
fn air_tape(constraints: &Constraints, min_class: usize) -> tape::Tape {
    fn section<II: InputIndicator + tape::TapeInput>(
        builder: &mut tape::TapeBuilder,
        constraints: &[ConstraintCircuit<II>],
        index: usize,
        first_weight: &mut usize,
        min_class: usize,
    ) {
        // Same order as the Rust backend: constraints that evaluate to base
        // field elements come first.
        let (main_constraints, aux_constraints): (Vec<_>, Vec<_>) = constraints
            .iter()
            .partition(|constraint| constraint.evaluates_to_base_element());
        let mut is_empty = true;
        for constraint in main_constraints.into_iter().chain(aux_constraints) {
            let class = coset_class(constraint, index);
            if class >= min_class {
                let value = builder.evaluate(constraint);
                builder.accumulate(value, *first_weight, class);
                is_empty = false;
            }
            *first_weight += 1;
        }
        builder.end_section(index, !is_empty);
    }

    let mut builder = tape::TapeBuilder::default();
    let mut first_weight = 0;
    let weight = &mut first_weight;
    section(&mut builder, &constraints.init(), 0, weight, min_class);
    section(&mut builder, &constraints.cons(), 1, weight, min_class);
    section(&mut builder, &constraints.tran(), 2, weight, min_class);
    section(&mut builder, &constraints.term(), 3, weight, min_class);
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

    // One tape per coset of the trace domain: on coset `k`, only the
    // constraints of class `k` or above are evaluated.
    let air_tapes = (0..NUM_COSET_CLASSES)
        .map(|min_class| air_tape(&constraints, min_class))
        .collect::<Vec<_>>();
    for (min_class, tape) in air_tapes.iter().enumerate() {
        println!(
            "cargo::warning=AIR tape for classes from {min_class}: {} operations, {} constants, \
             {} words of memory",
            tape.num_ops,
            tape.constants.len(),
            tape.num_words,
        );
    }
    // The runs of neighboring base field columns of the main table and of
    // the auxiliary table that each tape reads.
    let air_tape_columns = air_tapes
        .iter()
        .map(|tape| {
            let [main, aux] = tape::table_columns(&tape.ops);
            let aux = aux.iter().flat_map(|&column| 3 * column..3 * column + 3);
            [main.clone(), aux.collect()].map(|columns| {
                let mut runs: Vec<(usize, usize)> = vec![];
                for column in columns {
                    match runs.last_mut() {
                        Some((_, end)) if *end == column => *end += 1,
                        _ => runs.push((column, column + 1)),
                    }
                }
                runs
            })
        })
        .collect::<Vec<_>>();
    for (min_class, [main, aux]) in air_tape_columns.iter().enumerate() {
        let len =
            |runs: &[(usize, usize)]| runs.iter().map(|(start, end)| end - start).sum::<usize>();
        println!(
            "cargo::warning=AIR tape for classes from {min_class} reads {} main columns in {} runs, \
             {} auxiliary base columns in {} runs",
            len(main),
            main.len(),
            len(aux),
            aux.len(),
        );
    }
    let air_tape_num_words = air_tapes.iter().map(|tape| tape.num_words).max().unwrap();
    let max_degree = (constraints
        .init()
        .iter()
        .map(|constraint| constraint.degree()))
    .chain(
        constraints
            .cons()
            .iter()
            .map(|constraint| constraint.degree()),
    )
    .chain(
        constraints
            .tran()
            .iter()
            .map(|constraint| constraint.degree()),
    )
    .chain(
        constraints
            .term()
            .iter()
            .map(|constraint| constraint.degree()),
    )
    .max()
    .unwrap();
    let num_constraints = constraints.init.len()
        + constraints.cons.len()
        + constraints.tran.len()
        + constraints.term.len();
    let tapes = format!(
        "pub const AIR_NUM_CONSTRAINTS: usize = {num_constraints};\n\
         /// The highest degree of any constraint.\n\
         pub const AIR_MAX_DEGREE: usize = {max_degree};\n\
         /// Per coset of the trace domain in the quotient domain: the tape for\n\
         /// the constraints that are evaluated there, and its constants.\n\
         pub const AIR_TAPES: [(&[u64], &[u64]); {NUM_COSET_CLASSES}] = [{}];\n\
         pub const AIR_TAPE_NUM_WORDS: usize = {air_tape_num_words};\n\
         /// Per tape: the runs of neighboring base field columns it reads, of\n\
         /// the main table and of the auxiliary table, as first column and end.\n\
         pub const AIR_TAPE_COLUMNS: [[&[(usize, usize)]; 2]; {NUM_COSET_CLASSES}] = [{}];\n",
        air_tapes
            .iter()
            .map(|tape| {
                // an empty array would have no address on the GPU
                let constants = if tape.constants.is_empty() {
                    &[0][..]
                } else {
                    &tape.constants[..]
                };
                format!("(&{:?}, &{constants:?})", tape.ops)
            })
            .collect::<Vec<_>>()
            .join(", "),
        air_tape_columns
            .iter()
            .map(|[main, aux]| format!("[&{main:?}, &{aux:?}]"))
            .collect::<Vec<_>>()
            .join(", "),
    );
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
            air_tape_num_words.max(1),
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
