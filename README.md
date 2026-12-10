# triton-vm-cuda

A prover for [Triton VM](https://github.com/TritonVM/triton-vm) that runs on an NVIDIA GPU.

Triton VM executes the program and records the execution trace on the CPU, as usual. Everything
from there on happens on the GPU: the tables, their low-degree extension, the Merkle trees, the
quotient, and FRI. The proofs are those of Triton VM's own prover: given the same randomness
seed, the two provers produce the same proof, bit for bit, and Triton VM's verifier is the
verifier.

## Performance

Measured on an RTX 6000 Ada (48 GB) next to a CPU with 192 threads, for the program
`programs/spin.tasm`, which squeezes a sponge, writes to RAM and splits a number in a loop:

| Padded height | Triton VM 9.1.0, trace and proof | This prover, proof | This prover, trace and proof |
|---------------|----------------------------------|--------------------|------------------------------|
| 2^21          | 7.9 s                            | 2.4 s              | 2.5 s                        |
| 2^22          | not measured                     | 5.0 s              | 5.3 s                        |

The GPU runs at its power limit throughout a proof, so a card with a higher limit is faster for
that alone. About half of the time is spent hashing; see [Tip5](#tip5) below.

A process that produces a single proof also pays for starting the GPU, about a quarter of a
second, and a process that follows right after another one waits another half second for the
GPU's memory. The [prover that stays](#the-prover-that-stays) avoids both.

## Requirements

- Linux and an NVIDIA GPU. The prover has been developed and measured on one card, the RTX 6000
  Ada; its tuning for the GPU's cache fits that card.
- GPU memory: about 23 GiB free for a padded height of 2^21, about 44 GiB for 2^22, and half as
  much for every halving of the padded height. Cards with 24 GB or 32 GB can prove 2^21; this
  has been tested by limiting the memory the prover may use, not on such cards.
- The CUDA toolkit with `nvcc`, at `/usr/local/cuda` or wherever `CUDA_HOME` points. Version
  13.3 is the one that has been used. The kernels are compiled for the GPU of the machine that
  builds them.
- The Rust toolchain that `rust-toolchain.toml` names, which is Triton VM's.

## Building and testing

```sh
cargo build --release
cargo test --release
cargo install --locked --path .     # the two provers, into ~/.cargo/bin
```

The build script generates the constraint evaluation from Triton VM's constraint circuits and
compiles the kernels, which takes a minute or two.

The tests need a GPU. `tests/proofs.rs` checks that the proofs are the CPU prover's for a range
of programs and padded heights; the test for 2^21 is ignored by default, because the CPU's proof
takes a while:

```sh
cargo test --release --test proofs -- --ignored
```

## Usage

### As a library

```rust
use triton_vm::prelude::*;
use triton_vm_cuda::prover::GpuProver;

let (aet, output) = VM::trace_execution(program.clone(), input.clone().into(), non_determinism)?;
let claim = Claim::about_program(&program).with_input(input).with_output(output);

let prover = GpuProver {
    parameters: Stark::default(),
    randomness_seed: rand::random(),
};
let proof = prover.prove(&claim, &aet)?;
```

The proofs are zero-knowledge only as long as the seed is random, secret, and used for a single
proof.

One proof is produced at a time; concurrent calls wait for each other. Errors of the GPU, such
as running out of memory, abort the process: they are not returned.

### From the command line

```sh
cargo run --release --example prove -- programs/spin.tasm 21
```

proves an execution of padded height 2^21 and prints where the time went. With `--compare`, the
CPU's prover produces the proof, too, and the two are compared. `programs/spin_small.tasm` is
the same program for shorter executions: its input `i` gives a padded height of about
2^(i + 4).

### The prover that stays

`triton-vm-cuda-prover` holds the GPU and proves for whoever connects to its Unix domain
socket, one proof at a time:

```sh
cargo run --release --bin triton-vm-cuda-prover            # listens until it is terminated
cargo run --release --example request_proof -- programs/spin.tasm 21
```

The socket is `$XDG_RUNTIME_DIR/triton-vm-cuda-prover.sock` unless given as argument, and only
its owner can connect. A client sends the program, its input and non-determinism; the prover
runs the program and answers with the claim and its proof. See `src/service.rs` for the
protocol and `triton_vm_cuda::service::prove` for a client. While it runs, the prover keeps all
of the GPU's free memory, and expects to have the GPU to itself: if another program takes
GPU memory during a proof, such as a second prover that was started before this one listened,
the proof can run out of memory. If the GPU fails, the prover aborts; it is meant to be
restarted by whatever supervises it. Start it before whoever asks it for proofs.

### With neptune-core

`triton-vm-cuda-neptune-prover` takes the jobs of neptune-core's `neptune-prover`. Name it as
proxy for the padded heights that the GPU is to prove, among the environment variables that
neptune-core sets by padded height:

```sh
neptune-core --triton-vm-env-vars='17:NEPTUNE_PROVER_PROXY=triton-vm-cuda-neptune-prover,18:NEPTUNE_PROVER_PROXY=triton-vm-cuda-neptune-prover,…,22:NEPTUNE_PROVER_PROXY=triton-vm-cuda-neptune-prover'
```

The program must be found by the shell, or be named by its path. `neptune-prover` offers every
job to the proxy, which proves it if the execution has one of those padded heights and
declines it otherwise. Name it only for padded heights that fit the GPU's memory. Whatever is
declined, or fails, `neptune-prover` proves itself, on the CPU. This takes a neptune-core whose
`neptune-prover` knows proxies by padded height. With any neptune-core that knows
`NEPTUNE_PROVER_PROXY`, the variable can be set for `neptune-prover` as a whole, in which case
all jobs go to the GPU, and those that do not fit fail.

If the prover that stays is running, the proxy leaves the work to it.

## Environment variables

| Variable | Effect |
|----------|--------|
| `CUDA_HOME` | Where the CUDA toolkit is, at build time. |
| `TVM_TIP5_CUDA` | A file with another implementation of Tip5, at build time; see below. |
| `TVM_CUDA_MEMORY_LIMIT_GIB` | Plan as if the GPU had only this much free memory. For trying out how the prover fares on smaller cards. |
| `TVM_CUDA_VERBOSE` | Report decisions about memory, and, for the prover that stays, every proof with its profile. |
| `TVM_CUDA_TRACE_ARENA` | Report large allocations. |

For debugging, there are also `TVM_DEBUG_CHECK_DERIVED` (compare the tables that the GPU
creates with the CPU's), `TVM_CUDA_CACHED_COSETS`, `TVM_CUDA_NO_ARENA`,
`TVM_CUDA_FULL_COSET_OPENING` and `TVM_NTT_RADIX`, which switch to simpler ways of doing things.

## Tip5

Hashing rows and building Merkle trees is about half of the work, and all of it is the Tip5
permutation. The implementation in `cuda/kernels.cu` is a plain one. Another one can be
compiled in by pointing `TVM_TIP5_CUDA` to a file that defines, as device functions,

- `void init_lookup_table()`, called once at the start of every kernel that hashes,
- `void tip5_permutation(uint64_t state[16])`, on a state in Montgomery form, and
- `uint64_t canonical(uint64_t)`, which makes a result of the permutation canonical.

## How it works

The prover follows the structure of Triton VM's prover that keeps no table over the FRI
domain: it evaluates the tables on one coset of the trace domain at a time. Some of what is
specific to it:

- The constraints are evaluated by a small interpreter that runs a program, a "tape", for
  every row. The build script compiles the constraint circuits into tapes. Straight-line code
  for the constraints would be far too long for the GPU's instruction cache.
- A constraint of degree `d` over a trace domain of `n` points, divided by its zerofier,
  contributes to the quotient a polynomial of few more than `(d-1)·n` coefficients. It is
  evaluated on only as many cosets as that takes; its values on the other cosets of the
  quotient domain are derived. See `Derivation` in `src/quotient.rs`.
- The transforms work on one column at a time, with all passes over a column before the next
  one, on two streams: a column fits the GPU's cache, a table does not.
- All buffers come out of one allocation of the GPU's memory, made while the program runs.
  If memory is short, cosets are not kept, and the leafs of Merkle trees wait in host memory
  until rows are opened.

## Limitations

- One GPU.
- Only the default parameters of `Stark` have been tried.

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option.
