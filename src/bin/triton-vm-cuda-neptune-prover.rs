//! A prover for neptune-core: set `NEPTUNE_PROVER_PROXY` to this program,
//! and neptune-core's `neptune-prover` hands its jobs to it.
//!
//! Like `neptune-prover`, it reads a job as JSON from standard input and
//! writes the proof, serialized with bincode, to standard output. It exits
//! with status 200 plus the binary logarithm of the padded height if that
//! exceeds the job's limit.
//!
//! Executions of a padded height of up to 2^22 are proven on the GPU,
//! anything longer by Triton VM's prover, on the CPU. A job's environment
//! variables for a padded height can say otherwise: `TVM_CUDA_PROVER=cpu` or
//! `TVM_CUDA_PROVER=gpu`. The job's other variables for the padded height at
//! hand are set before a proof is produced on the CPU, as `neptune-prover`
//! does.
//!
//! If `triton-vm-cuda-prover` is running, see there, it does the GPU's
//! work, which saves starting the GPU for every proof. Otherwise, another
//! process of this program does: should anything go wrong with the GPU, the
//! proof is still produced, on the CPU.

use std::collections::HashMap;
use std::io::Read;
use std::io::Write;
use std::process::Command;
use std::process::Stdio;

use serde::Deserialize;
use serde::Serialize;
use triton_vm::config::CacheDecision;
use triton_vm::config::ENV_VAR_LDE_CACHE;
use triton_vm::config::ENV_VAR_LDE_CACHE_NO_CACHE;
use triton_vm::config::ENV_VAR_LDE_CACHE_WITH_CACHE;
use triton_vm::config::overwrite_lde_trace_caching_to;
use triton_vm::prelude::*;
use triton_vm_cuda::service;
use triton_vm_cuda::service::Failure;
use triton_vm_cuda::service::Request;
use triton_vm_cuda::service::Response;

/// neptune-core's `NeptuneProverJob`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Job {
    program: Program,
    claim: Claim,
    non_determinism: NonDeterminism,
    max_log2_padded_height: Option<u8>,

    /// The environment variables to set for a proof, by binary logarithm of
    /// the padded height.
    env_vars: HashMap<u8, Vec<(String, String)>>,
}

/// neptune-core's `PROOF_PADDED_HEIGHT_TOO_BIG_PROCESS_OFFSET_ERROR_CODE`.
const PADDED_HEIGHT_TOO_BIG_EXIT_CODE: i32 = 200;

/// The job's environment variable that selects the prover for a padded
/// height.
const PROVER_VARIABLE: &str = "TVM_CUDA_PROVER";

/// The argument that makes this program prove on the GPU and nothing else.
const GPU_WORKER_ARGUMENT: &str = "--gpu-worker";

impl Job {
    fn env_vars(&self, log2_padded_height: u8) -> &[(String, String)] {
        self.env_vars
            .get(&log2_padded_height)
            .map_or(&[], Vec::as_slice)
    }

    fn is_too_big(&self, log2_padded_height: u8) -> bool {
        self.max_log2_padded_height
            .is_some_and(|max| log2_padded_height > max)
    }

    /// Whether an execution of the given padded height is proven on the GPU.
    fn is_for_gpu(&self, log2_padded_height: u8) -> bool {
        let choice = self
            .env_vars(log2_padded_height)
            .iter()
            .rev()
            .find(|(name, _)| name == PROVER_VARIABLE)
            .map(|(_, value)| value.to_ascii_lowercase());
        match choice.as_deref() {
            Some("gpu") => true,
            Some("cpu") => false,
            _ => log2_padded_height <= service::max_log2_padded_height(),
        }
    }

    /// What to ask the GPU prover for.
    fn request(&self) -> Request {
        let mut request = Request::new(
            self.program.clone(),
            self.claim.input.clone(),
            self.non_determinism.clone(),
        );
        request.log2_padded_heights = (0..u64::BITS as u8)
            .filter(|&log2| !self.is_too_big(log2) && self.is_for_gpu(log2))
            .fold(0, |heights, log2| heights | (1 << log2));
        request
    }
}

fn main() {
    let mut job = String::new();
    std::io::stdin()
        .read_to_string(&mut job)
        .expect("ERROR: the job must be readable from standard input");
    let job_json = job;
    let job: Job = match serde_json::from_str(&job_json) {
        Ok(job) => job,
        Err(error) => {
            eprintln!("ERROR: Failed to deserialize the prover job from STDIN:\n{error}");
            std::process::exit(1);
        }
    };

    if std::env::args().any(|argument| argument == GPU_WORKER_ARGUMENT) {
        let response = service::run_and_prove(job.request());
        write_to_stdout(&bincode::serialize(&response).unwrap());
        return;
    }

    let proof = match prove_on_gpu(&job, &job_json) {
        Some(Ok(proven)) if proven.claim == job.claim => proven.proof,
        Some(Ok(_)) => {
            eprintln!("ERROR: the program's output is not the claimed one");
            std::process::exit(1);
        }
        Some(Err(Failure::PaddedHeight(log2_padded_height))) => {
            exit_if_too_big(&job, log2_padded_height);
            eprintln!("INFO: padded height 2^{log2_padded_height}: proving on the CPU");
            prove_on_cpu(&job)
        }
        Some(Err(Failure::Error(error))) => {
            eprintln!("ERROR: {error}");
            std::process::exit(1);
        }
        None => {
            eprintln!("WARN: the GPU prover failed: proving on the CPU");
            prove_on_cpu(&job)
        }
    };
    eprintln!("DEBUG: triton-vm-cuda-neptune-prover: completed proof");
    write_to_stdout(&bincode::serialize(&proof).unwrap());
}

fn write_to_stdout(bytes: &[u8]) {
    let mut stdout = std::io::stdout();
    stdout.write_all(bytes).unwrap();
    stdout.flush().unwrap();
}

fn exit_if_too_big(job: &Job, log2_padded_height: u8) {
    if job.is_too_big(log2_padded_height) {
        eprintln!(
            "ERROR: Canceling prover because padded height exceeds max value of {}",
            job.max_log2_padded_height.unwrap()
        );
        std::process::exit(PADDED_HEIGHT_TOO_BIG_EXIT_CODE + i32::from(log2_padded_height));
    }
}

/// The GPU prover's answer: that of the prover that stays, if there is one,
/// or else that of another process of this program. `None` if neither gives
/// an answer.
fn prove_on_gpu(job: &Job, job_json: &str) -> Option<Response> {
    let request = job.request();
    if request.log2_padded_heights == 0 {
        // nothing is for the GPU: the CPU has to find the padded height
        let no_height = u8::try_from(u64::BITS).unwrap();
        return Some(Err(Failure::PaddedHeight(no_height)));
    }

    let socket = service::default_socket_path();
    if let Ok(response) = service::prove(&socket, &request) {
        eprintln!("DEBUG: asked the prover at {}", socket.display());
        return Some(response);
    }

    let this_program = std::env::current_exe().ok()?;
    let mut worker = Command::new(this_program)
        .arg(GPU_WORKER_ARGUMENT)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .ok()?;
    let mut stdin = worker.stdin.take()?;
    let job_json = job_json.to_owned();
    let writing = std::thread::spawn(move || stdin.write_all(job_json.as_bytes()));
    let output = worker.wait_with_output().ok()?;
    writing.join().ok()?.ok()?;
    if !output.status.success() {
        return None;
    }
    bincode::deserialize(&output.stdout).ok()
}

/// What `neptune-prover` does: Triton VM's prover, with the job's
/// environment variables for the padded height at hand.
fn prove_on_cpu(job: &Job) -> Proof {
    let program = job.program.clone();
    let non_determinism = job.non_determinism.clone();
    let (aet, _) = VM::trace_execution(program, (&job.claim.input).into(), non_determinism)
        .unwrap_or_else(|error| {
            eprintln!("ERROR: {error}");
            std::process::exit(1);
        });
    let log2_padded_height = aet.padded_height().ilog2() as u8;
    exit_if_too_big(job, log2_padded_height);

    let mut num_threads = None;
    for (name, value) in job.env_vars(log2_padded_height) {
        eprintln!("TRACE: Setting env variable for Triton VM: {name}={value}");
        // SAFETY: no other thread reads or writes the environment: the
        // threads that recorded the trace are idle.
        unsafe { std::env::set_var(name, value) };
        // Triton VM may have read the variable already.
        if name == ENV_VAR_LDE_CACHE {
            let value = value.to_ascii_lowercase();
            if value == ENV_VAR_LDE_CACHE_WITH_CACHE {
                overwrite_lde_trace_caching_to(CacheDecision::Cache);
            } else if value == ENV_VAR_LDE_CACHE_NO_CACHE {
                overwrite_lde_trace_caching_to(CacheDecision::NoCache);
            }
        }
        if name == "RAYON_NUM_THREADS" {
            num_threads = value.parse::<usize>().ok().filter(|&n| n > 0);
        }
    }

    // A low priority, so that neptune-core remains responsive. Threads that
    // are started from here on inherit it.
    // SAFETY: no preconditions.
    unsafe { nice(19) };

    // The threads that recorded the trace were started before the number of
    // threads was known: the prover gets threads of its own.
    let mut threads = rayon::ThreadPoolBuilder::new();
    if let Some(num_threads) = num_threads {
        threads = threads.num_threads(num_threads);
    }
    let threads = threads.build().expect("threads must be available");
    threads.install(|| Stark::default().prove(&job.claim, &aet).unwrap())
}

unsafe extern "C" {
    fn nice(increment: i32) -> i32;
}
