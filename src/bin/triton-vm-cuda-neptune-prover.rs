//! A GPU prover for neptune-core.
//!
//! neptune-core's `neptune-prover` hands jobs to the program that the
//! environment variable `NEPTUNE_PROVER_PROXY` names. Like `neptune-prover`,
//! this program reads a job as JSON from standard input and writes the
//! proof, serialized with bincode, to standard output.
//!
//! The variable is best set for those padded heights that the GPU is to
//! prove, among the environment variables that neptune-core sets by padded
//! height:
//!
//! ```text
//! --triton-vm-env-vars='21:NEPTUNE_PROVER_PROXY=triton-vm-cuda-neptune-prover,22:…'
//! ```
//!
//! `neptune-prover` then offers every job to this program, which takes it if
//! the execution's padded height is one of those, and declines otherwise:
//! `neptune-prover` proves what is declined, as it does if anything goes
//! wrong here. If no padded height has the variable, which means that it is
//! set for `neptune-prover` as a whole, all jobs are taken. In either case,
//! the GPU's memory sets a limit, see
//! [`max_log2_padded_height`](triton_vm_cuda::service::max_log2_padded_height).
//!
//! Exit status: 0 with a proof; 200 plus the binary logarithm of the padded
//! height if that exceeds the job's limit, as `neptune-prover` does; 3 if
//! the job is declined; anything else is a failure.
//!
//! If `triton-vm-cuda-prover` is running, see there, it does the work, which
//! saves starting the GPU for every proof.

use std::collections::HashMap;
use std::io::Read;
use std::io::Write;

use serde::Deserialize;
use triton_vm::prelude::*;
use triton_vm_cuda::service;
use triton_vm_cuda::service::Failure;
use triton_vm_cuda::service::Request;

/// neptune-core's `NeptuneProverJob`.
#[derive(Debug, Clone, Deserialize)]
struct Job {
    program: Program,
    claim: Claim,
    non_determinism: NonDeterminism,
    max_log2_padded_height: Option<u8>,

    /// The environment variables for a proof, by binary logarithm of the
    /// padded height.
    env_vars: HashMap<u8, Vec<(String, String)>>,
}

/// neptune-core's `PROOF_PADDED_HEIGHT_TOO_BIG_PROCESS_OFFSET_ERROR_CODE`.
const PADDED_HEIGHT_TOO_BIG_EXIT_CODE: i32 = 200;

/// The exit status for a job that is someone else's.
const DECLINED_EXIT_CODE: i32 = 3;

/// The environment variable that names this program.
const PROXY_VARIABLE: &str = "NEPTUNE_PROVER_PROXY";

impl Job {
    fn is_too_big(&self, log2_padded_height: u8) -> bool {
        self.max_log2_padded_height
            .is_some_and(|max| log2_padded_height > max)
    }

    /// Whether the job names a proxy for the given padded height.
    fn names_proxy_for(&self, log2_padded_height: u8) -> bool {
        self.env_vars
            .get(&log2_padded_height)
            .is_some_and(|vars| vars.iter().any(|(name, _)| name == PROXY_VARIABLE))
    }

    /// Whether an execution of the given padded height is to be proven here,
    /// the job's limit aside.
    fn is_for_gpu(&self, log2_padded_height: u8) -> bool {
        let names_proxy_for_some_height =
            self.env_vars.keys().any(|&log2| self.names_proxy_for(log2));
        let is_wanted = !names_proxy_for_some_height || self.names_proxy_for(log2_padded_height);
        is_wanted && log2_padded_height <= service::max_log2_padded_height()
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

/// Ends this process when nobody waits for its proof anymore.
///
/// neptune-core cancels a job by killing `neptune-prover`. Without this, the
/// proof would be completed for nobody, and hold the GPU's memory while the
/// next job wants it.
///
/// Whoever started this process is either `neptune-prover`, in which case
/// its death is what to wait for, or a shell that `neptune-prover` started,
/// which survives it. In that case, `neptune-prover` usually is the reader
/// of the pipe that is this process's standard output, and the pipe breaks
/// when it dies.
#[cfg(unix)]
fn exit_when_abandoned() {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    unsafe extern "C" {
        fn poll(fds: *mut PollFd, num_fds: u64, timeout: i32) -> i32;
        fn getppid() -> i32;
    }
    const POLLERR: i16 = 0x8;
    const STDOUT: i32 = 1;

    // SAFETY: no preconditions.
    let parent = unsafe { getppid() };
    std::thread::spawn(move || {
        loop {
            let mut stdout = PollFd {
                fd: STDOUT,
                events: 0,
                revents: 0,
            };
            // SAFETY: one valid entry, as announced; returns at once.
            let num_events = unsafe { poll(&mut stdout, 1, 0) };
            let is_pipe_broken = num_events > 0 && stdout.revents & POLLERR != 0;
            // SAFETY: no preconditions.
            let is_orphan = unsafe { getppid() } != parent;
            if is_pipe_broken || is_orphan {
                std::process::exit(1);
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    });
}

#[cfg(not(unix))]
fn exit_when_abandoned() {}

fn main() {
    exit_when_abandoned();
    let mut job = String::new();
    std::io::stdin()
        .read_to_string(&mut job)
        .expect("ERROR: the job must be readable from standard input");
    let job: Job = match serde_json::from_str(&job) {
        Ok(job) => job,
        Err(error) => {
            eprintln!("ERROR: Failed to deserialize the prover job from STDIN:\n{error}");
            std::process::exit(1);
        }
    };

    // The prover that stays does the work if it is there.
    let request = job.request();
    let socket = service::default_socket_path();
    let response = match service::prove(&socket, &request) {
        Ok(response) => {
            eprintln!("DEBUG: asked the prover at {}", socket.display());
            response
        }
        Err(_) => service::run_and_prove(request),
    };

    let proof = match response {
        Ok(proven) if proven.claim == job.claim => proven.proof,
        Ok(_) => {
            eprintln!("ERROR: the program's output is not the claimed one");
            std::process::exit(1);
        }
        Err(Failure::PaddedHeight(log2_padded_height)) if job.is_too_big(log2_padded_height) => {
            eprintln!(
                "ERROR: Canceling prover because padded height exceeds max value of {}",
                job.max_log2_padded_height.unwrap()
            );
            std::process::exit(PADDED_HEIGHT_TOO_BIG_EXIT_CODE + i32::from(log2_padded_height));
        }
        Err(Failure::PaddedHeight(log2_padded_height)) => {
            eprintln!("INFO: padded height 2^{log2_padded_height} is not for the GPU");
            std::process::exit(DECLINED_EXIT_CODE);
        }
        Err(Failure::Error(error)) => {
            eprintln!("ERROR: {error}");
            std::process::exit(1);
        }
    };

    eprintln!("DEBUG: triton-vm-cuda-neptune-prover: completed proof");
    let mut stdout = std::io::stdout();
    stdout
        .write_all(&bincode::serialize(&proof).unwrap())
        .unwrap();
    stdout.flush().unwrap();
}
