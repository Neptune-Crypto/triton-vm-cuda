//! A prover that stays: one process holds the GPU and proves for whoever
//! connects to its Unix domain socket.
//!
//! Starting the GPU takes a quarter of a second per process, and memory that
//! a process returns is not available to the next one right away. A process
//! that keeps the GPU avoids both.
//!
//! Messages in either direction are a little-endian `u64` byte count followed
//! by that many bytes of [`bincode`]: a [`Request`] one way, a [`Response`]
//! the other. A connection can carry any number of requests, one at a time.

use std::io;
use std::io::Read;
use std::io::Write;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;

use serde::Deserialize;
use serde::Serialize;
use serde::de::DeserializeOwned;
use triton_vm::prelude::*;

use crate::prover::GpuProver;

/// What to prove: the correct execution of the program on the inputs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Request {
    pub program: Program,
    pub public_input: Vec<BFieldElement>,
    pub non_determinism: NonDeterminism,
    pub parameters: Stark,

    /// The seed for the prover's randomness. Proofs with a seed that anyone
    /// else knows are not zero-knowledge: `None`, which lets the prover pick
    /// a seed, is right for anything but tests.
    pub randomness_seed: Option<[u8; 32]>,
}

impl Request {
    pub fn new(
        program: Program,
        public_input: Vec<BFieldElement>,
        non_determinism: NonDeterminism,
    ) -> Self {
        Self {
            program,
            public_input,
            non_determinism,
            parameters: Stark::default(),
            randomness_seed: None,
        }
    }
}

/// The claim that the program's execution gives rise to, and its proof.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Proven {
    pub claim: Claim,
    pub proof: Proof,
}

/// The error is that of running the program or of proving, as text.
pub type Response = Result<Proven, String>;

/// Where the prover listens unless told otherwise: in the user's runtime
/// directory, which only that user can access, or else in the directory for
/// temporary files, under a name with the user's ID.
pub fn default_socket_path() -> PathBuf {
    match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(directory) => PathBuf::from(directory).join("triton-vm-cuda-prover.sock"),
        None => {
            // SAFETY: no preconditions.
            let user = unsafe { getuid() };
            std::env::temp_dir().join(format!("triton-vm-cuda-prover-{user}.sock"))
        }
    }
}

unsafe extern "C" {
    fn getuid() -> u32;
}

/// Asks the prover that listens on the socket for a proof.
pub fn prove(socket: impl AsRef<Path>, request: &Request) -> io::Result<Response> {
    let mut stream = UnixStream::connect(socket)?;
    send(&mut stream, request)?;
    receive(&mut stream)?.ok_or_else(|| io::ErrorKind::UnexpectedEof.into())
}

/// Listens on the socket, which must not exist unless a prover that is gone
/// left it behind.
pub fn bind(socket: impl AsRef<Path>) -> io::Result<UnixListener> {
    let socket = socket.as_ref();
    if socket.exists() {
        if UnixStream::connect(socket).is_ok() {
            let message = format!("a prover already listens on {}", socket.display());
            return Err(io::Error::new(io::ErrorKind::AddrInUse, message));
        }
        std::fs::remove_file(socket)?;
    }
    UnixListener::bind(socket)
}

/// Proves for whoever connects, forever. Requests are served one at a time:
/// there is one GPU.
///
/// The GPU's memory stays reserved between proofs, as much of it as is free
/// at the first proof.
pub fn serve(listener: UnixListener) -> io::Result<()> {
    drop(crate::device::prewarm(usize::MAX));
    for stream in listener.incoming() {
        let stream = stream?;
        std::thread::spawn(move || {
            if let Err(error) = serve_connection(stream) {
                eprintln!("connection failed: {error}");
            }
        });
    }
    Ok(())
}

fn serve_connection(mut stream: UnixStream) -> io::Result<()> {
    static GPU: Mutex<()> = Mutex::new(());

    while let Some(request) = receive::<Request>(&mut stream)? {
        let response = {
            let _gpu = GPU.lock().unwrap();
            // A panic leaves the GPU's state unknown, and whoever waits for
            // the GPU would wait in vain: no more proofs from this process.
            let proving = std::panic::AssertUnwindSafe(|| run_and_prove(request));
            std::panic::catch_unwind(proving).unwrap_or_else(|_| std::process::abort())
        };
        send(&mut stream, &response)?;
    }
    Ok(())
}

fn run_and_prove(request: Request) -> Response {
    let Request {
        program,
        public_input,
        non_determinism,
        parameters,
        randomness_seed,
    } = request;
    let verbose = std::env::var("TVM_CUDA_VERBOSE").is_ok();
    let start = std::time::Instant::now();

    let claim = Claim::about_program(&program).with_input(public_input.clone());
    let (aet, output) = VM::trace_execution(program, public_input.into(), non_determinism)
        .map_err(|error| error.to_string())?;
    let claim = claim.with_output(output);
    let trace_time = start.elapsed();

    let prover = GpuProver {
        parameters,
        randomness_seed: randomness_seed.unwrap_or_else(rand::random),
    };
    let proof = prover
        .prove(&claim, &aet)
        .map_err(|error| error.to_string())?;
    // The profile is kept per thread and grows until it is read.
    let profile = crate::profiler::report();
    if verbose {
        let log2_padded_height = aet.padded_height().ilog2();
        eprintln!(
            "proved an execution of padded height 2^{log2_padded_height} in {:?}, \
             of which {trace_time:?} for the trace",
            start.elapsed(),
        );
        eprint!("{profile}");
    }

    Ok(Proven { claim, proof })
}

fn send(stream: &mut UnixStream, message: &impl Serialize) -> io::Result<()> {
    let message = bincode::serialize(message).map_err(io::Error::other)?;
    stream.write_all(&(message.len() as u64).to_le_bytes())?;
    stream.write_all(&message)?;
    stream.flush()
}

/// The next message, or `None` if the other side has closed the connection.
fn receive<T: DeserializeOwned>(stream: &mut UnixStream) -> io::Result<Option<T>> {
    let mut len = [0; 8];
    match stream.read_exact(&mut len) {
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        result => result?,
    }
    let len = u64::from_le_bytes(len);

    // Memory is taken as the message arrives, not as its length announces.
    let mut message = vec![];
    stream.take(len).read_to_end(&mut message)?;
    if message.len() as u64 != len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    bincode::deserialize(&message)
        .map(Some)
        .map_err(io::Error::other)
}
