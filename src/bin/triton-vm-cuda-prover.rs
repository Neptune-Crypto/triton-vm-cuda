//! The prover that stays: proves on the GPU for whoever connects to its
//! socket, until it is terminated.
//!
//! ```text
//! triton-vm-cuda-prover [SOCKET]
//! ```
//!
//! With `TVM_CUDA_VERBOSE` set, every proof is reported with its profile.

use std::path::PathBuf;

use triton_vm_cuda::service;

fn main() -> std::io::Result<()> {
    let socket = std::env::args_os()
        .nth(1)
        .map_or_else(service::default_socket_path, PathBuf::from);
    let listener = service::bind(&socket)?;
    eprintln!("listening on {}", socket.display());
    service::serve(listener)
}
