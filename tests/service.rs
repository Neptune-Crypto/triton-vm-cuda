//! The prover that stays, in this process: needs a GPU.

use triton_vm::prelude::*;
use triton_vm_cuda::service;
use triton_vm_cuda::service::Request;

#[test]
fn prover_that_stays_proves_and_reports_errors() {
    let socket = std::env::temp_dir().join(format!(
        "triton-vm-cuda-prover-test-{}.sock",
        std::process::id()
    ));
    let listener = service::bind(&socket).unwrap();
    assert!(service::bind(&socket).is_err(), "the socket is in use");
    std::thread::spawn(move || service::serve(listener));

    let program = triton_program!(read_io 1 push 3 mul write_io 1 halt);
    for input in [2, 5] {
        let request = Request::new(program.clone(), vec![bfe!(input)], Default::default());
        let proven = service::prove(&socket, &request).unwrap().unwrap();
        assert_eq!(vec![bfe!(3 * input)], proven.claim.output);
        request
            .parameters
            .verify(&proven.claim, &proven.proof)
            .unwrap();
    }

    let failing_program = triton_program!(push 0 assert halt);
    let request = Request::new(failing_program, vec![], Default::default());
    let error = service::prove(&socket, &request).unwrap().unwrap_err();
    assert!(error.contains("assertion failed"), "{error}");

    // The prover is still there.
    let request = Request::new(program, vec![bfe!(7)], Default::default());
    assert!(service::prove(&socket, &request).unwrap().is_ok());
    std::fs::remove_file(socket).unwrap();
}
