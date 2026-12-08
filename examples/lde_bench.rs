//! Times the evaluation of polynomials on a coset of the trace domain.
//!
//! Usage: lde_bench [log2 rows] [columns] [reps]

use std::time::Instant;

use rand::RngExt;
use rayon::prelude::*;
use triton_vm::prelude::*;
use triton_vm::twenty_first::math::traits::ModPowU64;
use triton_vm::twenty_first::math::traits::PrimitiveRootOfUnity;
use triton_vm_cuda::device::Buf;
use triton_vm_cuda::ffi::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let log_n: usize = args.get(1).map_or(21, |s| s.parse().unwrap());
    let ncols: usize = args.get(2).map_or(379, |s| s.parse().unwrap());
    let reps: usize = args.get(3).map_or(16, |s| s.parse().unwrap());
    let num_buffers: usize = args.get(4).map_or(1, |s| s.parse().unwrap());
    let mode = args.get(5).map_or("", |s| s.as_str());
    let hashes = mode == "h";
    let n = 1usize << log_n;

    let coefficients: Vec<BFieldElement> = (0..n * ncols)
        .into_par_iter()
        .map_init(rand::rng, |rng, _| rng.random())
        .collect();
    let source = Buf::from_slice(&coefficients);
    let buffers: Vec<Buf> = (0..num_buffers).map(|_| Buf::new(n * ncols)).collect();
    let leafs = Buf::new(5 * n);
    let omega = BFieldElement::primitive_root_of_unity(n as u64).unwrap();
    let twiddles = Buf::powers(omega, n / 2);
    let scaled_twiddles = Buf::new(n);
    let mut times = vec![];
    for rep in 0..reps {
        if let Ok(ms) = std::env::var("BENCH_SLEEP_MS") {
            std::thread::sleep(std::time::Duration::from_millis(ms.parse().unwrap()));
        }
        let values = &buffers[rep % num_buffers];
        let offset = BFieldElement::generator().mod_pow_u64(rep as u64 + 1);
        // SAFETY: the buffers have the lengths the kernels assume.
        unsafe {
            gpu_scaled_twiddles(
                scaled_twiddles.as_ptr(),
                log_n as i32,
                twiddles.as_ptr(),
                offset.raw_u64(),
            );
            let one = BFieldElement::new(1).raw_u64();
            let start = Instant::now();
            {
                gpu_ntt_dit(
                    source.as_ptr(),
                    values.as_ptr(),
                    ncols as u64,
                    log_n as i32,
                    scaled_twiddles.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                );
                if hashes {
                    gpu_hash_rows(
                        values.as_ptr(),
                        ncols as i32,
                        n as u64,
                        leafs.as_ptr(),
                        one,
                        1,
                        0,
                    );
                }
            }
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    let mut digests = vec![BFieldElement::new(0); 5 * n];
    leafs.download(&mut digests);
    let checksum = digests
        .iter()
        .fold(0u64, |a, x| a.wrapping_mul(31).wrapping_add(x.raw_u64()));
    println!("digest checksum {checksum:016x}");
    let mut check = vec![BFieldElement::new(0); 4];
    buffers[(reps - 1) % num_buffers].download(&mut check);
    println!(
        "{}",
        times
            .iter()
            .map(|t| format!("{t:.1}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    times.sort_by(f64::total_cmp);
    println!(
        "evaluation of {ncols} polynomials on 2^{log_n} points: min {:.2} ms, median {:.2} ms, \
         max {:.2} ms; first values {:?}",
        times[0],
        times[reps / 2],
        times[reps - 1],
        check.iter().map(|x| x.value()).collect::<Vec<_>>(),
    );
}
