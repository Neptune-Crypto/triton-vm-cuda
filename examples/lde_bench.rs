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
    if mode == "twice" {
        // two cosets per repetition: one after the other, and with a
        // common first pass
        assert!(num_buffers >= 4);
        let other_twiddles = Buf::new(n);
        let (mut separate_times, mut common_times) = (vec![], vec![]);
        for rep in 0..reps {
            let offset_a = BFieldElement::generator().mod_pow_u64(rep as u64 + 1);
            let offset_b = BFieldElement::generator().mod_pow_u64(rep as u64 + 1001);
            // SAFETY: the buffers have the lengths the kernels assume.
            unsafe {
                let (tw_a, tw_b) = (scaled_twiddles.as_ptr(), other_twiddles.as_ptr());
                gpu_scaled_twiddles(tw_a, log_n as i32, twiddles.as_ptr(), offset_a.raw_u64());
                gpu_scaled_twiddles(tw_b, log_n as i32, twiddles.as_ptr(), offset_b.raw_u64());
                let start = Instant::now();
                for (tw, buffer) in [(tw_a, &buffers[0]), (tw_b, &buffers[1])] {
                    gpu_ntt_dit(
                        source.as_ptr(),
                        buffer.as_ptr(),
                        ncols as u64,
                        log_n as i32,
                        tw,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                    );
                }
                separate_times.push(start.elapsed().as_secs_f64() * 1e3);
                let start = Instant::now();
                gpu_ntt_dit_twice(
                    source.as_ptr(),
                    buffers[2].as_ptr(),
                    buffers[3].as_ptr(),
                    ncols as u64,
                    log_n as i32,
                    tw_a,
                    tw_b,
                    [std::ptr::null(); 2].as_ptr(),
                    [0; 2].as_ptr(),
                    [0; 2].as_ptr(),
                    [0; 2].as_ptr(),
                    0,
                );
                common_times.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        let download = |buffer: &Buf| {
            let mut values = vec![BFieldElement::new(0); n * ncols];
            buffer.download(&mut values);
            values
        };
        let is_same = download(&buffers[0]) == download(&buffers[2])
            && download(&buffers[1]) == download(&buffers[3]);
        separate_times.sort_by(f64::total_cmp);
        common_times.sort_by(f64::total_cmp);
        println!(
            "two cosets: separately median {:.2} ms, with a common first pass median {:.2} ms; \
             values are {}",
            separate_times[reps / 2],
            common_times[reps / 2],
            if is_same { "the same" } else { "DIFFERENT" },
        );
        return;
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
