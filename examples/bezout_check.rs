//! Compares the GPU's Bézout coefficients with Triton VM's, for random roots.
//!
//! Usage: bezout_check [number of roots]...

use rand::RngExt;
use triton_vm::prelude::*;
use triton_vm::table::ram::bezout_coefficient_polynomials_coefficients;
use triton_vm_cuda::create::bezout_coefficients_for_roots;

fn main() {
    let sizes = std::env::args()
        .skip(1)
        .map(|size| size.parse::<usize>().expect("sizes must be numbers"))
        .collect::<Vec<_>>();
    let sizes = if sizes.is_empty() {
        (1..=70)
            .chain([255, 256, 257, 1000, 1024, 1025, 5000, 70_000, 600_000])
            .collect()
    } else {
        sizes
    };

    let mut rng = rand::rng();
    let mut all_agree = true;
    for size in sizes {
        // small roots, like addresses, for even sizes; any for odd sizes
        let mut roots = (0..size)
            .map(|_| match size % 2 {
                0 => rng.random_range(0..10 * size as u64 + 10),
                _ => rng.random::<BFieldElement>().value(),
            })
            .collect::<Vec<_>>();
        roots.sort_unstable();
        roots.dedup();
        let roots = roots
            .into_iter()
            .map(BFieldElement::new)
            .collect::<Vec<_>>();

        let start = std::time::Instant::now();
        let expected = bezout_coefficient_polynomials_coefficients(&roots);
        let cpu_time = start.elapsed();
        let start = std::time::Instant::now();
        let actual = bezout_coefficients_for_roots(&roots);
        let gpu_time = start.elapsed();
        let verdict = match &actual {
            None => "no result",
            Some(actual) if *actual == expected => "equal",
            Some(_) => "DIFFERENT",
        };
        all_agree &= verdict == "equal";
        println!(
            "{} roots: {verdict}; CPU {cpu_time:?}, GPU {gpu_time:?}",
            roots.len()
        );
        if let Some(actual) = actual.filter(|actual| *actual != expected && roots.len() <= 4) {
            println!("  roots {roots:?}\n  expected {expected:?}\n  actual {actual:?}");
        }
    }
    assert!(all_agree);
}
