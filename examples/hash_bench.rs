//! Compares GPU row hashing and Merkle tree building against the CPU.
//!
//! Usage: hash_bench [log2 rows] [columns] [reps]

use std::time::Instant;

use rand::RngExt;
use rayon::prelude::*;
use triton_vm::prelude::*;
use triton_vm::twenty_first::tip5::LOOKUP_TABLE;
use triton_vm::twenty_first::tip5::MDS_MATRIX_FIRST_COLUMN;
use triton_vm::twenty_first::tip5::ROUND_CONSTANTS;
use triton_vm::twenty_first::util_types::merkle_tree::MerkleTree;
use triton_vm_cuda::ffi::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let log_n: usize = args.get(1).map_or(21, |s| s.parse().unwrap());
    let ncols: usize = args.get(2).map_or(379, |s| s.parse().unwrap());
    let reps: usize = args.get(3).map_or(3, |s| s.parse().unwrap());
    let n = 1usize << log_n;
    let one = BFieldElement::new(1).raw_u64();

    let rc: Vec<u64> = ROUND_CONSTANTS.iter().map(|x| x.raw_u64()).collect();
    let mds: Vec<u32> = MDS_MATRIX_FIRST_COLUMN.iter().map(|&x| x as u32).collect();
    unsafe { gpu_init(LOOKUP_TABLE.as_ptr(), rc.as_ptr(), mds.as_ptr()) };

    let data: Vec<BFieldElement> = (0..n * ncols)
        .into_par_iter()
        .map_init(rand::rng, |rng, _| rng.random())
        .collect();
    let bytes = (n * ncols * 8) as u64;
    let mut tree = vec![0u64; 2 * n * 5];
    unsafe {
        let dev = gpu_alloc(bytes);
        gpu_upload(dev, data.as_ptr().cast(), bytes);
        let d_tree = gpu_alloc((2 * n * 5 * 8) as u64);
        for _ in 0..reps {
            let t = Instant::now();
            gpu_hash_rows(dev, ncols as i32, n as u64, d_tree.add(n * 5), one, 1, 0);
            let e = t.elapsed();
            let perms = (n * (ncols / 10 + 1)) as f64;
            println!(
                "GPU hash rows: {e:?} ({:.0} M perm/s)",
                perms / e.as_secs_f64() / 1e6
            );
            let t = Instant::now();
            gpu_merkle(d_tree, n as u64, one);
            println!("GPU Merkle tree: {:?}", t.elapsed());
        }
        gpu_download(tree.as_mut_ptr(), d_tree, (2 * n * 5 * 8) as u64);
    }

    let cols: Vec<&[BFieldElement]> = data.chunks(n).collect();
    let chunk = n.min(1 << 12);
    let mut digests = vec![];
    for _ in 0..reps {
        let t = Instant::now();
        digests = (0..n / chunk)
            .into_par_iter()
            .flat_map_iter(|i| {
                let sub: Vec<_> = cols
                    .iter()
                    .map(|c| &c[i * chunk..(i + 1) * chunk])
                    .collect();
                Tip5::hash_rows_of_columns(&sub)
            })
            .collect::<Vec<Digest>>();
        println!("CPU hash rows: {:?}", t.elapsed());
    }
    let t = Instant::now();
    let root = MerkleTree::par_new(&digests).unwrap().root();
    println!("CPU Merkle tree: {:?}", t.elapsed());

    let raw = |d: &Digest| d.values().map(|x| x.raw_u64());
    let leafs_match = digests
        .par_iter()
        .enumerate()
        .all(|(r, d)| raw(d) == tree[(n + r) * 5..][..5]);
    let root_matches = raw(&root) == tree[5..10];
    println!("leafs match: {leafs_match}, root matches: {root_matches}");
    assert!(leafs_match && root_matches);
}
