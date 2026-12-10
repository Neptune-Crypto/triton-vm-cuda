//! Raw bindings to the CUDA kernels in `cuda/kernels.cu`.
//!
//! All field elements are passed as raw `u64`s in Montgomery representation,
//! which is the in-memory representation of `BFieldElement`. Tables are
//! column-major.

unsafe extern "C" {
    pub fn gpu_init(lut: *const u8, rc: *const u64, mds: *const u32);
    pub fn gpu_set_roots(root: u64, inverse_root: u64);
    pub fn gpu_alloc(bytes: u64) -> *mut u64;
    pub fn gpu_free(p: *mut u64);
    pub fn gpu_free_bytes() -> u64;
    pub fn gpu_upload(dev: *mut u64, host: *const u64, bytes: u64);
    /// Like [`gpu_upload`], without holding up the kernels of other threads.
    pub fn gpu_upload_concurrently(dev: *mut u64, host: *const u64, bytes: u64);
    /// Like [`gpu_download`], without holding up the kernels of other threads.
    pub fn gpu_download_concurrently(host: *mut u64, dev: *const u64, bytes: u64);
    pub fn gpu_download(host: *mut u64, dev: *const u64, bytes: u64);
    /// Rows to columns: `out[c * out_stride + out_offset + r] = in[r * ncols + c]`.
    pub fn gpu_columns_of_rows(
        r#in: *const u64,
        nrows: u64,
        ncols: u64,
        out: *mut u64,
        out_stride: u64,
        out_offset: u64,
    );
    pub fn gpu_hash_rows(
        cols: *const u64,
        ncols: i32,
        nrows: u64,
        out: *mut u64,
        one: u64,
        out_stride: u64,
        out_offset: u64,
    );
    pub fn gpu_ntt_first_radix(log_n: i32, max_radix: i32) -> i32;
    pub fn gpu_scaled_twiddles(out: *mut u64, log_n: i32, tw: *const u64, offset: u64);
    pub fn gpu_coset_scaling(lo: *mut u64, hi: *mut u64, log_n: i32, max_radix: i32, offset: u64);
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ntt_dit(
        src: *const u64,
        data: *mut u64,
        ncols: u64,
        log_n: i32,
        tw: *const u64,
        lo: *const u64,
        hi: *const u64,
        max_radix: i32,
    );
    pub fn gpu_ntt_dif(data: *mut u64, ncols: u64, log_n: i32, tw: *const u64, scale: u64);
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ntt_dit_twice(
        src: *const u64,
        data_a: *mut u64,
        data_b: *mut u64,
        ncols: u64,
        log_n: i32,
        tw_a: *const u64,
        tw_b: *const u64,
        rand: *const *const u64,
        rand_first: *const u64,
        rand_ncols: *const u64,
        rand_len: *const u64,
        delta: u64,
    );
    pub fn gpu_ntt_dit_twice_pays(ncols: u64, log_n: i32) -> i32;
    pub fn gpu_add_randomizers(
        coefs: *mut u64,
        log_n: i32,
        col_first: u64,
        ncols: u64,
        len: u64,
        rand: *const u64,
        factor: u64,
    );
    pub fn gpu_deinterleave3(inp: *const u64, out: *mut u64, ncols: u64, n: u64);
    pub fn gpu_merkle(tree: *mut u64, n_leafs: u64, one: u64);
    pub fn gpu_ntt(data: *mut u64, ncols: u64, log_n: i32, tw: *const u64, max_radix: i32);
    pub fn gpu_bitrev(inp: *const u64, out: *mut u64, ncols: u64, log_n: i32);
    pub fn gpu_inner_products(
        coefs: *const u64,
        ncols: u64,
        n: u64,
        block_len: u64,
        vecs: *const u64,
        npoints: i32,
        vecs_are_powers: i32,
        scratch: *mut u64,
        out: *mut u64,
    );
    pub fn gpu_reduce_short(
        coefs: *const u64,
        ncols: u64,
        log_n: i32,
        log_len: i32,
        cp: *const u64,
        num_tables: i32,
        out: *mut u64,
    );
    pub fn gpu_gather_digests(digests: *const u64, idx: *const u64, count: u64, out: *mut u64);
    pub fn gpu_zero(p: *mut u64, bytes: u64);
    pub fn gpu_scatter_poly(inp: *const u64, len: u64, out: *mut u64, log_n: i32);
    pub fn gpu_deep(
        cws: *const u64,
        log_n: i32,
        offset: u64,
        generator: u64,
        comps: *const u64,
        num_comps: i32,
        out: *mut u64,
    );
    pub fn gpu_xfe_leafs(cw: *const u64, n: u64, leafs: *mut u64);
    pub fn gpu_fri_fold(
        cw: *const u64,
        n: u64,
        offset_inv: u64,
        generator_inv: u64,
        ch: *const u64,
        two_inv: u64,
        out: *mut u64,
    );
    pub fn gpu_powers(out: *mut u64, len: u64, base: u64, scale: u64);
    pub fn gpu_xpowers_bitrev(out: *mut u64, log_n: i32, z: *const u64);
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_air_tape(
        main: *const u64,
        aux: *const u64,
        n: u64,
        unit_distance: u64,
        chal: *const u64,
        wt: *const u64,
        tape: *const u64,
        tape_len: u32,
        consts: *const u64,
        coset_offset: u64,
        tw: *const u64,
        cons_zinv: u64,
        omega_inv: u64,
        out: *mut u64,
        out_stride: u64,
        out_offset: u64,
        out_classes: *const *mut u64,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_fill_tape(
        main: *mut u64,
        aux: *const u64,
        aux_out: *mut u64,
        n: u64,
        chal: *const u64,
        tape: *const u64,
        tape_len: u32,
        consts: *const u64,
        is_dual_row: i32,
    );
    pub fn gpu_copy(dst: *mut u64, src: *const u64, bytes: u64);
    pub fn gpu_scale_powers_bitrev(data: *mut u64, ncols: u64, log_n: i32, base: u64, factor: u64);
    pub fn gpu_split_segments(
        src: *const u64,
        ncols: u64,
        log_n: i32,
        dst: *mut u64,
        log_l: i32,
        num_segments: u64,
    );
    pub fn gpu_poke_add(dst: *mut u64, positions: *const u64, values: *const u64, count: u64);
    pub fn gpu_add_scaled_powers_bitrev(
        segment: *mut u64,
        next: *const u64,
        ncols: u64,
        log_l: i32,
        base: u64,
        factor: u64,
    );
    pub fn gpu_spread(src: *const u64, dst: *mut u64, ncols: u64, log_l: i32, log_n: i32);
    pub fn gpu_weighted_sum_columns(
        coefs: *const u64,
        ncols: u64,
        n: u64,
        wts: *const u64,
        out: *mut u64,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_sparse_eval(
        coefs: *const u64,
        ncols: u64,
        log_n: i32,
        num_cosets: i32,
        twiddles: *const u64,
        weights: *const u64,
        residues: *const u32,
        starts: *const u32,
        num_points: i32,
        scratch: *mut u64,
        out: *mut u64,
    );
    pub fn gpu_sparse_eval_groups(log_n: i32, ncols: u64) -> u64;
    pub fn gpu_powers_bitrev(out: *mut u64, log_len: i32, shift: i32, base: u64);
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ext_sums(
        columns: *const u64,
        num_columns: u64,
        main: *const u64,
        n: u64,
        chal: *const u64,
        instr: *const u64,
        aux: *mut u64,
        chunk_len: u64,
        batch_sums: *mut u64,
        sums: *mut u64,
    );
    pub fn gpu_ext_sum_fill(
        columns: *const u64,
        num_columns: u64,
        aux: *mut u64,
        n: u64,
        chunk_len: u64,
        initials: *const u64,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ext_affine_chunks(
        columns: *const u64,
        num_columns: u64,
        main: *const u64,
        n: u64,
        chal: *const u64,
        instr: *const u64,
        aux: *const u64,
        chunk_len: u64,
        out: *mut u64,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ext_affine_fill(
        columns: *const u64,
        num_columns: u64,
        main: *const u64,
        n: u64,
        chal: *const u64,
        instr: *const u64,
        aux: *mut u64,
        chunk_len: u64,
        initials: *const u64,
    );
    pub fn gpu_add_columns(
        dst: *mut u64,
        dst_len: u64,
        src: *const u64,
        len: u64,
        stride: u64,
        offset: u64,
    );
    pub fn gpu_add_scaled(dst: *mut u64, src: *const u64, count: u64, factor: u64, overwrites: i32);
    pub fn gpu_combine_randomized(
        sums_0: *const u64,
        sums_1: *const u64,
        rand_0: *const u64,
        rand_1: *const u64,
        log_n: i32,
        out: *mut u64,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_ext_affine_prefixes(
        columns: *const u64,
        num_columns: u64,
        main: *const u64,
        n: u64,
        chal: *const u64,
        instr: *const u64,
        aux: *const u64,
        chunk_len: u64,
        prefixes: *mut u64,
        out: *mut u64,
    );
    pub fn gpu_ext_affine_apply(
        columns: *const u64,
        num_columns: u64,
        n: u64,
        chunk_len: u64,
        prefixes: *const u64,
        initials: *const u64,
        aux: *mut u64,
    );
    pub fn gpu_tab_keys(
        trace: *const u64,
        rows: u64,
        width: u64,
        column: u64,
        len: u64,
        out: *mut u64,
    );
    pub fn gpu_tab_stable_argsort(keys: *const u64, len: u64, perm: *mut u64);
    pub fn gpu_tab_groups(keys: *const u64, perm: *const u64, len: u64, groups: *mut u64) -> u64;
    pub fn gpu_tab_clock_jump_differences(
        keys: *const u64,
        clocks: *const u64,
        perm: *const u64,
        len: u64,
        num_real: u64,
        counts: *mut u64,
    );
    pub fn gpu_tab_processor(
        trace: *const u64,
        rows: u64,
        n: u64,
        counts: *const u64,
        out: *mut u64,
    );
    pub fn gpu_tab_op_stack(trace: *const u64, perm: *const u64, rows: u64, n: u64, out: *mut u64);
    pub fn gpu_tab_ram(trace: *const u64, perm: *const u64, rows: u64, n: u64, out: *mut u64);
    pub fn gpu_tab_ram_bezout(
        groups: *const u64,
        rows: u64,
        num_groups: u64,
        coefficients_0: *const u64,
        coefficients_1: *const u64,
        n: u64,
        out: *mut u64,
    );
    pub fn gpu_bezout_scratch_len(num_groups: u64) -> u64;
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_bezout_coefficients(
        keys: *const u64,
        perm: *const u64,
        groups: *const u64,
        rows: u64,
        num_groups: u64,
        roots: *mut u64,
        scratch: *mut u64,
        w: *const u64,
        w_inverse: *const u64,
        log_m: i32,
        inverse_sizes: *const u64,
        offset: u64,
        offset_to_len: u64,
        offset_inverse: u64,
        out_a: *mut u64,
        out_b: *mut u64,
    ) -> i32;
    pub fn gpu_tab_jump_stack(
        trace: *const u64,
        perm: *const u64,
        rows: u64,
        n: u64,
        out: *mut u64,
    );
    pub fn gpu_tab_program(
        words: *const u64,
        multiplicities: *const u64,
        program_len: u64,
        padded_program_len: u64,
        inverses: *const u64,
        n: u64,
        out: *mut u64,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_tab_hash(
        trace: *const u64,
        width: u64,
        program_hash_rows: u64,
        sponge_rows: u64,
        hash_rows: u64,
        padding_row: *const u64,
        n: u64,
        out: *mut u64,
    );
    pub fn gpu_tab_cascade(
        limbs: *const u64,
        multiplicities: *const u64,
        rows: u64,
        lookup: *const u64,
        n: u64,
        out: *mut u64,
    );
    pub fn gpu_tab_lookup(multiplicities: *const u64, lookup: *const u64, n: u64, out: *mut u64);
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_tab_u32(
        opcodes: *const u64,
        lhs: *const u64,
        rhs: *const u64,
        multiplicities: *const u64,
        starts: *const u64,
        num_entries: u64,
        rows: u64,
        n: u64,
        out: *mut u64,
    );
    pub fn gpu_gather_rows(
        table: *const u64,
        ncols: u64,
        n: u64,
        rows: *const u64,
        num_rows: u64,
        out: *mut u64,
    );
}
