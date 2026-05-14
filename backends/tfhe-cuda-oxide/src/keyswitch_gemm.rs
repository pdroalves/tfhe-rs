use cuda_device::*;

use crate::decomposition;

/// Zero the output LWE buffer at indexed positions.
///
/// Grid/Block: covers num_samples * lwe_size_out elements.
#[kernel]
pub fn ks_gemm_zero_output(
    output: *mut u64,
    lwe_output_indexes: *const u64,
    lwe_size_out: u32,
    num_samples: u32,
) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let total = num_samples * lwe_size_out;
    if gid >= total {
        return;
    }

    let sample_idx = gid / lwe_size_out;
    let elem_idx = (gid % lwe_size_out) as usize;

    unsafe {
        let out_idx = *lwe_output_indexes.add(sample_idx as usize) as usize;
        *output.add(out_idx * lwe_size_out as usize + elem_idx) = 0;
    }
}

/// Copy negated body from input LWE to output LWE body position.
///
/// For each sample, output_body = -input_body (wrapping).
///
/// Grid: (num_samples, 1, 1), Block: (1, 1, 1)
#[kernel]
pub fn ks_gemm_negate_body(
    output: *mut u64,
    input: *const u64,
    lwe_output_indexes: *const u64,
    lwe_input_indexes: *const u64,
    lwe_dimension_in: u32,
    lwe_dimension_out: u32,
    num_samples: u32,
) {
    let sample_idx = thread::blockIdx_x();
    if sample_idx >= num_samples {
        return;
    }

    let lwe_size_in = (lwe_dimension_in + 1) as usize;
    let lwe_size_out = (lwe_dimension_out + 1) as usize;

    unsafe {
        let in_idx = *lwe_input_indexes.add(sample_idx as usize) as usize;
        let out_idx = *lwe_output_indexes.add(sample_idx as usize) as usize;
        let body_in = *input.add(in_idx * lwe_size_in + lwe_dimension_in as usize);
        *output.add(out_idx * lwe_size_out + lwe_dimension_out as usize) = body_in.wrapping_neg();
    }
}

/// Initial decomposition of all input LWE mask elements.
///
/// Computes init_decomposer_state for each mask coefficient and stores
/// the state for subsequent digit extraction steps.
///
/// Grid/Block: covers num_samples * lwe_dimension_in elements.
#[kernel]
pub fn ks_gemm_decompose_init(
    decomp_state: *mut u64,
    lwe_array_in: *const u64,
    lwe_input_indexes: *const u64,
    lwe_dimension_in: u32,
    base_log: u32,
    level_count: u32,
    num_samples: u32,
) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let total = num_samples * lwe_dimension_in;
    if gid >= total {
        return;
    }

    let sample_idx = gid / lwe_dimension_in;
    let elem_idx = gid % lwe_dimension_in;
    let lwe_size_in = (lwe_dimension_in + 1) as usize;

    unsafe {
        let in_idx = *lwe_input_indexes.add(sample_idx as usize) as usize;
        let val = *lwe_array_in.add(in_idx * lwe_size_in + elem_idx as usize);
        let state = decomposition::init_decomposer_state(val, base_log, level_count);
        *decomp_state.add(gid as usize) = state;
    }
}

/// Extract one decomposition digit from each element's state.
///
/// Reads the decomposer state, extracts one digit, writes the digit to
/// the digit buffer (as u64, two's complement), and updates the state.
///
/// Grid/Block: covers num_samples * lwe_dimension_in elements.
#[kernel]
pub fn ks_gemm_decompose_step(
    digits: *mut u64,
    decomp_state: *mut u64,
    lwe_dimension_in: u32,
    base_log: u32,
    num_samples: u32,
) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let total = num_samples * lwe_dimension_in;
    if gid >= total {
        return;
    }

    unsafe {
        let mut state = *decomp_state.add(gid as usize);
        let digit = decomposition::decompose_one(&mut state, base_log);
        *digits.add(gid as usize) = digit as u64;
        *decomp_state.add(gid as usize) = state;
    }
}

/// GEMM: output += KSK_level * digits
///
/// Performs the matrix-vector multiplication step of the GEMM keyswitch.
/// Each thread computes one output element by summing over the input dimension.
///
/// The KSK is stored as ksk[i][l][out], so stride_ksk = level_count * lwe_size_out.
/// The ksk_level pointer points to ksk + l * lwe_size_out (start of level l for input 0).
///
/// Grid: (ceil(lwe_size_out / blockDim.x), num_samples, 1)
/// Block: (threads, 1, 1)
#[kernel]
pub fn ks_gemm_tgemm(
    output: *mut u64,
    ksk_level: *const u64,
    digits: *const u64,
    lwe_output_indexes: *const u64,
    lwe_dimension_in: u32,
    lwe_dimension_out: u32,
    stride_ksk: u32,
    num_samples: u32,
) {
    let sample_idx = thread::blockIdx_y();
    if sample_idx >= num_samples {
        return;
    }

    let out_col = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let lwe_size_out = (lwe_dimension_out + 1) as usize;

    if out_col as usize >= lwe_size_out {
        return;
    }

    unsafe {
        let out_idx = *lwe_output_indexes.add(sample_idx as usize) as usize;
        let digit_base = digits.add(sample_idx as usize * lwe_dimension_in as usize);

        let mut acc: u64 = 0;
        let mut k = 0u32;
        while k < lwe_dimension_in {
            let digit = *digit_base.add(k as usize);
            let ksk_val = *ksk_level.add(k as usize * stride_ksk as usize + out_col as usize);
            acc = acc.wrapping_add(digit.wrapping_mul(ksk_val));
            k += 1;
        }

        let out_ptr = output.add(out_idx * lwe_size_out + out_col as usize);
        *out_ptr = (*out_ptr).wrapping_add(acc);
    }
}

/// Final negation of the output (after accumulation).
///
/// The keyswitch formula computes body - sum(digit * ksk), but the GEMM
/// computed sum(digit * ksk). This kernel applies the negation:
/// output[i] = body - accumulated[i] for mask, or keeps body for body element.
///
/// Grid/Block: covers all output elements.
#[kernel]
pub fn ks_gemm_negate_result(
    output: *mut u64,
    lwe_output_indexes: *const u64,
    lwe_dimension_out: u32,
    num_samples: u32,
) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let lwe_size_out = (lwe_dimension_out + 1) as usize;
    let total = num_samples * lwe_size_out as u32;

    if gid >= total {
        return;
    }

    let sample_idx = gid / lwe_size_out as u32;
    let elem_idx = (gid % lwe_size_out as u32) as usize;

    unsafe {
        let out_idx = *lwe_output_indexes.add(sample_idx as usize) as usize;
        let ptr = output.add(out_idx * lwe_size_out + elem_idx);

        *ptr = (*ptr).wrapping_neg();
    }
}
