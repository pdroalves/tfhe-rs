use cuda_device::*;

use crate::decomposition;

/// Standard LWE keyswitch.
///
/// For each input LWE sample, decomposes each mask coefficient into base-β
/// digits and accumulates the corresponding KSK entries into the output.
///
/// KSK layout: ksk[input_dim][level_count][output_lwe_size]
///
/// Grid: (num_samples, ceil(output_lwe_size / blockDim.x), 1)
/// Block: (threads_x, 1, 1) — threads cover output LWE elements
#[kernel]
pub fn keyswitch_lwe_ciphertext_vector(
    lwe_array_out: *mut u64,
    lwe_output_indexes: *const u64,
    lwe_array_in: *const u64,
    lwe_input_indexes: *const u64,
    ksk: *const u64,
    lwe_dimension_in: u32,
    lwe_dimension_out: u32,
    base_log: u32,
    level_count: u32,
    num_samples: u32,
) {
    let sample_idx = thread::blockIdx_x();
    if sample_idx >= num_samples {
        return;
    }

    let block_col = thread::blockIdx_y();
    let tid = thread::threadIdx_x();
    let out_elem = block_col * thread::blockDim_x() + tid;

    let lwe_size_in = (lwe_dimension_in + 1) as usize;
    let lwe_size_out = (lwe_dimension_out + 1) as usize;

    if out_elem as usize >= lwe_size_out {
        return;
    }

    unsafe {
        let input_idx = *lwe_input_indexes.add(sample_idx as usize) as usize;
        let output_idx = *lwe_output_indexes.add(sample_idx as usize) as usize;
        let lwe_in = lwe_array_in.add(input_idx * lwe_size_in);
        let lwe_out = lwe_array_out.add(output_idx * lwe_size_out);

        // Start with the body contribution: only the body element of the input
        // maps to the body element of the output
        let mut acc: u64 = if out_elem as usize == lwe_size_out - 1 {
            *lwe_in.add(lwe_dimension_in as usize) // body
        } else {
            0
        };

        // For each input mask coefficient
        let mut i = 0u32;
        while i < lwe_dimension_in {
            let a_i = *lwe_in.add(i as usize);
            let mut state = decomposition::init_decomposer_state(a_i, base_log, level_count);

            // For each decomposition level
            let mut l = 0u32;
            while l < level_count {
                let digit = decomposition::decompose_one(&mut state, base_log);

                if digit != 0 {
                    // KSK entry: ksk[i][l] is an LWE of size lwe_size_out
                    let ksk_offset =
                        (i as usize * level_count as usize + l as usize) * lwe_size_out;
                    let ksk_entry = *ksk.add(ksk_offset + out_elem as usize);

                    // Accumulate: acc -= digit * ksk_entry
                    // (subtraction because the decomposition gives signed digits)
                    if digit > 0 {
                        acc = acc.wrapping_sub((digit as u64).wrapping_mul(ksk_entry));
                    } else {
                        acc = acc.wrapping_add(((-digit) as u64).wrapping_mul(ksk_entry));
                    }
                }

                l += 1;
            }

            i += 1;
        }

        *lwe_out.add(out_elem as usize) = acc;
    }
}
