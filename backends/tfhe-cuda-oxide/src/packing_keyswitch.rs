use cuda_device::*;

use crate::decomposition;

/// Packing keyswitch: convert a list of LWE ciphertexts to a GLWE ciphertext.
///
/// For each output GLWE, accumulates contributions from all contributing LWEs.
/// Each LWE at position `j` within a GLWE applies negacyclic rotation by `j`
/// to the PKSK polynomials before accumulating.
///
/// Grid: (num_output_glwes, 1, 1)
/// Block: (threads, 1, 1) — threads cover polynomial elements
#[kernel]
pub fn packing_keyswitch_lwe_to_glwe(
    glwe_array_out: *mut u64,
    lwe_array_in: *const u64,
    pksk: *const u64,
    lwe_dimension_in: u32,
    glwe_dimension: u32,
    poly_size: u32,
    base_log: u32,
    level_count: u32,
    num_lwes: u32,
    lwe_per_glwe: u32,
) {
    let glwe_idx = thread::blockIdx_x();
    let num_output_glwes = (num_lwes + lwe_per_glwe - 1) / lwe_per_glwe;
    if glwe_idx >= num_output_glwes {
        return;
    }

    let tid = thread::threadIdx_x();
    let n = poly_size as usize;
    let k = glwe_dimension;
    let kp1 = (k + 1) as usize;
    let lwe_size_in = (lwe_dimension_in + 1) as usize;
    let glwe_size = kp1 * n;

    let first_lwe = glwe_idx * lwe_per_glwe;
    let last_lwe_excl = if first_lwe + lwe_per_glwe > num_lwes {
        num_lwes
    } else {
        first_lwe + lwe_per_glwe
    };

    unsafe {
        let glwe_out = glwe_array_out.add(glwe_idx as usize * glwe_size);

        let mut lwe_idx = first_lwe;
        while lwe_idx < last_lwe_excl {
            let j = (lwe_idx - first_lwe) as usize; // position within GLWE
            let lwe_in = lwe_array_in.add(lwe_idx as usize * lwe_size_in);

            // Body contribution: add body at position j (body polynomial is index k)
            let body = *lwe_in.add(lwe_dimension_in as usize);
            let body_poly = glwe_out.add(k as usize * n);
            if tid == 0 {
                let old = *body_poly.add(j);
                *body_poly.add(j) = old.wrapping_add(body);
            }

            // Mask contributions with decomposition
            let mut i = 0u32;
            while i < lwe_dimension_in {
                let a_i = *lwe_in.add(i as usize);
                let mut state =
                    decomposition::init_decomposer_state(a_i, base_log, level_count);

                let mut l = 0u32;
                while l < level_count {
                    let digit = decomposition::decompose_one(&mut state, base_log);

                    if digit != 0 {
                        // PKSK layout: pksk[input_dim][level][kp1][poly_size]
                        let pksk_base = pksk.add(
                            (i as usize * level_count as usize + l as usize) * glwe_size,
                        );

                        // Accumulate with negacyclic rotation by j
                        let mut q = 0u32;
                        while q < k + 1 {
                            let pksk_poly = pksk_base.add(q as usize * n);
                            let out_poly = glwe_out.add(q as usize * n);

                            let mut t = tid;
                            while t < poly_size {
                                let ti = t as usize;
                                // Read PKSK value at rotated index:
                                // out[ti] -= digit * pksk[(ti - j) mod N] * sign
                                // Negacyclic: if (ti - j) wraps, negate
                                let (src_idx, negate) = if ti >= j {
                                    (ti - j, false)
                                } else {
                                    (ti + n - j, true)
                                };
                                let pksk_val = *pksk_poly.add(src_idx);
                                let rotated_val = if negate {
                                    pksk_val.wrapping_neg()
                                } else {
                                    pksk_val
                                };

                                let contribution = if digit > 0 {
                                    (digit as u64).wrapping_mul(rotated_val)
                                } else {
                                    ((-digit) as u64).wrapping_mul(rotated_val).wrapping_neg()
                                };
                                let old = *out_poly.add(ti);
                                *out_poly.add(ti) = old.wrapping_sub(contribution);
                                t += thread::blockDim_x();
                            }

                            q += 1;
                        }
                    }

                    l += 1;
                }

                i += 1;
            }

            thread::sync_threads();
            lwe_idx += 1;
        }
    }
}
