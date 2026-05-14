use cuda_device::*;

use crate::decomposition;
use crate::fft;

/// Initialize the GLWE accumulator for PBS by rotating the LUT.
///
/// For each sample, modulus-switches the LWE body to [0, 2N), then
/// rotates the test vector (LUT) by that amount (negacyclic rotation).
///
/// Grid: (num_samples, glwe_dimension + 1, 1)
/// Block: (threads, 1, 1) where threads cover poly_size elements
#[kernel]
pub fn pbs_init_accumulator(
    accumulator: *mut u64,
    lut_vector: *const u64,
    lut_indexes: *const u64,
    lwe_array_in: *const u64,
    lwe_input_indexes: *const u64,
    lwe_dimension: u32,
    poly_size: u32,
    glwe_dimension: u32,
    num_samples: u32,
) {
    let sample_idx = thread::blockIdx_x();
    let poly_idx = thread::blockIdx_y();
    if sample_idx >= num_samples {
        return;
    }

    let n = poly_size as usize;
    let lwe_size = (lwe_dimension + 1) as usize;
    let glwe_poly_count = (glwe_dimension + 1) as usize;
    let tid = thread::threadIdx_x() as u32;

    unsafe {
        // Get the body of this LWE sample
        let input_idx = *lwe_input_indexes.add(sample_idx as usize) as usize;
        let body = *lwe_array_in.add(input_idx * lwe_size + lwe_dimension as usize);

        // Modulus switch body to [0, 2N)
        let log_2n = fft::log2_u32(poly_size) + 1;
        let shift = 64 - log_2n;
        let half = 1u64 << (shift - 1);
        let j = body.wrapping_add(half) >> shift;
        let j = j as u32;

        // Get the LUT for this sample
        let lut_idx = *lut_indexes.add(sample_idx as usize) as usize;
        let lut_ptr = lut_vector.add(lut_idx * glwe_poly_count * n);
        let src = lut_ptr.add(poly_idx as usize * n);

        // Output accumulator pointer for this sample and polynomial
        let acc = accumulator.add((sample_idx as usize) * glwe_poly_count * n
            + (poly_idx as usize) * n);

        // Rotate LUT by -body (negacyclic): acc[t] = lut[(t + j) mod 2N]
        let mut t = tid;
        while t < poly_size {
            let ti = t as usize;
            let ji = j as usize;
            if ji < n {
                let src_idx = (ti + ji) % n;
                let val = *src.add(src_idx);
                *acc.add(ti) = if ti + ji < n { val } else { val.wrapping_neg() };
            } else {
                let jj = ji - n;
                let src_idx = (ti + jj) % n;
                let val = *src.add(src_idx);
                *acc.add(ti) = if ti + jj < n {
                    val.wrapping_neg()
                } else {
                    val
                };
            }
            t += thread::blockDim_x();
        }
    }
}

/// One step of the blind rotation.
///
/// For the given LWE mask coefficient (indexed by `iteration`), this kernel:
/// 1. Modulus-switches the coefficient to [0, 2N)
/// 2. Computes rotated = acc * X^a_hat - acc for each input polynomial
/// 3. Decomposes rotated into base-β digits
/// 4. Forward FFTs each digit, pointwise multiplies with BSK, accumulates
/// 5. Inverse FFTs the accumulated result
/// 6. Adds result back to the accumulator
///
/// Grid: (num_samples, 1, 1)
/// Block: (poly_size / choose_opt(poly_size), 1, 1)
/// Shared memory: poly_size * sizeof(f64) bytes (fft_buf only)
///
/// Shared memory: poly_size * sizeof(f64) bytes for fft_buf, plus
/// poly_size * sizeof(f64) bytes for the rotated polynomial buffer
/// (total: 2 * poly_size * sizeof(f64)).
#[kernel]
pub fn pbs_blind_rotate_step(
    accumulator: *mut u64,
    lwe_array_in: *const u64,
    lwe_input_indexes: *const u64,
    fourier_bsk: *const f64,
    scratch_fourier: *mut f64,
    twiddles: *const f64,
    lwe_dimension: u32,
    poly_size: u32,
    glwe_dimension: u32,
    base_log: u32,
    level_count: u32,
    iteration: u32,
    num_samples: u32,
) {
    let sample_idx = thread::blockIdx_x();
    if sample_idx >= num_samples {
        return;
    }

    let n = poly_size as usize;
    let half = n / 2;
    let lwe_size = (lwe_dimension + 1) as usize;
    let k = glwe_dimension;
    let kp1 = (k + 1) as usize;
    let tid = thread::threadIdx_x() as usize;
    let opt = fft::choose_opt(poly_size);
    let stride = (poly_size / opt) as usize;
    let elems_per_thread = (opt / 2) as usize;

    let smem: *mut f64 = DynamicSharedArray::<f64>::get();
    let fft_buf = smem;
    let rotated_u64 = unsafe { smem.add(n) as *mut u64 };

    unsafe {
        // Get mask coefficient a_i for this iteration
        let input_idx = *lwe_input_indexes.add(sample_idx as usize) as usize;
        let a_i = *lwe_array_in.add(input_idx * lwe_size + iteration as usize);

        // Modulus switch to [0, 2N)
        let log_2n = fft::log2_u32(poly_size) + 1;
        let shift = 64 - log_2n;
        let half_round = 1u64 << (shift - 1);
        let a_hat = (a_i.wrapping_add(half_round) >> shift) as u32;

        // If a_hat == 0, this rotation is identity minus identity = 0, skip
        if a_hat == 0 {
            return;
        }

        // Accumulator pointer for this sample
        let acc_base = accumulator.add(sample_idx as usize * kp1 * n);

        // Scratch Fourier buffer for this sample: kp1 Fourier polynomials
        let scratch_base = scratch_fourier.add(sample_idx as usize * kp1 * n);

        // Zero scratch for this sample
        let total_scratch_f64 = kp1 * n;
        let mut j = tid;
        while j < total_scratch_f64 {
            *scratch_base.add(j) = 0.0;
            j += stride;
        }
        thread::sync_threads();

        // BSK layout: bsk[lwe_dim][level_count][kp1_input][kp1_output][poly_size]
        // For GGSW index `iteration`, level `l`, input poly `p`, output poly `q`:
        // fourier_bsk offset = ((iteration * level_count + l) * kp1 + p) * kp1 * n + q * n
        let bsk_ggsw_offset = iteration as usize * level_count as usize * kp1 * kp1 * n;

        // For each input polynomial p in [0, k+1):
        let mut p = 0u32;
        while p < k + 1 {
            let acc_p = acc_base.add(p as usize * n);

            // Load accumulator polynomial p and compute
            // rotated = acc * X^a_hat - acc
            let mut t = tid as u32;
            while t < poly_size {
                let ti = t as usize;
                let ai = a_hat as usize;
                let acc_val = *acc_p.add(ti);

                let rotated_val = if ai < n {
                    let src_idx = if ti >= ai { ti - ai } else { ti + n - ai };
                    let src_val = *acc_p.add(src_idx);
                    let rot = if ti < ai {
                        src_val.wrapping_neg()
                    } else {
                        src_val
                    };
                    rot.wrapping_sub(acc_val)
                } else {
                    let jj = ai - n;
                    let src_idx = if ti >= jj { ti - jj } else { ti + n - jj };
                    let src_val = *acc_p.add(src_idx);
                    let rot = if ti < jj { src_val } else { src_val.wrapping_neg() };
                    rot.wrapping_sub(acc_val)
                };

                *rotated_u64.add(ti) = rotated_val;
                t += thread::blockDim_x();
            }
            thread::sync_threads();

            // Initialize decomposer state for each element
            // We process element by element in the thread's range
            let mut t = tid as u32;
            while t < poly_size {
                let ti = t as usize;
                let val = *rotated_u64.add(ti);
                let state = decomposition::init_decomposer_state(val, base_log, level_count);
                *rotated_u64.add(ti) = state;
                t += thread::blockDim_x();
            }
            thread::sync_threads();

            // For each decomposition level
            let mut l = 0u32;
            while l < level_count {
                // Extract one digit from each element, pack into complex, FFT
                // Split packing: first half → re, second half → im
                let mut t_pack = tid;
                while t_pack < half {
                    let first_idx = t_pack;
                    let second_idx = t_pack + half;

                    let mut state_first = *rotated_u64.add(first_idx);
                    let digit_first = decomposition::decompose_one(&mut state_first, base_log);
                    *rotated_u64.add(first_idx) = state_first;

                    let mut state_second = *rotated_u64.add(second_idx);
                    let digit_second = decomposition::decompose_one(&mut state_second, base_log);
                    *rotated_u64.add(second_idx) = state_second;

                    *fft_buf.add(t_pack * 2) = digit_first as f64;
                    *fft_buf.add(t_pack * 2 + 1) = digit_second as f64;

                    t_pack += stride;
                }
                thread::sync_threads();

                // Forward FFT of the digit polynomial
                fft::nsmfft_forward(fft_buf, twiddles, poly_size);
                thread::sync_threads();

                // Pointwise multiply-accumulate with BSK for each output polynomial q
                // BSK levels are stored most-significant first, but decomposition
                // extracts least-significant digit first, so reverse the level index
                let l_rev = (level_count - 1 - l) as usize;
                let bsk_level_offset =
                    bsk_ggsw_offset + l_rev * kp1 * kp1 * n + p as usize * kp1 * n;

                let mut q = 0u32;
                while q < k + 1 {
                    let bsk_poly = fourier_bsk.add(bsk_level_offset + q as usize * n);
                    let scratch_q = scratch_base.add(q as usize * n);

                    // Pointwise complex multiply-accumulate
                    let mut t_pw = tid;
                    while t_pw < half {
                        let a_re = *fft_buf.add(t_pw * 2);
                        let a_im = *fft_buf.add(t_pw * 2 + 1);
                        let b_re = *bsk_poly.add(t_pw * 2);
                        let b_im = *bsk_poly.add(t_pw * 2 + 1);

                        let prod_re = a_re * b_re - a_im * b_im;
                        let prod_im = a_re * b_im + a_im * b_re;

                        let prev_re = *scratch_q.add(t_pw * 2);
                        let prev_im = *scratch_q.add(t_pw * 2 + 1);
                        *scratch_q.add(t_pw * 2) = prev_re + prod_re;
                        *scratch_q.add(t_pw * 2 + 1) = prev_im + prod_im;

                        t_pw += stride;
                    }

                    q += 1;
                }
                thread::sync_threads();

                l += 1;
            }

            p += 1;
        }

        // Inverse FFT each output polynomial and add to accumulator
        let mut q = 0u32;
        while q < k + 1 {
            let scratch_q = scratch_base.add(q as usize * n);
            let acc_q = acc_base.add(q as usize * n);

            // Load scratch into fft_buf
            let mut t_load = tid;
            while t_load < half {
                *fft_buf.add(t_load * 2) = *scratch_q.add(t_load * 2);
                *fft_buf.add(t_load * 2 + 1) = *scratch_q.add(t_load * 2 + 1);
                t_load += stride;
            }
            thread::sync_threads();

            // Inverse FFT
            fft::nsmfft_inverse(fft_buf, twiddles, poly_size);
            thread::sync_threads();

            // Convert back to torus and add to accumulator (split unpacking)
            let mut t_store = tid;
            while t_store < half {
                let re_val = *fft_buf.add(t_store * 2);
                let im_val = *fft_buf.add(t_store * 2 + 1);
                let torus_re = fft::double_round_to_torus(re_val);
                let torus_im = fft::double_round_to_torus(im_val);

                let acc_first = *acc_q.add(t_store);
                *acc_q.add(t_store) = acc_first.wrapping_add(torus_re);

                let acc_second = *acc_q.add(t_store + half);
                *acc_q.add(t_store + half) = acc_second.wrapping_add(torus_im);

                t_store += stride;
            }
            thread::sync_threads();

            // Zero scratch for next iteration
            let mut t_zero = tid;
            while t_zero < half {
                *scratch_q.add(t_zero * 2) = 0.0;
                *scratch_q.add(t_zero * 2 + 1) = 0.0;
                t_zero += stride;
            }

            q += 1;
        }
        thread::sync_threads();
    }
}

/// Extract LWE sample from the GLWE accumulator after blind rotation.
///
/// Body: constant term of the body polynomial (last GLWE polynomial).
/// Mask: coefficients of mask polynomials, reversed and negated.
///
/// Grid: (num_samples, 1, 1)
/// Block: (threads, 1, 1)
#[kernel]
pub fn pbs_sample_extract(
    lwe_array_out: *mut u64,
    lwe_output_indexes: *const u64,
    accumulator: *const u64,
    poly_size: u32,
    glwe_dimension: u32,
    num_samples: u32,
) {
    let sample_idx = thread::blockIdx_x();
    if sample_idx >= num_samples {
        return;
    }

    let n = poly_size as usize;
    let k = glwe_dimension;
    let kp1 = (k + 1) as usize;
    let lwe_dimension = k * poly_size;
    let lwe_size = (lwe_dimension + 1) as usize;
    let tid = thread::threadIdx_x();

    unsafe {
        let out_idx = *lwe_output_indexes.add(sample_idx as usize) as usize;
        let lwe_out = lwe_array_out.add(out_idx * lwe_size);
        let acc = accumulator.add(sample_idx as usize * kp1 * n);

        // Body: constant term of body polynomial (index k)
        if tid == 0 {
            let body_poly = acc.add(k as usize * n);
            *lwe_out.add(lwe_dimension as usize) = *body_poly;
        }

        // Mask: for each mask polynomial, extract and reverse+negate
        let mut elem = tid;
        while elem < lwe_dimension {
            let poly_idx = elem / poly_size;
            let coeff_idx = elem % poly_size;
            let mask_poly = acc.add(poly_idx as usize * n);

            let out_lwe_idx = (poly_idx * poly_size + coeff_idx) as usize;
            if coeff_idx == 0 {
                *lwe_out.add(out_lwe_idx) = *mask_poly;
            } else {
                *lwe_out.add(out_lwe_idx) =
                    (*mask_poly.add((poly_size - coeff_idx) as usize)).wrapping_neg();
            }

            elem += thread::blockDim_x();
        }
    }
}

