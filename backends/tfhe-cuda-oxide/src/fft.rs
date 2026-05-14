use cuda_device::*;

const MAX_BUTTERFLY_DEPTH: usize = 4;
const INV_SQRT2: f64 = 0.707106781186547461715008466854;

pub fn choose_opt(poly_size: u32) -> u32 {
    if poly_size <= 4096 {
        4
    } else if poly_size == 8192 {
        8
    } else {
        16
    }
}

pub fn log2_u32(n: u32) -> u32 {
    31 - n.leading_zeros()
}

fn shfl_xor_f64(val: f64, lane_mask: u32) -> f64 {
    let bits = val.to_bits();
    let lo = bits as u32;
    let hi = (bits >> 32) as u32;
    let lo_s = warp::shuffle_xor_sync(0xFFFFFFFF, lo, lane_mask);
    let hi_s = warp::shuffle_xor_sync(0xFFFFFFFF, hi, lane_mask);
    f64::from_bits((hi_s as u64) << 32 | lo_s as u64)
}

/// Forward negacyclic FFT (Stockham mixed-radix, device function).
///
/// Operates in-place on shared memory buffer `a` containing `half_degree`
/// complex values stored as interleaved f64 (re0, im0, re1, im1, ...).
///
/// `poly_size` is the full polynomial size N. The FFT operates on N/2
/// complex values (the "half-size FFT").
///
/// `twiddles` points to the negacyclic twiddle table (interleaved re/im).
///
/// The calling kernel must have `poly_size / choose_opt(poly_size)` threads
/// per block and sync_threads before and after this call.
///
/// # Safety
/// - `a` must point to shared memory with at least `poly_size` f64 values
/// - `twiddles` must point to the twiddle table with sufficient entries
/// - Thread count must match the expected stride
pub unsafe fn nsmfft_forward(a: *mut f64, twiddles: *const f64, poly_size: u32) {
    let opt = choose_opt(poly_size);
    let half_degree = poly_size / 2;
    let half_opt = opt / 2;
    let butterfly_depth = (half_opt / 2) as usize;
    let stride = (half_degree / half_opt) as usize;
    let log2_half = log2_u32(half_degree);
    let half_deg = (half_degree / 2) as usize;

    let tid = thread::threadIdx_x() as usize;

    let mut u_re = [0.0f64; MAX_BUTTERFLY_DEPTH];
    let mut u_im = [0.0f64; MAX_BUTTERFLY_DEPTH];
    let mut v_re = [0.0f64; MAX_BUTTERFLY_DEPTH];
    let mut v_im = [0.0f64; MAX_BUTTERFLY_DEPTH];

    // Load: u[i] = A[t], v[i] = A[t + HALF_DEGREE]
    let mut t = tid;
    let mut i = 0usize;
    while i < butterfly_depth {
        u_re[i] = *a.add(t * 2);
        u_im[i] = *a.add(t * 2 + 1);
        v_re[i] = *a.add((t + half_deg) * 2);
        v_im[i] = *a.add((t + half_deg) * 2 + 1);
        t += stride;
        i += 1;
    }

    // Level 1: multiply v by (1+i)/√2 = (INV_SQRT2, INV_SQRT2)
    i = 0;
    while i < butterfly_depth {
        let w_re = v_re[i] * INV_SQRT2 - v_im[i] * INV_SQRT2;
        let w_im = v_re[i] * INV_SQRT2 + v_im[i] * INV_SQRT2;
        v_re[i] = u_re[i] - w_re;
        v_im[i] = u_im[i] - w_im;
        u_re[i] = u_re[i] + w_re;
        u_im[i] = u_im[i] + w_im;
        i += 1;
    }

    // Upper levels (shared memory exchange): LOG2_HALF-1 down to 5
    let mut twiddle_shift: usize = 1;
    if log2_half > 5 {
        let mut l = log2_half - 1;
        while l >= 5 {
            let lane_mask = 1usize << (l - 1);
            let thread_mask = (1usize << l) - 1;
            twiddle_shift <<= 1;

            // Write to shared memory: partner thread's needed register
            t = tid;
            thread::sync_threads();
            i = 0;
            while i < butterfly_depth {
                let rank = t & thread_mask;
                if rank < lane_mask {
                    *a.add(t * 2) = v_re[i];
                    *a.add(t * 2 + 1) = v_im[i];
                } else {
                    *a.add(t * 2) = u_re[i];
                    *a.add(t * 2 + 1) = u_im[i];
                }
                t += stride;
                i += 1;
            }
            thread::sync_threads();

            // Read partner value and apply butterfly
            t = tid;
            i = 0;
            while i < butterfly_depth {
                let rank = t & thread_mask;
                let partner = t ^ lane_mask;
                let w_re = *a.add(partner * 2);
                let w_im = *a.add(partner * 2 + 1);

                if rank < lane_mask {
                    v_re[i] = w_re;
                    v_im[i] = w_im;
                } else {
                    u_re[i] = w_re;
                    u_im[i] = w_im;
                }

                // Twiddle multiply: product = twiddle * v
                let tw_idx = t / lane_mask + twiddle_shift;
                let tw_re = *twiddles.add(tw_idx * 2);
                let tw_im = *twiddles.add(tw_idx * 2 + 1);
                let p_re = tw_re * v_re[i] - tw_im * v_im[i];
                let p_im = tw_re * v_im[i] + tw_im * v_re[i];

                v_re[i] = u_re[i] - p_re;
                v_im[i] = u_im[i] - p_im;
                u_re[i] = u_re[i] + p_re;
                u_im[i] = u_im[i] + p_im;

                t += stride;
                i += 1;
            }

            if l == 5 {
                break;
            }
            l -= 1;
        }
    }

    // Lower levels (warp shuffle exchange): 4 down to 1
    let lower_start = if log2_half > 5 { 4u32 } else { log2_half - 1 };
    let mut l = lower_start;
    loop {
        if l == 0 {
            break;
        }
        let lane_mask_u32 = 1u32 << (l - 1);
        let lane_mask = lane_mask_u32 as usize;
        let thread_mask = (1usize << l) - 1;
        twiddle_shift <<= 1;

        t = tid;
        i = 0;
        while i < butterfly_depth {
            let rank = t & thread_mask;
            let (reg_re, reg_im) = if rank < lane_mask {
                (v_re[i], v_im[i])
            } else {
                (u_re[i], u_im[i])
            };

            let w_re = shfl_xor_f64(reg_re, lane_mask_u32);
            let w_im = shfl_xor_f64(reg_im, lane_mask_u32);

            if rank < lane_mask {
                v_re[i] = w_re;
                v_im[i] = w_im;
            } else {
                u_re[i] = w_re;
                u_im[i] = w_im;
            }

            let tw_idx = t / lane_mask + twiddle_shift;
            let tw_re = *twiddles.add(tw_idx * 2);
            let tw_im = *twiddles.add(tw_idx * 2 + 1);
            let p_re = tw_re * v_re[i] - tw_im * v_im[i];
            let p_im = tw_re * v_im[i] + tw_im * v_re[i];

            v_re[i] = u_re[i] - p_re;
            v_im[i] = u_im[i] - p_im;
            u_re[i] = u_re[i] + p_re;
            u_im[i] = u_im[i] + p_im;

            t += stride;
            i += 1;
        }

        if l == 1 {
            break;
        }
        l -= 1;
    }

    // Store in interleaved order: A[t*2] = u, A[t*2+1] = v
    thread::sync_threads();
    t = tid;
    i = 0;
    while i < butterfly_depth {
        *a.add(t * 4) = u_re[i];
        *a.add(t * 4 + 1) = u_im[i];
        *a.add(t * 4 + 2) = v_re[i];
        *a.add(t * 4 + 3) = v_im[i];
        t += stride;
        i += 1;
    }
    thread::sync_threads();
}

/// Inverse negacyclic FFT (Stockham mixed-radix, device function).
///
/// The inverse of `nsmfft_forward`. Operates in-place on shared memory,
/// transforming from Fourier domain back to coefficient domain.
///
/// Input is in interleaved order (as produced by the forward FFT).
/// Output is in natural order (split into first/second half).
///
/// # Safety
/// Same requirements as `nsmfft_forward`.
pub unsafe fn nsmfft_inverse(a: *mut f64, twiddles: *const f64, poly_size: u32) {
    let opt = choose_opt(poly_size);
    let half_degree = poly_size / 2;
    let half_opt = opt / 2;
    let butterfly_depth = (half_opt / 2) as usize;
    let stride = (half_degree / half_opt) as usize;
    let log2_half = log2_u32(half_degree);
    let half_deg = (half_degree / 2) as usize;
    let degree_f = half_degree as f64;

    let tid = thread::threadIdx_x() as usize;

    let mut u_re = [0.0f64; MAX_BUTTERFLY_DEPTH];
    let mut u_im = [0.0f64; MAX_BUTTERFLY_DEPTH];
    let mut v_re = [0.0f64; MAX_BUTTERFLY_DEPTH];
    let mut v_im = [0.0f64; MAX_BUTTERFLY_DEPTH];

    // Load from interleaved layout and divide by degree
    let mut t = tid;
    let mut i = 0usize;
    while i < butterfly_depth {
        u_re[i] = *a.add(t * 4) / degree_f;
        u_im[i] = *a.add(t * 4 + 1) / degree_f;
        v_re[i] = *a.add(t * 4 + 2) / degree_f;
        v_im[i] = *a.add(t * 4 + 3) / degree_f;
        t += stride;
        i += 1;
    }

    // Lower levels (warp shuffle): 1 to min(4, LOG2_HALF-1)
    let mut twiddle_shift = half_degree as usize;
    let upper_warp = if log2_half > 5 { 4u32 } else { log2_half - 1 };

    let mut l = 1u32;
    while l <= upper_warp {
        let lane_mask_u32 = 1u32 << (l - 1);
        let lane_mask = lane_mask_u32 as usize;
        let thread_mask = (1usize << l) - 1;
        twiddle_shift >>= 1;

        // Butterfly: w = u - v; u += v; v = w * conj(twiddle)
        t = tid;
        i = 0;
        while i < butterfly_depth {
            let diff_re = u_re[i] - v_re[i];
            let diff_im = u_im[i] - v_im[i];
            u_re[i] = u_re[i] + v_re[i];
            u_im[i] = u_im[i] + v_im[i];

            // conjugate(twiddle) = (tw_re, -tw_im)
            let tw_idx = t / lane_mask + twiddle_shift;
            let tw_re = *twiddles.add(tw_idx * 2);
            let tw_im = *twiddles.add(tw_idx * 2 + 1);
            v_re[i] = diff_re * tw_re + diff_im * tw_im;
            v_im[i] = -diff_re * tw_im + diff_im * tw_re;

            t += stride;
            i += 1;
        }

        // Exchange: write to register, shuffle, reassign
        t = tid;
        i = 0;
        while i < butterfly_depth {
            let rank = t & thread_mask;
            let (reg_re, reg_im) = if rank < lane_mask {
                (v_re[i], v_im[i])
            } else {
                (u_re[i], u_im[i])
            };

            let w_re = shfl_xor_f64(reg_re, lane_mask_u32);
            let w_im = shfl_xor_f64(reg_im, lane_mask_u32);

            if rank < lane_mask {
                // u stays, v gets shuffled partner
            } else {
                u_re[i] = w_re;
                u_im[i] = w_im;
            }
            if rank < lane_mask {
                v_re[i] = w_re;
                v_im[i] = w_im;
            }

            t += stride;
            i += 1;
        }

        l += 1;
    }

    // Upper levels (shared memory): 5 to LOG2_HALF-1
    if log2_half > 5 {
        let mut l = 5u32;
        while l <= log2_half - 1 {
            let lane_mask = 1usize << (l - 1);
            let thread_mask = (1usize << l) - 1;
            twiddle_shift >>= 1;

            // Butterfly and write to shared memory
            t = tid;
            thread::sync_threads();
            i = 0;
            while i < butterfly_depth {
                let diff_re = u_re[i] - v_re[i];
                let diff_im = u_im[i] - v_im[i];
                u_re[i] = u_re[i] + v_re[i];
                u_im[i] = u_im[i] + v_im[i];

                let tw_idx = t / lane_mask + twiddle_shift;
                let tw_re = *twiddles.add(tw_idx * 2);
                let tw_im = *twiddles.add(tw_idx * 2 + 1);
                v_re[i] = diff_re * tw_re + diff_im * tw_im;
                v_im[i] = -diff_re * tw_im + diff_im * tw_re;

                let rank = t & thread_mask;
                if rank < lane_mask {
                    *a.add(t * 2) = v_re[i];
                    *a.add(t * 2 + 1) = v_im[i];
                } else {
                    *a.add(t * 2) = u_re[i];
                    *a.add(t * 2 + 1) = u_im[i];
                }

                t += stride;
                i += 1;
            }
            thread::sync_threads();

            // Read partner
            t = tid;
            i = 0;
            while i < butterfly_depth {
                let rank = t & thread_mask;
                let partner = t ^ lane_mask;
                let w_re = *a.add(partner * 2);
                let w_im = *a.add(partner * 2 + 1);

                if rank < lane_mask {
                    // u stays, v gets partner
                } else {
                    u_re[i] = w_re;
                    u_im[i] = w_im;
                }
                if rank < lane_mask {
                    v_re[i] = w_re;
                    v_im[i] = w_im;
                }

                t += stride;
                i += 1;
            }

            l += 1;
        }
    }

    // Last iteration (level LOG2_HALF): conjugate (INV_SQRT2, INV_SQRT2)
    i = 0;
    while i < butterfly_depth {
        let diff_re = u_re[i] - v_re[i];
        let diff_im = u_im[i] - v_im[i];
        u_re[i] = u_re[i] + v_re[i];
        u_im[i] = u_im[i] + v_im[i];
        // conj(INV_SQRT2, INV_SQRT2) = (INV_SQRT2, -INV_SQRT2)
        v_re[i] = diff_re * INV_SQRT2 + diff_im * INV_SQRT2;
        v_im[i] = -diff_re * INV_SQRT2 + diff_im * INV_SQRT2;
        i += 1;
    }

    // Store in natural order: A[t] = u, A[t + HALF_DEGREE] = v
    thread::sync_threads();
    t = tid;
    i = 0;
    while i < butterfly_depth {
        *a.add(t * 2) = u_re[i];
        *a.add(t * 2 + 1) = u_im[i];
        *a.add((t + half_deg) * 2) = v_re[i];
        *a.add((t + half_deg) * 2 + 1) = v_im[i];
        t += stride;
        i += 1;
    }
    thread::sync_threads();
}

const TWO_POW_64: f64 = 18446744073709551616.0;

/// u64 torus to f64 conversion (signed interpretation).
///
/// Interprets the u64 as a signed integer and converts to f64.
/// Equivalent to CUDA's `__ll2double_rn`.
pub fn torus_to_double(val: u64) -> f64 {
    val as i64 as f64
}

/// f64 to u64 torus conversion (with rounding).
///
/// Matches C++ `typecast_double_round_to_torus<uint64_t>`:
/// takes fractional part of x, scales by 2^64, rounds to nearest.
pub fn double_round_to_torus(x: f64) -> u64 {
    let frac = x - x.floor();
    let scaled = (frac * TWO_POW_64).round();
    if scaled >= TWO_POW_64 { 0u64 } else { scaled as u64 }
}

/// Pack N u64 coefficients into N/2 complex f64 values in shared memory.
///
/// Even coefficients → real parts, odd coefficients → imaginary parts,
/// each divided by 2^64 (interpreted as signed then cast to f64).
///
/// The output is stored as interleaved (re, im) pairs starting at `fft_buf`.
/// The input `poly` has N u64 values.
///
/// Each thread handles `elems_per_thread` pairs at stride `blockDim.x`.
///
/// # Safety
/// Pointers must be valid, thread count and elems_per_thread must be correct.
pub unsafe fn pack_u64_to_complex(
    fft_buf: *mut f64,
    poly: *const u64,
    poly_size: u32,
) {
    let half = (poly_size / 2) as usize;
    let tid = thread::threadIdx_x() as usize;
    let block_size = thread::blockDim_x() as usize;

    let mut j = tid;
    while j < half {
        let first = *poly.add(j);
        let second = *poly.add(j + half);
        *fft_buf.add(j * 2) = torus_to_double(first) / TWO_POW_64;
        *fft_buf.add(j * 2 + 1) = torus_to_double(second) / TWO_POW_64;
        j += block_size;
    }
}

/// Unpack N/2 complex f64 values back to N u64 torus coefficients.
///
/// Inverse of `pack_u64_to_complex`: real parts → even coefficients,
/// imaginary parts → odd coefficients, each converted via rounding to torus.
///
/// # Safety
/// Same as `pack_u64_to_complex`.
pub unsafe fn unpack_complex_to_u64(
    poly: *mut u64,
    fft_buf: *const f64,
    poly_size: u32,
) {
    let half = (poly_size / 2) as usize;
    let tid = thread::threadIdx_x() as usize;
    let block_size = thread::blockDim_x() as usize;

    let mut j = tid;
    while j < half {
        let re = *fft_buf.add(j * 2);
        let im = *fft_buf.add(j * 2 + 1);
        *poly.add(j) = double_round_to_torus(re);
        *poly.add(j + half) = double_round_to_torus(im);
        j += block_size;
    }
}

/// Batch forward negacyclic FFT kernel.
///
/// Transforms `num_polys` polynomials from complex coefficient domain to
/// Fourier domain. Input and output are interleaved complex f64 values
/// (N/2 complex values = N f64 per polynomial).
///
/// Grid: (num_polys, 1, 1)
/// Block: (poly_size / choose_opt(poly_size), 1, 1)
/// Shared memory: poly_size * sizeof(f64) bytes
#[kernel]
pub fn negacyclic_fft_batch(
    d_input: *const f64,
    d_output: *mut f64,
    twiddles: *const f64,
    poly_size: u32,
) {
    let fft: *mut f64 = DynamicSharedArray::<f64>::get();
    let block_id = thread::blockIdx_x() as usize;
    let half = (poly_size / 2) as usize;
    let opt = choose_opt(poly_size);
    let stride = (poly_size / opt) as usize;
    let elems_per_thread = (opt / 2) as usize;
    let tid = thread::threadIdx_x() as usize;

    // Load from global to shared
    let mut t = tid;
    let mut i = 0usize;
    while i < elems_per_thread {
        let src = block_id * half * 2 + t * 2;
        unsafe {
            *fft.add(t * 2) = *d_input.add(src);
            *fft.add(t * 2 + 1) = *d_input.add(src + 1);
        }
        t += stride;
        i += 1;
    }

    thread::sync_threads();
    unsafe {
        nsmfft_forward(fft, twiddles, poly_size);
    }
    thread::sync_threads();

    // Store from shared to global
    t = tid;
    i = 0;
    while i < elems_per_thread {
        let dst = block_id * half * 2 + t * 2;
        unsafe {
            *d_output.add(dst) = *fft.add(t * 2);
            *d_output.add(dst + 1) = *fft.add(t * 2 + 1);
        }
        t += stride;
        i += 1;
    }
}
