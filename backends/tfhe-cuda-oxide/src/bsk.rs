use cuda_device::*;

use crate::fft;

/// Convert integer bootstrap key to Fourier domain.
///
/// Each polynomial of N u64 values is packed into N/2 complex values
/// and forward-FFT'd.
///
/// BSK layout: total_polynomials contiguous polynomials, each of poly_size u64.
/// Output: total_polynomials contiguous Fourier polynomials, each of poly_size f64
/// (N/2 complex values stored as N interleaved f64).
///
/// Grid: (total_polynomials, 1, 1)
/// Block: (poly_size / choose_opt(poly_size), 1, 1)
/// Shared memory: poly_size * sizeof(f64) bytes
#[kernel]
pub fn bsk_convert_to_fourier(
    input: *const u64,
    output: *mut f64,
    twiddles: *const f64,
    poly_size: u32,
    total_polynomials: u32,
) {
    let block_id = thread::blockIdx_x();
    if block_id >= total_polynomials {
        return;
    }

    let fft_buf: *mut f64 = DynamicSharedArray::<f64>::get();
    let block_id = block_id as usize;
    let n = poly_size as usize;
    let half = n / 2;

    // Pack u64 polynomial into complex f64 in shared memory
    let poly_ptr = unsafe { input.add(block_id * n) };
    unsafe {
        fft::pack_u64_to_complex(fft_buf, poly_ptr, poly_size);
    }
    thread::sync_threads();

    // Forward FFT in shared memory
    unsafe {
        fft::nsmfft_forward(fft_buf, twiddles, poly_size);
    }
    thread::sync_threads();

    // Copy result to global output
    let out_ptr = unsafe { output.add(block_id * n) };
    let tid = thread::threadIdx_x() as usize;
    let opt = fft::choose_opt(poly_size);
    let stride = (poly_size / opt) as usize;
    let elems_per_thread = (opt / 2) as usize;

    let mut t = tid;
    let mut i = 0usize;
    while i < elems_per_thread {
        unsafe {
            *out_ptr.add(t * 2) = *fft_buf.add(t * 2);
            *out_ptr.add(t * 2 + 1) = *fft_buf.add(t * 2 + 1);
        }
        t += stride;
        i += 1;
    }
}
