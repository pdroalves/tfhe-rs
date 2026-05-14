use cuda_device::*;

/// Extract LWE ciphertexts from GLWE ciphertexts.
///
/// For each extraction (one per block), reads the nth coefficient from the GLWE body
/// and performs the negacyclic sample extraction for the mask.
///
/// Grid: (num_nths, 1, 1), Block: (threads_per_block, 1, 1)
/// where threads_per_block covers poly_size elements with striding
#[kernel]
pub fn glwe_sample_extract(
    lwe_array_out: *mut u64,
    glwe_array_in: *const u64,
    nth_array: *const u32,
    num_lwes_to_extract_per_glwe: u32,
    num_lwes_stored_per_glwe: u32,
    glwe_dimension: u32,
    poly_size: u32,
) {
    let input_id = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let block_dim = thread::blockDim_x();

    let glwe_input_size = (glwe_dimension + 1) * poly_size;
    let lwe_output_size = glwe_dimension * poly_size + 1;

    unsafe {
        let lwe_out = lwe_array_out.add((input_id * lwe_output_size) as usize);
        let glwe_in = glwe_array_in
            .add(((input_id / num_lwes_to_extract_per_glwe) * glwe_input_size) as usize);
        let nth = *nth_array.add(input_id as usize) % num_lwes_stored_per_glwe;

        // Body: glwe body polynomial's nth coefficient
        if tid == 0 {
            let body_offset = (glwe_dimension * poly_size + nth) as usize;
            *lwe_out.add((glwe_dimension * poly_size) as usize) = *glwe_in.add(body_offset);
        }

        // Mask: for each mask polynomial z, extract with negacyclic rotation
        let mut z = 0u32;
        while z < glwe_dimension {
            let glwe_slice = glwe_in.add((z * poly_size) as usize);
            let lwe_slice = lwe_out.add((z * poly_size) as usize);

            let mut t = tid;
            while t < poly_size {
                // Read reversed: glwe[N - t - 1]
                let rev_val = *glwe_slice.add((poly_size - t - 1) as usize);
                // If t >= N - nth, keep as-is; else negate
                let val = if t >= poly_size - nth {
                    rev_val
                } else {
                    rev_val.wrapping_neg()
                };

                // Destination: (t + 1 + nth) mod N, with special handling for N boundary
                let dst = t + 1 + nth;
                if dst == poly_size {
                    *lwe_slice.add(0) = val.wrapping_neg();
                } else {
                    let dst = if dst >= poly_size { dst - poly_size } else { dst };
                    *lwe_slice.add(dst as usize) = val;
                }

                t += block_dim;
            }
            z += 1;
        }
    }
}
