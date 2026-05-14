use cuda_device::*;

#[kernel]
pub fn lwe_add(ct_out: *mut u64, ct_1: *const u64, ct_2: *const u64, num_entries: u32) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if gid < num_entries {
        let i = gid as usize;
        unsafe {
            *ct_out.add(i) = (*ct_1.add(i)).wrapping_add(*ct_2.add(i));
        }
    }
}

#[kernel]
pub fn lwe_add_inplace(ct: *mut u64, ct_in: *const u64, num_entries: u32) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if gid < num_entries {
        let i = gid as usize;
        unsafe {
            let val = (*ct.add(i)).wrapping_add(*ct_in.add(i));
            *ct.add(i) = val;
        }
    }
}

#[kernel]
pub fn lwe_add_plaintext_vector(
    ct_out: *mut u64,
    ct_in: *const u64,
    pt: *const u64,
    lwe_size: u32,
    num_samples: u32,
) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if gid < lwe_size * num_samples {
        let i = gid as usize;
        let sample_idx = gid / lwe_size;
        let elem_idx = gid % lwe_size;
        unsafe {
            let val = *ct_in.add(i);
            if elem_idx == lwe_size - 1 {
                *ct_out.add(i) = val.wrapping_add(*pt.add(sample_idx as usize));
            } else {
                *ct_out.add(i) = val;
            }
        }
    }
}

#[kernel]
pub fn lwe_add_plaintext_scalar(
    ct_out: *mut u64,
    ct_in: *const u64,
    scalar: u64,
    lwe_size: u32,
    num_samples: u32,
) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if gid < lwe_size * num_samples {
        let i = gid as usize;
        let elem_idx = gid % lwe_size;
        unsafe {
            let val = *ct_in.add(i);
            if elem_idx == lwe_size - 1 {
                *ct_out.add(i) = val.wrapping_add(scalar);
            } else {
                *ct_out.add(i) = val;
            }
        }
    }
}

#[kernel]
pub fn lwe_negate(ct_out: *mut u64, ct_in: *const u64, num_entries: u32) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if gid < num_entries {
        let i = gid as usize;
        unsafe {
            *ct_out.add(i) = (*ct_in.add(i)).wrapping_neg();
        }
    }
}

#[kernel]
pub fn lwe_mult_cleartext(
    ct_out: *mut u64,
    ct_in: *const u64,
    cleartext: *const u64,
    lwe_size: u32,
    num_samples: u32,
) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if gid < lwe_size * num_samples {
        let i = gid as usize;
        let sample_idx = (gid / lwe_size) as usize;
        unsafe {
            *ct_out.add(i) = (*ct_in.add(i)).wrapping_mul(*cleartext.add(sample_idx));
        }
    }
}

#[kernel]
pub fn closest_representable_64(
    output: *mut u64,
    input: *const u64,
    base_log: u32,
    level_count: u32,
    num_entries: u32,
) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if gid < num_entries {
        let i = gid as usize;
        unsafe {
            let val = *input.add(i);
            let rep_bit_count = (level_count * base_log) as u64;
            let non_rep_bit_count = 64 - rep_bit_count;
            let shift = non_rep_bit_count - 1;
            let half = 1u64 << shift;
            let mask = (1u64 << rep_bit_count) - 1;
            let rounded = val.wrapping_add(half) >> (shift + 1);
            let result = (rounded & mask) << non_rep_bit_count;
            *output.add(i) = result;
        }
    }
}
