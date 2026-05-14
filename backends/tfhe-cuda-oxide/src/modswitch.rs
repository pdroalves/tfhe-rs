use cuda_device::*;

#[kernel]
pub fn modulus_switch_inplace_64(array: *mut u64, num_elements: u32, log_modulus: u32) {
    let gid = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if gid < num_elements {
        let i = gid as usize;
        unsafe {
            let val = *array.add(i);
            let shift = 64 - log_modulus;
            let half = 1u64 << (shift - 1);
            *array.add(i) = val.wrapping_add(half) >> shift;
        }
    }
}
