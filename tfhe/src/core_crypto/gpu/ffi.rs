#![deny(clippy::cast_possible_truncation)]
use super::CudaStreams;
use crate::core_crypto::gpu::lwe_bootstrap_key::CudaModulusSwitchNoiseReductionConfiguration;
use crate::core_crypto::gpu::vec::CudaVec;
use crate::core_crypto::prelude::{
    DecompositionBaseLog, DecompositionLevelCount, GlweDimension, LweBskGroupingFactor,
    LweCiphertextCount, LweDimension, PolynomialSize, UnsignedInteger,
};
use std::any::{Any, TypeId};
use std::ffi::c_void;

fn choose_opt(poly_size: u32) -> u32 {
    if poly_size <= 4096 {
        4
    } else if poly_size == 8192 {
        8
    } else {
        16
    }
}

unsafe fn launch_kernel(
    func: &cuda_core::CudaFunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem: u32,
    streams: &CudaStreams,
    args: &mut [*mut c_void],
) {
    cuda_core::launch_kernel_on_stream(func, grid, block, smem, &streams.oxide.streams[0], args)
        .expect("Kernel launch failed");
}

/// Programmable bootstrap on a vector of LWE ciphertexts
#[allow(clippy::too_many_arguments)]
pub unsafe fn programmable_bootstrap<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    lwe_out_indexes: &CudaVec<T>,
    test_vector: &CudaVec<T>,
    test_vector_indexes: &CudaVec<T>,
    lwe_array_in: &CudaVec<T>,
    lwe_in_indexes: &CudaVec<T>,
    bootstrapping_key: &CudaVec<f64>,
    lwe_dimension: LweDimension,
    glwe_dimension: GlweDimension,
    polynomial_size: PolynomialSize,
    base_log: DecompositionBaseLog,
    level: DecompositionLevelCount,
    num_samples: u32,
    _ms_noise_reduction_configuration: Option<&CudaModulusSwitchNoiseReductionConfiguration>,
) {
    assert!(
        TypeId::of::<T>() == TypeId::of::<u64>(),
        "cuda-oxide backend only supports u64"
    );
    assert!(
        polynomial_size.0 <= 4096,
        "cuda-oxide backend supports polynomial_size up to 4096, got {}",
        polynomial_size.0,
    );

    let kernels = &streams.oxide.kernels;
    let poly_size = u32::try_from(polynomial_size.0).unwrap();
    let lwe_dim = u32::try_from(lwe_dimension.0).unwrap();
    let glwe_dim = u32::try_from(glwe_dimension.0).unwrap();
    let b_log = u32::try_from(base_log.0).unwrap();
    let l_count = u32::try_from(level.0).unwrap();
    let opt = choose_opt(poly_size);
    let threads = poly_size / opt;
    let kp1 = glwe_dim + 1;

    // Allocate accumulator: num_samples * (k+1) * N
    let acc_size = num_samples as usize * kp1 as usize * poly_size as usize;
    let mut accumulator = CudaVec::<u64>::new_async(acc_size, streams, 0);

    // Allocate scratch Fourier: num_samples * (k+1) * N (f64)
    let scratch_size = num_samples as usize * kp1 as usize * poly_size as usize;
    let mut scratch_fourier = CudaVec::<f64>::new_async(scratch_size, streams, 0);

    // 1. Init accumulator (rotate LUT by -body)
    {
        let mut acc_ptr = accumulator.as_mut_c_ptr(0) as *mut u64;
        let mut lut_ptr = test_vector.as_c_ptr(0) as *const u64;
        let mut lut_idx_ptr = test_vector_indexes.as_c_ptr(0) as *const u64;
        let mut lwe_in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
        let mut lwe_in_idx_ptr = lwe_in_indexes.as_c_ptr(0) as *const u64;
        let mut p_lwe_dim = lwe_dim;
        let mut p_poly_size = poly_size;
        let mut p_glwe_dim = glwe_dim;
        let mut p_num_samples = num_samples;

        let mut args: Vec<*mut c_void> = vec![
            &mut acc_ptr as *mut _ as *mut c_void,
            &mut lut_ptr as *mut _ as *mut c_void,
            &mut lut_idx_ptr as *mut _ as *mut c_void,
            &mut lwe_in_ptr as *mut _ as *mut c_void,
            &mut lwe_in_idx_ptr as *mut _ as *mut c_void,
            &mut p_lwe_dim as *mut _ as *mut c_void,
            &mut p_poly_size as *mut _ as *mut c_void,
            &mut p_glwe_dim as *mut _ as *mut c_void,
            &mut p_num_samples as *mut _ as *mut c_void,
        ];

        launch_kernel(
            &kernels.pbs_init_accumulator,
            (num_samples, kp1, 1),
            (threads, 1, 1),
            0,
            streams,
            &mut args,
        );
    }

    // 2. Blind rotation: one step per LWE mask coefficient
    let twiddles_ptr = streams.oxide.d_twiddles_ptr as *const f64;
    let smem_bytes = 2 * poly_size * std::mem::size_of::<f64>() as u32;

    for iteration in 0..lwe_dim {
        let mut acc_ptr = accumulator.as_mut_c_ptr(0) as *mut u64;
        let mut lwe_in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
        let mut lwe_in_idx_ptr = lwe_in_indexes.as_c_ptr(0) as *const u64;
        let mut bsk_ptr = bootstrapping_key.as_c_ptr(0) as *const f64;
        let mut scratch_ptr = scratch_fourier.as_mut_c_ptr(0) as *mut f64;
        let mut tw_ptr = twiddles_ptr;
        let mut p_lwe_dim = lwe_dim;
        let mut p_poly_size = poly_size;
        let mut p_glwe_dim = glwe_dim;
        let mut p_base_log = b_log;
        let mut p_level_count = l_count;
        let mut p_iteration = iteration;
        let mut p_num_samples = num_samples;

        let mut args: Vec<*mut c_void> = vec![
            &mut acc_ptr as *mut _ as *mut c_void,
            &mut lwe_in_ptr as *mut _ as *mut c_void,
            &mut lwe_in_idx_ptr as *mut _ as *mut c_void,
            &mut bsk_ptr as *mut _ as *mut c_void,
            &mut scratch_ptr as *mut _ as *mut c_void,
            &mut tw_ptr as *mut _ as *mut c_void,
            &mut p_lwe_dim as *mut _ as *mut c_void,
            &mut p_poly_size as *mut _ as *mut c_void,
            &mut p_glwe_dim as *mut _ as *mut c_void,
            &mut p_base_log as *mut _ as *mut c_void,
            &mut p_level_count as *mut _ as *mut c_void,
            &mut p_iteration as *mut _ as *mut c_void,
            &mut p_num_samples as *mut _ as *mut c_void,
        ];

        launch_kernel(
            &kernels.pbs_blind_rotate_step,
            (num_samples, 1, 1),
            (threads, 1, 1),
            smem_bytes,
            streams,
            &mut args,
        );
    }

    // 3. Sample extract
    {
        let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
        let mut out_idx_ptr = lwe_out_indexes.as_c_ptr(0) as *const u64;
        let mut acc_ptr = accumulator.as_c_ptr(0) as *const u64;
        let mut p_poly_size = poly_size;
        let mut p_glwe_dim = glwe_dim;
        let mut p_num_samples = num_samples;

        let mut args: Vec<*mut c_void> = vec![
            &mut out_ptr as *mut _ as *mut c_void,
            &mut out_idx_ptr as *mut _ as *mut c_void,
            &mut acc_ptr as *mut _ as *mut c_void,
            &mut p_poly_size as *mut _ as *mut c_void,
            &mut p_glwe_dim as *mut _ as *mut c_void,
            &mut p_num_samples as *mut _ as *mut c_void,
        ];

        let out_lwe_dim = glwe_dim * poly_size;
        let extract_threads = out_lwe_dim.min(256);

        launch_kernel(
            &kernels.pbs_sample_extract,
            (num_samples, 1, 1),
            (extract_threads, 1, 1),
            0,
            streams,
            &mut args,
        );
    }

    // Synchronize before accumulator and scratch_fourier are dropped —
    // they were allocated with malloc_async but Drop uses free_sync,
    // which doesn't wait for in-flight kernels.
    streams.synchronize();
}

#[allow(clippy::too_many_arguments)]
pub fn get_programmable_bootstrap_size_on_gpu(
    _streams: &CudaStreams,
    _lwe_dimension: LweDimension,
    glwe_dimension: GlweDimension,
    polynomial_size: PolynomialSize,
    _level: DecompositionLevelCount,
    num_samples: u32,
    _ms_noise_reduction_configuration: Option<&CudaModulusSwitchNoiseReductionConfiguration>,
) -> u64 {
    let kp1 = (glwe_dimension.0 + 1) as u64;
    let n = polynomial_size.0 as u64;
    let acc_bytes = num_samples as u64 * kp1 * n * 8;
    let scratch_bytes = num_samples as u64 * kp1 * n * 8;
    acc_bytes + scratch_bytes
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn programmable_bootstrap_128<T: UnsignedInteger>(
    _streams: &CudaStreams,
    _lwe_array_out: &mut CudaVec<T>,
    _test_vector: &CudaVec<T>,
    _lwe_array_in: &CudaVec<u64>,
    _bootstrapping_key: &CudaVec<f64>,
    _lwe_dimension: LweDimension,
    _glwe_dimension: GlweDimension,
    _polynomial_size: PolynomialSize,
    _base_log: DecompositionBaseLog,
    _level: DecompositionLevelCount,
    _num_samples: u32,
    _ms_noise_reduction_configuration: Option<&CudaModulusSwitchNoiseReductionConfiguration>,
) {
    unimplemented!("128-bit PBS not supported in cuda-oxide backend")
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn programmable_bootstrap_multi_bit<T: UnsignedInteger, B: Any + UnsignedInteger>(
    _streams: &CudaStreams,
    _lwe_array_out: &mut CudaVec<B>,
    _output_indexes: &CudaVec<T>,
    _test_vector: &CudaVec<B>,
    _test_vector_indexes: &CudaVec<T>,
    _lwe_array_in: &CudaVec<T>,
    _input_indexes: &CudaVec<T>,
    _bootstrapping_key: &CudaVec<B>,
    _lwe_dimension: LweDimension,
    _glwe_dimension: GlweDimension,
    _polynomial_size: PolynomialSize,
    _base_log: DecompositionBaseLog,
    _level: DecompositionLevelCount,
    _grouping_factor: LweBskGroupingFactor,
    _num_samples: u32,
) {
    unimplemented!("Multi-bit PBS not supported in cuda-oxide backend")
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub unsafe fn programmable_bootstrap_multi_bit_noise_tests<T: UnsignedInteger>(
    _streams: &CudaStreams,
    _lwe_array_out: &mut CudaVec<u64>,
    _output_indexes: &CudaVec<T>,
    _test_vector: &CudaVec<u64>,
    _test_vector_indexes: &CudaVec<T>,
    _lwe_array_in: &CudaVec<T>,
    _input_indexes: &CudaVec<T>,
    _bootstrapping_key: &CudaVec<u64>,
    _lwe_dimension: LweDimension,
    _glwe_dimension: GlweDimension,
    _polynomial_size: PolynomialSize,
    _base_log: DecompositionBaseLog,
    _level: DecompositionLevelCount,
    _grouping_factor: LweBskGroupingFactor,
    _num_samples: u32,
) {
    unimplemented!("Multi-bit PBS noise tests not supported in cuda-oxide backend")
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub unsafe fn programmable_bootstrap_multi_bit_noise_tests_128<T: UnsignedInteger>(
    _streams: &CudaStreams,
    _lwe_array_out: &mut CudaVec<u128>,
    _output_indexes: &CudaVec<T>,
    _test_vector: &CudaVec<u128>,
    _lwe_array_in: &CudaVec<T>,
    _input_indexes: &CudaVec<T>,
    _bootstrapping_key: &CudaVec<u128>,
    _lwe_dimension: LweDimension,
    _glwe_dimension: GlweDimension,
    _polynomial_size: PolynomialSize,
    _base_log: DecompositionBaseLog,
    _level: DecompositionLevelCount,
    _grouping_factor: LweBskGroupingFactor,
    _num_samples: u32,
) {
    unimplemented!("128-bit multi-bit PBS noise tests not supported in cuda-oxide backend")
}

#[allow(clippy::too_many_arguments)]
pub fn get_programmable_bootstrap_multi_bit_size_on_gpu(
    _streams: &CudaStreams,
    _glwe_dimension: GlweDimension,
    _polynomial_size: PolynomialSize,
    _level: DecompositionLevelCount,
    _num_samples: u32,
) -> u64 {
    unimplemented!("Multi-bit PBS not supported in cuda-oxide backend")
}

/// Keyswitch on a vector of LWE ciphertexts using GEMM approach
#[allow(clippy::too_many_arguments)]
pub unsafe fn keyswitch_gemm<T: UnsignedInteger, KST: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<KST>,
    lwe_out_indexes: &CudaVec<T>,
    lwe_array_in: &CudaVec<T>,
    lwe_in_indexes: &CudaVec<T>,
    input_lwe_dimension: LweDimension,
    output_lwe_dimension: LweDimension,
    keyswitch_key: &CudaVec<KST>,
    base_log: DecompositionBaseLog,
    l_gadget: DecompositionLevelCount,
    num_samples: u32,
    _uses_trivial_indices: bool,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    assert_eq!(TypeId::of::<KST>(), TypeId::of::<u64>());

    let kernels = &streams.oxide.kernels;
    let lwe_dim_in = u32::try_from(input_lwe_dimension.0).unwrap();
    let lwe_dim_out = u32::try_from(output_lwe_dimension.0).unwrap();
    let b_log = u32::try_from(base_log.0).unwrap();
    let levels = u32::try_from(l_gadget.0).unwrap();
    let lwe_size_out = lwe_dim_out + 1;

    // 1. Zero output at indexed positions
    {
        let total = num_samples * lwe_size_out;
        let block_size = 256u32;
        let grid_x = (total + block_size - 1) / block_size;
        let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
        let mut out_idx = lwe_out_indexes.as_c_ptr(0) as *const u64;
        let mut p_lwe_size_out = lwe_size_out;
        let mut p_ns = num_samples;
        let mut args: Vec<*mut c_void> = vec![
            &mut out_ptr as *mut _ as *mut c_void,
            &mut out_idx as *mut _ as *mut c_void,
            &mut p_lwe_size_out as *mut _ as *mut c_void,
            &mut p_ns as *mut _ as *mut c_void,
        ];
        launch_kernel(&kernels.ks_gemm_zero_output, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
    }

    // 2. Negate body
    {
        let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
        let mut in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
        let mut out_idx = lwe_out_indexes.as_c_ptr(0) as *const u64;
        let mut in_idx = lwe_in_indexes.as_c_ptr(0) as *const u64;
        let mut p_dim_in = lwe_dim_in;
        let mut p_dim_out = lwe_dim_out;
        let mut p_ns = num_samples;
        let mut args: Vec<*mut c_void> = vec![
            &mut out_ptr as *mut _ as *mut c_void,
            &mut in_ptr as *mut _ as *mut c_void,
            &mut out_idx as *mut _ as *mut c_void,
            &mut in_idx as *mut _ as *mut c_void,
            &mut p_dim_in as *mut _ as *mut c_void,
            &mut p_dim_out as *mut _ as *mut c_void,
            &mut p_ns as *mut _ as *mut c_void,
        ];
        launch_kernel(&kernels.ks_gemm_negate_body, (num_samples, 1, 1), (1, 1, 1), 0, streams, &mut args);
    }

    // 3. Decompose init
    let decomp_total = num_samples * lwe_dim_in;
    let mut decomp_state = CudaVec::<u64>::new_async(decomp_total as usize, streams, 0);
    {
        let block_size = 256u32;
        let grid_x = (decomp_total + block_size - 1) / block_size;
        let mut state_ptr = decomp_state.as_mut_c_ptr(0) as *mut u64;
        let mut in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
        let mut in_idx = lwe_in_indexes.as_c_ptr(0) as *const u64;
        let mut p_dim_in = lwe_dim_in;
        let mut p_bl = b_log;
        let mut p_lc = levels;
        let mut p_ns = num_samples;
        let mut args: Vec<*mut c_void> = vec![
            &mut state_ptr as *mut _ as *mut c_void,
            &mut in_ptr as *mut _ as *mut c_void,
            &mut in_idx as *mut _ as *mut c_void,
            &mut p_dim_in as *mut _ as *mut c_void,
            &mut p_bl as *mut _ as *mut c_void,
            &mut p_lc as *mut _ as *mut c_void,
            &mut p_ns as *mut _ as *mut c_void,
        ];
        launch_kernel(&kernels.ks_gemm_decompose_init, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
    }

    // 4. For each level: decompose step + tgemm
    let mut digits = CudaVec::<u64>::new_async(decomp_total as usize, streams, 0);

    for l in 0..levels {
        // Decompose step
        {
            let block_size = 256u32;
            let grid_x = (decomp_total + block_size - 1) / block_size;
            let mut dig_ptr = digits.as_mut_c_ptr(0) as *mut u64;
            let mut state_ptr = decomp_state.as_mut_c_ptr(0) as *mut u64;
            let mut p_dim_in = lwe_dim_in;
            let mut p_bl = b_log;
            let mut p_ns = num_samples;
            let mut args: Vec<*mut c_void> = vec![
                &mut dig_ptr as *mut _ as *mut c_void,
                &mut state_ptr as *mut _ as *mut c_void,
                &mut p_dim_in as *mut _ as *mut c_void,
                &mut p_bl as *mut _ as *mut c_void,
                &mut p_ns as *mut _ as *mut c_void,
            ];
            launch_kernel(&kernels.ks_gemm_decompose_step, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
        }

        // TGEMM: output += KSK_level^T * digits
        // KSK layout: ksk[input_dim][level_count][lwe_size_out]
        // ksk_level points to level l for input 0: offset = l * lwe_size_out
        // stride between input coefficients: level_count * lwe_size_out
        {
            let block_x = 256u32;
            let grid_x = (lwe_size_out + block_x - 1) / block_x;
            let ksk_level_offset = l as usize * lwe_size_out as usize;
            let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
            let mut ksk_ptr = (keyswitch_key.as_c_ptr(0) as *const u64)
                .add(ksk_level_offset);
            let mut dig_ptr = digits.as_c_ptr(0) as *const u64;
            let mut out_idx = lwe_out_indexes.as_c_ptr(0) as *const u64;
            let mut p_dim_in = lwe_dim_in;
            let mut p_dim_out = lwe_dim_out;
            let mut p_stride_ksk = levels * lwe_size_out;
            let mut p_ns = num_samples;
            let mut args: Vec<*mut c_void> = vec![
                &mut out_ptr as *mut _ as *mut c_void,
                &mut ksk_ptr as *mut _ as *mut c_void,
                &mut dig_ptr as *mut _ as *mut c_void,
                &mut out_idx as *mut _ as *mut c_void,
                &mut p_dim_in as *mut _ as *mut c_void,
                &mut p_dim_out as *mut _ as *mut c_void,
                &mut p_stride_ksk as *mut _ as *mut c_void,
                &mut p_ns as *mut _ as *mut c_void,
            ];
            launch_kernel(&kernels.ks_gemm_tgemm, (grid_x, num_samples, 1), (block_x, 1, 1), 0, streams, &mut args);
        }
    }

    // 5. Negate all output elements
    {
        let total = num_samples * lwe_size_out;
        let block_size = 256u32;
        let grid_x = (total + block_size - 1) / block_size;
        let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
        let mut out_idx = lwe_out_indexes.as_c_ptr(0) as *const u64;
        let mut p_dim_out = lwe_dim_out;
        let mut p_ns = num_samples;
        let mut args: Vec<*mut c_void> = vec![
            &mut out_ptr as *mut _ as *mut c_void,
            &mut out_idx as *mut _ as *mut c_void,
            &mut p_dim_out as *mut _ as *mut c_void,
            &mut p_ns as *mut _ as *mut c_void,
        ];
        launch_kernel(&kernels.ks_gemm_negate_result, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
    }

    // Synchronize before decomp_state and digits are dropped —
    // they were allocated with malloc_async but Drop uses free_sync.
    streams.synchronize();
}

/// Standard keyswitch on a vector of LWE ciphertexts
#[allow(clippy::too_many_arguments)]
pub unsafe fn keyswitch_async<T: UnsignedInteger, KT: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<KT>,
    lwe_out_indexes: &CudaVec<T>,
    lwe_array_in: &CudaVec<T>,
    lwe_in_indexes: &CudaVec<T>,
    input_lwe_dimension: LweDimension,
    output_lwe_dimension: LweDimension,
    keyswitch_key: &CudaVec<KT>,
    base_log: DecompositionBaseLog,
    l_gadget: DecompositionLevelCount,
    num_samples: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    assert_eq!(TypeId::of::<KT>(), TypeId::of::<u64>());

    let kernels = &streams.oxide.kernels;
    let lwe_dim_in = u32::try_from(input_lwe_dimension.0).unwrap();
    let lwe_dim_out = u32::try_from(output_lwe_dimension.0).unwrap();
    let lwe_size_out = lwe_dim_out + 1;
    let b_log = u32::try_from(base_log.0).unwrap();
    let levels = u32::try_from(l_gadget.0).unwrap();

    let block_x = 256u32;
    let grid_y = (lwe_size_out + block_x - 1) / block_x;

    let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut out_idx = lwe_out_indexes.as_c_ptr(0) as *const u64;
    let mut in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
    let mut in_idx = lwe_in_indexes.as_c_ptr(0) as *const u64;
    let mut ksk_ptr = keyswitch_key.as_c_ptr(0) as *const u64;
    let mut p_dim_in = lwe_dim_in;
    let mut p_dim_out = lwe_dim_out;
    let mut p_bl = b_log;
    let mut p_lc = levels;
    let mut p_ns = num_samples;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut out_idx as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut in_idx as *mut _ as *mut c_void,
        &mut ksk_ptr as *mut _ as *mut c_void,
        &mut p_dim_in as *mut _ as *mut c_void,
        &mut p_dim_out as *mut _ as *mut c_void,
        &mut p_bl as *mut _ as *mut c_void,
        &mut p_lc as *mut _ as *mut c_void,
        &mut p_ns as *mut _ as *mut c_void,
    ];

    launch_kernel(
        &kernels.keyswitch_lwe_ciphertext_vector,
        (num_samples, grid_y, 1),
        (block_x, 1, 1),
        0,
        streams,
        &mut args,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn convert_lwe_keyswitch_key_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    dest: &mut CudaVec<T>,
    src: &[T],
) {
    dest.copy_from_cpu_multi_gpu_async(src, streams);
}

/// Packing keyswitch on a vector of LWE ciphertexts
#[allow(clippy::too_many_arguments)]
pub unsafe fn packing_keyswitch_list_64<T: UnsignedInteger>(
    streams: &CudaStreams,
    glwe_array_out: &mut CudaVec<T>,
    lwe_array_in: &CudaVec<T>,
    input_lwe_dimension: LweDimension,
    output_glwe_dimension: GlweDimension,
    output_polynomial_size: PolynomialSize,
    packing_keyswitch_key: &CudaVec<T>,
    base_log: DecompositionBaseLog,
    l_gadget: DecompositionLevelCount,
    num_lwes: LweCiphertextCount,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());

    let kernels = &streams.oxide.kernels;
    let lwe_dim_in = u32::try_from(input_lwe_dimension.0).unwrap();
    let glwe_dim = u32::try_from(output_glwe_dimension.0).unwrap();
    let poly_size = u32::try_from(output_polynomial_size.0).unwrap();
    let b_log = u32::try_from(base_log.0).unwrap();
    let levels = u32::try_from(l_gadget.0).unwrap();
    let n_lwes = u32::try_from(num_lwes.0).unwrap();

    let kp1 = glwe_dim + 1;
    let glwe_size = kp1 as usize * poly_size as usize;
    let num_output_glwes = (n_lwes + poly_size - 1) / poly_size;
    let lwe_per_glwe = poly_size;

    // Zero the output first
    let _total_out = num_output_glwes as usize * glwe_size;
    glwe_array_out.memset_async(0, streams, 0);

    let mut out_ptr = glwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
    let mut pksk_ptr = packing_keyswitch_key.as_c_ptr(0) as *const u64;
    let mut p_lwe_dim = lwe_dim_in;
    let mut p_glwe_dim = glwe_dim;
    let mut p_poly_size = poly_size;
    let mut p_bl = b_log;
    let mut p_lc = levels;
    let mut p_num_lwes = n_lwes;
    let mut p_lwe_per_glwe = lwe_per_glwe;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut pksk_ptr as *mut _ as *mut c_void,
        &mut p_lwe_dim as *mut _ as *mut c_void,
        &mut p_glwe_dim as *mut _ as *mut c_void,
        &mut p_poly_size as *mut _ as *mut c_void,
        &mut p_bl as *mut _ as *mut c_void,
        &mut p_lc as *mut _ as *mut c_void,
        &mut p_num_lwes as *mut _ as *mut c_void,
        &mut p_lwe_per_glwe as *mut _ as *mut c_void,
    ];

    let threads = poly_size.min(256);
    launch_kernel(
        &kernels.packing_keyswitch_lwe_to_glwe,
        (num_output_glwes, 1, 1),
        (threads, 1, 1),
        0,
        streams,
        &mut args,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn packing_keyswitch_list_128<T: UnsignedInteger>(
    _streams: &CudaStreams,
    _glwe_array_out: &mut CudaVec<T>,
    _lwe_array_in: &CudaVec<T>,
    _input_lwe_dimension: LweDimension,
    _output_glwe_dimension: GlweDimension,
    _output_polynomial_size: PolynomialSize,
    _packing_keyswitch_key: &CudaVec<T>,
    _base_log: DecompositionBaseLog,
    _l_gadget: DecompositionLevelCount,
    _num_lwes: LweCiphertextCount,
) {
    unimplemented!("128-bit packing keyswitch not supported in cuda-oxide backend")
}

/// Convert programmable bootstrap key (integer → Fourier domain)
#[allow(clippy::too_many_arguments)]
pub unsafe fn convert_lwe_programmable_bootstrap_key_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    dest: &mut CudaVec<f64>,
    src: &[T],
    input_lwe_dim: LweDimension,
    glwe_dim: GlweDimension,
    l_gadget: DecompositionLevelCount,
    polynomial_size: PolynomialSize,
) {
    assert_eq!(size_of::<T>(), 8, "cuda-oxide BSK conversion only supports u64");

    let kernels = &streams.oxide.kernels;
    let poly_size = u32::try_from(polynomial_size.0).unwrap();
    let opt = choose_opt(poly_size);
    let threads = poly_size / opt;

    let kp1 = glwe_dim.0 + 1;
    let total_polynomials = (input_lwe_dim.0 * l_gadget.0 * kp1 * kp1) as u32;

    // Upload raw BSK to GPU first
    let src_size = src.len() * std::mem::size_of::<T>();
    let stream = streams.oxide.streams[0].cu_stream();
    let d_src = cuda_core::memory::malloc_async(stream, src_size)
        .expect("Failed to allocate BSK source on GPU");
    cuda_core::memory::memcpy_htod_async(d_src, src.as_ptr(), src_size, stream)
        .expect("Failed to upload BSK to GPU");

    let twiddles_ptr = streams.oxide.d_twiddles_ptr as *const f64;
    let smem_bytes = poly_size * std::mem::size_of::<f64>() as u32;

    let mut input_ptr = d_src as *const u64;
    let mut output_ptr = dest.as_mut_c_ptr(0) as *mut f64;
    let mut tw_ptr = twiddles_ptr;
    let mut p_poly_size = poly_size;
    let mut p_total = total_polynomials;

    let mut args: Vec<*mut c_void> = vec![
        &mut input_ptr as *mut _ as *mut c_void,
        &mut output_ptr as *mut _ as *mut c_void,
        &mut tw_ptr as *mut _ as *mut c_void,
        &mut p_poly_size as *mut _ as *mut c_void,
        &mut p_total as *mut _ as *mut c_void,
    ];

    launch_kernel(
        &kernels.bsk_convert_to_fourier,
        (total_polynomials, 1, 1),
        (threads, 1, 1),
        smem_bytes,
        streams,
        &mut args,
    );

    // Free the temporary source buffer after the kernel completes
    cuda_core::memory::free_async(d_src, stream)
        .expect("Failed to free BSK source buffer");
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn convert_lwe_multi_bit_programmable_bootstrap_key_async<T: Any + UnsignedInteger>(
    _streams: &CudaStreams,
    _dest: &mut CudaVec<T>,
    _src: &[T],
    _input_lwe_dim: LweDimension,
    _glwe_dim: GlweDimension,
    _l_gadget: DecompositionLevelCount,
    _polynomial_size: PolynomialSize,
    _grouping_factor: LweBskGroupingFactor,
) {
    unimplemented!("Multi-bit BSK conversion not supported in cuda-oxide backend")
}

/// Sample extraction from GLWE ciphertext list
#[allow(clippy::too_many_arguments)]
pub unsafe fn extract_lwe_samples_from_glwe_ciphertext_list_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    glwe_array_in: &CudaVec<T>,
    nth_array: &CudaVec<u32>,
    num_nths: u32,
    num_lwes_to_extract_per_glwe: u32,
    num_lwes_stored_per_glwe: u32,
    glwe_dimension: GlweDimension,
    polynomial_size: PolynomialSize,
) {
    assert_eq!(size_of::<T>(), 8, "cuda-oxide sample extract only supports u64");

    let kernels = &streams.oxide.kernels;
    let poly_size = u32::try_from(polynomial_size.0).unwrap();
    let glwe_dim = u32::try_from(glwe_dimension.0).unwrap();
    let threads = poly_size.min(256);

    let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = glwe_array_in.as_c_ptr(0) as *const u64;
    let mut nth_ptr = nth_array.as_c_ptr(0) as *const u32;
    let mut p_extract = num_lwes_to_extract_per_glwe;
    let mut p_stored = num_lwes_stored_per_glwe;
    let mut p_glwe_dim = glwe_dim;
    let mut p_poly_size = poly_size;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut nth_ptr as *mut _ as *mut c_void,
        &mut p_extract as *mut _ as *mut c_void,
        &mut p_stored as *mut _ as *mut c_void,
        &mut p_glwe_dim as *mut _ as *mut c_void,
        &mut p_poly_size as *mut _ as *mut c_void,
    ];

    launch_kernel(
        &kernels.glwe_sample_extract,
        (num_nths, 1, 1),
        (threads, 1, 1),
        0,
        streams,
        &mut args,
    );
}

/// Modulus switch in-place
pub unsafe fn cuda_modulus_switch_ciphertext_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    log_modulus: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let num_elements = u32::try_from(lwe_array_out.len()).unwrap();
    let block_size = 256u32;
    let grid_x = (num_elements + block_size - 1) / block_size;

    let mut arr_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut p_num = num_elements;
    let mut p_log = log_modulus;

    let mut args: Vec<*mut c_void> = vec![
        &mut arr_ptr as *mut _ as *mut c_void,
        &mut p_num as *mut _ as *mut c_void,
        &mut p_log as *mut _ as *mut c_void,
    ];

    launch_kernel(
        &kernels.modulus_switch_inplace_64,
        (grid_x, 1, 1),
        (block_size, 1, 1),
        0,
        streams,
        &mut args,
    );
}

pub fn cuda_modulus_switch_ciphertext<Scalar>(
    output_lwe_ciphertext: &mut CudaVec<Scalar>,
    log_modulus: u32,
    streams: &CudaStreams,
) where
    Scalar: UnsignedInteger,
{
    unsafe {
        cuda_modulus_switch_ciphertext_async(streams, output_lwe_ciphertext, log_modulus);
    }
    streams.synchronize();
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_modulus_switch_multi_bit_ciphertext<T: UnsignedInteger>(
    _streams: &CudaStreams,
    _lwe_array_out: &mut CudaVec<T>,
    _lwe_array_in: &mut CudaVec<T>,
    _log_modulus: u32,
    _polynomial_size: u32,
    _grouping_factor: u32,
) {
    unimplemented!("Multi-bit modulus switch not supported in cuda-oxide backend")
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_modulus_switch_multi_bit_ciphertext_u128<T: UnsignedInteger>(
    _streams: &CudaStreams,
    _lwe_array_out: &mut CudaVec<T>,
    _lwe_array_in: &mut CudaVec<T>,
    _log_modulus: u32,
    _polynomial_size: u32,
    _grouping_factor: u32,
) {
    unimplemented!("128-bit multi-bit modulus switch not supported in cuda-oxide backend")
}

/// LWE add: out = a + b
pub unsafe fn add_lwe_ciphertext_vector_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    lwe_array_in_1: &CudaVec<T>,
    lwe_array_in_2: &CudaVec<T>,
    lwe_dimension: LweDimension,
    num_samples: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let lwe_size = u32::try_from(lwe_dimension.0 + 1).unwrap();
    let total = num_samples * lwe_size;
    let block_size = 256u32;
    let grid_x = (total + block_size - 1) / block_size;

    let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut in1_ptr = lwe_array_in_1.as_c_ptr(0) as *const u64;
    let mut in2_ptr = lwe_array_in_2.as_c_ptr(0) as *const u64;
    let mut p_total = total;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in1_ptr as *mut _ as *mut c_void,
        &mut in2_ptr as *mut _ as *mut c_void,
        &mut p_total as *mut _ as *mut c_void,
    ];
    launch_kernel(&kernels.lwe_add, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
}

/// LWE add assign: out += in
pub unsafe fn add_lwe_ciphertext_vector_assign_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    lwe_array_in: &CudaVec<T>,
    lwe_dimension: LweDimension,
    num_samples: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let lwe_size = u32::try_from(lwe_dimension.0 + 1).unwrap();
    let total = num_samples * lwe_size;
    let block_size = 256u32;
    let grid_x = (total + block_size - 1) / block_size;

    let mut inout_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
    let mut p_total = total;

    let mut args: Vec<*mut c_void> = vec![
        &mut inout_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut p_total as *mut _ as *mut c_void,
    ];
    launch_kernel(&kernels.lwe_add_inplace, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
}

/// LWE + plaintext vector
pub unsafe fn add_lwe_ciphertext_vector_plaintext_vector_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    lwe_array_in: &CudaVec<T>,
    plaintext_in: &CudaVec<T>,
    lwe_dimension: LweDimension,
    num_samples: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let lwe_dim = u32::try_from(lwe_dimension.0).unwrap();

    let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
    let mut pt_ptr = plaintext_in.as_c_ptr(0) as *const u64;
    let mut p_dim = lwe_dim;
    let mut p_ns = num_samples;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut pt_ptr as *mut _ as *mut c_void,
        &mut p_dim as *mut _ as *mut c_void,
        &mut p_ns as *mut _ as *mut c_void,
    ];
    launch_kernel(&kernels.lwe_add_plaintext_vector, (num_samples, 1, 1), (1, 1, 1), 0, streams, &mut args);
}

/// LWE + plaintext scalar
pub unsafe fn add_lwe_ciphertext_vector_plaintext_scalar_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    lwe_array_in: &CudaVec<T>,
    plaintext_in: u64,
    lwe_dimension: LweDimension,
    num_samples: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let lwe_dim = u32::try_from(lwe_dimension.0).unwrap();

    let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
    let mut p_pt = plaintext_in;
    let mut p_dim = lwe_dim;
    let mut p_ns = num_samples;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut p_pt as *mut _ as *mut c_void,
        &mut p_dim as *mut _ as *mut c_void,
        &mut p_ns as *mut _ as *mut c_void,
    ];
    launch_kernel(&kernels.lwe_add_plaintext_scalar, (num_samples, 1, 1), (1, 1, 1), 0, streams, &mut args);
}

/// LWE + plaintext vector (assign)
pub unsafe fn add_lwe_ciphertext_vector_plaintext_vector_assign_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    plaintext_in: &CudaVec<T>,
    lwe_dimension: LweDimension,
    num_samples: u32,
) {
    // Implemented as: out = out + plaintext
    add_lwe_ciphertext_vector_plaintext_vector_async(
        streams,
        lwe_array_out,
        // Use the output as both input and output
        &*(lwe_array_out as *const CudaVec<T>),
        plaintext_in,
        lwe_dimension,
        num_samples,
    );
}

/// Negate LWE
pub unsafe fn negate_lwe_ciphertext_vector_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    lwe_array_in: &CudaVec<T>,
    lwe_dimension: LweDimension,
    num_samples: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let lwe_size = u32::try_from(lwe_dimension.0 + 1).unwrap();
    let total = num_samples * lwe_size;
    let block_size = 256u32;
    let grid_x = (total + block_size - 1) / block_size;

    let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
    let mut p_total = total;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut p_total as *mut _ as *mut c_void,
    ];
    launch_kernel(&kernels.lwe_negate, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
}

/// Negate LWE (assign)
pub unsafe fn negate_lwe_ciphertext_vector_assign_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    lwe_dimension: LweDimension,
    num_samples: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let lwe_size = u32::try_from(lwe_dimension.0 + 1).unwrap();
    let total = num_samples * lwe_size;
    let block_size = 256u32;
    let grid_x = (total + block_size - 1) / block_size;

    let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = lwe_array_out.as_c_ptr(0) as *const u64;
    let mut p_total = total;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut p_total as *mut _ as *mut c_void,
    ];
    launch_kernel(&kernels.lwe_negate, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
}

/// Multiply LWE by cleartext (assign)
pub unsafe fn mult_lwe_ciphertext_vector_cleartext_vector_assign_async<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array: &mut CudaVec<T>,
    cleartext_array_in: &CudaVec<T>,
    lwe_dimension: LweDimension,
    num_samples: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let lwe_dim = u32::try_from(lwe_dimension.0).unwrap();
    let lwe_size = lwe_dim + 1;
    let total = num_samples * lwe_size;
    let block_size = 256u32;
    let grid_x = (total + block_size - 1) / block_size;

    let mut out_ptr = lwe_array.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = lwe_array.as_c_ptr(0) as *const u64;
    let mut ct_ptr = cleartext_array_in.as_c_ptr(0) as *const u64;
    let mut p_dim = lwe_dim;
    let mut p_ns = num_samples;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut ct_ptr as *mut _ as *mut c_void,
        &mut p_dim as *mut _ as *mut c_void,
        &mut p_ns as *mut _ as *mut c_void,
    ];
    launch_kernel(&kernels.lwe_mult_cleartext, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
}

/// Multiply LWE by cleartext (out-of-place)
pub unsafe fn mult_lwe_ciphertext_vector_cleartext_vector<T: UnsignedInteger>(
    streams: &CudaStreams,
    lwe_array_out: &mut CudaVec<T>,
    lwe_array_in: &CudaVec<T>,
    cleartext_array_in: &CudaVec<T>,
    lwe_dimension: LweDimension,
    num_samples: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let lwe_dim = u32::try_from(lwe_dimension.0).unwrap();
    let lwe_size = lwe_dim + 1;
    let total = num_samples * lwe_size;
    let block_size = 256u32;
    let grid_x = (total + block_size - 1) / block_size;

    let mut out_ptr = lwe_array_out.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = lwe_array_in.as_c_ptr(0) as *const u64;
    let mut ct_ptr = cleartext_array_in.as_c_ptr(0) as *const u64;
    let mut p_dim = lwe_dim;
    let mut p_ns = num_samples;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut ct_ptr as *mut _ as *mut c_void,
        &mut p_dim as *mut _ as *mut c_void,
        &mut p_ns as *mut _ as *mut c_void,
    ];
    launch_kernel(&kernels.lwe_mult_cleartext, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
}

/// f128 Fourier transforms — not supported
#[allow(clippy::too_many_arguments)]
pub unsafe fn fourier_transform_forward_as_integer_f128_async<T: UnsignedInteger>(
    _streams: &CudaStreams,
    _re0: &mut [f64],
    _re1: &mut [f64],
    _im0: &mut [f64],
    _im1: &mut [f64],
    _standard: &[T],
    _fft_size: u32,
    _number_of_samples: u32,
) {
    unimplemented!("f128 Fourier transform not supported in cuda-oxide backend")
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn fourier_transform_forward_as_torus_f128_async<T: UnsignedInteger>(
    _streams: &CudaStreams,
    _re0: &mut [f64],
    _re1: &mut [f64],
    _im0: &mut [f64],
    _im1: &mut [f64],
    _standard: &[T],
    _fft_size: u32,
    _number_of_samples: u32,
) {
    unimplemented!("f128 Fourier transform not supported in cuda-oxide backend")
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn fourier_transform_backward_as_torus_f128_async<T: UnsignedInteger>(
    _streams: &CudaStreams,
    _standard: &mut [T],
    _re0: &[f64],
    _re1: &[f64],
    _im0: &[f64],
    _im1: &[f64],
    _fft_size: u32,
    _number_of_samples: u32,
) {
    unimplemented!("f128 Fourier transform not supported in cuda-oxide backend")
}

/// Closest representable rounding
pub fn cuda_closest_representable<T: UnsignedInteger>(
    streams: &CudaStreams,
    input: &CudaVec<T>,
    output: &mut CudaVec<T>,
    base_log: u32,
    level_count: u32,
) {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<u64>());
    let kernels = &streams.oxide.kernels;
    let num_elements = u32::try_from(input.len()).unwrap();
    let block_size = 256u32;
    let grid_x = (num_elements + block_size - 1) / block_size;

    let mut out_ptr = output.as_mut_c_ptr(0) as *mut u64;
    let mut in_ptr = input.as_c_ptr(0) as *const u64;
    let mut p_bl = base_log;
    let mut p_lc = level_count;
    let mut p_num = num_elements;

    let mut args: Vec<*mut c_void> = vec![
        &mut out_ptr as *mut _ as *mut c_void,
        &mut in_ptr as *mut _ as *mut c_void,
        &mut p_bl as *mut _ as *mut c_void,
        &mut p_lc as *mut _ as *mut c_void,
        &mut p_num as *mut _ as *mut c_void,
    ];
    unsafe {
        launch_kernel(&kernels.closest_representable_64, (grid_x, 1, 1), (block_size, 1, 1), 0, streams, &mut args);
    }
    streams.synchronize();
}

pub fn get_packing_keyswitch_list_64_size_on_gpu(
    _streams: &CudaStreams,
    _input_lwe_dimension: LweDimension,
    _output_glwe_dimension: GlweDimension,
    _output_polynomial_size: PolynomialSize,
    _num_lwes: LweCiphertextCount,
) -> u64 {
    0
}

