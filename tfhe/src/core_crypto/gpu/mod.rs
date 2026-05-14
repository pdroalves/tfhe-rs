pub mod algorithms;
pub mod entities;
pub mod ffi;
pub mod slice;
pub mod vec;

use crate::core_crypto::gpu::vec::{CudaVec, GpuIndex};
use crate::core_crypto::prelude::{
    CiphertextModulus, DecompositionBaseLog, DecompositionLevelCount, GlweCiphertextCount,
    GlweDimension, LweCiphertextCount, LweDimension, PolynomialSize, UnsignedInteger,
};
pub use algorithms::*;
pub use entities::*;
pub use ffi::*;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::sync::Arc;

use cuda_core::context::CudaContext;
use cuda_core::module::{CudaFunction, CudaModule};
use cuda_core::stream::CudaStream as OxideCudaStream;
use cuda_core::IntoResult;

#[repr(C)]
pub struct CudaStreamsFFI {
    pub streams: *const *mut c_void,
    pub gpu_indexes: *const u32,
    pub gpu_count: u32,
}

pub enum PBSMSNoiseReductionType {
    NoReduction = 0,
    Centered = 1,
}

pub(crate) struct OxideKernels {
    pub bsk_convert_to_fourier: CudaFunction,
    pub pbs_init_accumulator: CudaFunction,
    pub pbs_blind_rotate_step: CudaFunction,
    pub pbs_sample_extract: CudaFunction,
    pub keyswitch_lwe_ciphertext_vector: CudaFunction,
    pub ks_gemm_zero_output: CudaFunction,
    pub ks_gemm_negate_body: CudaFunction,
    pub ks_gemm_decompose_init: CudaFunction,
    pub ks_gemm_decompose_step: CudaFunction,
    pub ks_gemm_tgemm: CudaFunction,
    pub ks_gemm_negate_result: CudaFunction,
    pub packing_keyswitch_lwe_to_glwe: CudaFunction,
    pub lwe_add: CudaFunction,
    pub lwe_add_inplace: CudaFunction,
    pub lwe_add_plaintext_vector: CudaFunction,
    pub lwe_add_plaintext_scalar: CudaFunction,
    pub lwe_negate: CudaFunction,
    pub lwe_mult_cleartext: CudaFunction,
    pub closest_representable_64: CudaFunction,
    pub modulus_switch_inplace_64: CudaFunction,
    pub glwe_sample_extract: CudaFunction,
}

impl OxideKernels {
    fn load(module: &Arc<CudaModule>) -> Self {
        Self {
            bsk_convert_to_fourier: module.load_function("bsk_convert_to_fourier").unwrap(),
            pbs_init_accumulator: module.load_function("pbs_init_accumulator").unwrap(),
            pbs_blind_rotate_step: module.load_function("pbs_blind_rotate_step").unwrap(),
            pbs_sample_extract: module.load_function("pbs_sample_extract").unwrap(),
            keyswitch_lwe_ciphertext_vector: module
                .load_function("keyswitch_lwe_ciphertext_vector")
                .unwrap(),
            ks_gemm_zero_output: module.load_function("ks_gemm_zero_output").unwrap(),
            ks_gemm_negate_body: module.load_function("ks_gemm_negate_body").unwrap(),
            ks_gemm_decompose_init: module.load_function("ks_gemm_decompose_init").unwrap(),
            ks_gemm_decompose_step: module.load_function("ks_gemm_decompose_step").unwrap(),
            ks_gemm_tgemm: module.load_function("ks_gemm_tgemm").unwrap(),
            ks_gemm_negate_result: module.load_function("ks_gemm_negate_result").unwrap(),
            packing_keyswitch_lwe_to_glwe: module
                .load_function("packing_keyswitch_lwe_to_glwe")
                .unwrap(),
            lwe_add: module.load_function("lwe_add").unwrap(),
            lwe_add_inplace: module.load_function("lwe_add_inplace").unwrap(),
            lwe_add_plaintext_vector: module.load_function("lwe_add_plaintext_vector").unwrap(),
            lwe_add_plaintext_scalar: module.load_function("lwe_add_plaintext_scalar").unwrap(),
            lwe_negate: module.load_function("lwe_negate").unwrap(),
            lwe_mult_cleartext: module.load_function("lwe_mult_cleartext").unwrap(),
            closest_representable_64: module.load_function("closest_representable_64").unwrap(),
            modulus_switch_inplace_64: module.load_function("modulus_switch_inplace_64").unwrap(),
            glwe_sample_extract: module.load_function("glwe_sample_extract").unwrap(),
        }
    }
}

pub(crate) struct OxideState {
    pub ctx: Arc<CudaContext>,
    pub streams: Vec<Arc<OxideCudaStream>>,
    pub module: Arc<CudaModule>,
    pub kernels: OxideKernels,
    pub d_twiddles_ptr: u64,
    pub d_twiddles_len: usize,
}

impl Drop for OxideState {
    fn drop(&mut self) {
        if self.d_twiddles_ptr != 0 {
            let _ = unsafe { cuda_core::memory::free_sync(self.d_twiddles_ptr) };
        }
    }
}

fn load_oxide_module(ctx: &Arc<CudaContext>) -> Arc<CudaModule> {
    let ptx_path = std::env::var("TFHE_CUDA_OXIDE_PTX").unwrap_or_else(|_| {
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        format!("{manifest_dir}/../backends/tfhe-cuda-oxide/tfhe_cuda_oxide.ptx")
    });
    let ptx_src = std::fs::read_to_string(&ptx_path).unwrap_or_else(|e| {
        panic!(
            "Failed to load CUDA PTX from '{ptx_path}': {e}. \
             Run `cargo oxide build` in backends/tfhe-cuda-oxide/ first, \
             or set TFHE_CUDA_OXIDE_PTX to the path of the .ptx file."
        )
    });
    ctx.load_module_from_ptx_src(&ptx_src)
        .expect("Failed to load CUDA module from PTX")
}

const TWIDDLE_TABLE_SIZE: usize = 8192;

fn bit_reverse(mut val: u32, num_bits: u32) -> u32 {
    if num_bits == 0 {
        return 0;
    }
    let mut result = 0u32;
    for _ in 0..num_bits {
        result = (result << 1) | (val & 1);
        val >>= 1;
    }
    result
}

fn generate_negtwiddles() -> Vec<f64> {
    let mut twiddles = vec![0.0f64; TWIDDLE_TABLE_SIZE * 2];
    for k in 0..13u32 {
        let num_unique = if k == 0 { 1u32 } else { 1u32 << (k - 1) };
        let base_idx = 1u32 << k;
        for j in 0..num_unique {
            let br = if k > 0 { bit_reverse(j, k) } else { 0 };
            let denom = 1u64 << (k + 2);
            let angle = std::f64::consts::PI * (2 * br as u64 + 1) as f64 / denom as f64;
            let cos_a = angle.cos();
            let sin_a = angle.sin();
            let idx0 = (base_idx + 2 * j) as usize;
            let idx1 = (base_idx + 2 * j + 1) as usize;
            twiddles[idx0 * 2] = cos_a;
            twiddles[idx0 * 2 + 1] = sin_a;
            twiddles[idx1 * 2] = -sin_a;
            twiddles[idx1 * 2 + 1] = cos_a;
        }
    }
    twiddles
}

fn upload_twiddles(
    _ctx: &Arc<CudaContext>,
    stream: &OxideCudaStream,
) -> (u64, usize) {
    let twiddles = generate_negtwiddles();
    let len = twiddles.len();
    let size_bytes = len * std::mem::size_of::<f64>();

    let d_ptr = unsafe { cuda_core::memory::malloc_sync(size_bytes) }
        .expect("Failed to allocate twiddle table on GPU");

    unsafe {
        cuda_core::memory::memcpy_htod_async(
            d_ptr,
            twiddles.as_ptr(),
            size_bytes,
            stream.cu_stream(),
        )
        .expect("Failed to upload twiddle table to GPU");
    }
    stream.synchronize().expect("Failed to synchronize after twiddle upload");

    (d_ptr, len)
}

pub struct CudaStreams {
    pub ptr: Vec<*mut c_void>,
    pub gpu_indexes: Vec<GpuIndex>,
    pub(crate) oxide: OxideState,
}

#[allow(clippy::non_send_fields_in_send_ty)]
unsafe impl Send for CudaStreams {}
unsafe impl Sync for CudaStreams {}

impl CudaStreams {
    #[cfg(feature = "gpu-debug-fake-multi-gpu")]
    pub fn new_multi_gpu() -> Self {
        let gpu_count = 4;
        let ctx = CudaContext::new(0).expect("Failed to create CUDA context");
        let module = load_oxide_module(&ctx);
        let kernels = OxideKernels::load(&module);

        let mut gpu_indexes = Vec::with_capacity(gpu_count);
        let mut ptr_array = Vec::with_capacity(gpu_count);
        let mut oxide_streams = Vec::with_capacity(gpu_count);

        for _ in 0..gpu_count {
            let stream = ctx.new_stream().expect("Failed to create CUDA stream");
            ptr_array.push(stream.cu_stream() as *mut c_void);
            oxide_streams.push(stream);
            gpu_indexes.push(GpuIndex::new(0));
        }

        let (d_twiddles_ptr, d_twiddles_len) = upload_twiddles(&ctx, &oxide_streams[0]);

        Self {
            ptr: ptr_array,
            gpu_indexes,
            oxide: OxideState {
                ctx,
                streams: oxide_streams,
                module,
                kernels,
                d_twiddles_ptr,
                d_twiddles_len,
            },
        }
    }

    #[cfg(not(feature = "gpu-debug-fake-multi-gpu"))]
    pub fn new_multi_gpu() -> Self {
        let gpu_count = get_number_of_gpus();
        let ctx = CudaContext::new(0).expect("Failed to create CUDA context");
        let module = load_oxide_module(&ctx);
        let kernels = OxideKernels::load(&module);

        let mut gpu_indexes = Vec::with_capacity(gpu_count as usize);
        let mut ptr_array = Vec::with_capacity(gpu_count as usize);
        let mut oxide_streams = Vec::with_capacity(gpu_count as usize);

        for i in 0..gpu_count {
            let gpu_ctx = CudaContext::new(i as usize).expect("Failed to create CUDA context");
            let stream = gpu_ctx.new_stream().expect("Failed to create CUDA stream");
            ptr_array.push(stream.cu_stream() as *mut c_void);
            oxide_streams.push(stream);
            gpu_indexes.push(GpuIndex::new(i));
        }

        let (d_twiddles_ptr, d_twiddles_len) = upload_twiddles(&ctx, &oxide_streams[0]);

        Self {
            ptr: ptr_array,
            gpu_indexes,
            oxide: OxideState {
                ctx,
                streams: oxide_streams,
                module,
                kernels,
                d_twiddles_ptr,
                d_twiddles_len,
            },
        }
    }

    pub fn new_multi_gpu_with_indexes(indexes: &[GpuIndex]) -> Self {
        let gpu_count = get_number_of_gpus();
        let ctx = CudaContext::new(0).expect("Failed to create CUDA context");
        let module = load_oxide_module(&ctx);
        let kernels = OxideKernels::load(&module);

        let mut gpu_indexes = Vec::with_capacity(indexes.len());
        let mut ptr_array = Vec::with_capacity(indexes.len());
        let mut oxide_streams = Vec::with_capacity(indexes.len());

        for &i in indexes {
            let index = i.get();
            assert!(index < gpu_count, "Cuda error: invalid device index");
            let gpu_ctx = CudaContext::new(index as usize).expect("Failed to create CUDA context");
            let stream = gpu_ctx.new_stream().expect("Failed to create CUDA stream");
            ptr_array.push(stream.cu_stream() as *mut c_void);
            oxide_streams.push(stream);
            gpu_indexes.push(i);
        }

        let (d_twiddles_ptr, d_twiddles_len) = upload_twiddles(&ctx, &oxide_streams[0]);

        Self {
            ptr: ptr_array,
            gpu_indexes,
            oxide: OxideState {
                ctx,
                streams: oxide_streams,
                module,
                kernels,
                d_twiddles_ptr,
                d_twiddles_len,
            },
        }
    }

    pub fn new_single_gpu(gpu_index: GpuIndex) -> Self {
        let ctx = CudaContext::new(gpu_index.get() as usize)
            .expect("Failed to create CUDA context");
        let module = load_oxide_module(&ctx);
        let kernels = OxideKernels::load(&module);
        let stream = ctx.new_stream().expect("Failed to create CUDA stream");

        let raw_ptr = stream.cu_stream() as *mut c_void;
        let (d_twiddles_ptr, d_twiddles_len) = upload_twiddles(&ctx, &stream);

        Self {
            ptr: vec![raw_ptr],
            gpu_indexes: vec![gpu_index],
            oxide: OxideState {
                ctx,
                streams: vec![stream],
                module,
                kernels,
                d_twiddles_ptr,
                d_twiddles_len,
            },
        }
    }

    pub fn synchronize(&self) {
        for stream in &self.oxide.streams {
            stream.synchronize().expect("Failed to synchronize CUDA stream");
        }
    }

    pub fn synchronize_one(&self, gpu_index: u32) {
        self.oxide.streams[gpu_index as usize]
            .synchronize()
            .expect("Failed to synchronize CUDA stream");
    }

    pub fn len(&self) -> usize {
        self.gpu_indexes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn gpu_indexes(&self) -> &[GpuIndex] {
        &self.gpu_indexes
    }

    pub(crate) fn gpu_indexes_ptr(&self) -> *const u32 {
        self.gpu_indexes.as_ptr().cast()
    }

    pub fn ffi(&self) -> CudaStreamsFFI {
        CudaStreamsFFI {
            streams: self.ptr.as_ptr(),
            gpu_indexes: self.gpu_indexes_ptr(),
            gpu_count: self.len() as u32,
        }
    }
}

impl Clone for CudaStreams {
    fn clone(&self) -> Self {
        Self::new_multi_gpu_with_indexes(self.gpu_indexes.as_slice())
    }
}

impl Drop for CudaStreams {
    fn drop(&mut self) {
        // OxideState handles cleanup via its own Drop impl
        // Streams are dropped by Arc<CudaStream>'s Drop
    }
}

#[derive(Clone, Debug)]
pub struct CudaLweList<T: UnsignedInteger> {
    pub d_vec: CudaVec<T>,
    pub lwe_ciphertext_count: LweCiphertextCount,
    pub lwe_dimension: LweDimension,
    pub ciphertext_modulus: CiphertextModulus<T>,
}

impl<T: UnsignedInteger> CudaLweList<T> {
    pub fn duplicate(&self, streams: &CudaStreams) -> Self {
        Self {
            d_vec: self.d_vec.duplicate(streams),
            lwe_ciphertext_count: self.lwe_ciphertext_count,
            lwe_dimension: self.lwe_dimension,
            ciphertext_modulus: self.ciphertext_modulus,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CudaGlweList<T: UnsignedInteger> {
    pub d_vec: CudaVec<T>,
    pub glwe_ciphertext_count: GlweCiphertextCount,
    pub glwe_dimension: GlweDimension,
    pub polynomial_size: PolynomialSize,
    pub ciphertext_modulus: CiphertextModulus<T>,
}

impl<T: UnsignedInteger> CudaGlweList<T> {
    pub fn duplicate(&self, streams: &CudaStreams) -> Self {
        Self {
            d_vec: self.d_vec.duplicate(streams),
            glwe_ciphertext_count: self.glwe_ciphertext_count,
            glwe_dimension: self.glwe_dimension,
            polynomial_size: self.polynomial_size,
            ciphertext_modulus: self.ciphertext_modulus,
        }
    }
}

pub fn get_number_of_gpus() -> u32 {
    unsafe {
        cuda_core::init(0).expect("Failed to init CUDA");
        let mut count = MaybeUninit::uninit();
        cuda_core::sys::cuDeviceGetCount(count.as_mut_ptr())
            .result()
            .expect("Failed to get GPU count");
        count.assume_init() as u32
    }
}

pub fn get_number_of_sms() -> u32 {
    unsafe {
        let mut val = MaybeUninit::uninit();
        cuda_core::sys::cuDeviceGetAttribute(
            val.as_mut_ptr(),
            cuda_core::sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            0,
        )
        .result()
        .expect("Failed to get SM count");
        val.assume_init() as u32
    }
}

pub fn synchronize_device(gpu_index: u32) {
    let ctx = CudaContext::new(gpu_index as usize)
        .expect("Failed to create CUDA context for synchronize");
    ctx.synchronize().expect("Failed to synchronize device");
}

pub fn synchronize_devices(streams: &CudaStreams) {
    for stream in &streams.oxide.streams {
        stream.synchronize().expect("Failed to synchronize stream");
    }
}

pub fn check_valid_cuda_malloc(size: u64, _gpu_index: GpuIndex) -> bool {
    unsafe {
        let mut free = MaybeUninit::uninit();
        let mut total = MaybeUninit::uninit();
        let result = cuda_core::sys::cuMemGetInfo_v2(free.as_mut_ptr(), total.as_mut_ptr());
        if result.result().is_err() {
            return false;
        }
        free.assume_init() as u64 >= size
    }
}

pub fn check_valid_cuda_malloc_assert_oom(size: u64, gpu_index: GpuIndex) {
    if !check_valid_cuda_malloc(size, gpu_index) {
        unsafe {
            let mut _free = MaybeUninit::uninit();
            let mut total = MaybeUninit::uninit();
            cuda_core::sys::cuMemGetInfo_v2(_free.as_mut_ptr(), total.as_mut_ptr())
                .result()
                .ok();
            let total_memory = total.assume_init();
            panic!(
                "Not enough memory on GPU {}. Allocating {} bytes exceeds total memory: {} bytes",
                gpu_index.get(),
                size,
                total_memory
            );
        }
    }
}

pub fn is_cuda_available() -> bool {
    unsafe { cuda_core::init(0).is_ok() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn print_gpu_info() {
        println!("Number of GPUs: {}", get_number_of_gpus());
    }
    #[test]
    fn allocate_and_copy() {
        let vec = vec![1_u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let stream = CudaStreams::new_single_gpu(GpuIndex::new(0));
        unsafe {
            let mut d_vec: CudaVec<u64> = CudaVec::<u64>::new_async(vec.len(), &stream, 0);
            d_vec.copy_from_cpu_async(&vec, &stream, 0);
            let mut empty = vec![0_u64; vec.len()];
            d_vec.copy_to_cpu_async(&mut empty, &stream, 0);
            stream.synchronize();
            assert_eq!(vec, empty);
        }
    }
}
