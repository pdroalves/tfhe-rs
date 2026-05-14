use super::get_number_of_gpus;
use crate::core_crypto::gpu::slice::{CudaSlice, CudaSliceMut};
use crate::core_crypto::gpu::CudaStreams;
use crate::core_crypto::prelude::Numeric;
use std::collections::Bound::{Excluded, Included, Unbounded};
use std::ffi::c_void;
use std::marker::PhantomData;

use cuda_core::memory;

fn ptr_to_dptr(ptr: *mut c_void) -> u64 {
    ptr as u64
}

fn dptr_to_ptr(dptr: u64) -> *mut c_void {
    dptr as usize as *mut c_void
}

fn cu_stream(streams: &CudaStreams, index: usize) -> cuda_core::sys::CUstream {
    streams.oxide.streams[index].cu_stream()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct GpuIndex(u32);

impl GpuIndex {
    pub fn try_new(index: u32) -> Option<Self> {
        if index < get_number_of_gpus() {
            Some(Self(index))
        } else {
            None
        }
    }

    pub fn new(index: u32) -> Self {
        let num_gpus = get_number_of_gpus();
        assert!(
            index < num_gpus,
            "Gpu index {index} is out of range ({num_gpus} GPUs detected)"
        );
        Self(index)
    }

    pub fn get(self) -> u32 {
        self.0
    }
}

#[derive(Debug)]
pub struct CudaVec<T: Numeric> {
    pub ptr: Vec<*mut c_void>,
    pub len: usize,
    pub gpu_indexes: Vec<GpuIndex>,
    _phantom: PhantomData<T>,
}

impl<T: Numeric> Clone for CudaVec<T> {
    fn clone(&self) -> Self {
        let size = self.len * std::mem::size_of::<T>();
        let mut cloned_vec = Vec::with_capacity(self.ptr.len());
        for (index, &gpu_index) in self.gpu_indexes.iter().enumerate() {
            unsafe {
                let ctx = cuda_core::CudaContext::new(gpu_index.0 as usize)
                    .expect("Failed to create CUDA context for clone");
                let stream = ctx.new_stream().expect("Failed to create stream for clone");

                let dptr = memory::malloc_sync(size)
                    .expect("Failed to allocate GPU memory");
                memory::memcpy_dtod_async(dptr, ptr_to_dptr(self.ptr[index]), size, stream.cu_stream())
                    .expect("Failed to copy GPU memory");
                stream.synchronize().expect("Failed to synchronize clone");
                cloned_vec.push(dptr_to_ptr(dptr));
            }
        }
        Self {
            ptr: cloned_vec,
            len: self.len,
            gpu_indexes: self.gpu_indexes.clone(),
            _phantom: self._phantom,
        }
    }
}

impl<T: Numeric> CudaVec<T> {
    pub fn new(len: usize, streams: &CudaStreams, stream_index: u32) -> Self {
        let vec = unsafe { Self::new_async(len, streams, stream_index) };
        streams.synchronize();
        vec
    }

    pub unsafe fn new_async(len: usize, streams: &CudaStreams, stream_index: u32) -> Self {
        let size = len as u64 * std::mem::size_of::<T>() as u64;
        let stream = cu_stream(streams, stream_index as usize);

        let dptr = memory::malloc_async(stream, size as usize)
            .expect("Failed to allocate GPU memory async");
        memory::memset_d8_async(dptr, 0, size as usize, stream)
            .expect("Failed to memset GPU memory");

        Self {
            ptr: vec![dptr_to_ptr(dptr); 1],
            len,
            gpu_indexes: vec![streams.gpu_indexes[stream_index as usize]; 1],
            _phantom: PhantomData,
        }
    }

    pub fn new_multi_gpu(len: usize, streams: &CudaStreams) -> Self {
        let size = len as u64 * std::mem::size_of::<T>() as u64;
        let mut ptrs = Vec::with_capacity(streams.len());
        for i in 0..streams.len() {
            let stream = cu_stream(streams, i);
            let dptr = unsafe { memory::malloc_async(stream, size as usize) }
                .expect("Failed to allocate GPU memory");
            unsafe {
                memory::memset_d8_async(dptr, 0, size as usize, stream)
                    .expect("Failed to memset GPU memory");
            }
            streams.synchronize_one(i as u32);
            ptrs.push(dptr_to_ptr(dptr));
        }

        Self {
            ptr: ptrs,
            len,
            gpu_indexes: streams.gpu_indexes.clone(),
            _phantom: PhantomData,
        }
    }

    pub unsafe fn from_cpu_async(src: &[T], streams: &CudaStreams, stream_index: u32) -> Self {
        let mut res = Self::new(src.len(), streams, stream_index);
        if !src.is_empty() {
            res.copy_from_cpu_async(src, streams, stream_index);
        }
        res
    }

    pub unsafe fn from_cpu_multi_gpu_async(src: &[T], streams: &CudaStreams) -> Self {
        let mut res = Self::new_multi_gpu(src.len(), streams);
        if !src.is_empty() {
            res.copy_from_cpu_multi_gpu_async(src, streams);
        }
        res
    }

    pub fn memset(&mut self, value: u64, streams: &CudaStreams, stream_index: u32) {
        unsafe {
            self.memset_async(value, streams, stream_index);
        }
        streams.synchronize();
    }

    pub unsafe fn memset_async(&mut self, value: u64, streams: &CudaStreams, stream_index: u32) {
        let size = self.len() * std::mem::size_of::<T>();
        if size > 0 {
            let stream = cu_stream(streams, stream_index as usize);
            let dptr = ptr_to_dptr(self.as_mut_c_ptr(stream_index));
            // memset_d8 sets bytes; for zero-fill this is correct
            // For non-zero u64 values we'd need memset_d32 or manual fill
            memory::memset_d8_async(dptr, value as u8, size, stream)
                .expect("Failed to memset GPU memory");
        }
    }

    pub unsafe fn copy_from_cpu_async(
        &mut self,
        src: &[T],
        streams: &CudaStreams,
        stream_index: u32,
    ) where
        T: Numeric,
    {
        assert!(self.len() >= src.len());
        let size = std::mem::size_of_val(src);
        if size > 0 {
            let stream = cu_stream(streams, stream_index as usize);
            let dptr = ptr_to_dptr(self.as_mut_c_ptr(stream_index));
            memory::memcpy_htod_async(dptr, src.as_ptr(), size, stream)
                .expect("Failed to copy CPU to GPU");
        }
    }

    pub unsafe fn copy_from_cpu_multi_gpu_async(&mut self, src: &[T], streams: &CudaStreams)
    where
        T: Numeric,
    {
        for i in 0..streams.len() {
            assert!(self.len() >= src.len());
            let size = std::mem::size_of_val(src);
            if size > 0 {
                let stream = cu_stream(streams, i);
                let dptr = ptr_to_dptr(self.get_mut_c_ptr(i as u32));
                memory::memcpy_htod_async(dptr, src.as_ptr(), size, stream)
                    .expect("Failed to copy CPU to GPU");
            }
        }
    }

    pub unsafe fn copy_from_gpu_async(
        &mut self,
        src: &Self,
        streams: &CudaStreams,
        stream_index: u32,
    ) where
        T: Numeric,
    {
        assert!(self.len() >= src.len());
        let size = src.len() * std::mem::size_of::<T>();
        if size > 0 {
            let stream = cu_stream(streams, stream_index as usize);
            let dst_dptr = ptr_to_dptr(self.as_mut_c_ptr(stream_index));
            let src_dptr = ptr_to_dptr(src.as_c_ptr(stream_index) as *mut c_void);
            memory::memcpy_dtod_async(dst_dptr, src_dptr, size, stream)
                .expect("Failed to copy GPU to GPU");
        }
    }

    pub unsafe fn copy_src_range_gpu_to_gpu_async<R>(
        &mut self,
        range: R,
        src: &Self,
        streams: &CudaStreams,
        stream_index: u32,
    ) where
        R: std::ops::RangeBounds<usize>,
        T: Numeric,
    {
        let (start, end) = range_bounds_to_start_end(src.len(), range).into_inner();
        if end < start {
            return;
        }

        assert!(end < src.len());
        assert!(end - start < self.len());

        let src_dptr = ptr_to_dptr(src.as_c_ptr(stream_index) as *mut c_void)
            + (start * std::mem::size_of::<T>()) as u64;
        let dst_dptr = ptr_to_dptr(self.as_mut_c_ptr(stream_index));
        let size = (end - start + 1) * std::mem::size_of::<T>();
        let stream = cu_stream(streams, stream_index as usize);
        memory::memcpy_dtod_async(dst_dptr, src_dptr, size, stream)
            .expect("Failed to copy GPU range");
    }

    pub unsafe fn copy_self_range_gpu_to_gpu_async<R>(
        &mut self,
        range: R,
        src: &Self,
        streams: &CudaStreams,
        stream_index: u32,
    ) where
        R: std::ops::RangeBounds<usize>,
        T: Numeric,
    {
        let (start, end) = range_bounds_to_start_end(self.len(), range).into_inner();
        if end < start {
            return;
        }
        assert!(end < self.len());
        assert!(end - start < src.len());

        let dst_dptr = ptr_to_dptr(self.as_mut_c_ptr(stream_index))
            + (start * std::mem::size_of::<T>()) as u64;
        let src_dptr = ptr_to_dptr(src.as_c_ptr(stream_index) as *mut c_void);
        let size = (end - start + 1) * std::mem::size_of::<T>();
        let stream = cu_stream(streams, stream_index as usize);
        memory::memcpy_dtod_async(dst_dptr, src_dptr, size, stream)
            .expect("Failed to copy GPU range");
    }

    pub unsafe fn copy_to_cpu_async(&self, dest: &mut [T], streams: &CudaStreams, stream_index: u32)
    where
        T: Numeric,
    {
        assert!(dest.len() >= self.len());
        let size = self.len() * std::mem::size_of::<T>();
        if size > 0 {
            let stream = cu_stream(streams, stream_index as usize);
            let src_dptr = ptr_to_dptr(self.as_c_ptr(stream_index) as *mut c_void);
            memory::memcpy_dtoh_async(dest.as_mut_ptr(), src_dptr, size, stream)
                .expect("Failed to copy GPU to CPU");
        }
    }

    #[allow(clippy::needless_pass_by_ref_mut)]
    pub(crate) fn as_mut_c_ptr(&mut self, index: u32) -> *mut c_void {
        self.ptr[index as usize]
    }

    pub(crate) fn get_mut_c_ptr(&self, index: u32) -> *mut c_void {
        self.ptr[index as usize]
    }

    pub(crate) fn as_c_ptr(&self, index: u32) -> *const c_void {
        self.ptr[index as usize].cast_const()
    }

    pub(crate) fn as_slice<R>(&self, range: R, index: usize) -> Option<CudaSlice<'_, T>>
    where
        R: std::ops::RangeBounds<usize>,
        T: Numeric,
    {
        let (start, end) = range_bounds_to_start_end(self.len(), range).into_inner();

        if start > end || end >= self.len {
            None
        } else {
            let shifted_ptr: *mut c_void =
                self.ptr[index].wrapping_byte_add(start * std::mem::size_of::<T>());
            let new_len = end - start + 1;
            Some(unsafe { CudaSlice::new(shifted_ptr, new_len, self.gpu_indexes[index]) })
        }
    }

    #[allow(clippy::needless_pass_by_ref_mut)]
    pub(crate) fn as_mut_slice<R>(&mut self, range: R, index: usize) -> Option<CudaSliceMut<'_, T>>
    where
        R: std::ops::RangeBounds<usize>,
        T: Numeric,
    {
        let (start, end) = range_bounds_to_start_end(self.len(), range).into_inner();

        if start > end || end >= self.len {
            None
        } else {
            let shifted_ptr: *mut c_void =
                self.ptr[index].wrapping_byte_add(start * std::mem::size_of::<T>());
            let new_len = end - start + 1;
            Some(unsafe { CudaSliceMut::new(shifted_ptr, new_len, self.gpu_indexes[index]) })
        }
    }

    pub fn gpu_index(&self, index: u32) -> GpuIndex {
        self.gpu_indexes[index as usize]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn duplicate(&self, streams: &CudaStreams) -> Self {
        let d_vec = unsafe {
            let mut d_vec = Self::new_async(self.len(), streams, 0);
            d_vec.copy_from_gpu_async(self, streams, 0);
            d_vec
        };
        streams.synchronize();
        d_vec
    }
}

#[allow(clippy::non_send_fields_in_send_ty)]
unsafe impl<T> Send for CudaVec<T> where T: Send + Numeric {}
unsafe impl<T> Sync for CudaVec<T> where T: Sync + Numeric {}

impl<T: Numeric> Drop for CudaVec<T> {
    fn drop(&mut self) {
        for &ptr in &self.ptr {
            let dptr = ptr_to_dptr(ptr);
            if dptr != 0 {
                let _ = unsafe { memory::free_sync(dptr) };
            }
        }
    }
}

pub(crate) fn range_bounds_to_start_end<R>(len: usize, range: R) -> std::ops::RangeInclusive<usize>
where
    R: std::ops::RangeBounds<usize>,
{
    let start = match range.start_bound() {
        Unbounded => 0usize,
        Included(start) => *start,
        Excluded(start) => *start + 1,
    };

    let end = match range.end_bound() {
        Unbounded => len.saturating_sub(1),
        Included(end) => *end,
        Excluded(end) => end.saturating_sub(1),
    };

    assert!(start <= end && end < len);
    start..=end
}
