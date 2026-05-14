; ModuleID = 'builtin.module'
source_filename = "tfhe_cuda_oxide"
target datalayout = "e-p:64:64:64-p3:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"

@__dynamic_smem_pbs_blind_rotate_step = external addrspace(3) global [0 x i8], align 16
@__dynamic_smem_bsk_convert_to_fourier = external addrspace(3) global [0 x i8], align 16
@__dynamic_smem_negacyclic_fft_batch = external addrspace(3) global [0 x i8], align 16
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare void @llvm.nvvm.barrier0() #0

define void @negacyclic_fft_batch(ptr %v0, ptr %v1, ptr %v2, i32 %v3) {
entry:
  br label %bb0
bb0:
  %v4 = phi ptr [ %v0, %entry ]
  %v5 = phi ptr [ %v1, %entry ]
  %v6 = phi ptr [ %v2, %entry ]
  %v7 = phi i32 [ %v3, %entry ]
  br label %bb1
bb1:
  %v9 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb2
bb2:
  %v10 = zext i32 %v9 to i64
  %v11 = udiv i32 %v7, 2
  %v12 = zext i32 %v11 to i64
  %v13 = icmp ule i32 %v7, 4096
  %v14 = xor i1 %v13, 1
  br i1 %v14, label %bb15, label %bb14
bb3:
  %v15 = udiv i32 %v7, %v70
  %v16 = zext i32 %v15 to i64
  %v17 = udiv i32 %v70, 2
  %v18 = zext i32 %v17 to i64
  %v19 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb4
bb4:
  %v20 = zext i32 %v19 to i64
  br label %bb5
bb5:
  %v21 = phi i64 [ %v20, %bb4 ], [ %v41, %bb6 ]
  %v22 = phi i64 [ 0, %bb4 ], [ %v42, %bb6 ]
  %v23 = icmp ult i64 %v22, %v18
  %v24 = xor i1 %v23, 1
  br i1 %v24, label %bb7, label %bb6
bb6:
  %v25 = mul i64 %v10, %v12
  %v26 = mul i64 %v25, 2
  %v27 = mul i64 %v21, 2
  %v28 = add i64 %v26, %v27
  %v29 = getelementptr inbounds double, ptr %v4, i64 %v28
  %v30 = load double, ptr %v29
  %v31 = mul i64 %v21, 2
  %v32 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_negacyclic_fft_batch, i64 %v31
  %v33 = addrspacecast ptr addrspace(3) %v32 to ptr
  store double %v30, ptr %v33
  %v34 = add i64 %v28, 1
  %v35 = getelementptr inbounds double, ptr %v4, i64 %v34
  %v36 = load double, ptr %v35
  %v37 = mul i64 %v21, 2
  %v38 = add i64 %v37, 1
  %v39 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_negacyclic_fft_batch, i64 %v38
  %v40 = addrspacecast ptr addrspace(3) %v39 to ptr
  store double %v36, ptr %v40
  %v41 = add i64 %v21, %v16
  %v42 = add i64 %v22, 1
  br label %bb5
bb7:
  call void @llvm.nvvm.barrier0() #0
  br label %bb8
bb8:
  %v44 = addrspacecast ptr addrspace(3) @__dynamic_smem_negacyclic_fft_batch to ptr
  call void @tfhe_cuda_oxide__fft__nsmfft_forward(ptr %v44, ptr %v6, i32 %v7)
  br label %bb9
bb9:
  call void @llvm.nvvm.barrier0() #0
  br label %bb10
bb10:
  br label %bb11
bb11:
  %v47 = phi i64 [ %v20, %bb10 ], [ %v67, %bb12 ]
  %v48 = phi i64 [ 0, %bb10 ], [ %v68, %bb12 ]
  %v49 = icmp ult i64 %v48, %v18
  %v50 = xor i1 %v49, 1
  br i1 %v50, label %bb13, label %bb12
bb12:
  %v51 = mul i64 %v10, %v12
  %v52 = mul i64 %v51, 2
  %v53 = mul i64 %v47, 2
  %v54 = add i64 %v52, %v53
  %v55 = mul i64 %v47, 2
  %v56 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_negacyclic_fft_batch, i64 %v55
  %v57 = addrspacecast ptr addrspace(3) %v56 to ptr
  %v58 = load double, ptr %v57
  %v59 = getelementptr inbounds double, ptr %v5, i64 %v54
  store double %v58, ptr %v59
  %v60 = mul i64 %v47, 2
  %v61 = add i64 %v60, 1
  %v62 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_negacyclic_fft_batch, i64 %v61
  %v63 = addrspacecast ptr addrspace(3) %v62 to ptr
  %v64 = load double, ptr %v63
  %v65 = add i64 %v54, 1
  %v66 = getelementptr inbounds double, ptr %v5, i64 %v65
  store double %v64, ptr %v66
  %v67 = add i64 %v47, %v16
  %v68 = add i64 %v48, 1
  br label %bb11
bb13:
  ret void
bb14:
  br label %bb18
bb15:
  %v69 = icmp eq i32 %v7, 8192
  br i1 %v69, label %bb16, label %bb17
bb16:
  br label %bb18
bb17:
  br label %bb18
bb18:
  %v70 = phi i32 [ 4, %bb14 ], [ 8, %bb16 ], [ 16, %bb17 ]
  %v71 = icmp eq i32 %v70, 0
  %v72 = xor i1 %v71, 1
  br i1 %v72, label %bb3, label %bb19
bb19:
  unreachable
}

declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()

define void @ks_gemm_negate_result(ptr %v0, ptr %v1, i32 %v2, i32 %v3) {
entry:
  br label %bb0
bb0:
  %v4 = phi ptr [ %v0, %entry ]
  %v5 = phi ptr [ %v1, %entry ]
  %v6 = phi i32 [ %v2, %entry ]
  %v7 = phi i32 [ %v3, %entry ]
  %v8 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v9 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v10 = mul i32 %v8, %v9
  %v11 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v12 = add i32 %v10, %v11
  %v13 = add i32 %v6, 1
  %v14 = zext i32 %v13 to i64
  %v15 = trunc i64 %v14 to i32
  %v16 = mul i32 %v7, %v15
  %v17 = icmp uge i32 %v12, %v16
  %v18 = xor i1 %v17, 1
  br i1 %v18, label %bb5, label %bb4
bb4:
  br label %bb7
bb5:
  %v19 = icmp eq i32 %v15, 0
  %v20 = xor i1 %v19, 1
  br i1 %v20, label %bb6, label %bb8
bb6:
  %v21 = udiv i32 %v12, %v15
  %v22 = urem i32 %v12, %v15
  %v23 = zext i32 %v22 to i64
  %v24 = zext i32 %v21 to i64
  %v25 = getelementptr inbounds i64, ptr %v5, i64 %v24
  %v26 = load i64, ptr %v25
  %v27 = bitcast i64 %v26 to i64
  %v28 = mul i64 %v27, %v14
  %v29 = add i64 %v28, %v23
  %v30 = getelementptr inbounds i64, ptr %v4, i64 %v29
  %v31 = load i64, ptr %v30
  %v32 = sub i64 0, %v31
  store i64 %v32, ptr %v30
  br label %bb7
bb7:
  ret void
bb8:
  unreachable
}

declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()

define void @ks_gemm_tgemm(ptr %v0, ptr %v1, ptr %v2, ptr %v3, i32 %v4, i32 %v5, i32 %v6, i32 %v7) {
entry:
  br label %bb0
bb0:
  %v8 = phi ptr [ %v0, %entry ]
  %v9 = phi ptr [ %v1, %entry ]
  %v10 = phi ptr [ %v2, %entry ]
  %v11 = phi ptr [ %v3, %entry ]
  %v12 = phi i32 [ %v4, %entry ]
  %v13 = phi i32 [ %v5, %entry ]
  %v14 = phi i32 [ %v6, %entry ]
  %v15 = phi i32 [ %v7, %entry ]
  %v16 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  br label %bb1
bb1:
  %v17 = icmp uge i32 %v16, %v15
  %v18 = xor i1 %v17, 1
  br i1 %v18, label %bb3, label %bb2
bb2:
  br label %bb12
bb3:
  %v19 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb4
bb4:
  %v20 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb5
bb5:
  %v21 = mul i32 %v19, %v20
  %v22 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb6
bb6:
  %v23 = add i32 %v21, %v22
  %v24 = add i32 %v13, 1
  %v25 = zext i32 %v24 to i64
  %v26 = zext i32 %v23 to i64
  %v27 = icmp uge i64 %v26, %v25
  %v28 = xor i1 %v27, 1
  br i1 %v28, label %bb8, label %bb7
bb7:
  br label %bb12
bb8:
  %v29 = zext i32 %v16 to i64
  %v30 = getelementptr inbounds i64, ptr %v11, i64 %v29
  %v31 = load i64, ptr %v30
  %v32 = bitcast i64 %v31 to i64
  %v33 = zext i32 %v12 to i64
  %v34 = mul i64 %v29, %v33
  %v35 = getelementptr inbounds i64, ptr %v10, i64 %v34
  br label %bb9
bb9:
  %v36 = phi i64 [ 0, %bb8 ], [ %v50, %bb10 ]
  %v37 = phi i32 [ 0, %bb8 ], [ %v51, %bb10 ]
  %v38 = icmp ult i32 %v37, %v12
  %v39 = xor i1 %v38, 1
  br i1 %v39, label %bb11, label %bb10
bb10:
  %v40 = zext i32 %v37 to i64
  %v41 = getelementptr inbounds i64, ptr %v35, i64 %v40
  %v42 = load i64, ptr %v41
  %v43 = zext i32 %v37 to i64
  %v44 = zext i32 %v14 to i64
  %v45 = mul i64 %v43, %v44
  %v46 = add i64 %v45, %v26
  %v47 = getelementptr inbounds i64, ptr %v9, i64 %v46
  %v48 = load i64, ptr %v47
  %v49 = mul i64 %v42, %v48
  %v50 = add i64 %v36, %v49
  %v51 = add i32 %v37, 1
  br label %bb9
bb11:
  %v52 = mul i64 %v32, %v25
  %v53 = add i64 %v52, %v26
  %v54 = getelementptr inbounds i64, ptr %v8, i64 %v53
  %v55 = load i64, ptr %v54
  %v56 = add i64 %v55, %v36
  store i64 %v56, ptr %v54
  br label %bb12
bb12:
  ret void
}

define void @ks_gemm_negate_body(ptr %v0, ptr %v1, ptr %v2, ptr %v3, i32 %v4, i32 %v5, i32 %v6) {
entry:
  br label %bb0
bb0:
  %v7 = phi ptr [ %v0, %entry ]
  %v8 = phi ptr [ %v1, %entry ]
  %v9 = phi ptr [ %v2, %entry ]
  %v10 = phi ptr [ %v3, %entry ]
  %v11 = phi i32 [ %v4, %entry ]
  %v12 = phi i32 [ %v5, %entry ]
  %v13 = phi i32 [ %v6, %entry ]
  %v14 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v15 = icmp uge i32 %v14, %v13
  %v16 = xor i1 %v15, 1
  br i1 %v16, label %bb3, label %bb2
bb2:
  br label %bb4
bb3:
  %v17 = add i32 %v11, 1
  %v18 = zext i32 %v17 to i64
  %v19 = add i32 %v12, 1
  %v20 = zext i32 %v19 to i64
  %v21 = zext i32 %v14 to i64
  %v22 = getelementptr inbounds i64, ptr %v10, i64 %v21
  %v23 = load i64, ptr %v22
  %v24 = bitcast i64 %v23 to i64
  %v25 = getelementptr inbounds i64, ptr %v9, i64 %v21
  %v26 = load i64, ptr %v25
  %v27 = bitcast i64 %v26 to i64
  %v28 = mul i64 %v24, %v18
  %v29 = zext i32 %v11 to i64
  %v30 = add i64 %v28, %v29
  %v31 = getelementptr inbounds i64, ptr %v8, i64 %v30
  %v32 = load i64, ptr %v31
  %v33 = sub i64 0, %v32
  %v34 = mul i64 %v27, %v20
  %v35 = zext i32 %v12 to i64
  %v36 = add i64 %v34, %v35
  %v37 = getelementptr inbounds i64, ptr %v7, i64 %v36
  store i64 %v33, ptr %v37
  br label %bb4
bb4:
  ret void
}

define void @ks_gemm_zero_output(ptr %v0, ptr %v1, i32 %v2, i32 %v3) {
entry:
  br label %bb0
bb0:
  %v4 = phi ptr [ %v0, %entry ]
  %v5 = phi ptr [ %v1, %entry ]
  %v6 = phi i32 [ %v2, %entry ]
  %v7 = phi i32 [ %v3, %entry ]
  %v8 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v9 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v10 = mul i32 %v8, %v9
  %v11 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v12 = add i32 %v10, %v11
  %v13 = mul i32 %v7, %v6
  %v14 = icmp uge i32 %v12, %v13
  %v15 = xor i1 %v14, 1
  br i1 %v15, label %bb5, label %bb4
bb4:
  br label %bb7
bb5:
  %v16 = icmp eq i32 %v6, 0
  %v17 = xor i1 %v16, 1
  br i1 %v17, label %bb6, label %bb8
bb6:
  %v18 = udiv i32 %v12, %v6
  %v19 = urem i32 %v12, %v6
  %v20 = zext i32 %v19 to i64
  %v21 = zext i32 %v18 to i64
  %v22 = getelementptr inbounds i64, ptr %v5, i64 %v21
  %v23 = load i64, ptr %v22
  %v24 = bitcast i64 %v23 to i64
  %v25 = zext i32 %v6 to i64
  %v26 = mul i64 %v24, %v25
  %v27 = add i64 %v26, %v20
  %v28 = getelementptr inbounds i64, ptr %v4, i64 %v27
  store i64 0, ptr %v28
  br label %bb7
bb7:
  ret void
bb8:
  unreachable
}

define void @ks_gemm_decompose_step(ptr %v0, ptr %v1, i32 %v2, i32 %v3, i32 %v4) {
entry:
  br label %bb0
bb0:
  %v5 = phi ptr [ %v0, %entry ]
  %v6 = phi ptr [ %v1, %entry ]
  %v7 = phi i32 [ %v2, %entry ]
  %v8 = phi i32 [ %v3, %entry ]
  %v9 = phi i32 [ %v4, %entry ]
  %v10 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v11 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v12 = mul i32 %v10, %v11
  %v13 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v14 = add i32 %v12, %v13
  %v15 = mul i32 %v9, %v7
  %v16 = icmp uge i32 %v14, %v15
  %v17 = xor i1 %v16, 1
  br i1 %v17, label %bb5, label %bb4
bb4:
  br label %bb6
bb5:
  %v18 = zext i32 %v14 to i64
  %v19 = getelementptr inbounds i64, ptr %v6, i64 %v18
  %v20 = load i64, ptr %v19
  %v21 = zext i32 %v8 to i64
  %v22 = and i64 %v21, 63
  %v23 = shl i64 1, %v22
  %v24 = sub i64 %v23, 1
  %v25 = and i64 %v20, %v24
  %v26 = bitcast i64 %v20 to i64
  %v27 = zext i32 %v8 to i64
  %v28 = and i64 %v27, 63
  %v29 = ashr i64 %v26, %v28
  %v30 = bitcast i64 %v29 to i64
  %v31 = sub i64 %v25, 1
  %v32 = or i64 %v31, %v30
  %v33 = and i64 %v32, %v25
  %v34 = sub i32 %v8, 1
  %v35 = zext i32 %v34 to i64
  %v36 = and i64 %v35, 63
  %v37 = lshr i64 %v33, %v36
  %v38 = add i64 %v30, %v37
  %v39 = zext i32 %v8 to i64
  %v40 = and i64 %v39, 63
  %v41 = shl i64 %v37, %v40
  %v42 = sub i64 %v25, %v41
  %v43 = bitcast i64 %v42 to i64
  %v44 = getelementptr inbounds i64, ptr %v5, i64 %v18
  %v45 = bitcast i64 %v43 to i64
  store i64 %v45, ptr %v44
  store i64 %v38, ptr %v19
  br label %bb6
bb6:
  ret void
}

define void @ks_gemm_decompose_init(ptr %v0, ptr %v1, ptr %v2, i32 %v3, i32 %v4, i32 %v5, i32 %v6) {
entry:
  br label %bb0
bb0:
  %v7 = phi ptr [ %v0, %entry ]
  %v8 = phi ptr [ %v1, %entry ]
  %v9 = phi ptr [ %v2, %entry ]
  %v10 = phi i32 [ %v3, %entry ]
  %v11 = phi i32 [ %v4, %entry ]
  %v12 = phi i32 [ %v5, %entry ]
  %v13 = phi i32 [ %v6, %entry ]
  %v14 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v15 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v16 = mul i32 %v14, %v15
  %v17 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v18 = add i32 %v16, %v17
  %v19 = mul i32 %v13, %v10
  %v20 = icmp uge i32 %v18, %v19
  %v21 = xor i1 %v20, 1
  br i1 %v21, label %bb5, label %bb4
bb4:
  br label %bb7
bb5:
  %v22 = icmp eq i32 %v10, 0
  %v23 = xor i1 %v22, 1
  br i1 %v23, label %bb6, label %bb8
bb6:
  %v24 = udiv i32 %v18, %v10
  %v25 = urem i32 %v18, %v10
  %v26 = add i32 %v10, 1
  %v27 = zext i32 %v26 to i64
  %v28 = zext i32 %v24 to i64
  %v29 = getelementptr inbounds i64, ptr %v9, i64 %v28
  %v30 = load i64, ptr %v29
  %v31 = bitcast i64 %v30 to i64
  %v32 = mul i64 %v31, %v27
  %v33 = zext i32 %v25 to i64
  %v34 = add i64 %v32, %v33
  %v35 = getelementptr inbounds i64, ptr %v8, i64 %v34
  %v36 = load i64, ptr %v35
  %v37 = mul i32 %v12, %v11
  %v38 = zext i32 %v37 to i64
  %v39 = sub i64 64, %v38
  %v40 = sub i64 %v39, 1
  %v41 = and i64 %v40, 63
  %v42 = lshr i64 %v36, %v41
  %v43 = and i64 %v42, 1
  %v44 = add i64 %v42, 1
  %v45 = zext i32 1 to i64
  %v46 = and i64 %v45, 63
  %v47 = lshr i64 %v44, %v46
  %v48 = and i64 %v39, 63
  %v49 = lshr i64 18446744073709551615, %v48
  %v50 = and i64 %v47, %v49
  %v51 = sub i64 %v38, 1
  %v52 = and i64 %v51, 63
  %v53 = shl i64 %v43, %v52
  %v54 = sub i64 %v50, 1
  %v55 = or i64 %v54, %v53
  %v56 = and i64 %v55, %v50
  %v57 = and i64 %v51, 63
  %v58 = lshr i64 %v56, %v57
  %v59 = and i64 %v38, 63
  %v60 = shl i64 %v58, %v59
  %v61 = sub i64 %v50, %v60
  %v62 = zext i32 %v18 to i64
  %v63 = getelementptr inbounds i64, ptr %v7, i64 %v62
  store i64 %v61, ptr %v63
  br label %bb7
bb7:
  ret void
bb8:
  unreachable
}

define void @keyswitch_lwe_ciphertext_vector(ptr %v0, ptr %v1, ptr %v2, ptr %v3, ptr %v4, i32 %v5, i32 %v6, i32 %v7, i32 %v8, i32 %v9) {
entry:
  br label %bb0
bb0:
  %v10 = phi ptr [ %v0, %entry ]
  %v11 = phi ptr [ %v1, %entry ]
  %v12 = phi ptr [ %v2, %entry ]
  %v13 = phi ptr [ %v3, %entry ]
  %v14 = phi ptr [ %v4, %entry ]
  %v15 = phi i32 [ %v5, %entry ]
  %v16 = phi i32 [ %v6, %entry ]
  %v17 = phi i32 [ %v7, %entry ]
  %v18 = phi i32 [ %v8, %entry ]
  %v19 = phi i32 [ %v9, %entry ]
  %v20 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v21 = icmp uge i32 %v20, %v19
  %v22 = xor i1 %v21, 1
  br i1 %v22, label %bb3, label %bb2
bb2:
  br label %bb23
bb3:
  %v23 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  br label %bb4
bb4:
  %v24 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb5
bb5:
  %v25 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb6
bb6:
  %v26 = mul i32 %v23, %v25
  %v27 = add i32 %v26, %v24
  %v28 = add i32 %v15, 1
  %v29 = zext i32 %v28 to i64
  %v30 = add i32 %v16, 1
  %v31 = zext i32 %v30 to i64
  %v32 = zext i32 %v27 to i64
  %v33 = icmp uge i64 %v32, %v31
  %v34 = xor i1 %v33, 1
  br i1 %v34, label %bb8, label %bb7
bb7:
  br label %bb23
bb8:
  %v35 = zext i32 %v20 to i64
  %v36 = getelementptr inbounds i64, ptr %v13, i64 %v35
  %v37 = load i64, ptr %v36
  %v38 = bitcast i64 %v37 to i64
  %v39 = getelementptr inbounds i64, ptr %v11, i64 %v35
  %v40 = load i64, ptr %v39
  %v41 = bitcast i64 %v40 to i64
  %v42 = mul i64 %v38, %v29
  %v43 = getelementptr inbounds i64, ptr %v12, i64 %v42
  %v44 = mul i64 %v41, %v31
  %v45 = getelementptr inbounds i64, ptr %v10, i64 %v44
  %v46 = sub i64 %v31, 1
  %v47 = icmp eq i64 %v32, %v46
  %v48 = xor i1 %v47, 1
  br i1 %v48, label %bb10, label %bb9
bb9:
  %v49 = zext i32 %v15 to i64
  %v50 = getelementptr inbounds i64, ptr %v43, i64 %v49
  %v51 = load i64, ptr %v50
  br label %bb11
bb10:
  br label %bb11
bb11:
  %v52 = phi i64 [ %v51, %bb9 ], [ 0, %bb10 ]
  br label %bb12
bb12:
  %v53 = phi i64 [ %v52, %bb11 ], [ %v85, %bb21 ]
  %v54 = phi i32 [ 0, %bb11 ], [ %v135, %bb21 ]
  %v55 = icmp ult i32 %v54, %v15
  %v56 = xor i1 %v55, 1
  br i1 %v56, label %bb22, label %bb13
bb13:
  %v57 = zext i32 %v54 to i64
  %v58 = getelementptr inbounds i64, ptr %v43, i64 %v57
  %v59 = load i64, ptr %v58
  %v60 = mul i32 %v18, %v17
  %v61 = zext i32 %v60 to i64
  %v62 = sub i64 64, %v61
  %v63 = sub i64 %v62, 1
  %v64 = and i64 %v63, 63
  %v65 = lshr i64 %v59, %v64
  %v66 = and i64 %v65, 1
  %v67 = add i64 %v65, 1
  %v68 = zext i32 1 to i64
  %v69 = and i64 %v68, 63
  %v70 = lshr i64 %v67, %v69
  %v71 = and i64 %v62, 63
  %v72 = lshr i64 18446744073709551615, %v71
  %v73 = and i64 %v70, %v72
  %v74 = sub i64 %v61, 1
  %v75 = and i64 %v74, 63
  %v76 = shl i64 %v66, %v75
  %v77 = sub i64 %v73, 1
  %v78 = or i64 %v77, %v76
  %v79 = and i64 %v78, %v73
  %v80 = and i64 %v74, 63
  %v81 = lshr i64 %v79, %v80
  %v82 = and i64 %v61, 63
  %v83 = shl i64 %v81, %v82
  %v84 = sub i64 %v73, %v83
  br label %bb14
bb14:
  %v85 = phi i64 [ %v53, %bb13 ], [ %v133, %bb20 ]
  %v86 = phi i64 [ %v84, %bb13 ], [ %v107, %bb20 ]
  %v87 = phi i32 [ 0, %bb13 ], [ %v134, %bb20 ]
  %v88 = icmp ult i32 %v87, %v18
  %v89 = xor i1 %v88, 1
  br i1 %v89, label %bb21, label %bb15
bb15:
  %v90 = zext i32 %v17 to i64
  %v91 = and i64 %v90, 63
  %v92 = shl i64 1, %v91
  %v93 = sub i64 %v92, 1
  %v94 = and i64 %v86, %v93
  %v95 = bitcast i64 %v86 to i64
  %v96 = zext i32 %v17 to i64
  %v97 = and i64 %v96, 63
  %v98 = ashr i64 %v95, %v97
  %v99 = bitcast i64 %v98 to i64
  %v100 = sub i64 %v94, 1
  %v101 = or i64 %v100, %v99
  %v102 = and i64 %v101, %v94
  %v103 = sub i32 %v17, 1
  %v104 = zext i32 %v103 to i64
  %v105 = and i64 %v104, 63
  %v106 = lshr i64 %v102, %v105
  %v107 = add i64 %v99, %v106
  %v108 = zext i32 %v17 to i64
  %v109 = and i64 %v108, 63
  %v110 = shl i64 %v106, %v109
  %v111 = sub i64 %v94, %v110
  %v112 = bitcast i64 %v111 to i64
  %v113 = icmp eq i64 %v112, 0
  br i1 %v113, label %bb20, label %bb16
bb16:
  %v114 = zext i32 %v54 to i64
  %v115 = zext i32 %v18 to i64
  %v116 = mul i64 %v114, %v115
  %v117 = zext i32 %v87 to i64
  %v118 = add i64 %v116, %v117
  %v119 = mul i64 %v118, %v31
  %v120 = add i64 %v119, %v32
  %v121 = getelementptr inbounds i64, ptr %v14, i64 %v120
  %v122 = load i64, ptr %v121
  %v123 = icmp sgt i64 %v112, 0
  %v124 = xor i1 %v123, 1
  br i1 %v124, label %bb18, label %bb17
bb17:
  %v125 = bitcast i64 %v112 to i64
  %v126 = mul i64 %v125, %v122
  %v127 = sub i64 %v85, %v126
  br label %bb19
bb18:
  %v128 = sub i64 0, %v112
  %v129 = bitcast i64 %v128 to i64
  %v130 = mul i64 %v129, %v122
  %v131 = add i64 %v85, %v130
  br label %bb19
bb19:
  %v132 = phi i64 [ %v127, %bb17 ], [ %v131, %bb18 ]
  br label %bb20
bb20:
  %v133 = phi i64 [ %v85, %bb15 ], [ %v132, %bb19 ]
  %v134 = add i32 %v87, 1
  br label %bb14
bb21:
  %v135 = add i32 %v54, 1
  br label %bb12
bb22:
  %v136 = getelementptr inbounds i64, ptr %v45, i64 %v32
  store i64 %v53, ptr %v136
  br label %bb23
bb23:
  ret void
}

define void @bsk_convert_to_fourier(ptr %v0, ptr %v1, ptr %v2, i32 %v3, i32 %v4) {
entry:
  br label %bb0
bb0:
  %v5 = phi ptr [ %v0, %entry ]
  %v6 = phi ptr [ %v1, %entry ]
  %v7 = phi ptr [ %v2, %entry ]
  %v8 = phi i32 [ %v3, %entry ]
  %v9 = phi i32 [ %v4, %entry ]
  %v10 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v11 = icmp uge i32 %v10, %v9
  %v12 = xor i1 %v11, 1
  br i1 %v12, label %bb3, label %bb2
bb2:
  br label %bb14
bb3:
  br label %bb4
bb4:
  %v14 = zext i32 %v10 to i64
  %v15 = zext i32 %v8 to i64
  %v16 = udiv i64 %v15, 2
  %v17 = mul i64 %v14, %v15
  %v18 = getelementptr inbounds i64, ptr %v5, i64 %v17
  %v19 = addrspacecast ptr addrspace(3) @__dynamic_smem_bsk_convert_to_fourier to ptr
  call void @tfhe_cuda_oxide__fft__pack_u64_to_complex(ptr %v19, ptr %v18, i32 %v8)
  br label %bb5
bb5:
  call void @llvm.nvvm.barrier0() #0
  br label %bb6
bb6:
  %v22 = addrspacecast ptr addrspace(3) @__dynamic_smem_bsk_convert_to_fourier to ptr
  call void @tfhe_cuda_oxide__fft__nsmfft_forward(ptr %v22, ptr %v7, i32 %v8)
  br label %bb7
bb7:
  call void @llvm.nvvm.barrier0() #0
  br label %bb8
bb8:
  %v25 = getelementptr inbounds double, ptr %v6, i64 %v17
  %v26 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb9
bb9:
  %v27 = zext i32 %v26 to i64
  %v28 = icmp ule i32 %v8, 4096
  %v29 = xor i1 %v28, 1
  br i1 %v29, label %bb16, label %bb15
bb10:
  %v30 = udiv i32 %v8, %v55
  %v31 = zext i32 %v30 to i64
  %v32 = udiv i32 %v55, 2
  %v33 = zext i32 %v32 to i64
  br label %bb11
bb11:
  %v34 = phi i64 [ %v27, %bb10 ], [ %v52, %bb12 ]
  %v35 = phi i64 [ 0, %bb10 ], [ %v53, %bb12 ]
  %v36 = icmp ult i64 %v35, %v33
  %v37 = xor i1 %v36, 1
  br i1 %v37, label %bb13, label %bb12
bb12:
  %v38 = mul i64 %v34, 2
  %v39 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_bsk_convert_to_fourier, i64 %v38
  %v40 = addrspacecast ptr addrspace(3) %v39 to ptr
  %v41 = load double, ptr %v40
  %v42 = mul i64 %v34, 2
  %v43 = getelementptr inbounds double, ptr %v25, i64 %v42
  store double %v41, ptr %v43
  %v44 = mul i64 %v34, 2
  %v45 = add i64 %v44, 1
  %v46 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_bsk_convert_to_fourier, i64 %v45
  %v47 = addrspacecast ptr addrspace(3) %v46 to ptr
  %v48 = load double, ptr %v47
  %v49 = mul i64 %v34, 2
  %v50 = add i64 %v49, 1
  %v51 = getelementptr inbounds double, ptr %v25, i64 %v50
  store double %v48, ptr %v51
  %v52 = add i64 %v34, %v31
  %v53 = add i64 %v35, 1
  br label %bb11
bb13:
  br label %bb14
bb14:
  ret void
bb15:
  br label %bb19
bb16:
  %v54 = icmp eq i32 %v8, 8192
  br i1 %v54, label %bb17, label %bb18
bb17:
  br label %bb19
bb18:
  br label %bb19
bb19:
  %v55 = phi i32 [ 4, %bb15 ], [ 8, %bb17 ], [ 16, %bb18 ]
  %v56 = icmp eq i32 %v55, 0
  %v57 = xor i1 %v56, 1
  br i1 %v57, label %bb10, label %bb20
bb20:
  unreachable
}

define void @modulus_switch_inplace_64(ptr %v0, i32 %v1, i32 %v2) {
entry:
  br label %bb0
bb0:
  %v3 = phi ptr [ %v0, %entry ]
  %v4 = phi i32 [ %v1, %entry ]
  %v5 = phi i32 [ %v2, %entry ]
  %v6 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v7 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v8 = mul i32 %v6, %v7
  %v9 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v10 = add i32 %v8, %v9
  %v11 = icmp ult i32 %v10, %v4
  %v12 = xor i1 %v11, 1
  br i1 %v12, label %bb5, label %bb4
bb4:
  %v13 = zext i32 %v10 to i64
  %v14 = getelementptr inbounds i64, ptr %v3, i64 %v13
  %v15 = load i64, ptr %v14
  %v16 = sub i32 64, %v5
  %v17 = sub i32 %v16, 1
  %v18 = zext i32 %v17 to i64
  %v19 = and i64 %v18, 63
  %v20 = shl i64 1, %v19
  %v21 = add i64 %v15, %v20
  %v22 = zext i32 %v16 to i64
  %v23 = and i64 %v22, 63
  %v24 = lshr i64 %v21, %v23
  store i64 %v24, ptr %v14
  br label %bb5
bb5:
  ret void
}

define void @packing_keyswitch_lwe_to_glwe(ptr %v0, ptr %v1, ptr %v2, i32 %v3, i32 %v4, i32 %v5, i32 %v6, i32 %v7, i32 %v8, i32 %v9) {
entry:
  br label %bb0
bb0:
  %v10 = phi ptr [ %v0, %entry ]
  %v11 = phi ptr [ %v1, %entry ]
  %v12 = phi ptr [ %v2, %entry ]
  %v13 = phi i32 [ %v3, %entry ]
  %v14 = phi i32 [ %v4, %entry ]
  %v15 = phi i32 [ %v5, %entry ]
  %v16 = phi i32 [ %v6, %entry ]
  %v17 = phi i32 [ %v7, %entry ]
  %v18 = phi i32 [ %v8, %entry ]
  %v19 = phi i32 [ %v9, %entry ]
  %v20 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v21 = add i32 %v18, %v19
  %v22 = sub i32 %v21, 1
  %v23 = icmp eq i32 %v19, 0
  %v24 = xor i1 %v23, 1
  br i1 %v24, label %bb2, label %bb40
bb2:
  %v25 = udiv i32 %v22, %v19
  %v26 = icmp uge i32 %v20, %v25
  %v27 = xor i1 %v26, 1
  br i1 %v27, label %bb4, label %bb3
bb3:
  br label %bb39
bb4:
  %v28 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb5
bb5:
  %v29 = zext i32 %v15 to i64
  %v30 = add i32 %v14, 1
  %v31 = zext i32 %v30 to i64
  %v32 = add i32 %v13, 1
  %v33 = zext i32 %v32 to i64
  %v34 = mul i64 %v31, %v29
  %v35 = mul i32 %v20, %v19
  %v36 = add i32 %v35, %v19
  %v37 = icmp ugt i32 %v36, %v18
  %v38 = xor i1 %v37, 1
  br i1 %v38, label %bb7, label %bb6
bb6:
  br label %bb8
bb7:
  br label %bb8
bb8:
  %v39 = phi i32 [ %v18, %bb6 ], [ %v36, %bb7 ]
  %v40 = zext i32 %v20 to i64
  %v41 = mul i64 %v40, %v34
  %v42 = getelementptr inbounds i64, ptr %v10, i64 %v41
  br label %bb9
bb9:
  %v43 = phi i32 [ %v35, %bb8 ], [ %v170, %bb37 ]
  %v44 = icmp ult i32 %v43, %v39
  %v45 = xor i1 %v44, 1
  br i1 %v45, label %bb38, label %bb10
bb10:
  %v46 = sub i32 %v43, %v35
  %v47 = zext i32 %v46 to i64
  %v48 = zext i32 %v43 to i64
  %v49 = mul i64 %v48, %v33
  %v50 = getelementptr inbounds i64, ptr %v11, i64 %v49
  %v51 = zext i32 %v13 to i64
  %v52 = getelementptr inbounds i64, ptr %v50, i64 %v51
  %v53 = load i64, ptr %v52
  %v54 = zext i32 %v14 to i64
  %v55 = mul i64 %v54, %v29
  %v56 = getelementptr inbounds i64, ptr %v42, i64 %v55
  %v57 = icmp eq i32 %v28, 0
  br i1 %v57, label %bb11, label %bb12
bb11:
  %v58 = getelementptr inbounds i64, ptr %v56, i64 %v47
  %v59 = load i64, ptr %v58
  %v60 = add i64 %v59, %v53
  store i64 %v60, ptr %v58
  br label %bb12
bb12:
  br label %bb13
bb13:
  %v61 = phi i32 [ 0, %bb12 ], [ %v168, %bb35 ]
  %v62 = icmp ult i32 %v61, %v13
  %v63 = xor i1 %v62, 1
  br i1 %v63, label %bb36, label %bb14
bb14:
  %v64 = zext i32 %v61 to i64
  %v65 = getelementptr inbounds i64, ptr %v50, i64 %v64
  %v66 = load i64, ptr %v65
  %v67 = mul i32 %v17, %v16
  %v68 = zext i32 %v67 to i64
  %v69 = sub i64 64, %v68
  %v70 = sub i64 %v69, 1
  %v71 = and i64 %v70, 63
  %v72 = lshr i64 %v66, %v71
  %v73 = and i64 %v72, 1
  %v74 = add i64 %v72, 1
  %v75 = zext i32 1 to i64
  %v76 = and i64 %v75, 63
  %v77 = lshr i64 %v74, %v76
  %v78 = and i64 %v69, 63
  %v79 = lshr i64 18446744073709551615, %v78
  %v80 = and i64 %v77, %v79
  %v81 = sub i64 %v68, 1
  %v82 = and i64 %v81, 63
  %v83 = shl i64 %v73, %v82
  %v84 = sub i64 %v80, 1
  %v85 = or i64 %v84, %v83
  %v86 = and i64 %v85, %v80
  %v87 = and i64 %v81, 63
  %v88 = lshr i64 %v86, %v87
  %v89 = and i64 %v68, 63
  %v90 = shl i64 %v88, %v89
  %v91 = sub i64 %v80, %v90
  br label %bb15
bb15:
  %v92 = phi i64 [ %v91, %bb14 ], [ %v113, %bb34 ]
  %v93 = phi i32 [ 0, %bb14 ], [ %v167, %bb34 ]
  %v94 = icmp ult i32 %v93, %v17
  %v95 = xor i1 %v94, 1
  br i1 %v95, label %bb35, label %bb16
bb16:
  %v96 = zext i32 %v16 to i64
  %v97 = and i64 %v96, 63
  %v98 = shl i64 1, %v97
  %v99 = sub i64 %v98, 1
  %v100 = and i64 %v92, %v99
  %v101 = bitcast i64 %v92 to i64
  %v102 = zext i32 %v16 to i64
  %v103 = and i64 %v102, 63
  %v104 = ashr i64 %v101, %v103
  %v105 = bitcast i64 %v104 to i64
  %v106 = sub i64 %v100, 1
  %v107 = or i64 %v106, %v105
  %v108 = and i64 %v107, %v100
  %v109 = sub i32 %v16, 1
  %v110 = zext i32 %v109 to i64
  %v111 = and i64 %v110, 63
  %v112 = lshr i64 %v108, %v111
  %v113 = add i64 %v105, %v112
  %v114 = zext i32 %v16 to i64
  %v115 = and i64 %v114, 63
  %v116 = shl i64 %v112, %v115
  %v117 = sub i64 %v100, %v116
  %v118 = bitcast i64 %v117 to i64
  %v119 = icmp eq i64 %v118, 0
  br i1 %v119, label %bb34, label %bb17
bb17:
  %v120 = zext i32 %v61 to i64
  %v121 = zext i32 %v17 to i64
  %v122 = mul i64 %v120, %v121
  %v123 = zext i32 %v93 to i64
  %v124 = add i64 %v122, %v123
  %v125 = mul i64 %v124, %v34
  %v126 = getelementptr inbounds i64, ptr %v12, i64 %v125
  br label %bb18
bb18:
  %v127 = phi i32 [ 0, %bb17 ], [ %v166, %bb32 ]
  %v128 = icmp ult i32 %v127, %v30
  %v129 = xor i1 %v128, 1
  br i1 %v129, label %bb33, label %bb19
bb19:
  %v130 = zext i32 %v127 to i64
  %v131 = mul i64 %v130, %v29
  %v132 = getelementptr inbounds i64, ptr %v126, i64 %v131
  %v133 = zext i32 %v127 to i64
  %v134 = mul i64 %v133, %v29
  %v135 = getelementptr inbounds i64, ptr %v42, i64 %v134
  br label %bb20
bb20:
  %v136 = phi i32 [ %v28, %bb19 ], [ %v165, %bb31 ]
  %v137 = icmp ult i32 %v136, %v15
  %v138 = xor i1 %v137, 1
  br i1 %v138, label %bb32, label %bb21
bb21:
  %v139 = zext i32 %v136 to i64
  %v140 = icmp uge i64 %v139, %v47
  %v141 = xor i1 %v140, 1
  br i1 %v141, label %bb23, label %bb22
bb22:
  %v142 = sub i64 %v139, %v47
  br label %bb24
bb23:
  %v143 = add i64 %v139, %v29
  %v144 = sub i64 %v143, %v47
  br label %bb24
bb24:
  %v145 = phi i64 [ %v142, %bb22 ], [ %v144, %bb23 ]
  %v146 = phi i1 [ 0, %bb22 ], [ 1, %bb23 ]
  %v147 = getelementptr inbounds i64, ptr %v132, i64 %v145
  %v148 = load i64, ptr %v147
  %v149 = xor i1 %v146, 1
  br i1 %v149, label %bb26, label %bb25
bb25:
  %v150 = sub i64 0, %v148
  br label %bb27
bb26:
  br label %bb27
bb27:
  %v151 = phi i64 [ %v150, %bb25 ], [ %v148, %bb26 ]
  %v152 = icmp sgt i64 %v118, 0
  %v153 = xor i1 %v152, 1
  br i1 %v153, label %bb29, label %bb28
bb28:
  %v154 = bitcast i64 %v118 to i64
  %v155 = mul i64 %v154, %v151
  br label %bb30
bb29:
  %v156 = sub i64 0, %v118
  %v157 = bitcast i64 %v156 to i64
  %v158 = mul i64 %v157, %v151
  %v159 = sub i64 0, %v158
  br label %bb30
bb30:
  %v160 = phi i64 [ %v155, %bb28 ], [ %v159, %bb29 ]
  %v161 = getelementptr inbounds i64, ptr %v135, i64 %v139
  %v162 = load i64, ptr %v161
  %v163 = sub i64 %v162, %v160
  store i64 %v163, ptr %v161
  %v164 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb31
bb31:
  %v165 = add i32 %v136, %v164
  br label %bb20
bb32:
  %v166 = add i32 %v127, 1
  br label %bb18
bb33:
  br label %bb34
bb34:
  %v167 = add i32 %v93, 1
  br label %bb15
bb35:
  %v168 = add i32 %v61, 1
  br label %bb13
bb36:
  call void @llvm.nvvm.barrier0() #0
  br label %bb37
bb37:
  %v170 = add i32 %v43, 1
  br label %bb9
bb38:
  br label %bb39
bb39:
  ret void
bb40:
  unreachable
}

define void @lwe_add(ptr %v0, ptr %v1, ptr %v2, i32 %v3) {
entry:
  br label %bb0
bb0:
  %v4 = phi ptr [ %v0, %entry ]
  %v5 = phi ptr [ %v1, %entry ]
  %v6 = phi ptr [ %v2, %entry ]
  %v7 = phi i32 [ %v3, %entry ]
  %v8 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v9 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v10 = mul i32 %v8, %v9
  %v11 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v12 = add i32 %v10, %v11
  %v13 = icmp ult i32 %v12, %v7
  %v14 = xor i1 %v13, 1
  br i1 %v14, label %bb5, label %bb4
bb4:
  %v15 = zext i32 %v12 to i64
  %v16 = getelementptr inbounds i64, ptr %v5, i64 %v15
  %v17 = load i64, ptr %v16
  %v18 = getelementptr inbounds i64, ptr %v6, i64 %v15
  %v19 = load i64, ptr %v18
  %v20 = add i64 %v17, %v19
  %v21 = getelementptr inbounds i64, ptr %v4, i64 %v15
  store i64 %v20, ptr %v21
  br label %bb5
bb5:
  ret void
}

define void @lwe_negate(ptr %v0, ptr %v1, i32 %v2) {
entry:
  br label %bb0
bb0:
  %v3 = phi ptr [ %v0, %entry ]
  %v4 = phi ptr [ %v1, %entry ]
  %v5 = phi i32 [ %v2, %entry ]
  %v6 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v7 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v8 = mul i32 %v6, %v7
  %v9 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v10 = add i32 %v8, %v9
  %v11 = icmp ult i32 %v10, %v5
  %v12 = xor i1 %v11, 1
  br i1 %v12, label %bb5, label %bb4
bb4:
  %v13 = zext i32 %v10 to i64
  %v14 = getelementptr inbounds i64, ptr %v4, i64 %v13
  %v15 = load i64, ptr %v14
  %v16 = sub i64 0, %v15
  %v17 = getelementptr inbounds i64, ptr %v3, i64 %v13
  store i64 %v16, ptr %v17
  br label %bb5
bb5:
  ret void
}

define void @closest_representable_64(ptr %v0, ptr %v1, i32 %v2, i32 %v3, i32 %v4) {
entry:
  br label %bb0
bb0:
  %v5 = phi ptr [ %v0, %entry ]
  %v6 = phi ptr [ %v1, %entry ]
  %v7 = phi i32 [ %v2, %entry ]
  %v8 = phi i32 [ %v3, %entry ]
  %v9 = phi i32 [ %v4, %entry ]
  %v10 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v11 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v12 = mul i32 %v10, %v11
  %v13 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v14 = add i32 %v12, %v13
  %v15 = icmp ult i32 %v14, %v9
  %v16 = xor i1 %v15, 1
  br i1 %v16, label %bb5, label %bb4
bb4:
  %v17 = zext i32 %v14 to i64
  %v18 = getelementptr inbounds i64, ptr %v6, i64 %v17
  %v19 = load i64, ptr %v18
  %v20 = mul i32 %v8, %v7
  %v21 = zext i32 %v20 to i64
  %v22 = sub i64 64, %v21
  %v23 = sub i64 %v22, 1
  %v24 = and i64 %v23, 63
  %v25 = shl i64 1, %v24
  %v26 = and i64 %v21, 63
  %v27 = shl i64 1, %v26
  %v28 = sub i64 %v27, 1
  %v29 = add i64 %v19, %v25
  %v30 = add i64 %v23, 1
  %v31 = and i64 %v30, 63
  %v32 = lshr i64 %v29, %v31
  %v33 = and i64 %v32, %v28
  %v34 = and i64 %v22, 63
  %v35 = shl i64 %v33, %v34
  %v36 = getelementptr inbounds i64, ptr %v5, i64 %v17
  store i64 %v35, ptr %v36
  br label %bb5
bb5:
  ret void
}

define void @lwe_mult_cleartext(ptr %v0, ptr %v1, ptr %v2, i32 %v3, i32 %v4) {
entry:
  br label %bb0
bb0:
  %v5 = phi ptr [ %v0, %entry ]
  %v6 = phi ptr [ %v1, %entry ]
  %v7 = phi ptr [ %v2, %entry ]
  %v8 = phi i32 [ %v3, %entry ]
  %v9 = phi i32 [ %v4, %entry ]
  %v10 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v11 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v12 = mul i32 %v10, %v11
  %v13 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v14 = add i32 %v12, %v13
  %v15 = mul i32 %v8, %v9
  %v16 = icmp ult i32 %v14, %v15
  %v17 = xor i1 %v16, 1
  br i1 %v17, label %bb6, label %bb4
bb4:
  %v18 = zext i32 %v14 to i64
  %v19 = icmp eq i32 %v8, 0
  %v20 = xor i1 %v19, 1
  br i1 %v20, label %bb5, label %bb8
bb5:
  %v21 = udiv i32 %v14, %v8
  %v22 = zext i32 %v21 to i64
  %v23 = getelementptr inbounds i64, ptr %v6, i64 %v18
  %v24 = load i64, ptr %v23
  %v25 = getelementptr inbounds i64, ptr %v7, i64 %v22
  %v26 = load i64, ptr %v25
  %v27 = mul i64 %v24, %v26
  %v28 = getelementptr inbounds i64, ptr %v5, i64 %v18
  store i64 %v27, ptr %v28
  br label %bb7
bb6:
  br label %bb7
bb7:
  ret void
bb8:
  unreachable
}

define void @lwe_add_plaintext_scalar(ptr %v0, ptr %v1, i64 %v2, i32 %v3, i32 %v4) {
entry:
  br label %bb0
bb0:
  %v5 = phi ptr [ %v0, %entry ]
  %v6 = phi ptr [ %v1, %entry ]
  %v7 = phi i64 [ %v2, %entry ]
  %v8 = phi i32 [ %v3, %entry ]
  %v9 = phi i32 [ %v4, %entry ]
  %v10 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v11 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v12 = mul i32 %v10, %v11
  %v13 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v14 = add i32 %v12, %v13
  %v15 = mul i32 %v8, %v9
  %v16 = icmp ult i32 %v14, %v15
  %v17 = xor i1 %v16, 1
  br i1 %v17, label %bb9, label %bb4
bb4:
  %v18 = zext i32 %v14 to i64
  %v19 = icmp eq i32 %v8, 0
  %v20 = xor i1 %v19, 1
  br i1 %v20, label %bb5, label %bb11
bb5:
  %v21 = urem i32 %v14, %v8
  %v22 = getelementptr inbounds i64, ptr %v6, i64 %v18
  %v23 = load i64, ptr %v22
  %v24 = sub i32 %v8, 1
  %v25 = icmp eq i32 %v21, %v24
  %v26 = xor i1 %v25, 1
  br i1 %v26, label %bb7, label %bb6
bb6:
  %v27 = add i64 %v23, %v7
  %v28 = getelementptr inbounds i64, ptr %v5, i64 %v18
  store i64 %v27, ptr %v28
  br label %bb8
bb7:
  %v29 = getelementptr inbounds i64, ptr %v5, i64 %v18
  store i64 %v23, ptr %v29
  br label %bb8
bb8:
  br label %bb10
bb9:
  br label %bb10
bb10:
  ret void
bb11:
  unreachable
}

define void @lwe_add_inplace(ptr %v0, ptr %v1, i32 %v2) {
entry:
  br label %bb0
bb0:
  %v3 = phi ptr [ %v0, %entry ]
  %v4 = phi ptr [ %v1, %entry ]
  %v5 = phi i32 [ %v2, %entry ]
  %v6 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v7 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v8 = mul i32 %v6, %v7
  %v9 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v10 = add i32 %v8, %v9
  %v11 = icmp ult i32 %v10, %v5
  %v12 = xor i1 %v11, 1
  br i1 %v12, label %bb5, label %bb4
bb4:
  %v13 = zext i32 %v10 to i64
  %v14 = getelementptr inbounds i64, ptr %v3, i64 %v13
  %v15 = load i64, ptr %v14
  %v16 = getelementptr inbounds i64, ptr %v4, i64 %v13
  %v17 = load i64, ptr %v16
  %v18 = add i64 %v15, %v17
  store i64 %v18, ptr %v14
  br label %bb5
bb5:
  ret void
}

define void @lwe_add_plaintext_vector(ptr %v0, ptr %v1, ptr %v2, i32 %v3, i32 %v4) {
entry:
  br label %bb0
bb0:
  %v5 = phi ptr [ %v0, %entry ]
  %v6 = phi ptr [ %v1, %entry ]
  %v7 = phi ptr [ %v2, %entry ]
  %v8 = phi i32 [ %v3, %entry ]
  %v9 = phi i32 [ %v4, %entry ]
  %v10 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v11 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v12 = mul i32 %v10, %v11
  %v13 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb3
bb3:
  %v14 = add i32 %v12, %v13
  %v15 = mul i32 %v8, %v9
  %v16 = icmp ult i32 %v14, %v15
  %v17 = xor i1 %v16, 1
  br i1 %v17, label %bb9, label %bb4
bb4:
  %v18 = zext i32 %v14 to i64
  %v19 = icmp eq i32 %v8, 0
  %v20 = xor i1 %v19, 1
  br i1 %v20, label %bb5, label %bb11
bb5:
  %v21 = udiv i32 %v14, %v8
  %v22 = urem i32 %v14, %v8
  %v23 = getelementptr inbounds i64, ptr %v6, i64 %v18
  %v24 = load i64, ptr %v23
  %v25 = sub i32 %v8, 1
  %v26 = icmp eq i32 %v22, %v25
  %v27 = xor i1 %v26, 1
  br i1 %v27, label %bb7, label %bb6
bb6:
  %v28 = zext i32 %v21 to i64
  %v29 = getelementptr inbounds i64, ptr %v7, i64 %v28
  %v30 = load i64, ptr %v29
  %v31 = add i64 %v24, %v30
  %v32 = getelementptr inbounds i64, ptr %v5, i64 %v18
  store i64 %v31, ptr %v32
  br label %bb8
bb7:
  %v33 = getelementptr inbounds i64, ptr %v5, i64 %v18
  store i64 %v24, ptr %v33
  br label %bb8
bb8:
  br label %bb10
bb9:
  br label %bb10
bb10:
  ret void
bb11:
  unreachable
}

define void @glwe_sample_extract(ptr %v0, ptr %v1, ptr %v2, i32 %v3, i32 %v4, i32 %v5, i32 %v6) {
entry:
  br label %bb0
bb0:
  %v7 = phi ptr [ %v0, %entry ]
  %v8 = phi ptr [ %v1, %entry ]
  %v9 = phi ptr [ %v2, %entry ]
  %v10 = phi i32 [ %v3, %entry ]
  %v11 = phi i32 [ %v4, %entry ]
  %v12 = phi i32 [ %v5, %entry ]
  %v13 = phi i32 [ %v6, %entry ]
  %v14 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v15 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb2
bb2:
  %v16 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb3
bb3:
  %v17 = add i32 %v12, 1
  %v18 = mul i32 %v17, %v13
  %v19 = mul i32 %v12, %v13
  %v20 = add i32 %v19, 1
  %v21 = mul i32 %v14, %v20
  %v22 = zext i32 %v21 to i64
  %v23 = getelementptr inbounds i64, ptr %v7, i64 %v22
  %v24 = icmp eq i32 %v10, 0
  %v25 = xor i1 %v24, 1
  br i1 %v25, label %bb4, label %bb23
bb4:
  %v26 = udiv i32 %v14, %v10
  %v27 = mul i32 %v26, %v18
  %v28 = zext i32 %v27 to i64
  %v29 = getelementptr inbounds i64, ptr %v8, i64 %v28
  %v30 = zext i32 %v14 to i64
  %v31 = getelementptr inbounds i32, ptr %v9, i64 %v30
  %v32 = load i32, ptr %v31
  %v33 = icmp eq i32 %v11, 0
  %v34 = xor i1 %v33, 1
  br i1 %v34, label %bb5, label %bb24
bb5:
  %v35 = urem i32 %v32, %v11
  %v36 = icmp eq i32 %v15, 0
  br i1 %v36, label %bb6, label %bb7
bb6:
  %v37 = add i32 %v19, %v35
  %v38 = zext i32 %v37 to i64
  %v39 = getelementptr inbounds i64, ptr %v29, i64 %v38
  %v40 = load i64, ptr %v39
  %v41 = zext i32 %v19 to i64
  %v42 = getelementptr inbounds i64, ptr %v23, i64 %v41
  store i64 %v40, ptr %v42
  br label %bb7
bb7:
  br label %bb8
bb8:
  %v43 = phi i32 [ 0, %bb7 ], [ %v77, %bb21 ]
  %v44 = icmp ult i32 %v43, %v12
  %v45 = xor i1 %v44, 1
  br i1 %v45, label %bb22, label %bb9
bb9:
  %v46 = mul i32 %v43, %v13
  %v47 = zext i32 %v46 to i64
  %v48 = getelementptr inbounds i64, ptr %v29, i64 %v47
  %v49 = mul i32 %v43, %v13
  %v50 = zext i32 %v49 to i64
  %v51 = getelementptr inbounds i64, ptr %v23, i64 %v50
  br label %bb10
bb10:
  %v52 = phi i32 [ %v15, %bb9 ], [ %v76, %bb20 ]
  %v53 = icmp ult i32 %v52, %v13
  %v54 = xor i1 %v53, 1
  br i1 %v54, label %bb21, label %bb11
bb11:
  %v55 = sub i32 %v13, %v52
  %v56 = sub i32 %v55, 1
  %v57 = zext i32 %v56 to i64
  %v58 = getelementptr inbounds i64, ptr %v48, i64 %v57
  %v59 = load i64, ptr %v58
  %v60 = sub i32 %v13, %v35
  %v61 = icmp uge i32 %v52, %v60
  %v62 = xor i1 %v61, 1
  br i1 %v62, label %bb13, label %bb12
bb12:
  br label %bb14
bb13:
  %v63 = sub i64 0, %v59
  br label %bb14
bb14:
  %v64 = phi i64 [ %v59, %bb12 ], [ %v63, %bb13 ]
  %v65 = add i32 %v52, 1
  %v66 = add i32 %v65, %v35
  %v67 = icmp eq i32 %v66, %v13
  %v68 = xor i1 %v67, 1
  br i1 %v68, label %bb16, label %bb15
bb15:
  %v69 = sub i64 0, %v64
  store i64 %v69, ptr %v51
  br label %bb20
bb16:
  %v70 = icmp uge i32 %v66, %v13
  %v71 = xor i1 %v70, 1
  br i1 %v71, label %bb18, label %bb17
bb17:
  %v72 = sub i32 %v66, %v13
  br label %bb19
bb18:
  br label %bb19
bb19:
  %v73 = phi i32 [ %v72, %bb17 ], [ %v66, %bb18 ]
  %v74 = zext i32 %v73 to i64
  %v75 = getelementptr inbounds i64, ptr %v51, i64 %v74
  store i64 %v64, ptr %v75
  br label %bb20
bb20:
  %v76 = add i32 %v52, %v16
  br label %bb10
bb21:
  %v77 = add i32 %v43, 1
  br label %bb8
bb22:
  ret void
bb23:
  unreachable
bb24:
  unreachable
}

define void @pbs_sample_extract(ptr %v0, ptr %v1, ptr %v2, i32 %v3, i32 %v4, i32 %v5) {
entry:
  br label %bb0
bb0:
  %v6 = phi ptr [ %v0, %entry ]
  %v7 = phi ptr [ %v1, %entry ]
  %v8 = phi ptr [ %v2, %entry ]
  %v9 = phi i32 [ %v3, %entry ]
  %v10 = phi i32 [ %v4, %entry ]
  %v11 = phi i32 [ %v5, %entry ]
  %v12 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v13 = icmp uge i32 %v12, %v11
  %v14 = xor i1 %v13, 1
  br i1 %v14, label %bb3, label %bb2
bb2:
  br label %bb15
bb3:
  %v15 = zext i32 %v9 to i64
  %v16 = add i32 %v10, 1
  %v17 = zext i32 %v16 to i64
  %v18 = mul i32 %v10, %v9
  %v19 = add i32 %v18, 1
  %v20 = zext i32 %v19 to i64
  %v21 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb4
bb4:
  %v22 = zext i32 %v12 to i64
  %v23 = getelementptr inbounds i64, ptr %v7, i64 %v22
  %v24 = load i64, ptr %v23
  %v25 = bitcast i64 %v24 to i64
  %v26 = mul i64 %v25, %v20
  %v27 = getelementptr inbounds i64, ptr %v6, i64 %v26
  %v28 = mul i64 %v22, %v17
  %v29 = mul i64 %v28, %v15
  %v30 = getelementptr inbounds i64, ptr %v8, i64 %v29
  %v31 = icmp eq i32 %v21, 0
  br i1 %v31, label %bb5, label %bb6
bb5:
  %v32 = zext i32 %v10 to i64
  %v33 = mul i64 %v32, %v15
  %v34 = getelementptr inbounds i64, ptr %v30, i64 %v33
  %v35 = load i64, ptr %v34
  %v36 = zext i32 %v18 to i64
  %v37 = getelementptr inbounds i64, ptr %v27, i64 %v36
  store i64 %v35, ptr %v37
  br label %bb6
bb6:
  br label %bb7
bb7:
  %v38 = phi i32 [ %v21, %bb6 ], [ %v61, %bb13 ]
  %v39 = icmp ult i32 %v38, %v18
  %v40 = xor i1 %v39, 1
  br i1 %v40, label %bb14, label %bb8
bb8:
  %v41 = icmp eq i32 %v9, 0
  %v42 = xor i1 %v41, 1
  br i1 %v42, label %bb9, label %bb16
bb9:
  %v43 = udiv i32 %v38, %v9
  %v44 = urem i32 %v38, %v9
  %v45 = zext i32 %v43 to i64
  %v46 = mul i64 %v45, %v15
  %v47 = getelementptr inbounds i64, ptr %v30, i64 %v46
  %v48 = mul i32 %v43, %v9
  %v49 = add i32 %v48, %v44
  %v50 = zext i32 %v49 to i64
  %v51 = icmp eq i32 %v44, 0
  br i1 %v51, label %bb10, label %bb11
bb10:
  %v52 = load i64, ptr %v47
  %v53 = getelementptr inbounds i64, ptr %v27, i64 %v50
  store i64 %v52, ptr %v53
  br label %bb12
bb11:
  %v54 = sub i32 %v9, %v44
  %v55 = zext i32 %v54 to i64
  %v56 = getelementptr inbounds i64, ptr %v47, i64 %v55
  %v57 = load i64, ptr %v56
  %v58 = sub i64 0, %v57
  %v59 = getelementptr inbounds i64, ptr %v27, i64 %v50
  store i64 %v58, ptr %v59
  br label %bb12
bb12:
  %v60 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb13
bb13:
  %v61 = add i32 %v38, %v60
  br label %bb7
bb14:
  br label %bb15
bb15:
  ret void
bb16:
  unreachable
}

declare i32 @llvm.ctlz.i32(i32, i1)
declare double @__nv_floor(double)
declare double @__nv_round(double)
declare i64 @llvm.fptoui.sat.i64.f64(double)

define void @pbs_blind_rotate_step(ptr %v0, ptr %v1, ptr %v2, ptr %v3, ptr %v4, ptr %v5, i32 %v6, i32 %v7, i32 %v8, i32 %v9, i32 %v10, i32 %v11, i32 %v12) {
entry:
  br label %bb0
bb0:
  %v13 = phi ptr [ %v0, %entry ]
  %v14 = phi ptr [ %v1, %entry ]
  %v15 = phi ptr [ %v2, %entry ]
  %v16 = phi ptr [ %v3, %entry ]
  %v17 = phi ptr [ %v4, %entry ]
  %v18 = phi ptr [ %v5, %entry ]
  %v19 = phi i32 [ %v6, %entry ]
  %v20 = phi i32 [ %v7, %entry ]
  %v21 = phi i32 [ %v8, %entry ]
  %v22 = phi i32 [ %v9, %entry ]
  %v23 = phi i32 [ %v10, %entry ]
  %v24 = phi i32 [ %v11, %entry ]
  %v25 = phi i32 [ %v12, %entry ]
  %v26 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v27 = icmp uge i32 %v26, %v25
  %v28 = xor i1 %v27, 1
  br i1 %v28, label %bb3, label %bb2
bb2:
  br label %bb74
bb3:
  %v29 = zext i32 %v20 to i64
  %v30 = udiv i64 %v29, 2
  %v31 = add i32 %v19, 1
  %v32 = zext i32 %v31 to i64
  %v33 = add i32 %v21, 1
  %v34 = zext i32 %v33 to i64
  %v35 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb4
bb4:
  %v36 = zext i32 %v35 to i64
  %v37 = icmp ule i32 %v20, 4096
  %v38 = xor i1 %v37, 1
  br i1 %v38, label %bb76, label %bb75
bb5:
  %v39 = udiv i32 %v20, %v344
  %v40 = zext i32 %v39 to i64
  %v41 = udiv i32 %v344, 2
  %v42 = zext i32 %v41 to i64
  br label %bb6
bb6:
  %v44 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step, i64 %v29
  %v45 = addrspacecast ptr addrspace(3) %v44 to ptr
  %v46 = bitcast ptr %v45 to ptr
  %v47 = zext i32 %v26 to i64
  %v48 = getelementptr inbounds i64, ptr %v15, i64 %v47
  %v49 = load i64, ptr %v48
  %v50 = bitcast i64 %v49 to i64
  %v51 = mul i64 %v50, %v32
  %v52 = zext i32 %v24 to i64
  %v53 = add i64 %v51, %v52
  %v54 = getelementptr inbounds i64, ptr %v14, i64 %v53
  %v55 = load i64, ptr %v54
  %v56 = call i32 @llvm.ctlz.i32(i32 %v20, i1 0)
  br label %bb80
bb7:
  br label %bb74
bb8:
  %v57 = mul i64 %v47, %v34
  %v58 = mul i64 %v57, %v29
  %v59 = getelementptr inbounds i64, ptr %v13, i64 %v58
  %v60 = getelementptr inbounds double, ptr %v17, i64 %v58
  %v61 = mul i64 %v34, %v29
  br label %bb9
bb9:
  %v62 = phi i64 [ %v36, %bb8 ], [ %v66, %bb10 ]
  %v63 = icmp ult i64 %v62, %v61
  %v64 = xor i1 %v63, 1
  br i1 %v64, label %bb11, label %bb10
bb10:
  %v65 = getelementptr inbounds double, ptr %v60, i64 %v62
  store double 0.0, ptr %v65
  %v66 = add i64 %v62, %v40
  br label %bb9
bb11:
  call void @llvm.nvvm.barrier0() #0
  br label %bb12
bb12:
  %v68 = zext i32 %v23 to i64
  %v69 = mul i64 %v52, %v68
  %v70 = mul i64 %v69, %v34
  %v71 = mul i64 %v70, %v34
  %v72 = mul i64 %v71, %v29
  br label %bb13
bb13:
  %v73 = phi i32 [ 0, %bb12 ], [ %v286, %bb55 ]
  %v74 = icmp ult i32 %v73, %v33
  %v75 = xor i1 %v74, 1
  br i1 %v75, label %bb56, label %bb14
bb14:
  %v76 = zext i32 %v73 to i64
  %v77 = mul i64 %v76, %v29
  %v78 = getelementptr inbounds i64, ptr %v59, i64 %v77
  %v79 = trunc i64 %v36 to i32
  br label %bb15
bb15:
  %v80 = phi i32 [ %v79, %bb14 ], [ %v119, %bb32 ]
  %v81 = icmp ult i32 %v80, %v20
  %v82 = xor i1 %v81, 1
  br i1 %v82, label %bb33, label %bb16
bb16:
  %v83 = zext i32 %v80 to i64
  %v84 = zext i32 %v358 to i64
  %v85 = getelementptr inbounds i64, ptr %v78, i64 %v83
  %v86 = load i64, ptr %v85
  %v87 = icmp ult i64 %v84, %v29
  %v88 = xor i1 %v87, 1
  br i1 %v88, label %bb24, label %bb17
bb17:
  %v89 = icmp uge i64 %v83, %v84
  %v90 = xor i1 %v89, 1
  br i1 %v90, label %bb19, label %bb18
bb18:
  %v91 = sub i64 %v83, %v84
  br label %bb20
bb19:
  %v92 = add i64 %v83, %v29
  %v93 = sub i64 %v92, %v84
  br label %bb20
bb20:
  %v94 = phi i64 [ %v91, %bb18 ], [ %v93, %bb19 ]
  %v95 = getelementptr inbounds i64, ptr %v78, i64 %v94
  %v96 = load i64, ptr %v95
  %v97 = icmp ult i64 %v83, %v84
  %v98 = xor i1 %v97, 1
  br i1 %v98, label %bb22, label %bb21
bb21:
  %v99 = sub i64 0, %v96
  br label %bb23
bb22:
  br label %bb23
bb23:
  %v100 = phi i64 [ %v99, %bb21 ], [ %v96, %bb22 ]
  %v101 = sub i64 %v100, %v86
  br label %bb31
bb24:
  %v102 = sub i64 %v84, %v29
  %v103 = icmp uge i64 %v83, %v102
  %v104 = xor i1 %v103, 1
  br i1 %v104, label %bb26, label %bb25
bb25:
  %v105 = sub i64 %v83, %v102
  br label %bb27
bb26:
  %v106 = add i64 %v83, %v29
  %v107 = sub i64 %v106, %v102
  br label %bb27
bb27:
  %v108 = phi i64 [ %v105, %bb25 ], [ %v107, %bb26 ]
  %v109 = getelementptr inbounds i64, ptr %v78, i64 %v108
  %v110 = load i64, ptr %v109
  %v111 = icmp ult i64 %v83, %v102
  %v112 = xor i1 %v111, 1
  br i1 %v112, label %bb29, label %bb28
bb28:
  br label %bb30
bb29:
  %v113 = sub i64 0, %v110
  br label %bb30
bb30:
  %v114 = phi i64 [ %v110, %bb28 ], [ %v113, %bb29 ]
  %v115 = sub i64 %v114, %v86
  br label %bb31
bb31:
  %v116 = phi i64 [ %v101, %bb23 ], [ %v115, %bb30 ]
  %v117 = getelementptr inbounds i64, ptr %v46, i64 %v83
  store i64 %v116, ptr %v117
  %v118 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb32
bb32:
  %v119 = add i32 %v80, %v118
  br label %bb15
bb33:
  call void @llvm.nvvm.barrier0() #0
  br label %bb34
bb34:
  %v121 = trunc i64 %v36 to i32
  br label %bb35
bb35:
  %v122 = phi i32 [ %v121, %bb34 ], [ %v154, %bb37 ]
  %v123 = icmp ult i32 %v122, %v20
  %v124 = xor i1 %v123, 1
  br i1 %v124, label %bb38, label %bb36
bb36:
  %v125 = zext i32 %v122 to i64
  %v126 = getelementptr inbounds i64, ptr %v46, i64 %v125
  %v127 = load i64, ptr %v126
  %v128 = mul i32 %v23, %v22
  %v129 = zext i32 %v128 to i64
  %v130 = sub i64 64, %v129
  %v131 = sub i64 %v130, 1
  %v132 = and i64 %v131, 63
  %v133 = lshr i64 %v127, %v132
  %v134 = and i64 %v133, 1
  %v135 = add i64 %v133, 1
  %v136 = zext i32 1 to i64
  %v137 = and i64 %v136, 63
  %v138 = lshr i64 %v135, %v137
  %v139 = and i64 %v130, 63
  %v140 = lshr i64 18446744073709551615, %v139
  %v141 = and i64 %v138, %v140
  %v142 = sub i64 %v129, 1
  %v143 = and i64 %v142, 63
  %v144 = shl i64 %v134, %v143
  %v145 = sub i64 %v141, 1
  %v146 = or i64 %v145, %v144
  %v147 = and i64 %v146, %v141
  %v148 = and i64 %v142, 63
  %v149 = lshr i64 %v147, %v148
  %v150 = and i64 %v129, 63
  %v151 = shl i64 %v149, %v150
  %v152 = sub i64 %v141, %v151
  store i64 %v152, ptr %v126
  %v153 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb37
bb37:
  %v154 = add i32 %v122, %v153
  br label %bb35
bb38:
  call void @llvm.nvvm.barrier0() #0
  br label %bb39
bb39:
  br label %bb40
bb40:
  %v156 = phi i32 [ 0, %bb39 ], [ %v285, %bb54 ]
  %v157 = icmp ult i32 %v156, %v23
  %v158 = xor i1 %v157, 1
  br i1 %v158, label %bb55, label %bb41
bb41:
  br label %bb42
bb42:
  %v159 = phi i64 [ %v36, %bb41 ], [ %v217, %bb43 ]
  %v160 = icmp ult i64 %v159, %v30
  %v161 = xor i1 %v160, 1
  br i1 %v161, label %bb44, label %bb43
bb43:
  %v162 = add i64 %v159, %v30
  %v163 = getelementptr inbounds i64, ptr %v46, i64 %v159
  %v164 = load i64, ptr %v163
  %v165 = zext i32 %v22 to i64
  %v166 = and i64 %v165, 63
  %v167 = shl i64 1, %v166
  %v168 = sub i64 %v167, 1
  %v169 = and i64 %v164, %v168
  %v170 = bitcast i64 %v164 to i64
  %v171 = zext i32 %v22 to i64
  %v172 = and i64 %v171, 63
  %v173 = ashr i64 %v170, %v172
  %v174 = bitcast i64 %v173 to i64
  %v175 = sub i64 %v169, 1
  %v176 = or i64 %v175, %v174
  %v177 = and i64 %v176, %v169
  %v178 = sub i32 %v22, 1
  %v179 = zext i32 %v178 to i64
  %v180 = and i64 %v179, 63
  %v181 = lshr i64 %v177, %v180
  %v182 = add i64 %v174, %v181
  %v183 = zext i32 %v22 to i64
  %v184 = and i64 %v183, 63
  %v185 = shl i64 %v181, %v184
  %v186 = sub i64 %v169, %v185
  %v187 = bitcast i64 %v186 to i64
  store i64 %v182, ptr %v163
  %v188 = getelementptr inbounds i64, ptr %v46, i64 %v162
  %v189 = load i64, ptr %v188
  %v190 = and i64 %v189, %v168
  %v191 = bitcast i64 %v189 to i64
  %v192 = zext i32 %v22 to i64
  %v193 = and i64 %v192, 63
  %v194 = ashr i64 %v191, %v193
  %v195 = bitcast i64 %v194 to i64
  %v196 = sub i64 %v190, 1
  %v197 = or i64 %v196, %v195
  %v198 = and i64 %v197, %v190
  %v199 = zext i32 %v178 to i64
  %v200 = and i64 %v199, 63
  %v201 = lshr i64 %v198, %v200
  %v202 = add i64 %v195, %v201
  %v203 = zext i32 %v22 to i64
  %v204 = and i64 %v203, 63
  %v205 = shl i64 %v201, %v204
  %v206 = sub i64 %v190, %v205
  %v207 = bitcast i64 %v206 to i64
  store i64 %v202, ptr %v188
  %v208 = mul i64 %v159, 2
  %v209 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step, i64 %v208
  %v210 = addrspacecast ptr addrspace(3) %v209 to ptr
  %v211 = sitofp i64 %v187 to double
  store double %v211, ptr %v210
  %v212 = mul i64 %v159, 2
  %v213 = add i64 %v212, 1
  %v214 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step, i64 %v213
  %v215 = addrspacecast ptr addrspace(3) %v214 to ptr
  %v216 = sitofp i64 %v207 to double
  store double %v216, ptr %v215
  %v217 = add i64 %v159, %v40
  br label %bb42
bb44:
  call void @llvm.nvvm.barrier0() #0
  br label %bb45
bb45:
  %v219 = addrspacecast ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step to ptr
  call void @tfhe_cuda_oxide__fft__nsmfft_forward(ptr %v219, ptr %v18, i32 %v20)
  br label %bb46
bb46:
  call void @llvm.nvvm.barrier0() #0
  br label %bb47
bb47:
  %v222 = sub i32 %v23, 1
  %v223 = sub i32 %v222, %v156
  %v224 = zext i32 %v223 to i64
  %v225 = mul i64 %v224, %v34
  %v226 = mul i64 %v225, %v34
  %v227 = mul i64 %v226, %v29
  %v228 = add i64 %v72, %v227
  %v229 = zext i32 %v73 to i64
  %v230 = mul i64 %v229, %v34
  %v231 = mul i64 %v230, %v29
  %v232 = add i64 %v228, %v231
  br label %bb48
bb48:
  %v233 = phi i32 [ 0, %bb47 ], [ %v283, %bb52 ]
  %v234 = icmp ult i32 %v233, %v33
  %v235 = xor i1 %v234, 1
  br i1 %v235, label %bb53, label %bb49
bb49:
  %v236 = zext i32 %v233 to i64
  %v237 = mul i64 %v236, %v29
  %v238 = add i64 %v232, %v237
  %v239 = getelementptr inbounds double, ptr %v16, i64 %v238
  %v240 = zext i32 %v233 to i64
  %v241 = mul i64 %v240, %v29
  %v242 = getelementptr inbounds double, ptr %v60, i64 %v241
  br label %bb50
bb50:
  %v243 = phi i64 [ %v36, %bb49 ], [ %v282, %bb51 ]
  %v244 = icmp ult i64 %v243, %v30
  %v245 = xor i1 %v244, 1
  br i1 %v245, label %bb52, label %bb51
bb51:
  %v246 = mul i64 %v243, 2
  %v247 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step, i64 %v246
  %v248 = addrspacecast ptr addrspace(3) %v247 to ptr
  %v249 = load double, ptr %v248
  %v250 = mul i64 %v243, 2
  %v251 = add i64 %v250, 1
  %v252 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step, i64 %v251
  %v253 = addrspacecast ptr addrspace(3) %v252 to ptr
  %v254 = load double, ptr %v253
  %v255 = mul i64 %v243, 2
  %v256 = getelementptr inbounds double, ptr %v239, i64 %v255
  %v257 = load double, ptr %v256
  %v258 = mul i64 %v243, 2
  %v259 = add i64 %v258, 1
  %v260 = getelementptr inbounds double, ptr %v239, i64 %v259
  %v261 = load double, ptr %v260
  %v262 = fmul double %v249, %v257
  %v263 = fmul double %v254, %v261
  %v264 = fsub double %v262, %v263
  %v265 = fmul double %v249, %v261
  %v266 = fmul double %v254, %v257
  %v267 = fadd double %v265, %v266
  %v268 = mul i64 %v243, 2
  %v269 = getelementptr inbounds double, ptr %v242, i64 %v268
  %v270 = load double, ptr %v269
  %v271 = mul i64 %v243, 2
  %v272 = add i64 %v271, 1
  %v273 = getelementptr inbounds double, ptr %v242, i64 %v272
  %v274 = load double, ptr %v273
  %v275 = mul i64 %v243, 2
  %v276 = getelementptr inbounds double, ptr %v242, i64 %v275
  %v277 = fadd double %v270, %v264
  store double %v277, ptr %v276
  %v278 = mul i64 %v243, 2
  %v279 = add i64 %v278, 1
  %v280 = getelementptr inbounds double, ptr %v242, i64 %v279
  %v281 = fadd double %v274, %v267
  store double %v281, ptr %v280
  %v282 = add i64 %v243, %v40
  br label %bb50
bb52:
  %v283 = add i32 %v233, 1
  br label %bb48
bb53:
  call void @llvm.nvvm.barrier0() #0
  br label %bb54
bb54:
  %v285 = add i32 %v156, 1
  br label %bb40
bb55:
  %v286 = add i32 %v73, 1
  br label %bb13
bb56:
  br label %bb57
bb57:
  %v287 = phi i32 [ 0, %bb56 ], [ %v341, %bb71 ]
  %v288 = icmp ult i32 %v287, %v33
  %v289 = xor i1 %v288, 1
  br i1 %v289, label %bb72, label %bb58
bb58:
  %v290 = zext i32 %v287 to i64
  %v291 = mul i64 %v290, %v29
  %v292 = getelementptr inbounds double, ptr %v60, i64 %v291
  %v293 = zext i32 %v287 to i64
  %v294 = mul i64 %v293, %v29
  %v295 = getelementptr inbounds i64, ptr %v59, i64 %v294
  br label %bb59
bb59:
  %v296 = phi i64 [ %v36, %bb58 ], [ %v313, %bb60 ]
  %v297 = icmp ult i64 %v296, %v30
  %v298 = xor i1 %v297, 1
  br i1 %v298, label %bb61, label %bb60
bb60:
  %v299 = mul i64 %v296, 2
  %v300 = getelementptr inbounds double, ptr %v292, i64 %v299
  %v301 = load double, ptr %v300
  %v302 = mul i64 %v296, 2
  %v303 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step, i64 %v302
  %v304 = addrspacecast ptr addrspace(3) %v303 to ptr
  store double %v301, ptr %v304
  %v305 = mul i64 %v296, 2
  %v306 = add i64 %v305, 1
  %v307 = getelementptr inbounds double, ptr %v292, i64 %v306
  %v308 = load double, ptr %v307
  %v309 = mul i64 %v296, 2
  %v310 = add i64 %v309, 1
  %v311 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step, i64 %v310
  %v312 = addrspacecast ptr addrspace(3) %v311 to ptr
  store double %v308, ptr %v312
  %v313 = add i64 %v296, %v40
  br label %bb59
bb61:
  call void @llvm.nvvm.barrier0() #0
  br label %bb62
bb62:
  %v315 = addrspacecast ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step to ptr
  call void @tfhe_cuda_oxide__fft__nsmfft_inverse(ptr %v315, ptr %v18, i32 %v20)
  br label %bb63
bb63:
  call void @llvm.nvvm.barrier0() #0
  br label %bb64
bb64:
  br label %bb65
bb65:
  %v318 = phi i64 [ %v36, %bb64 ], [ %v380, %bb88 ]
  %v319 = icmp ult i64 %v318, %v30
  %v320 = xor i1 %v319, 1
  br i1 %v320, label %bb67, label %bb66
bb66:
  %v321 = mul i64 %v318, 2
  %v322 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step, i64 %v321
  %v323 = addrspacecast ptr addrspace(3) %v322 to ptr
  %v324 = load double, ptr %v323
  %v325 = mul i64 %v318, 2
  %v326 = add i64 %v325, 1
  %v327 = getelementptr inbounds double, ptr addrspace(3) @__dynamic_smem_pbs_blind_rotate_step, i64 %v326
  %v328 = addrspacecast ptr addrspace(3) %v327 to ptr
  %v329 = load double, ptr %v328
  %v330 = call double @__nv_floor(double %v324)
  br label %bb84
bb67:
  call void @llvm.nvvm.barrier0() #0
  br label %bb68
bb68:
  br label %bb69
bb69:
  %v332 = phi i64 [ %v36, %bb68 ], [ %v340, %bb70 ]
  %v333 = icmp ult i64 %v332, %v30
  %v334 = xor i1 %v333, 1
  br i1 %v334, label %bb71, label %bb70
bb70:
  %v335 = mul i64 %v332, 2
  %v336 = getelementptr inbounds double, ptr %v292, i64 %v335
  store double 0.0, ptr %v336
  %v337 = mul i64 %v332, 2
  %v338 = add i64 %v337, 1
  %v339 = getelementptr inbounds double, ptr %v292, i64 %v338
  store double 0.0, ptr %v339
  %v340 = add i64 %v332, %v40
  br label %bb69
bb71:
  %v341 = add i32 %v287, 1
  br label %bb57
bb72:
  call void @llvm.nvvm.barrier0() #0
  br label %bb73
bb73:
  br label %bb74
bb74:
  ret void
bb75:
  br label %bb79
bb76:
  %v343 = icmp eq i32 %v20, 8192
  br i1 %v343, label %bb77, label %bb78
bb77:
  br label %bb79
bb78:
  br label %bb79
bb79:
  %v344 = phi i32 [ 4, %bb75 ], [ 8, %bb77 ], [ 16, %bb78 ]
  %v345 = icmp eq i32 %v344, 0
  %v346 = xor i1 %v345, 1
  br i1 %v346, label %bb5, label %bb91
bb80:
  %v347 = sub i32 31, %v56
  %v348 = add i32 %v347, 1
  %v349 = sub i32 64, %v348
  %v350 = sub i32 %v349, 1
  %v351 = zext i32 %v350 to i64
  %v352 = and i64 %v351, 63
  %v353 = shl i64 1, %v352
  %v354 = add i64 %v55, %v353
  %v355 = zext i32 %v349 to i64
  %v356 = and i64 %v355, 63
  %v357 = lshr i64 %v354, %v356
  %v358 = trunc i64 %v357 to i32
  %v359 = icmp eq i32 %v358, 0
  br i1 %v359, label %bb7, label %bb8
bb81:
  br label %bb83
bb82:
  %v360 = call i64 @llvm.fptoui.sat.i64.f64(double %v365)
  br label %bb83
bb83:
  %v361 = phi i64 [ 0, %bb81 ], [ %v360, %bb82 ]
  %v362 = call double @__nv_floor(double %v329)
  br label %bb89
bb84:
  %v363 = fsub double %v324, %v330
  %v364 = fmul double %v363, 18446744073709552000.0
  %v365 = call double @__nv_round(double %v364)
  br label %bb85
bb85:
  %v366 = fcmp oge double %v365, 18446744073709552000.0
  %v367 = xor i1 %v366, 1
  br i1 %v367, label %bb82, label %bb81
bb86:
  br label %bb88
bb87:
  %v368 = call i64 @llvm.fptoui.sat.i64.f64(double %v383)
  br label %bb88
bb88:
  %v369 = phi i64 [ 0, %bb86 ], [ %v368, %bb87 ]
  %v370 = getelementptr inbounds i64, ptr %v295, i64 %v318
  %v371 = load i64, ptr %v370
  %v372 = add i64 %v371, %v361
  %v373 = getelementptr inbounds i64, ptr %v295, i64 %v318
  store i64 %v372, ptr %v373
  %v374 = add i64 %v318, %v30
  %v375 = getelementptr inbounds i64, ptr %v295, i64 %v374
  %v376 = load i64, ptr %v375
  %v377 = add i64 %v376, %v369
  %v378 = add i64 %v318, %v30
  %v379 = getelementptr inbounds i64, ptr %v295, i64 %v378
  store i64 %v377, ptr %v379
  %v380 = add i64 %v318, %v40
  br label %bb65
bb89:
  %v381 = fsub double %v329, %v362
  %v382 = fmul double %v381, 18446744073709552000.0
  %v383 = call double @__nv_round(double %v382)
  br label %bb90
bb90:
  %v384 = fcmp oge double %v383, 18446744073709552000.0
  %v385 = xor i1 %v384, 1
  br i1 %v385, label %bb87, label %bb86
bb91:
  unreachable
}

define void @pbs_init_accumulator(ptr %v0, ptr %v1, ptr %v2, ptr %v3, ptr %v4, i32 %v5, i32 %v6, i32 %v7, i32 %v8) {
entry:
  br label %bb0
bb0:
  %v9 = phi ptr [ %v0, %entry ]
  %v10 = phi ptr [ %v1, %entry ]
  %v11 = phi ptr [ %v2, %entry ]
  %v12 = phi ptr [ %v3, %entry ]
  %v13 = phi ptr [ %v4, %entry ]
  %v14 = phi i32 [ %v5, %entry ]
  %v15 = phi i32 [ %v6, %entry ]
  %v16 = phi i32 [ %v7, %entry ]
  %v17 = phi i32 [ %v8, %entry ]
  %v18 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  br label %bb1
bb1:
  %v19 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  br label %bb2
bb2:
  %v20 = icmp uge i32 %v18, %v17
  %v21 = xor i1 %v20, 1
  br i1 %v21, label %bb4, label %bb3
bb3:
  br label %bb21
bb4:
  %v22 = zext i32 %v15 to i64
  %v23 = add i32 %v14, 1
  %v24 = zext i32 %v23 to i64
  %v25 = add i32 %v16, 1
  %v26 = zext i32 %v25 to i64
  %v27 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb5
bb5:
  %v28 = zext i32 %v18 to i64
  %v29 = getelementptr inbounds i64, ptr %v13, i64 %v28
  %v30 = load i64, ptr %v29
  %v31 = bitcast i64 %v30 to i64
  %v32 = mul i64 %v31, %v24
  %v33 = zext i32 %v14 to i64
  %v34 = add i64 %v32, %v33
  %v35 = getelementptr inbounds i64, ptr %v12, i64 %v34
  %v36 = load i64, ptr %v35
  %v37 = call i32 @llvm.ctlz.i32(i32 %v15, i1 0)
  br label %bb22
bb6:
  %v38 = phi i32 [ %v69, %bb19 ], [ %v27, %bb22 ]
  %v39 = icmp ult i32 %v38, %v15
  %v40 = xor i1 %v39, 1
  br i1 %v40, label %bb20, label %bb7
bb7:
  %v41 = zext i32 %v38 to i64
  %v42 = zext i32 %v81 to i64
  %v43 = icmp ult i64 %v42, %v22
  %v44 = xor i1 %v43, 1
  br i1 %v44, label %bb13, label %bb8
bb8:
  %v45 = add i64 %v41, %v42
  %v46 = icmp eq i64 %v22, 0
  %v47 = xor i1 %v46, 1
  br i1 %v47, label %bb9, label %bb23
bb9:
  %v48 = urem i64 %v45, %v22
  %v49 = getelementptr inbounds i64, ptr %v90, i64 %v48
  %v50 = load i64, ptr %v49
  %v51 = icmp ult i64 %v45, %v22
  %v52 = xor i1 %v51, 1
  br i1 %v52, label %bb11, label %bb10
bb10:
  br label %bb12
bb11:
  %v53 = sub i64 0, %v50
  br label %bb12
bb12:
  %v54 = phi i64 [ %v50, %bb10 ], [ %v53, %bb11 ]
  %v55 = getelementptr inbounds i64, ptr %v94, i64 %v41
  store i64 %v54, ptr %v55
  br label %bb18
bb13:
  %v56 = sub i64 %v42, %v22
  %v57 = add i64 %v41, %v56
  %v58 = icmp eq i64 %v22, 0
  %v59 = xor i1 %v58, 1
  br i1 %v59, label %bb14, label %bb24
bb14:
  %v60 = urem i64 %v57, %v22
  %v61 = getelementptr inbounds i64, ptr %v90, i64 %v60
  %v62 = load i64, ptr %v61
  %v63 = icmp ult i64 %v57, %v22
  %v64 = xor i1 %v63, 1
  br i1 %v64, label %bb16, label %bb15
bb15:
  %v65 = sub i64 0, %v62
  br label %bb17
bb16:
  br label %bb17
bb17:
  %v66 = phi i64 [ %v65, %bb15 ], [ %v62, %bb16 ]
  %v67 = getelementptr inbounds i64, ptr %v94, i64 %v41
  store i64 %v66, ptr %v67
  br label %bb18
bb18:
  %v68 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb19
bb19:
  %v69 = add i32 %v38, %v68
  br label %bb6
bb20:
  br label %bb21
bb21:
  ret void
bb22:
  %v70 = sub i32 31, %v37
  %v71 = add i32 %v70, 1
  %v72 = sub i32 64, %v71
  %v73 = sub i32 %v72, 1
  %v74 = zext i32 %v73 to i64
  %v75 = and i64 %v74, 63
  %v76 = shl i64 1, %v75
  %v77 = add i64 %v36, %v76
  %v78 = zext i32 %v72 to i64
  %v79 = and i64 %v78, 63
  %v80 = lshr i64 %v77, %v79
  %v81 = trunc i64 %v80 to i32
  %v82 = getelementptr inbounds i64, ptr %v11, i64 %v28
  %v83 = load i64, ptr %v82
  %v84 = bitcast i64 %v83 to i64
  %v85 = mul i64 %v84, %v26
  %v86 = mul i64 %v85, %v22
  %v87 = getelementptr inbounds i64, ptr %v10, i64 %v86
  %v88 = zext i32 %v19 to i64
  %v89 = mul i64 %v88, %v22
  %v90 = getelementptr inbounds i64, ptr %v87, i64 %v89
  %v91 = mul i64 %v28, %v26
  %v92 = mul i64 %v91, %v22
  %v93 = add i64 %v92, %v89
  %v94 = getelementptr inbounds i64, ptr %v9, i64 %v93
  br label %bb6
bb23:
  unreachable
bb24:
  unreachable
}

define void @tfhe_cuda_oxide__fft__nsmfft_forward(ptr %v0, ptr %v1, i32 %v2) {
entry:
  br label %bb0
bb0:
  %v3 = phi ptr [ %v0, %entry ]
  %v4 = phi ptr [ %v1, %entry ]
  %v5 = phi i32 [ %v2, %entry ]
  %v6 = alloca [4 x double]
  %v7 = alloca [4 x double]
  %v8 = alloca [4 x double]
  %v9 = alloca [4 x double]
  %v10 = icmp ule i32 %v5, 4096
  %v11 = xor i1 %v10, 1
  br i1 %v11, label %bb119, label %bb118
bb1:
  %v12 = udiv i32 %v377, %v378
  %v13 = zext i32 %v12 to i64
  %v14 = call i32 @llvm.ctlz.i32(i32 %v377, i1 0)
  br label %bb123
bb2:
  %v15 = zext i32 %v386 to i64
  %v16 = insertvalue [4 x double] undef, double 0.0, 0
  %v17 = insertvalue [4 x double] %v16, double 0.0, 1
  %v18 = insertvalue [4 x double] %v17, double 0.0, 2
  %v19 = insertvalue [4 x double] %v18, double 0.0, 3
  store [4 x double] %v19, ptr %v6
  %v20 = insertvalue [4 x double] undef, double 0.0, 0
  %v21 = insertvalue [4 x double] %v20, double 0.0, 1
  %v22 = insertvalue [4 x double] %v21, double 0.0, 2
  %v23 = insertvalue [4 x double] %v22, double 0.0, 3
  store [4 x double] %v23, ptr %v7
  %v24 = insertvalue [4 x double] undef, double 0.0, 0
  %v25 = insertvalue [4 x double] %v24, double 0.0, 1
  %v26 = insertvalue [4 x double] %v25, double 0.0, 2
  %v27 = insertvalue [4 x double] %v26, double 0.0, 3
  store [4 x double] %v27, ptr %v8
  %v28 = insertvalue [4 x double] undef, double 0.0, 0
  %v29 = insertvalue [4 x double] %v28, double 0.0, 1
  %v30 = insertvalue [4 x double] %v29, double 0.0, 2
  %v31 = insertvalue [4 x double] %v30, double 0.0, 3
  store [4 x double] %v31, ptr %v9
  br label %bb3
bb3:
  %v32 = phi i64 [ %v15, %bb2 ], [ %v60, %bb8 ]
  %v33 = phi i64 [ 0, %bb2 ], [ %v61, %bb8 ]
  %v34 = icmp ult i64 %v33, %v380
  %v35 = xor i1 %v34, 1
  br i1 %v35, label %bb9, label %bb4
bb4:
  %v36 = mul i64 %v32, 2
  %v37 = getelementptr inbounds double, ptr %v3, i64 %v36
  %v38 = load double, ptr %v37
  %v39 = icmp ult i64 %v33, 4
  br i1 %v39, label %bb5, label %bb124
bb5:
  %v40 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v33
  store double %v38, ptr %v40
  %v41 = mul i64 %v32, 2
  %v42 = add i64 %v41, 1
  %v43 = getelementptr inbounds double, ptr %v3, i64 %v42
  %v44 = load double, ptr %v43
  %v45 = icmp ult i64 %v33, 4
  br i1 %v45, label %bb6, label %bb125
bb6:
  %v46 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v33
  store double %v44, ptr %v46
  %v47 = add i64 %v32, %v385
  %v48 = mul i64 %v47, 2
  %v49 = getelementptr inbounds double, ptr %v3, i64 %v48
  %v50 = load double, ptr %v49
  %v51 = icmp ult i64 %v33, 4
  br i1 %v51, label %bb7, label %bb126
bb7:
  %v52 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v33
  store double %v50, ptr %v52
  %v53 = add i64 %v32, %v385
  %v54 = mul i64 %v53, 2
  %v55 = add i64 %v54, 1
  %v56 = getelementptr inbounds double, ptr %v3, i64 %v55
  %v57 = load double, ptr %v56
  %v58 = icmp ult i64 %v33, 4
  br i1 %v58, label %bb8, label %bb127
bb8:
  %v59 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v33
  store double %v57, ptr %v59
  %v60 = add i64 %v32, %v13
  %v61 = add i64 %v33, 1
  br label %bb3
bb9:
  br label %bb10
bb10:
  %v62 = phi i64 [ 0, %bb9 ], [ %v107, %bb23 ]
  %v63 = icmp ult i64 %v62, %v380
  %v64 = xor i1 %v63, 1
  br i1 %v64, label %bb24, label %bb11
bb11:
  %v65 = icmp ult i64 %v62, 4
  br i1 %v65, label %bb12, label %bb128
bb12:
  %v66 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v62
  %v67 = load double, ptr %v66
  %v68 = fmul double %v67, 0.7071067811865475
  %v69 = icmp ult i64 %v62, 4
  br i1 %v69, label %bb13, label %bb129
bb13:
  %v70 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v62
  %v71 = load double, ptr %v70
  %v72 = fmul double %v71, 0.7071067811865475
  %v73 = fsub double %v68, %v72
  %v74 = icmp ult i64 %v62, 4
  br i1 %v74, label %bb14, label %bb130
bb14:
  %v75 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v62
  %v76 = load double, ptr %v75
  %v77 = fmul double %v76, 0.7071067811865475
  %v78 = icmp ult i64 %v62, 4
  br i1 %v78, label %bb15, label %bb131
bb15:
  %v79 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v62
  %v80 = load double, ptr %v79
  %v81 = fmul double %v80, 0.7071067811865475
  %v82 = fadd double %v77, %v81
  %v83 = icmp ult i64 %v62, 4
  br i1 %v83, label %bb16, label %bb132
bb16:
  %v84 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v62
  %v85 = load double, ptr %v84
  %v86 = icmp ult i64 %v62, 4
  br i1 %v86, label %bb17, label %bb133
bb17:
  %v87 = fsub double %v85, %v73
  %v88 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v62
  store double %v87, ptr %v88
  %v89 = icmp ult i64 %v62, 4
  br i1 %v89, label %bb18, label %bb134
bb18:
  %v90 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v62
  %v91 = load double, ptr %v90
  %v92 = icmp ult i64 %v62, 4
  br i1 %v92, label %bb19, label %bb135
bb19:
  %v93 = fsub double %v91, %v82
  %v94 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v62
  store double %v93, ptr %v94
  %v95 = icmp ult i64 %v62, 4
  br i1 %v95, label %bb20, label %bb136
bb20:
  %v96 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v62
  %v97 = load double, ptr %v96
  %v98 = icmp ult i64 %v62, 4
  br i1 %v98, label %bb21, label %bb137
bb21:
  %v99 = fadd double %v97, %v73
  %v100 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v62
  store double %v99, ptr %v100
  %v101 = icmp ult i64 %v62, 4
  br i1 %v101, label %bb22, label %bb138
bb22:
  %v102 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v62
  %v103 = load double, ptr %v102
  %v104 = icmp ult i64 %v62, 4
  br i1 %v104, label %bb23, label %bb139
bb23:
  %v105 = fadd double %v103, %v82
  %v106 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v62
  store double %v105, ptr %v106
  %v107 = add i64 %v62, 1
  br label %bb10
bb24:
  %v108 = icmp ugt i32 %v383, 5
  %v109 = xor i1 %v108, 1
  br i1 %v109, label %bb67, label %bb25
bb25:
  %v110 = sub i32 %v383, 1
  br label %bb26
bb26:
  %v111 = phi i64 [ 1, %bb25 ], [ %v125, %bb64 ]
  %v112 = phi i32 [ %v110, %bb25 ], [ %v236, %bb64 ]
  %v113 = icmp uge i32 %v112, 5
  %v114 = xor i1 %v113, 1
  br i1 %v114, label %bb65, label %bb27
bb27:
  %v115 = sub i32 %v112, 1
  %v116 = zext i32 %v115 to i64
  %v117 = and i64 %v116, 63
  %v118 = shl i64 1, %v117
  %v119 = zext i32 %v112 to i64
  %v120 = and i64 %v119, 63
  %v121 = shl i64 1, %v120
  %v122 = sub i64 %v121, 1
  %v123 = zext i32 1 to i64
  %v124 = and i64 %v123, 63
  %v125 = shl i64 %v111, %v124
  call void @llvm.nvvm.barrier0() #0
  br label %bb28
bb28:
  br label %bb29
bb29:
  %v127 = phi i64 [ %v15, %bb28 ], [ %v156, %bb37 ]
  %v128 = phi i64 [ 0, %bb28 ], [ %v157, %bb37 ]
  %v129 = icmp ult i64 %v128, %v380
  %v130 = xor i1 %v129, 1
  br i1 %v130, label %bb38, label %bb30
bb30:
  %v131 = and i64 %v127, %v122
  %v132 = icmp ult i64 %v131, %v118
  %v133 = xor i1 %v132, 1
  br i1 %v133, label %bb34, label %bb31
bb31:
  %v134 = icmp ult i64 %v128, 4
  br i1 %v134, label %bb32, label %bb140
bb32:
  %v135 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v128
  %v136 = load double, ptr %v135
  %v137 = mul i64 %v127, 2
  %v138 = getelementptr inbounds double, ptr %v3, i64 %v137
  store double %v136, ptr %v138
  %v139 = icmp ult i64 %v128, 4
  br i1 %v139, label %bb33, label %bb141
bb33:
  %v140 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v128
  %v141 = load double, ptr %v140
  %v142 = mul i64 %v127, 2
  %v143 = add i64 %v142, 1
  %v144 = getelementptr inbounds double, ptr %v3, i64 %v143
  store double %v141, ptr %v144
  br label %bb37
bb34:
  %v145 = icmp ult i64 %v128, 4
  br i1 %v145, label %bb35, label %bb142
bb35:
  %v146 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v128
  %v147 = load double, ptr %v146
  %v148 = mul i64 %v127, 2
  %v149 = getelementptr inbounds double, ptr %v3, i64 %v148
  store double %v147, ptr %v149
  %v150 = icmp ult i64 %v128, 4
  br i1 %v150, label %bb36, label %bb143
bb36:
  %v151 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v128
  %v152 = load double, ptr %v151
  %v153 = mul i64 %v127, 2
  %v154 = add i64 %v153, 1
  %v155 = getelementptr inbounds double, ptr %v3, i64 %v154
  store double %v152, ptr %v155
  br label %bb37
bb37:
  %v156 = add i64 %v127, %v13
  %v157 = add i64 %v128, 1
  br label %bb29
bb38:
  call void @llvm.nvvm.barrier0() #0
  br label %bb39
bb39:
  br label %bb40
bb40:
  %v159 = phi i64 [ %v15, %bb39 ], [ %v233, %bb61 ]
  %v160 = phi i64 [ 0, %bb39 ], [ %v234, %bb61 ]
  %v161 = icmp ult i64 %v160, %v380
  %v162 = xor i1 %v161, 1
  br i1 %v162, label %bb62, label %bb41
bb41:
  %v163 = and i64 %v159, %v122
  %v164 = xor i64 %v159, %v118
  %v165 = mul i64 %v164, 2
  %v166 = getelementptr inbounds double, ptr %v3, i64 %v165
  %v167 = load double, ptr %v166
  %v168 = add i64 %v165, 1
  %v169 = getelementptr inbounds double, ptr %v3, i64 %v168
  %v170 = load double, ptr %v169
  %v171 = icmp ult i64 %v163, %v118
  %v172 = xor i1 %v171, 1
  br i1 %v172, label %bb45, label %bb42
bb42:
  %v173 = icmp ult i64 %v160, 4
  br i1 %v173, label %bb43, label %bb144
bb43:
  %v174 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v160
  store double %v167, ptr %v174
  %v175 = icmp ult i64 %v160, 4
  br i1 %v175, label %bb44, label %bb145
bb44:
  %v176 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v160
  store double %v170, ptr %v176
  br label %bb48
bb45:
  %v177 = icmp ult i64 %v160, 4
  br i1 %v177, label %bb46, label %bb146
bb46:
  %v178 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v160
  store double %v167, ptr %v178
  %v179 = icmp ult i64 %v160, 4
  br i1 %v179, label %bb47, label %bb147
bb47:
  %v180 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v160
  store double %v170, ptr %v180
  br label %bb48
bb48:
  %v181 = icmp eq i64 %v118, 0
  %v182 = xor i1 %v181, 1
  br i1 %v182, label %bb49, label %bb148
bb49:
  %v183 = udiv i64 %v159, %v118
  %v184 = add i64 %v183, %v125
  %v185 = mul i64 %v184, 2
  %v186 = getelementptr inbounds double, ptr %v4, i64 %v185
  %v187 = load double, ptr %v186
  %v188 = add i64 %v185, 1
  %v189 = getelementptr inbounds double, ptr %v4, i64 %v188
  %v190 = load double, ptr %v189
  %v191 = icmp ult i64 %v160, 4
  br i1 %v191, label %bb50, label %bb149
bb50:
  %v192 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v160
  %v193 = load double, ptr %v192
  %v194 = fmul double %v187, %v193
  %v195 = icmp ult i64 %v160, 4
  br i1 %v195, label %bb51, label %bb150
bb51:
  %v196 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v160
  %v197 = load double, ptr %v196
  %v198 = fmul double %v190, %v197
  %v199 = fsub double %v194, %v198
  %v200 = icmp ult i64 %v160, 4
  br i1 %v200, label %bb52, label %bb151
bb52:
  %v201 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v160
  %v202 = load double, ptr %v201
  %v203 = fmul double %v187, %v202
  %v204 = icmp ult i64 %v160, 4
  br i1 %v204, label %bb53, label %bb152
bb53:
  %v205 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v160
  %v206 = load double, ptr %v205
  %v207 = fmul double %v190, %v206
  %v208 = fadd double %v203, %v207
  %v209 = icmp ult i64 %v160, 4
  br i1 %v209, label %bb54, label %bb153
bb54:
  %v210 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v160
  %v211 = load double, ptr %v210
  %v212 = icmp ult i64 %v160, 4
  br i1 %v212, label %bb55, label %bb154
bb55:
  %v213 = fsub double %v211, %v199
  %v214 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v160
  store double %v213, ptr %v214
  %v215 = icmp ult i64 %v160, 4
  br i1 %v215, label %bb56, label %bb155
bb56:
  %v216 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v160
  %v217 = load double, ptr %v216
  %v218 = icmp ult i64 %v160, 4
  br i1 %v218, label %bb57, label %bb156
bb57:
  %v219 = fsub double %v217, %v208
  %v220 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v160
  store double %v219, ptr %v220
  %v221 = icmp ult i64 %v160, 4
  br i1 %v221, label %bb58, label %bb157
bb58:
  %v222 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v160
  %v223 = load double, ptr %v222
  %v224 = icmp ult i64 %v160, 4
  br i1 %v224, label %bb59, label %bb158
bb59:
  %v225 = fadd double %v223, %v199
  %v226 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v160
  store double %v225, ptr %v226
  %v227 = icmp ult i64 %v160, 4
  br i1 %v227, label %bb60, label %bb159
bb60:
  %v228 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v160
  %v229 = load double, ptr %v228
  %v230 = icmp ult i64 %v160, 4
  br i1 %v230, label %bb61, label %bb160
bb61:
  %v231 = fadd double %v229, %v208
  %v232 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v160
  store double %v231, ptr %v232
  %v233 = add i64 %v159, %v13
  %v234 = add i64 %v160, 1
  br label %bb40
bb62:
  %v235 = icmp eq i32 %v112, 5
  br i1 %v235, label %bb63, label %bb64
bb63:
  br label %bb66
bb64:
  %v236 = sub i32 %v112, 1
  br label %bb26
bb65:
  br label %bb66
bb66:
  %v237 = phi i64 [ %v125, %bb63 ], [ %v111, %bb65 ]
  br label %bb67
bb67:
  %v238 = phi i64 [ 1, %bb24 ], [ %v237, %bb66 ]
  %v239 = xor i1 %v108, 1
  br i1 %v239, label %bb69, label %bb68
bb68:
  br label %bb70
bb69:
  %v240 = sub i32 %v383, 1
  br label %bb70
bb70:
  %v241 = phi i32 [ 4, %bb68 ], [ %v240, %bb69 ]
  br label %bb71
bb71:
  %v242 = phi i64 [ %v238, %bb70 ], [ %v255, %bb107 ]
  %v243 = phi i32 [ %v241, %bb70 ], [ %v343, %bb107 ]
  %v244 = icmp eq i32 %v243, 0
  br i1 %v244, label %bb72, label %bb73
bb72:
  br label %bb108
bb73:
  %v245 = sub i32 %v243, 1
  %v246 = and i32 %v245, 31
  %v247 = shl i32 1, %v246
  %v248 = zext i32 %v247 to i64
  %v249 = zext i32 %v243 to i64
  %v250 = and i64 %v249, 63
  %v251 = shl i64 1, %v250
  %v252 = sub i64 %v251, 1
  %v253 = zext i32 1 to i64
  %v254 = and i64 %v253, 63
  %v255 = shl i64 %v242, %v254
  br label %bb74
bb74:
  %v256 = phi i64 [ %v15, %bb73 ], [ %v340, %bb104 ]
  %v257 = phi i64 [ 0, %bb73 ], [ %v341, %bb104 ]
  %v258 = icmp ult i64 %v257, %v380
  %v259 = xor i1 %v258, 1
  br i1 %v259, label %bb105, label %bb75
bb75:
  %v260 = and i64 %v256, %v252
  %v261 = icmp ult i64 %v260, %v248
  %v262 = xor i1 %v261, 1
  br i1 %v262, label %bb79, label %bb76
bb76:
  %v263 = icmp ult i64 %v257, 4
  br i1 %v263, label %bb77, label %bb161
bb77:
  %v264 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v257
  %v265 = load double, ptr %v264
  %v266 = icmp ult i64 %v257, 4
  br i1 %v266, label %bb78, label %bb162
bb78:
  %v267 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v257
  %v268 = load double, ptr %v267
  br label %bb82
bb79:
  %v269 = icmp ult i64 %v257, 4
  br i1 %v269, label %bb80, label %bb163
bb80:
  %v270 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v257
  %v271 = load double, ptr %v270
  %v272 = icmp ult i64 %v257, 4
  br i1 %v272, label %bb81, label %bb164
bb81:
  %v273 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v257
  %v274 = load double, ptr %v273
  br label %bb82
bb82:
  %v275 = phi double [ %v265, %bb78 ], [ %v271, %bb81 ]
  %v276 = phi double [ %v268, %bb78 ], [ %v274, %bb81 ]
  %v277 = call double @tfhe_cuda_oxide__fft__shfl_xor_f64(double %v275, i32 %v247)
  br label %bb83
bb83:
  %v278 = call double @tfhe_cuda_oxide__fft__shfl_xor_f64(double %v276, i32 %v247)
  br label %bb84
bb84:
  %v279 = xor i1 %v261, 1
  br i1 %v279, label %bb88, label %bb85
bb85:
  %v280 = icmp ult i64 %v257, 4
  br i1 %v280, label %bb86, label %bb165
bb86:
  %v281 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v257
  store double %v277, ptr %v281
  %v282 = icmp ult i64 %v257, 4
  br i1 %v282, label %bb87, label %bb166
bb87:
  %v283 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v257
  store double %v278, ptr %v283
  br label %bb91
bb88:
  %v284 = icmp ult i64 %v257, 4
  br i1 %v284, label %bb89, label %bb167
bb89:
  %v285 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v257
  store double %v277, ptr %v285
  %v286 = icmp ult i64 %v257, 4
  br i1 %v286, label %bb90, label %bb168
bb90:
  %v287 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v257
  store double %v278, ptr %v287
  br label %bb91
bb91:
  %v288 = icmp eq i64 %v248, 0
  %v289 = xor i1 %v288, 1
  br i1 %v289, label %bb92, label %bb169
bb92:
  %v290 = udiv i64 %v256, %v248
  %v291 = add i64 %v290, %v255
  %v292 = mul i64 %v291, 2
  %v293 = getelementptr inbounds double, ptr %v4, i64 %v292
  %v294 = load double, ptr %v293
  %v295 = add i64 %v292, 1
  %v296 = getelementptr inbounds double, ptr %v4, i64 %v295
  %v297 = load double, ptr %v296
  %v298 = icmp ult i64 %v257, 4
  br i1 %v298, label %bb93, label %bb170
bb93:
  %v299 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v257
  %v300 = load double, ptr %v299
  %v301 = fmul double %v294, %v300
  %v302 = icmp ult i64 %v257, 4
  br i1 %v302, label %bb94, label %bb171
bb94:
  %v303 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v257
  %v304 = load double, ptr %v303
  %v305 = fmul double %v297, %v304
  %v306 = fsub double %v301, %v305
  %v307 = icmp ult i64 %v257, 4
  br i1 %v307, label %bb95, label %bb172
bb95:
  %v308 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v257
  %v309 = load double, ptr %v308
  %v310 = fmul double %v294, %v309
  %v311 = icmp ult i64 %v257, 4
  br i1 %v311, label %bb96, label %bb173
bb96:
  %v312 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v257
  %v313 = load double, ptr %v312
  %v314 = fmul double %v297, %v313
  %v315 = fadd double %v310, %v314
  %v316 = icmp ult i64 %v257, 4
  br i1 %v316, label %bb97, label %bb174
bb97:
  %v317 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v257
  %v318 = load double, ptr %v317
  %v319 = icmp ult i64 %v257, 4
  br i1 %v319, label %bb98, label %bb175
bb98:
  %v320 = fsub double %v318, %v306
  %v321 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v257
  store double %v320, ptr %v321
  %v322 = icmp ult i64 %v257, 4
  br i1 %v322, label %bb99, label %bb176
bb99:
  %v323 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v257
  %v324 = load double, ptr %v323
  %v325 = icmp ult i64 %v257, 4
  br i1 %v325, label %bb100, label %bb177
bb100:
  %v326 = fsub double %v324, %v315
  %v327 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v257
  store double %v326, ptr %v327
  %v328 = icmp ult i64 %v257, 4
  br i1 %v328, label %bb101, label %bb178
bb101:
  %v329 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v257
  %v330 = load double, ptr %v329
  %v331 = icmp ult i64 %v257, 4
  br i1 %v331, label %bb102, label %bb179
bb102:
  %v332 = fadd double %v330, %v306
  %v333 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v257
  store double %v332, ptr %v333
  %v334 = icmp ult i64 %v257, 4
  br i1 %v334, label %bb103, label %bb180
bb103:
  %v335 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v257
  %v336 = load double, ptr %v335
  %v337 = icmp ult i64 %v257, 4
  br i1 %v337, label %bb104, label %bb181
bb104:
  %v338 = fadd double %v336, %v315
  %v339 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v257
  store double %v338, ptr %v339
  %v340 = add i64 %v256, %v13
  %v341 = add i64 %v257, 1
  br label %bb74
bb105:
  %v342 = icmp eq i32 %v243, 1
  br i1 %v342, label %bb106, label %bb107
bb106:
  br label %bb108
bb107:
  %v343 = sub i32 %v243, 1
  br label %bb71
bb108:
  call void @llvm.nvvm.barrier0() #0
  br label %bb109
bb109:
  br label %bb110
bb110:
  %v345 = phi i64 [ %v15, %bb109 ], [ %v372, %bb115 ]
  %v346 = phi i64 [ 0, %bb109 ], [ %v373, %bb115 ]
  %v347 = icmp ult i64 %v346, %v380
  %v348 = xor i1 %v347, 1
  br i1 %v348, label %bb116, label %bb111
bb111:
  %v349 = icmp ult i64 %v346, 4
  br i1 %v349, label %bb112, label %bb182
bb112:
  %v350 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v346
  %v351 = load double, ptr %v350
  %v352 = mul i64 %v345, 4
  %v353 = getelementptr inbounds double, ptr %v3, i64 %v352
  store double %v351, ptr %v353
  %v354 = icmp ult i64 %v346, 4
  br i1 %v354, label %bb113, label %bb183
bb113:
  %v355 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v346
  %v356 = load double, ptr %v355
  %v357 = mul i64 %v345, 4
  %v358 = add i64 %v357, 1
  %v359 = getelementptr inbounds double, ptr %v3, i64 %v358
  store double %v356, ptr %v359
  %v360 = icmp ult i64 %v346, 4
  br i1 %v360, label %bb114, label %bb184
bb114:
  %v361 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v346
  %v362 = load double, ptr %v361
  %v363 = mul i64 %v345, 4
  %v364 = add i64 %v363, 2
  %v365 = getelementptr inbounds double, ptr %v3, i64 %v364
  store double %v362, ptr %v365
  %v366 = icmp ult i64 %v346, 4
  br i1 %v366, label %bb115, label %bb185
bb115:
  %v367 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v346
  %v368 = load double, ptr %v367
  %v369 = mul i64 %v345, 4
  %v370 = add i64 %v369, 3
  %v371 = getelementptr inbounds double, ptr %v3, i64 %v370
  store double %v368, ptr %v371
  %v372 = add i64 %v345, %v13
  %v373 = add i64 %v346, 1
  br label %bb110
bb116:
  call void @llvm.nvvm.barrier0() #0
  br label %bb117
bb117:
  ret void
bb118:
  br label %bb122
bb119:
  %v375 = icmp eq i32 %v5, 8192
  br i1 %v375, label %bb120, label %bb121
bb120:
  br label %bb122
bb121:
  br label %bb122
bb122:
  %v376 = phi i32 [ 4, %bb118 ], [ 8, %bb120 ], [ 16, %bb121 ]
  %v377 = udiv i32 %v5, 2
  %v378 = udiv i32 %v376, 2
  %v379 = udiv i32 %v378, 2
  %v380 = zext i32 %v379 to i64
  %v381 = icmp eq i32 %v378, 0
  %v382 = xor i1 %v381, 1
  br i1 %v382, label %bb1, label %bb186
bb123:
  %v383 = sub i32 31, %v14
  %v384 = udiv i32 %v377, 2
  %v385 = zext i32 %v384 to i64
  %v386 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb2
bb124:
  unreachable
bb125:
  unreachable
bb126:
  unreachable
bb127:
  unreachable
bb128:
  unreachable
bb129:
  unreachable
bb130:
  unreachable
bb131:
  unreachable
bb132:
  unreachable
bb133:
  unreachable
bb134:
  unreachable
bb135:
  unreachable
bb136:
  unreachable
bb137:
  unreachable
bb138:
  unreachable
bb139:
  unreachable
bb140:
  unreachable
bb141:
  unreachable
bb142:
  unreachable
bb143:
  unreachable
bb144:
  unreachable
bb145:
  unreachable
bb146:
  unreachable
bb147:
  unreachable
bb148:
  unreachable
bb149:
  unreachable
bb150:
  unreachable
bb151:
  unreachable
bb152:
  unreachable
bb153:
  unreachable
bb154:
  unreachable
bb155:
  unreachable
bb156:
  unreachable
bb157:
  unreachable
bb158:
  unreachable
bb159:
  unreachable
bb160:
  unreachable
bb161:
  unreachable
bb162:
  unreachable
bb163:
  unreachable
bb164:
  unreachable
bb165:
  unreachable
bb166:
  unreachable
bb167:
  unreachable
bb168:
  unreachable
bb169:
  unreachable
bb170:
  unreachable
bb171:
  unreachable
bb172:
  unreachable
bb173:
  unreachable
bb174:
  unreachable
bb175:
  unreachable
bb176:
  unreachable
bb177:
  unreachable
bb178:
  unreachable
bb179:
  unreachable
bb180:
  unreachable
bb181:
  unreachable
bb182:
  unreachable
bb183:
  unreachable
bb184:
  unreachable
bb185:
  unreachable
bb186:
  unreachable
}

define void @tfhe_cuda_oxide__fft__pack_u64_to_complex(ptr %v0, ptr %v1, i32 %v2) {
entry:
  br label %bb0
bb0:
  %v3 = phi ptr [ %v0, %entry ]
  %v4 = phi ptr [ %v1, %entry ]
  %v5 = phi i32 [ %v2, %entry ]
  %v6 = udiv i32 %v5, 2
  %v7 = zext i32 %v6 to i64
  %v8 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb1
bb1:
  %v9 = zext i32 %v8 to i64
  %v10 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  br label %bb2
bb2:
  %v11 = zext i32 %v10 to i64
  br label %bb3
bb3:
  %v12 = phi i64 [ %v9, %bb2 ], [ %v31, %bb4 ]
  %v13 = icmp ult i64 %v12, %v7
  %v14 = xor i1 %v13, 1
  br i1 %v14, label %bb5, label %bb4
bb4:
  %v15 = getelementptr inbounds i64, ptr %v4, i64 %v12
  %v16 = load i64, ptr %v15
  %v17 = add i64 %v12, %v7
  %v18 = getelementptr inbounds i64, ptr %v4, i64 %v17
  %v19 = load i64, ptr %v18
  %v20 = bitcast i64 %v16 to i64
  %v21 = sitofp i64 %v20 to double
  %v22 = mul i64 %v12, 2
  %v23 = getelementptr inbounds double, ptr %v3, i64 %v22
  %v24 = fdiv double %v21, 18446744073709552000.0
  store double %v24, ptr %v23
  %v25 = bitcast i64 %v19 to i64
  %v26 = sitofp i64 %v25 to double
  %v27 = mul i64 %v12, 2
  %v28 = add i64 %v27, 1
  %v29 = getelementptr inbounds double, ptr %v3, i64 %v28
  %v30 = fdiv double %v26, 18446744073709552000.0
  store double %v30, ptr %v29
  %v31 = add i64 %v12, %v11
  br label %bb3
bb5:
  ret void
}

define void @tfhe_cuda_oxide__fft__nsmfft_inverse(ptr %v0, ptr %v1, i32 %v2) {
entry:
  br label %bb0
bb0:
  %v3 = phi ptr [ %v0, %entry ]
  %v4 = phi ptr [ %v1, %entry ]
  %v5 = phi i32 [ %v2, %entry ]
  %v6 = alloca [4 x double]
  %v7 = alloca [4 x double]
  %v8 = alloca [4 x double]
  %v9 = alloca [4 x double]
  %v10 = icmp ule i32 %v5, 4096
  %v11 = xor i1 %v10, 1
  br i1 %v11, label %bb118, label %bb117
bb1:
  %v12 = udiv i32 %v389, %v390
  %v13 = zext i32 %v12 to i64
  %v14 = call i32 @llvm.ctlz.i32(i32 %v389, i1 0)
  br label %bb122
bb2:
  %v15 = zext i32 %v399 to i64
  %v16 = insertvalue [4 x double] undef, double 0.0, 0
  %v17 = insertvalue [4 x double] %v16, double 0.0, 1
  %v18 = insertvalue [4 x double] %v17, double 0.0, 2
  %v19 = insertvalue [4 x double] %v18, double 0.0, 3
  store [4 x double] %v19, ptr %v6
  %v20 = insertvalue [4 x double] undef, double 0.0, 0
  %v21 = insertvalue [4 x double] %v20, double 0.0, 1
  %v22 = insertvalue [4 x double] %v21, double 0.0, 2
  %v23 = insertvalue [4 x double] %v22, double 0.0, 3
  store [4 x double] %v23, ptr %v7
  %v24 = insertvalue [4 x double] undef, double 0.0, 0
  %v25 = insertvalue [4 x double] %v24, double 0.0, 1
  %v26 = insertvalue [4 x double] %v25, double 0.0, 2
  %v27 = insertvalue [4 x double] %v26, double 0.0, 3
  store [4 x double] %v27, ptr %v8
  %v28 = insertvalue [4 x double] undef, double 0.0, 0
  %v29 = insertvalue [4 x double] %v28, double 0.0, 1
  %v30 = insertvalue [4 x double] %v29, double 0.0, 2
  %v31 = insertvalue [4 x double] %v30, double 0.0, 3
  store [4 x double] %v31, ptr %v9
  br label %bb3
bb3:
  %v32 = phi i64 [ %v15, %bb2 ], [ %v63, %bb8 ]
  %v33 = phi i64 [ 0, %bb2 ], [ %v64, %bb8 ]
  %v34 = icmp ult i64 %v33, %v392
  %v35 = xor i1 %v34, 1
  br i1 %v35, label %bb9, label %bb4
bb4:
  %v36 = mul i64 %v32, 4
  %v37 = getelementptr inbounds double, ptr %v3, i64 %v36
  %v38 = load double, ptr %v37
  %v39 = icmp ult i64 %v33, 4
  br i1 %v39, label %bb5, label %bb123
bb5:
  %v40 = fdiv double %v38, %v398
  %v41 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v33
  store double %v40, ptr %v41
  %v42 = mul i64 %v32, 4
  %v43 = add i64 %v42, 1
  %v44 = getelementptr inbounds double, ptr %v3, i64 %v43
  %v45 = load double, ptr %v44
  %v46 = icmp ult i64 %v33, 4
  br i1 %v46, label %bb6, label %bb124
bb6:
  %v47 = fdiv double %v45, %v398
  %v48 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v33
  store double %v47, ptr %v48
  %v49 = mul i64 %v32, 4
  %v50 = add i64 %v49, 2
  %v51 = getelementptr inbounds double, ptr %v3, i64 %v50
  %v52 = load double, ptr %v51
  %v53 = icmp ult i64 %v33, 4
  br i1 %v53, label %bb7, label %bb125
bb7:
  %v54 = fdiv double %v52, %v398
  %v55 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v33
  store double %v54, ptr %v55
  %v56 = mul i64 %v32, 4
  %v57 = add i64 %v56, 3
  %v58 = getelementptr inbounds double, ptr %v3, i64 %v57
  %v59 = load double, ptr %v58
  %v60 = icmp ult i64 %v33, 4
  br i1 %v60, label %bb8, label %bb126
bb8:
  %v61 = fdiv double %v59, %v398
  %v62 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v33
  store double %v61, ptr %v62
  %v63 = add i64 %v32, %v13
  %v64 = add i64 %v33, 1
  br label %bb3
bb9:
  %v65 = zext i32 %v389 to i64
  %v66 = icmp ugt i32 %v395, 5
  %v67 = xor i1 %v66, 1
  br i1 %v67, label %bb11, label %bb10
bb10:
  br label %bb12
bb11:
  %v68 = sub i32 %v395, 1
  br label %bb12
bb12:
  %v69 = phi i32 [ 4, %bb10 ], [ %v68, %bb11 ]
  br label %bb13
bb13:
  %v70 = phi i64 [ %v65, %bb12 ], [ %v84, %bb50 ]
  %v71 = phi i32 [ 1, %bb12 ], [ %v179, %bb50 ]
  %v72 = icmp ule i32 %v71, %v69
  %v73 = xor i1 %v72, 1
  br i1 %v73, label %bb51, label %bb14
bb14:
  %v74 = sub i32 %v71, 1
  %v75 = and i32 %v74, 31
  %v76 = shl i32 1, %v75
  %v77 = zext i32 %v76 to i64
  %v78 = zext i32 %v71 to i64
  %v79 = and i64 %v78, 63
  %v80 = shl i64 1, %v79
  %v81 = sub i64 %v80, 1
  %v82 = zext i32 1 to i64
  %v83 = and i64 %v82, 63
  %v84 = lshr i64 %v70, %v83
  br label %bb15
bb15:
  %v85 = phi i64 [ %v15, %bb14 ], [ %v142, %bb29 ]
  %v86 = phi i64 [ 0, %bb14 ], [ %v143, %bb29 ]
  %v87 = icmp ult i64 %v86, %v392
  %v88 = xor i1 %v87, 1
  br i1 %v88, label %bb30, label %bb16
bb16:
  %v89 = icmp ult i64 %v86, 4
  br i1 %v89, label %bb17, label %bb127
bb17:
  %v90 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v86
  %v91 = load double, ptr %v90
  %v92 = icmp ult i64 %v86, 4
  br i1 %v92, label %bb18, label %bb128
bb18:
  %v93 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v86
  %v94 = load double, ptr %v93
  %v95 = fsub double %v91, %v94
  %v96 = icmp ult i64 %v86, 4
  br i1 %v96, label %bb19, label %bb129
bb19:
  %v97 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v86
  %v98 = load double, ptr %v97
  %v99 = icmp ult i64 %v86, 4
  br i1 %v99, label %bb20, label %bb130
bb20:
  %v100 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v86
  %v101 = load double, ptr %v100
  %v102 = fsub double %v98, %v101
  %v103 = icmp ult i64 %v86, 4
  br i1 %v103, label %bb21, label %bb131
bb21:
  %v104 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v86
  %v105 = load double, ptr %v104
  %v106 = icmp ult i64 %v86, 4
  br i1 %v106, label %bb22, label %bb132
bb22:
  %v107 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v86
  %v108 = load double, ptr %v107
  %v109 = icmp ult i64 %v86, 4
  br i1 %v109, label %bb23, label %bb133
bb23:
  %v110 = fadd double %v105, %v108
  %v111 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v86
  store double %v110, ptr %v111
  %v112 = icmp ult i64 %v86, 4
  br i1 %v112, label %bb24, label %bb134
bb24:
  %v113 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v86
  %v114 = load double, ptr %v113
  %v115 = icmp ult i64 %v86, 4
  br i1 %v115, label %bb25, label %bb135
bb25:
  %v116 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v86
  %v117 = load double, ptr %v116
  %v118 = icmp ult i64 %v86, 4
  br i1 %v118, label %bb26, label %bb136
bb26:
  %v119 = fadd double %v114, %v117
  %v120 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v86
  store double %v119, ptr %v120
  %v121 = icmp eq i64 %v77, 0
  %v122 = xor i1 %v121, 1
  br i1 %v122, label %bb27, label %bb137
bb27:
  %v123 = udiv i64 %v85, %v77
  %v124 = add i64 %v123, %v84
  %v125 = mul i64 %v124, 2
  %v126 = getelementptr inbounds double, ptr %v4, i64 %v125
  %v127 = load double, ptr %v126
  %v128 = add i64 %v125, 1
  %v129 = getelementptr inbounds double, ptr %v4, i64 %v128
  %v130 = load double, ptr %v129
  %v131 = fmul double %v95, %v127
  %v132 = fmul double %v102, %v130
  %v133 = icmp ult i64 %v86, 4
  br i1 %v133, label %bb28, label %bb138
bb28:
  %v134 = fadd double %v131, %v132
  %v135 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v86
  store double %v134, ptr %v135
  %v136 = fneg double %v95
  %v137 = fmul double %v136, %v130
  %v138 = fmul double %v102, %v127
  %v139 = icmp ult i64 %v86, 4
  br i1 %v139, label %bb29, label %bb139
bb29:
  %v140 = fadd double %v137, %v138
  %v141 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v86
  store double %v140, ptr %v141
  %v142 = add i64 %v85, %v13
  %v143 = add i64 %v86, 1
  br label %bb15
bb30:
  br label %bb31
bb31:
  %v144 = phi i64 [ %v15, %bb30 ], [ %v177, %bb49 ]
  %v145 = phi i64 [ 0, %bb30 ], [ %v178, %bb49 ]
  %v146 = icmp ult i64 %v145, %v392
  %v147 = xor i1 %v146, 1
  br i1 %v147, label %bb50, label %bb32
bb32:
  %v148 = and i64 %v144, %v81
  %v149 = icmp ult i64 %v148, %v77
  %v150 = xor i1 %v149, 1
  br i1 %v150, label %bb36, label %bb33
bb33:
  %v151 = icmp ult i64 %v145, 4
  br i1 %v151, label %bb34, label %bb140
bb34:
  %v152 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v145
  %v153 = load double, ptr %v152
  %v154 = icmp ult i64 %v145, 4
  br i1 %v154, label %bb35, label %bb141
bb35:
  %v155 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v145
  %v156 = load double, ptr %v155
  br label %bb39
bb36:
  %v157 = icmp ult i64 %v145, 4
  br i1 %v157, label %bb37, label %bb142
bb37:
  %v158 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v145
  %v159 = load double, ptr %v158
  %v160 = icmp ult i64 %v145, 4
  br i1 %v160, label %bb38, label %bb143
bb38:
  %v161 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v145
  %v162 = load double, ptr %v161
  br label %bb39
bb39:
  %v163 = phi double [ %v153, %bb35 ], [ %v159, %bb38 ]
  %v164 = phi double [ %v156, %bb35 ], [ %v162, %bb38 ]
  %v165 = call double @tfhe_cuda_oxide__fft__shfl_xor_f64(double %v163, i32 %v76)
  br label %bb40
bb40:
  %v166 = call double @tfhe_cuda_oxide__fft__shfl_xor_f64(double %v164, i32 %v76)
  br label %bb41
bb41:
  %v167 = xor i1 %v149, 1
  br i1 %v167, label %bb42, label %bb45
bb42:
  %v168 = icmp ult i64 %v145, 4
  br i1 %v168, label %bb43, label %bb144
bb43:
  %v169 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v145
  store double %v165, ptr %v169
  %v170 = icmp ult i64 %v145, 4
  br i1 %v170, label %bb44, label %bb145
bb44:
  %v171 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v145
  store double %v166, ptr %v171
  br label %bb45
bb45:
  %v172 = xor i1 %v149, 1
  br i1 %v172, label %bb49, label %bb46
bb46:
  %v173 = icmp ult i64 %v145, 4
  br i1 %v173, label %bb47, label %bb146
bb47:
  %v174 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v145
  store double %v165, ptr %v174
  %v175 = icmp ult i64 %v145, 4
  br i1 %v175, label %bb48, label %bb147
bb48:
  %v176 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v145
  store double %v166, ptr %v176
  br label %bb49
bb49:
  %v177 = add i64 %v144, %v13
  %v178 = add i64 %v145, 1
  br label %bb31
bb50:
  %v179 = add i32 %v71, 1
  br label %bb13
bb51:
  %v180 = xor i1 %v66, 1
  br i1 %v180, label %bb92, label %bb52
bb52:
  br label %bb53
bb53:
  %v181 = phi i64 [ %v70, %bb52 ], [ %v196, %bb90 ]
  %v182 = phi i32 [ 5, %bb52 ], [ %v308, %bb90 ]
  %v183 = sub i32 %v395, 1
  %v184 = icmp ule i32 %v182, %v183
  %v185 = xor i1 %v184, 1
  br i1 %v185, label %bb91, label %bb54
bb54:
  %v186 = sub i32 %v182, 1
  %v187 = zext i32 %v186 to i64
  %v188 = and i64 %v187, 63
  %v189 = shl i64 1, %v188
  %v190 = zext i32 %v182 to i64
  %v191 = and i64 %v190, 63
  %v192 = shl i64 1, %v191
  %v193 = sub i64 %v192, 1
  %v194 = zext i32 1 to i64
  %v195 = and i64 %v194, 63
  %v196 = lshr i64 %v181, %v195
  call void @llvm.nvvm.barrier0() #0
  br label %bb55
bb55:
  br label %bb56
bb56:
  %v198 = phi i64 [ %v15, %bb55 ], [ %v280, %bb77 ]
  %v199 = phi i64 [ 0, %bb55 ], [ %v281, %bb77 ]
  %v200 = icmp ult i64 %v199, %v392
  %v201 = xor i1 %v200, 1
  br i1 %v201, label %bb78, label %bb57
bb57:
  %v202 = icmp ult i64 %v199, 4
  br i1 %v202, label %bb58, label %bb148
bb58:
  %v203 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v199
  %v204 = load double, ptr %v203
  %v205 = icmp ult i64 %v199, 4
  br i1 %v205, label %bb59, label %bb149
bb59:
  %v206 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v199
  %v207 = load double, ptr %v206
  %v208 = fsub double %v204, %v207
  %v209 = icmp ult i64 %v199, 4
  br i1 %v209, label %bb60, label %bb150
bb60:
  %v210 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v199
  %v211 = load double, ptr %v210
  %v212 = icmp ult i64 %v199, 4
  br i1 %v212, label %bb61, label %bb151
bb61:
  %v213 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v199
  %v214 = load double, ptr %v213
  %v215 = fsub double %v211, %v214
  %v216 = icmp ult i64 %v199, 4
  br i1 %v216, label %bb62, label %bb152
bb62:
  %v217 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v199
  %v218 = load double, ptr %v217
  %v219 = icmp ult i64 %v199, 4
  br i1 %v219, label %bb63, label %bb153
bb63:
  %v220 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v199
  %v221 = load double, ptr %v220
  %v222 = icmp ult i64 %v199, 4
  br i1 %v222, label %bb64, label %bb154
bb64:
  %v223 = fadd double %v218, %v221
  %v224 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v199
  store double %v223, ptr %v224
  %v225 = icmp ult i64 %v199, 4
  br i1 %v225, label %bb65, label %bb155
bb65:
  %v226 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v199
  %v227 = load double, ptr %v226
  %v228 = icmp ult i64 %v199, 4
  br i1 %v228, label %bb66, label %bb156
bb66:
  %v229 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v199
  %v230 = load double, ptr %v229
  %v231 = icmp ult i64 %v199, 4
  br i1 %v231, label %bb67, label %bb157
bb67:
  %v232 = fadd double %v227, %v230
  %v233 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v199
  store double %v232, ptr %v233
  %v234 = icmp eq i64 %v189, 0
  %v235 = xor i1 %v234, 1
  br i1 %v235, label %bb68, label %bb158
bb68:
  %v236 = udiv i64 %v198, %v189
  %v237 = add i64 %v236, %v196
  %v238 = mul i64 %v237, 2
  %v239 = getelementptr inbounds double, ptr %v4, i64 %v238
  %v240 = load double, ptr %v239
  %v241 = add i64 %v238, 1
  %v242 = getelementptr inbounds double, ptr %v4, i64 %v241
  %v243 = load double, ptr %v242
  %v244 = fmul double %v208, %v240
  %v245 = fmul double %v215, %v243
  %v246 = icmp ult i64 %v199, 4
  br i1 %v246, label %bb69, label %bb159
bb69:
  %v247 = fadd double %v244, %v245
  %v248 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v199
  store double %v247, ptr %v248
  %v249 = fneg double %v208
  %v250 = fmul double %v249, %v243
  %v251 = fmul double %v215, %v240
  %v252 = icmp ult i64 %v199, 4
  br i1 %v252, label %bb70, label %bb160
bb70:
  %v253 = fadd double %v250, %v251
  %v254 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v199
  store double %v253, ptr %v254
  %v255 = and i64 %v198, %v193
  %v256 = icmp ult i64 %v255, %v189
  %v257 = xor i1 %v256, 1
  br i1 %v257, label %bb74, label %bb71
bb71:
  %v258 = icmp ult i64 %v199, 4
  br i1 %v258, label %bb72, label %bb161
bb72:
  %v259 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v199
  %v260 = load double, ptr %v259
  %v261 = mul i64 %v198, 2
  %v262 = getelementptr inbounds double, ptr %v3, i64 %v261
  store double %v260, ptr %v262
  %v263 = icmp ult i64 %v199, 4
  br i1 %v263, label %bb73, label %bb162
bb73:
  %v264 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v199
  %v265 = load double, ptr %v264
  %v266 = mul i64 %v198, 2
  %v267 = add i64 %v266, 1
  %v268 = getelementptr inbounds double, ptr %v3, i64 %v267
  store double %v265, ptr %v268
  br label %bb77
bb74:
  %v269 = icmp ult i64 %v199, 4
  br i1 %v269, label %bb75, label %bb163
bb75:
  %v270 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v199
  %v271 = load double, ptr %v270
  %v272 = mul i64 %v198, 2
  %v273 = getelementptr inbounds double, ptr %v3, i64 %v272
  store double %v271, ptr %v273
  %v274 = icmp ult i64 %v199, 4
  br i1 %v274, label %bb76, label %bb164
bb76:
  %v275 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v199
  %v276 = load double, ptr %v275
  %v277 = mul i64 %v198, 2
  %v278 = add i64 %v277, 1
  %v279 = getelementptr inbounds double, ptr %v3, i64 %v278
  store double %v276, ptr %v279
  br label %bb77
bb77:
  %v280 = add i64 %v198, %v13
  %v281 = add i64 %v199, 1
  br label %bb56
bb78:
  call void @llvm.nvvm.barrier0() #0
  br label %bb79
bb79:
  br label %bb80
bb80:
  %v283 = phi i64 [ %v15, %bb79 ], [ %v306, %bb89 ]
  %v284 = phi i64 [ 0, %bb79 ], [ %v307, %bb89 ]
  %v285 = icmp ult i64 %v284, %v392
  %v286 = xor i1 %v285, 1
  br i1 %v286, label %bb90, label %bb81
bb81:
  %v287 = and i64 %v283, %v193
  %v288 = xor i64 %v283, %v189
  %v289 = mul i64 %v288, 2
  %v290 = getelementptr inbounds double, ptr %v3, i64 %v289
  %v291 = load double, ptr %v290
  %v292 = add i64 %v289, 1
  %v293 = getelementptr inbounds double, ptr %v3, i64 %v292
  %v294 = load double, ptr %v293
  %v295 = icmp ult i64 %v287, %v189
  %v296 = xor i1 %v295, 1
  br i1 %v296, label %bb82, label %bb85
bb82:
  %v297 = icmp ult i64 %v284, 4
  br i1 %v297, label %bb83, label %bb165
bb83:
  %v298 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v284
  store double %v291, ptr %v298
  %v299 = icmp ult i64 %v284, 4
  br i1 %v299, label %bb84, label %bb166
bb84:
  %v300 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v284
  store double %v294, ptr %v300
  br label %bb85
bb85:
  %v301 = xor i1 %v295, 1
  br i1 %v301, label %bb89, label %bb86
bb86:
  %v302 = icmp ult i64 %v284, 4
  br i1 %v302, label %bb87, label %bb167
bb87:
  %v303 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v284
  store double %v291, ptr %v303
  %v304 = icmp ult i64 %v284, 4
  br i1 %v304, label %bb88, label %bb168
bb88:
  %v305 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v284
  store double %v294, ptr %v305
  br label %bb89
bb89:
  %v306 = add i64 %v283, %v13
  %v307 = add i64 %v284, 1
  br label %bb80
bb90:
  %v308 = add i32 %v182, 1
  br label %bb53
bb91:
  br label %bb92
bb92:
  br label %bb93
bb93:
  %v309 = phi i64 [ 0, %bb92 ], [ %v354, %bb106 ]
  %v310 = icmp ult i64 %v309, %v392
  %v311 = xor i1 %v310, 1
  br i1 %v311, label %bb107, label %bb94
bb94:
  %v312 = icmp ult i64 %v309, 4
  br i1 %v312, label %bb95, label %bb169
bb95:
  %v313 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v309
  %v314 = load double, ptr %v313
  %v315 = icmp ult i64 %v309, 4
  br i1 %v315, label %bb96, label %bb170
bb96:
  %v316 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v309
  %v317 = load double, ptr %v316
  %v318 = fsub double %v314, %v317
  %v319 = icmp ult i64 %v309, 4
  br i1 %v319, label %bb97, label %bb171
bb97:
  %v320 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v309
  %v321 = load double, ptr %v320
  %v322 = icmp ult i64 %v309, 4
  br i1 %v322, label %bb98, label %bb172
bb98:
  %v323 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v309
  %v324 = load double, ptr %v323
  %v325 = fsub double %v321, %v324
  %v326 = icmp ult i64 %v309, 4
  br i1 %v326, label %bb99, label %bb173
bb99:
  %v327 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v309
  %v328 = load double, ptr %v327
  %v329 = icmp ult i64 %v309, 4
  br i1 %v329, label %bb100, label %bb174
bb100:
  %v330 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v309
  %v331 = load double, ptr %v330
  %v332 = icmp ult i64 %v309, 4
  br i1 %v332, label %bb101, label %bb175
bb101:
  %v333 = fadd double %v328, %v331
  %v334 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v309
  store double %v333, ptr %v334
  %v335 = icmp ult i64 %v309, 4
  br i1 %v335, label %bb102, label %bb176
bb102:
  %v336 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v309
  %v337 = load double, ptr %v336
  %v338 = icmp ult i64 %v309, 4
  br i1 %v338, label %bb103, label %bb177
bb103:
  %v339 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v309
  %v340 = load double, ptr %v339
  %v341 = icmp ult i64 %v309, 4
  br i1 %v341, label %bb104, label %bb178
bb104:
  %v342 = fadd double %v337, %v340
  %v343 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v309
  store double %v342, ptr %v343
  %v344 = fmul double %v318, 0.7071067811865475
  %v345 = fmul double %v325, 0.7071067811865475
  %v346 = icmp ult i64 %v309, 4
  br i1 %v346, label %bb105, label %bb179
bb105:
  %v347 = fadd double %v344, %v345
  %v348 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v309
  store double %v347, ptr %v348
  %v349 = fneg double %v318
  %v350 = fmul double %v349, 0.7071067811865475
  %v351 = icmp ult i64 %v309, 4
  br i1 %v351, label %bb106, label %bb180
bb106:
  %v352 = fadd double %v350, %v345
  %v353 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v309
  store double %v352, ptr %v353
  %v354 = add i64 %v309, 1
  br label %bb93
bb107:
  call void @llvm.nvvm.barrier0() #0
  br label %bb108
bb108:
  br label %bb109
bb109:
  %v356 = phi i64 [ %v15, %bb108 ], [ %v384, %bb114 ]
  %v357 = phi i64 [ 0, %bb108 ], [ %v385, %bb114 ]
  %v358 = icmp ult i64 %v357, %v392
  %v359 = xor i1 %v358, 1
  br i1 %v359, label %bb115, label %bb110
bb110:
  %v360 = icmp ult i64 %v357, 4
  br i1 %v360, label %bb111, label %bb181
bb111:
  %v361 = getelementptr inbounds [4 x double], ptr %v6, i32 0, i64 %v357
  %v362 = load double, ptr %v361
  %v363 = mul i64 %v356, 2
  %v364 = getelementptr inbounds double, ptr %v3, i64 %v363
  store double %v362, ptr %v364
  %v365 = icmp ult i64 %v357, 4
  br i1 %v365, label %bb112, label %bb182
bb112:
  %v366 = getelementptr inbounds [4 x double], ptr %v7, i32 0, i64 %v357
  %v367 = load double, ptr %v366
  %v368 = mul i64 %v356, 2
  %v369 = add i64 %v368, 1
  %v370 = getelementptr inbounds double, ptr %v3, i64 %v369
  store double %v367, ptr %v370
  %v371 = icmp ult i64 %v357, 4
  br i1 %v371, label %bb113, label %bb183
bb113:
  %v372 = getelementptr inbounds [4 x double], ptr %v8, i32 0, i64 %v357
  %v373 = load double, ptr %v372
  %v374 = add i64 %v356, %v397
  %v375 = mul i64 %v374, 2
  %v376 = getelementptr inbounds double, ptr %v3, i64 %v375
  store double %v373, ptr %v376
  %v377 = icmp ult i64 %v357, 4
  br i1 %v377, label %bb114, label %bb184
bb114:
  %v378 = getelementptr inbounds [4 x double], ptr %v9, i32 0, i64 %v357
  %v379 = load double, ptr %v378
  %v380 = add i64 %v356, %v397
  %v381 = mul i64 %v380, 2
  %v382 = add i64 %v381, 1
  %v383 = getelementptr inbounds double, ptr %v3, i64 %v382
  store double %v379, ptr %v383
  %v384 = add i64 %v356, %v13
  %v385 = add i64 %v357, 1
  br label %bb109
bb115:
  call void @llvm.nvvm.barrier0() #0
  br label %bb116
bb116:
  ret void
bb117:
  br label %bb121
bb118:
  %v387 = icmp eq i32 %v5, 8192
  br i1 %v387, label %bb119, label %bb120
bb119:
  br label %bb121
bb120:
  br label %bb121
bb121:
  %v388 = phi i32 [ 4, %bb117 ], [ 8, %bb119 ], [ 16, %bb120 ]
  %v389 = udiv i32 %v5, 2
  %v390 = udiv i32 %v388, 2
  %v391 = udiv i32 %v390, 2
  %v392 = zext i32 %v391 to i64
  %v393 = icmp eq i32 %v390, 0
  %v394 = xor i1 %v393, 1
  br i1 %v394, label %bb1, label %bb185
bb122:
  %v395 = sub i32 31, %v14
  %v396 = udiv i32 %v389, 2
  %v397 = zext i32 %v396 to i64
  %v398 = uitofp i32 %v389 to double
  %v399 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  br label %bb2
bb123:
  unreachable
bb124:
  unreachable
bb125:
  unreachable
bb126:
  unreachable
bb127:
  unreachable
bb128:
  unreachable
bb129:
  unreachable
bb130:
  unreachable
bb131:
  unreachable
bb132:
  unreachable
bb133:
  unreachable
bb134:
  unreachable
bb135:
  unreachable
bb136:
  unreachable
bb137:
  unreachable
bb138:
  unreachable
bb139:
  unreachable
bb140:
  unreachable
bb141:
  unreachable
bb142:
  unreachable
bb143:
  unreachable
bb144:
  unreachable
bb145:
  unreachable
bb146:
  unreachable
bb147:
  unreachable
bb148:
  unreachable
bb149:
  unreachable
bb150:
  unreachable
bb151:
  unreachable
bb152:
  unreachable
bb153:
  unreachable
bb154:
  unreachable
bb155:
  unreachable
bb156:
  unreachable
bb157:
  unreachable
bb158:
  unreachable
bb159:
  unreachable
bb160:
  unreachable
bb161:
  unreachable
bb162:
  unreachable
bb163:
  unreachable
bb164:
  unreachable
bb165:
  unreachable
bb166:
  unreachable
bb167:
  unreachable
bb168:
  unreachable
bb169:
  unreachable
bb170:
  unreachable
bb171:
  unreachable
bb172:
  unreachable
bb173:
  unreachable
bb174:
  unreachable
bb175:
  unreachable
bb176:
  unreachable
bb177:
  unreachable
bb178:
  unreachable
bb179:
  unreachable
bb180:
  unreachable
bb181:
  unreachable
bb182:
  unreachable
bb183:
  unreachable
bb184:
  unreachable
bb185:
  unreachable
}

declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32) #0

define double @tfhe_cuda_oxide__fft__shfl_xor_f64(double %v0, i32 %v1) {
entry:
  br label %bb0
bb0:
  %v2 = phi double [ %v0, %entry ]
  %v3 = phi i32 [ %v1, %entry ]
  %v4 = bitcast double %v2 to i64
  %v5 = trunc i64 %v4 to i32
  %v6 = zext i32 32 to i64
  %v7 = and i64 %v6, 63
  %v8 = lshr i64 %v4, %v7
  %v9 = trunc i64 %v8 to i32
  %v10 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 4294967295, i32 %v5, i32 %v3, i32 31) #0
  br label %bb1
bb1:
  %v11 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 4294967295, i32 %v9, i32 %v3, i32 31) #0
  br label %bb2
bb2:
  %v12 = zext i32 %v11 to i64
  %v13 = zext i32 32 to i64
  %v14 = and i64 %v13, 63
  %v15 = shl i64 %v12, %v14
  %v16 = zext i32 %v10 to i64
  %v17 = or i64 %v15, %v16
  %v18 = bitcast i64 %v17 to double
  ret double %v18
}


@llvm.used = appending global [22 x ptr] [ptr @negacyclic_fft_batch, ptr @ks_gemm_negate_result, ptr @ks_gemm_tgemm, ptr @ks_gemm_negate_body, ptr @ks_gemm_zero_output, ptr @ks_gemm_decompose_step, ptr @ks_gemm_decompose_init, ptr @keyswitch_lwe_ciphertext_vector, ptr @bsk_convert_to_fourier, ptr @modulus_switch_inplace_64, ptr @packing_keyswitch_lwe_to_glwe, ptr @lwe_add, ptr @lwe_negate, ptr @closest_representable_64, ptr @lwe_mult_cleartext, ptr @lwe_add_plaintext_scalar, ptr @lwe_add_inplace, ptr @lwe_add_plaintext_vector, ptr @glwe_sample_extract, ptr @pbs_sample_extract, ptr @pbs_blind_rotate_step, ptr @pbs_init_accumulator], section "llvm.metadata"

attributes #0 = { convergent }

!0 = !{ptr @negacyclic_fft_batch, !"kernel", i32 1}
!1 = !{ptr @ks_gemm_negate_result, !"kernel", i32 1}
!2 = !{ptr @ks_gemm_tgemm, !"kernel", i32 1}
!3 = !{ptr @ks_gemm_negate_body, !"kernel", i32 1}
!4 = !{ptr @ks_gemm_zero_output, !"kernel", i32 1}
!5 = !{ptr @ks_gemm_decompose_step, !"kernel", i32 1}
!6 = !{ptr @ks_gemm_decompose_init, !"kernel", i32 1}
!7 = !{ptr @keyswitch_lwe_ciphertext_vector, !"kernel", i32 1}
!8 = !{ptr @bsk_convert_to_fourier, !"kernel", i32 1}
!9 = !{ptr @modulus_switch_inplace_64, !"kernel", i32 1}
!10 = !{ptr @packing_keyswitch_lwe_to_glwe, !"kernel", i32 1}
!11 = !{ptr @lwe_add, !"kernel", i32 1}
!12 = !{ptr @lwe_negate, !"kernel", i32 1}
!13 = !{ptr @closest_representable_64, !"kernel", i32 1}
!14 = !{ptr @lwe_mult_cleartext, !"kernel", i32 1}
!15 = !{ptr @lwe_add_plaintext_scalar, !"kernel", i32 1}
!16 = !{ptr @lwe_add_inplace, !"kernel", i32 1}
!17 = !{ptr @lwe_add_plaintext_vector, !"kernel", i32 1}
!18 = !{ptr @glwe_sample_extract, !"kernel", i32 1}
!19 = !{ptr @pbs_sample_extract, !"kernel", i32 1}
!20 = !{ptr @pbs_blind_rotate_step, !"kernel", i32 1}
!21 = !{ptr @pbs_init_accumulator, !"kernel", i32 1}
!nvvm.annotations = !{!0, !1, !2, !3, !4, !5, !6, !7, !8, !9, !10, !11, !12, !13, !14, !15, !16, !17, !18, !19, !20, !21}

!nvvmir.version = !{!22}
!22 = !{i32 2, i32 0, i32 3, i32 2}
