/// Polynomial device helper functions used by PBS kernels.
///
/// These are plain functions (not kernels) called from within device code.
/// The cuda-oxide compiler includes them in the device binary when called
/// from #[kernel] functions.

/// Multiply polynomial by X^j and subtract the original (negacyclic).
///
/// result[t] = acc[t - j mod N] * sign - acc[t]
///
/// where sign accounts for the negacyclic wrap (negative if wrapping around).
///
/// # Safety
/// Caller must ensure pointers are valid and `t` is in range.
pub unsafe fn monomial_mul_and_sub(
    acc: *const u64,
    result: *mut u64,
    j: u32,
    poly_size: u32,
    t: u32,
) {
    let n = poly_size as usize;
    let ti = t as usize;
    let ji = j as usize;

    if ji < n {
        let src_idx = if ti >= ji { ti - ji } else { ti + n - ji };
        let sign: u64 = if ti < ji { u64::MAX } else { 0 }; // -1 or 0
        let src_val = *acc.add(src_idx);
        let acc_val = *acc.add(ti);
        // sign == u64::MAX means negate: val ^ sign + (sign & 1) = wrapping_neg when sign=MAX
        let rotated = if ti < ji {
            src_val.wrapping_neg()
        } else {
            src_val
        };
        *result.add(ti) = rotated.wrapping_sub(acc_val);
    } else {
        let jj = ji - n;
        let src_idx = if ti >= jj { ti - jj } else { ti + n - jj };
        let rotated = if ti < jj {
            (*acc.add(src_idx))
        } else {
            (*acc.add(src_idx)).wrapping_neg()
        };
        *result.add(ti) = rotated.wrapping_sub(*acc.add(ti));
    }
}

/// Divide by monomial: compute result = input * X^{-j} (negacyclic).
///
/// This is equivalent to rotating the polynomial by j positions in the
/// opposite direction.
///
/// # Safety
/// Caller must ensure pointers are valid and `t` is in range.
pub unsafe fn divide_by_monomial_negacyclic(
    result: *mut u64,
    input: *const u64,
    j: u32,
    poly_size: u32,
    t: u32,
) {
    let n = poly_size as usize;
    let ti = t as usize;
    let ji = j as usize;

    if ji < n {
        let src_idx = (ti + ji) % n;
        let val = *input.add(src_idx);
        *result.add(ti) = if ti + ji < n { val } else { val.wrapping_neg() };
    } else {
        let jj = ji - n;
        let src_idx = (ti + jj) % n;
        let val = *input.add(src_idx);
        *result.add(ti) = if ti + jj < n {
            val.wrapping_neg()
        } else {
            val
        };
    }
}
