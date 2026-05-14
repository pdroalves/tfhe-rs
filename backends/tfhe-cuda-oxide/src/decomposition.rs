/// Gadget decomposition device functions.
///
/// These are plain functions (not kernels) called from within PBS and
/// keyswitch device code.

/// Initialize decomposer state from a torus value.
///
/// Rounds to the nearest representable value and returns the initial
/// state for iterated digit extraction via `decompose_one`.
pub fn init_decomposer_state(input: u64, base_log: u32, level_count: u32) -> u64 {
    let rep_bit_count = (level_count * base_log) as u64;
    let non_rep_bit_count = 64 - rep_bit_count;

    let mut res = input >> (non_rep_bit_count - 1);
    let rounding_bit = res & 1;
    res = res.wrapping_add(1);
    res >>= 1;

    let mod_mask = u64::MAX >> non_rep_bit_count;
    res &= mod_mask;

    let shifted_random = rounding_bit << (rep_bit_count - 1);
    let need_balance =
        (((res.wrapping_sub(1)) | shifted_random) & res) >> (rep_bit_count - 1);

    res.wrapping_sub(need_balance << rep_bit_count)
}

/// Extract one base-β digit from the decomposer state.
///
/// Returns the signed digit (in range [-β/2, β/2]) and advances
/// the state for the next level.
pub fn decompose_one(state: &mut u64, base_log: u32) -> i64 {
    let mask = (1u64 << base_log) - 1;
    let res = *state & mask;

    // Arithmetic right shift (sign-extending), matching CPU's arithmetic_shr
    *state = ((*state as i64) >> base_log) as u64;

    // Carry computation uses the SHIFTED state
    let carry = ((res.wrapping_sub(1)) | *state) & res;
    let carry = carry >> (base_log - 1);

    *state = (*state).wrapping_add(carry);

    res.wrapping_sub(carry << base_log) as i64
}
