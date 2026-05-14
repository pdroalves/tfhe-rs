/// Total number of complex twiddle entries in the negacyclic FFT table.
/// Supports polynomial sizes up to 2^14 = 16384 (half-FFT size up to 8192).
pub const TWIDDLE_TABLE_SIZE: usize = 8192;

/// Generate the negacyclic FFT twiddle table.
///
/// The table is organized by FFT level, with entries pre-ordered for Stockham
/// mixed-radix access. Each level k (0..12) stores 2^k entries starting at
/// index 2^k, consisting of 2^(k-1) unique complex twiddles and their i-rotations.
///
/// For level k, the j-th unique twiddle has angle:
///   angle = π * (2 * bit_reverse(j, k) + 1) / 2^(k+2)
///
/// Each twiddle (cos θ, sin θ) is followed by its i-rotation (-sin θ, cos θ).
///
/// Returns: array of (re, im) pairs stored as interleaved f64 values.
pub fn generate_negtwiddles() -> Vec<f64> {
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

            // (cos θ, sin θ)
            twiddles[idx0 * 2] = cos_a;
            twiddles[idx0 * 2 + 1] = sin_a;
            // (-sin θ, cos θ) = i * (cos θ, sin θ)
            twiddles[idx1 * 2] = -sin_a;
            twiddles[idx1 * 2 + 1] = cos_a;
        }
    }

    twiddles
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bit_reverse() {
        assert_eq!(bit_reverse(0, 0), 0);
        assert_eq!(bit_reverse(0, 1), 0);
        assert_eq!(bit_reverse(1, 1), 1);
        assert_eq!(bit_reverse(0, 2), 0);
        assert_eq!(bit_reverse(1, 2), 2);
        assert_eq!(bit_reverse(2, 2), 1);
        assert_eq!(bit_reverse(3, 2), 3);
        assert_eq!(bit_reverse(0, 3), 0);
        assert_eq!(bit_reverse(1, 3), 4);
        assert_eq!(bit_reverse(2, 3), 2);
        assert_eq!(bit_reverse(3, 3), 6);
    }

    #[test]
    fn test_twiddle_entry_1() {
        let tw = generate_negtwiddles();
        // Entry [1] = (cos(π/4), sin(π/4)) = (1/√2, 1/√2)
        let sqrt2_inv = std::f64::consts::FRAC_1_SQRT_2;
        assert!((tw[2] - sqrt2_inv).abs() < 1e-15);
        assert!((tw[3] - sqrt2_inv).abs() < 1e-15);
    }

    #[test]
    fn test_twiddle_entry_2() {
        let tw = generate_negtwiddles();
        // Entry [2] = (cos(π/8), sin(π/8))
        let angle = std::f64::consts::PI / 8.0;
        assert!((tw[4] - angle.cos()).abs() < 1e-15);
        assert!((tw[5] - angle.sin()).abs() < 1e-15);
    }

    #[test]
    fn test_twiddle_entry_6() {
        let tw = generate_negtwiddles();
        // Entry [6] = (cos(5π/16), sin(5π/16))
        let angle = 5.0 * std::f64::consts::PI / 16.0;
        assert!((tw[12] - angle.cos()).abs() < 1e-14);
        assert!((tw[13] - angle.sin()).abs() < 1e-14);
    }

    #[test]
    fn test_twiddle_i_rotation() {
        let tw = generate_negtwiddles();
        // Entry [3] = (-sin(π/8), cos(π/8)) = i * entry[2]
        let angle = std::f64::consts::PI / 8.0;
        assert!((tw[6] - (-angle.sin())).abs() < 1e-15);
        assert!((tw[7] - angle.cos()).abs() < 1e-15);
    }

    #[test]
    fn test_twiddle_count() {
        let tw = generate_negtwiddles();
        assert_eq!(tw.len(), TWIDDLE_TABLE_SIZE * 2);
    }

    #[test]
    fn test_validate_against_cpp_hex_values() {
        let tw = generate_negtwiddles();

        // Entry [1]: {0x1.6a09e667f3bccp-1, 0x1.6a09e667f3bcdp-1}
        let cpp_re: f64 = f64::from_bits(0x3FE6A09E667F3BCC);
        let cpp_im: f64 = f64::from_bits(0x3FE6A09E667F3BCD);
        assert!(
            (tw[2] - cpp_re).abs() < 1e-15,
            "entry[1].re: got {}, expected {}",
            tw[2],
            cpp_re
        );
        assert!(
            (tw[3] - cpp_im).abs() < 1e-15,
            "entry[1].im: got {}, expected {}",
            tw[3],
            cpp_im
        );

        // Entry [2]: {0x1.d906bcf328d46p-1, 0x1.87de2a6aea963p-2}
        let cpp_re2: f64 = f64::from_bits(0x3FED906BCF328D46);
        let cpp_im2: f64 = f64::from_bits(0x3FC87DE2A6AEA963);
        assert!(
            (tw[4] - cpp_re2).abs() < 1e-15,
            "entry[2].re: got {}, expected {}",
            tw[4],
            cpp_re2
        );
        assert!(
            (tw[5] - cpp_im2).abs() < 1e-15,
            "entry[2].im: got {}, expected {}",
            tw[5],
            cpp_im2
        );
    }
}
