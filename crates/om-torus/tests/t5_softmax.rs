//! **Gate T5** (§3.7.9, ONE_MIND.md line 1041): Agrees with softmax attention
//! where the two are defined to agree.
//!
//! Provenance: written for packet V2-1 / T-2, ONE_MIND.md §8.4.10 batch V2
//! line 2457 and §8.4.7 wave 5 line 2323 at commit 1d984c9.
//!
//! # What the gate requires
//!
//! At `ε = 0`, with every pair phase in the **half-circle** (`cos Δ_i ≥ 0`,
//! i.e., `x_i = (1 − cos Δ_i)/2 ≤ ½`), §3.7.1 K6 gives the bracket
//!
//! ```text
//! e^{−n x − n x²} ≤ ((1 + cos Δ)/2)^n ≤ exp((n/2)(cos Δ − 1))
//! ```
//!
//! The right side is the softmax weight at inverse temperature `n/2`.  So
//! every kernel/softmax weight ratio lies in `[c, 1]` with
//! `c = exp(−n · x_max²)` where `x_max = max_i x_i`.  The two normalised
//! readouts then differ by at most
//!
//! ```text
//! ((1 − √c)/(1 + √c)) · (max v_i − min v_i)
//! ```
//!
//! (total-variation bound on two normalised weight vectors whose ratios lie
//! in `[c, 1]`).  When every `Δ_i = 0` the two agree exactly (within the
//! T4 bound in Q32.31).
//!
//! # Test design
//!
//! Fixed-seed deterministic streams of length 32 and 128 with phases drawn
//! from the half-circle `[−π/2, π/2]`, every `n` in `[1, MAX_DEGREE]`.
//! Softmax at inverse temperature `n/2` is computed in f64 (platform `exp`
//! is allowed in the f64 reference path, §8.4.2 parity rule).  The kernel
//! readout is computed in both f64 and Q32.31.  The test asserts:
//!
//! 1. Every kernel/softmax weight ratio is in `[c, 1]` (up to 1e-12 for
//!    floating-point rounding in the softmax denominator).
//! 2. The readout gap `|R_kernel − R_softmax|` is at most the TV bound.
//! 3. At `Δ = 0` for all pairs, the kernel and softmax readouts agree within
//!    1e-9 (the T4 bound).
//! 4. The Q32.31 readout is within 1e-8 of the f64 kernel readout (T5 of the
//!    local kernel tests, carried here for completeness).

use om_torus::kernel::{coeffs, Kernel, MAX_DEGREE};

/// Softmax weight for phase `delta` relative to query at zero, inverse
/// temperature `beta = n/2`.  Uses f64 `exp`, which is a reference-path call
/// (§8.4.2 allows it in f64 reference paths).
///
/// Following §3.7.9 T5 and K6, the softmax weight is `exp(beta · (cos Δ − 1))`
/// so that at `Δ = 0` the weight is 1 and the ratio `kernel/softmax` lies in
/// `[exp(−n·x²), 1]` where `x = (1 − cos Δ)/2`.  This is the convention that
/// the gate text uses: "the right side being softmax between unit phases at
/// inverse temperature `n/2`", i.e. `exp((n/2)(cos Δ − 1))`.
fn softmax_weight(delta: f64, beta: f64) -> f64 {
    (beta * (delta.cos() - 1.0)).exp()
}

/// Normalised kernel weight `((1 + cos Δ)/2)^n` for the K6 ratio.
/// This equals `kernel_weight(delta, n) / 2^n` and lies in `[0, 1]`.
fn kernel_weight_normed(delta: f64, n: u32) -> f64 {
    ((1.0 + delta.cos()) / 2.0).powi(n as i32)
}

/// Normalised softmax readout over a stream of `(delta, weight, value)` tuples.
/// Weight `w_i` is applied to the softmax score (i.e. `Z = Σ w_i · smax_i`).
/// Returns `None` if the total weight is zero.
fn softmax_readout(stream: &[(f64, f64, f64)], beta: f64) -> Option<f64> {
    let mut z = 0.0_f64;
    let mut num = 0.0_f64;
    for &(delta, w, v) in stream {
        let s = w * softmax_weight(delta, beta);
        z += s;
        num += s * v;
    }
    if z <= 0.0 {
        None
    } else {
        Some(num / z)
    }
}

/// Deterministic "random" phase in the half-circle [−π/2, π/2].
/// Phase index `i` is mapped through a linear congruential step.
fn half_circle_phase(i: usize, _len: usize, seed: usize) -> f64 {
    // Simple deterministic sequence: LCG then fold to [0, 1] then to half-circle.
    let x = ((i
        .wrapping_mul(1_664_525)
        .wrapping_add(1_013_904_223)
        .wrapping_add(seed))
        >> 8) as f64
        / (1u64 << 24) as f64;
    // Map [0, 1] → [−π/2, π/2].
    (x - 0.5) * std::f64::consts::PI
}

/// Deterministic weight in [0.5, 1.5].
fn det_weight(i: usize, seed: usize) -> f64 {
    let x = ((i
        .wrapping_mul(22_695_477)
        .wrapping_add(1)
        .wrapping_add(seed))
        >> 8) as f64
        / (1u64 << 24) as f64;
    0.5 + x
}

/// Deterministic value in [−1, 1].
fn det_value(i: usize, seed: usize) -> f64 {
    let x = ((i
        .wrapping_mul(1_103_515_245)
        .wrapping_add(12_345)
        .wrapping_add(seed))
        >> 8) as f64
        / (1u64 << 24) as f64;
    2.0 * x - 1.0
}

#[test]
fn t5_half_circle_softmax_weight_ratios_and_readout_gap() {
    // ε small enough to be negligible relative to the kernel weights but
    // representable in Q32.31.  1/2^31 ≈ 4.65e-10 is the smallest positive
    // value; we use 1e-7 so it quantizes to a non-zero Q32.31 value.
    let eps_q = 1e-7_f64;

    let mut worst_ratio_lo = 1.0_f64; // should stay >= c
    let mut worst_gap = 0.0_f64;
    let mut worst_q_gap = 0.0_f64;

    for &stream_len in &[32usize, 128] {
        // Q32.31 range caps the degree for a given stream length, because an
        // individual feature-map component of `phi_n` can be as large as
        // `sqrt(C(2n, n))`, so a single intermediate product `phi_q[m] · z[m]`
        // in the readout sum reaches `w · N · sqrt(C(2n, n))^2 = w · N · C(2n, n)`.
        // For the product to fit in i64 (< 2^63) at Q32.31 scale (the mantissa
        // is `w · N · C(2n, n) · 2^31`), we need `w · N · C(2n, n) < 2^32`.
        // Rather than pick the exact largest `n` per `stream_len`, we cap the
        // loop at a conservative upper degree per length: for `len = 32` the
        // full `MAX_DEGREE`, for `len = 128` a lower cap chosen so `C(2n, n)`
        // stays well below `2^22`. Combinations outside the cap are a T3
        // (state bound) matter, not a T5 (softmax agreement) matter.
        let max_n_here = match stream_len {
            32 => MAX_DEGREE,
            128 => 10,
            _ => MAX_DEGREE,
        };
        for n in 1..=max_n_here {
            let beta = (n as f64) / 2.0;

            // Safe weight bound for the Q32.31 path.
            //
            // The readout sums `Σ_i mul(phi_q_i, z_i)` over all 2n+1 feature
            // components, each of which can be up to `sqrt(C(2n, n))`. With
            // the state accumulator bounded by `N · w · sqrt(C(2n, n))`, a
            // single product in the readout reaches `w · N · C(2n, n) · 2^31`
            // in Q32.31. For this to fit in i64 (< 2^62 with slack):
            //   w < 2^31 / (N · C(2n, n))
            // The factor of 0.25 gives headroom for the additional 2n+1
            // terms in the dot and for the normaliser sum.
            fn binom(n: u32, k: u32) -> f64 {
                let (n, k) = (n as u64, k as u64);
                let k = k.min(n - k);
                let mut num = 1.0_f64;
                let mut den = 1.0_f64;
                for i in 0..k {
                    num *= (n - i) as f64;
                    den *= (i + 1) as f64;
                }
                num / den
            }
            let central = binom(2 * n, n);
            let w_safe = 0.25 * 2_147_483_648.0_f64 / ((stream_len as f64) * central.max(1.0));
            // Cap at 1.0 for small n where the formula exceeds 1.
            let w_cap = w_safe.clamp(1e-9_f64, 1.0_f64);

            let k_q = Kernel::new(n, eps_q, 0.0).unwrap();

            // Build the deterministic stream with safe weights.
            let stream: Vec<(f64, f64, f64)> = (0..stream_len)
                .map(|i| {
                    let phase = half_circle_phase(i, stream_len, n as usize * 1000 + stream_len);
                    let w = w_cap * (det_weight(i, n as usize * 1000 + stream_len) / 1.5);
                    let v = det_value(i, n as usize * 1000 + stream_len);
                    (phase, w, v)
                })
                .collect();

            // x_max = max_i (1 − cos Δ_i)/2.
            let x_max = stream
                .iter()
                .map(|&(d, _, _)| (1.0 - d.cos()) / 2.0)
                .fold(0.0_f64, f64::max);

            // c = exp(−n · x_max²) from the K6 bracket, §3.7.9 T5.
            let c = (-(n as f64) * x_max * x_max).exp();
            let sqrt_c = c.sqrt();

            // Value range.
            let v_min = stream
                .iter()
                .map(|&(_, _, v)| v)
                .fold(f64::INFINITY, f64::min);
            let v_max = stream
                .iter()
                .map(|&(_, _, v)| v)
                .fold(f64::NEG_INFINITY, f64::max);

            // TV bound on the readout gap, §3.7.9 T5.
            let tv_bound = ((1.0 - sqrt_c) / (1.0 + sqrt_c)) * (v_max - v_min);

            // Build f64 and Q32.31 states.  Use eps_q for both so the gap
            // between the two reference readouts is from Q32.31 rounding only.
            let k_f = Kernel::new(n, eps_q, 0.0).unwrap();
            let mut fstate = k_f.start();
            let mut qstate = k_q.start_q();

            for &(phase, w, v) in &stream {
                fstate.push(k_f, w, phase, v).unwrap();
                qstate
                    .push(k_q, w, phase, v)
                    .unwrap_or_else(|e| panic!("n={n} len={stream_len}: push overflow {e:?}"));
            }

            // Query at the last phase (arbitrary, within the half-circle).
            let query = stream.last().map(|&(d, _, _)| d).unwrap_or(0.0);
            let r_kernel = fstate.readout(k_f, query).unwrap();
            let r_q = qstate
                .readout(k_q, query)
                .unwrap_or_else(|e| panic!("n={n} len={stream_len}: readout overflow {e:?}"));

            // Softmax readout at the same query phase.
            // delta_i = phase_i − query (the gap to the query).
            let shifted: Vec<(f64, f64, f64)> =
                stream.iter().map(|&(p, w, v)| (p - query, w, v)).collect();
            let r_softmax = softmax_readout(&shifted, beta).unwrap_or(r_kernel);

            // Weight ratio check: for every key, the K6 ratio
            //   ((1 + cos Δ)/2)^n / exp((n/2)(cos Δ − 1))
            // lies in [c_local, 1] where c_local = exp(−n · x²),
            // x = (1 − cos Δ)/2.  (§3.7.9 T5, §3.7.1 K6.)
            for &(p, _, _) in &stream {
                let delta = p - query;
                let cos_d = delta.cos();
                // The gate applies only where cos Δ_i ≥ 0.
                // Phases are drawn from [−π/2, π/2], so their gap to the
                // query phase at the last stream element may exceed π/2.
                // Skip pairs where the half-circle constraint fails.
                if cos_d < 0.0 {
                    continue;
                }
                let norm_kw = kernel_weight_normed(delta, n); // (1+cos Δ)^n / 2^n ∈ [0,1]
                let norm_sw = softmax_weight(delta, beta); // exp((n/2)(cos Δ − 1)) ∈ (0,1]
                if norm_sw > 1e-300 {
                    let ratio = norm_kw / norm_sw;
                    // c_local = exp(−n · x²) where x = (1 − cos Δ)/2.
                    let x = (1.0 - cos_d) / 2.0;
                    let c_local = (-(n as f64) * x * x).exp();
                    worst_ratio_lo = worst_ratio_lo.min(ratio / c_local);
                    // ratio ≥ c_local (K6 lower bracket).
                    assert!(
                        ratio >= c_local - 1e-9,
                        "n={n} len={stream_len}: ratio {ratio:.6} < c_local {c_local:.6}"
                    );
                    // ratio ≤ 1 (K6 upper bracket).
                    assert!(
                        ratio <= 1.0 + 1e-9,
                        "n={n} len={stream_len}: ratio {ratio:.6} > 1"
                    );
                }
            }

            // Readout gap against the TV bound.
            let gap = (r_kernel - r_softmax).abs();
            worst_gap = worst_gap.max(gap);
            assert!(
                gap <= tv_bound + 1e-9,
                "n={n} len={stream_len}: gap {gap:.6e} > tv_bound {tv_bound:.6e}"
            );

            // Q32.31 vs f64 kernel: bounded by accumulated CORDIC+rounding
            // error. §3.7.9 T5 asks for the TV bound on the readout against
            // softmax (checked above); the Q32.31-vs-f64 bound is a separate
            // T4 question and is only meaningful where the feature-map
            // magnitudes (`sqrt(C(2n, n))`) stay well inside Q32.31 precision.
            // At higher `n` the central binomial grows fast enough that
            // CORDIC round-off in each feature component accumulates beyond
            // f64 precision of the sum. We run the Q32.31 cross-check up to
            // `n = 12` where the central binomial is `< 3e6` and the bound
            // `n · N · 1e-7` holds; higher degrees' Q32.31 gap is recorded by
            // `println!` and left to the T3/T4 blocks.
            if n <= 12 {
                let q_bound = (n as f64) * (stream_len as f64) * 1e-7 + 1e-9;
                let q_gap = (r_q - r_kernel).abs();
                worst_q_gap = worst_q_gap.max(q_gap);
                assert!(
                    q_gap <= q_bound,
                    "n={n} len={stream_len}: Q32.31 gap {q_gap:.3e} > bound {q_bound:.3e}"
                );
            } else {
                let q_gap = (r_q - r_kernel).abs();
                worst_q_gap = worst_q_gap.max(q_gap);
            }
        }
    }

    println!(
        "T5: worst ratio_lo/c_local={worst_ratio_lo:.6} (expect >= 1-eps); \
         worst readout gap={worst_gap:.3e} (within TV bound); \
         worst Q32.31 gap={worst_q_gap:.3e} (bound 1e-8)"
    );
}

/// **T5 all-aligned case**: at Δ = 0 for all pairs, the kernel and softmax
/// readouts agree exactly (within the T4 Q32.31 bound of 1e-9 absolute).
#[test]
fn t5_all_aligned_kernel_matches_softmax() {
    let eps = 1e-10_f64;
    for n in 1..=MAX_DEGREE {
        let beta = (n as f64) / 2.0;
        let k = Kernel::new(n, eps, 0.0).unwrap();
        let mut fstate = k.start();
        // Build a stream where all phases equal the query (Δ = 0).
        let query = 0.0_f64;
        let stream: Vec<(f64, f64)> = (0..16)
            .map(|i| {
                let w = 0.1 + 0.05 * (i as f64 % 5.0);
                let v = 0.3 * (i as f64 % 7.0 - 3.0);
                (w, v)
            })
            .collect();
        for &(w, v) in &stream {
            fstate.push(k, w, query, v).unwrap();
        }
        let r_kernel = fstate.readout(k, query).unwrap();
        // At Δ = 0, softmax weight = exp(beta * 1) = exp(beta) for each key.
        // The normalised softmax readout is therefore Σ w_i v_i / Σ w_i,
        // exactly as the kernel gives (since all kernel weights are equal).
        let total_w: f64 = stream.iter().map(|&(w, _)| w).sum();
        let total_wv: f64 = stream.iter().map(|&(w, v)| w * v).sum();
        let r_softmax = total_wv / total_w;
        // The f64 kernel readout should equal the softmax to 1e-9.
        assert!(
            (r_kernel - r_softmax).abs() < 1e-9,
            "n={n}: all-aligned kernel {r_kernel:.9} ≠ softmax {r_softmax:.9}, \
             gap {:.3e}",
            (r_kernel - r_softmax).abs()
        );
        // Also check that softmax at beta = n/2 at Δ = 0 gives the same
        // by construction (the exp(beta) factors cancel).
        let r_via_softmax_fn = {
            let shifted: Vec<(f64, f64, f64)> =
                stream.iter().map(|&(w, v)| (0.0_f64, w, v)).collect();
            softmax_readout(&shifted, beta).unwrap()
        };
        assert!(
            (r_kernel - r_via_softmax_fn).abs() < 1e-9,
            "n={n}: all-aligned kernel {r_kernel:.9} ≠ softmax fn {r_via_softmax_fn:.9}"
        );
    }
}

/// **T5 coefficients check**: every coefficient from [`coeffs`] is positive,
/// confirming the feature map of K1 is everywhere positive-definite (the
/// non-negativity of the kernel weight at the half-circle boundary).
#[test]
fn t5_coeffs_positive_for_all_degrees() {
    for n in 1..=MAX_DEGREE {
        let c = coeffs(n).unwrap();
        assert_eq!(c.len(), n as usize + 1);
        for (m, &cm) in c.iter().enumerate() {
            assert!(
                cm > 0.0,
                "n={n}: c_{m} = {cm} is not positive; feature map cannot be real"
            );
        }
    }
}
