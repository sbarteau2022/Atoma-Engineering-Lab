//! B4 item (a): VelServe-style calibration, as pure functions (no clocks, no I/O).
//!
//! Eq. (1): t = a + c_p*p + c_d*b + g*sum(C_i*k_i) (p prefill tokens, b decode
//! sequences, the last term is the context cost). Algorithm 1 of arXiv:2611.18392:
//! residuals, share eta = beta(1-alpha)(k+1)/o_bar plus f_min, the rank statistic Q,
//! and N* = max{N : t_hat(N) + Q <= S_D - delta}.
//!
//! Numeric policy: the least-squares fit runs offline on the caller's log in f64;
//! its coefficients are rounded to integer microseconds, and every decision
//! (margin, share, N*) uses those integers. Shares are parts per million.

/// One logged engine step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalibSample {
    /// Prefill query tokens in the step.
    pub prefill_tokens: i64,
    /// Decode sequences in the step.
    pub decode_seqs: i64,
    /// Sum over sequences of C_i * k_i (context cost term).
    pub ctx_term: i64,
    /// Measured step time, microseconds.
    pub t_us: i64,
}

/// Integer cost model in microseconds (Eq. 1 after rounding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CostModel {
    pub a_us: i64,
    pub c_p_us: i64,
    pub c_d_us: i64,
    pub g_us: i64,
}

impl CostModel {
    /// Predicted step time for a step with `prefill` prefill tokens, `decode`
    /// decode sequences and context term `ctx`.
    pub fn predict(&self, prefill: i64, decode: i64, ctx: i64) -> i64 {
        self.a_us + self.c_p_us * prefill + self.c_d_us * decode + self.g_us * ctx
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibError {
    TooFewSamples,
    Singular,
    /// Share outside [0, 1e6) ppm.
    BadShare,
    /// Non-positive o_bar, or a negative prefill coefficient (N* needs monotone t).
    BadParams,
}

const PPM: i64 = 1_000_000;

/// Least-squares fit of Eq. (1) on `samples` (normal equations, Gauss-Jordan
/// with partial pivoting).
pub fn fit(samples: &[CalibSample]) -> Result<CostModel, CalibError> {
    if samples.len() < 4 {
        return Err(CalibError::TooFewSamples);
    }
    let mut m = [[0f64; 5]; 4];
    for s in samples {
        let x = [1.0, s.prefill_tokens as f64, s.decode_seqs as f64, s.ctx_term as f64];
        let y = s.t_us as f64;
        for i in 0..4 {
            for j in 0..4 {
                m[i][j] += x[i] * x[j];
            }
            m[i][4] += x[i] * y;
        }
    }
    let scale = m.iter().flatten().fold(0f64, |a, v| a.max(v.abs()));
    if scale == 0.0 {
        return Err(CalibError::Singular);
    }
    for col in 0..4 {
        let piv = (col..4)
            .max_by(|&r1, &r2| m[r1][col].abs().total_cmp(&m[r2][col].abs()))
            .unwrap_or(col);
        if m[piv][col].abs() <= 1e-12 * scale {
            return Err(CalibError::Singular);
        }
        m.swap(col, piv);
        let d = m[col][col];
        for v in m[col].iter_mut().skip(col) {
            *v /= d;
        }
        let row = m[col];
        for (r, mr) in m.iter_mut().enumerate() {
            if r != col {
                let f = mr[col];
                for j in col..5 {
                    mr[j] -= f * row[j];
                }
            }
        }
    }
    let beta: Vec<i64> = (0..4).map(|i| m[i][4].round() as i64).collect();
    Ok(CostModel { a_us: beta[0], c_p_us: beta[1], c_d_us: beta[2], g_us: beta[3] })
}

/// Residuals eps_s = t_s - t_hat(s), in microseconds.
pub fn residuals(model: &CostModel, samples: &[CalibSample]) -> Vec<i64> {
    samples
        .iter()
        .map(|s| s.t_us - model.predict(s.prefill_tokens, s.decode_seqs, s.ctx_term))
        .collect()
}

/// eta = beta(1-alpha)(k+1)/o_bar, in ppm, rounded up. Inputs are ppm for beta and alpha.
/// Example: beta = 1, alpha = 0.99, k = 0, o_bar = 100 gives 100 ppm.
pub fn eta_ppm(beta_ppm: i64, alpha_ppm: i64, k: i64, o_bar: i64) -> Result<i64, CalibError> {
    if o_bar <= 0 || k < 0 || !(0..=PPM).contains(&alpha_ppm) || beta_ppm < 0 {
        return Err(CalibError::BadParams);
    }
    let num = i128::from(beta_ppm) * i128::from(PPM - alpha_ppm) * i128::from(k + 1);
    let den = i128::from(o_bar) * i128::from(PPM);
    Ok(((num + den - 1) / den) as i64)
}

/// f_min in ppm: the share of residuals that would break the SLO even at the
/// smallest budget, i.e. residual > floor_us, where floor_us = S_D - delta - t_hat(N_min).
pub fn f_min_ppm(residuals: &[i64], floor_us: i64) -> i64 {
    if residuals.is_empty() {
        return 0;
    }
    let over = residuals.iter().filter(|&&r| r > floor_us).count() as i64;
    over * PPM / residuals.len() as i64
}

/// Q: the residual exceeded by at most `share_ppm` of the residuals. With the
/// residuals sorted ascending, Q = r_(j) for j = ceil((1 - s) * n), 1-based.
pub fn tail_q(residuals: &[i64], share_ppm: i64) -> Result<i64, CalibError> {
    if residuals.is_empty() {
        return Err(CalibError::TooFewSamples);
    }
    if !(0..PPM).contains(&share_ppm) {
        return Err(CalibError::BadShare);
    }
    let mut r = residuals.to_vec();
    r.sort_unstable();
    let n = r.len() as i64;
    let j = ((PPM - share_ppm) * n + PPM - 1) / PPM;
    let j = j.clamp(1, n);
    Ok(r[(j - 1) as usize])
}

/// Budget result: N* and whether it sits at the minimum (infeasible SLO).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub n_star: i64,
    pub infeasible: bool,
}

/// N* = max{N in [b_ref, n_max] : t_hat(N) + q_us <= slo_us}, where the reference
/// step has `b_ref` decode sequences with context term `ctx_ref`, and N is its total
/// query-token count (prefill part N - b_ref). `slo_us` is S_D - delta.
pub fn n_star(
    model: &CostModel,
    b_ref: i64,
    ctx_ref: i64,
    q_us: i64,
    slo_us: i64,
    n_max: i64,
) -> Result<Budget, CalibError> {
    if model.c_p_us < 0 || n_max < b_ref || b_ref < 0 {
        return Err(CalibError::BadParams);
    }
    let pred = |n: i64| model.predict(n - b_ref, b_ref, ctx_ref) + q_us;
    let mut best: Option<i64> = None;
    for n in b_ref..=n_max {
        if pred(n) <= slo_us {
            best = Some(n);
        }
    }
    match best {
        Some(n) => Ok(Budget { n_star: n, infeasible: n == b_ref }),
        None => Ok(Budget { n_star: b_ref, infeasible: true }),
    }
}

/// Algorithm 1 end to end: fit, residuals, share, Q and N*.
/// `beta_ppm`, `alpha_ppm`, `k`, `o_bar` as in [`eta_ppm`].
#[allow(clippy::too_many_arguments)]
pub fn calibrate(
    samples: &[CalibSample],
    beta_ppm: i64,
    alpha_ppm: i64,
    k: i64,
    o_bar: i64,
    slo_us: i64,
    b_ref: i64,
    ctx_ref: i64,
    n_max: i64,
) -> Result<(CostModel, Budget), CalibError> {
    let model = fit(samples)?;
    let res = residuals(&model, samples);
    let eta = eta_ppm(beta_ppm, alpha_ppm, k, o_bar)?;
    let floor_min = slo_us - model.predict(0, b_ref, ctx_ref);
    let share = eta + f_min_ppm(&res, floor_min);
    if share >= PPM {
        return Err(CalibError::BadShare);
    }
    let q = tail_q(&res, share)?;
    let budget = n_star(&model, b_ref, ctx_ref, q, slo_us, n_max)?;
    Ok((model, budget))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(p: i64, b: i64, ctx: i64, t: i64) -> CalibSample {
        CalibSample { prefill_tokens: p, decode_seqs: b, ctx_term: ctx, t_us: t }
    }

    #[test]
    fn b4_velserve_fit_recovers_known_coefficients() {
        let truth = CostModel { a_us: 5_000, c_p_us: 20, c_d_us: 300, g_us: 7 };
        let mut v = Vec::new();
        for p in [0i64, 64, 128, 512] {
            for b in [1i64, 4, 8] {
                for ctx in [100i64, 2_000, 9_000] {
                    v.push(s(p, b, ctx, truth.predict(p, b, ctx)));
                }
            }
        }
        assert_eq!(fit(&v).unwrap(), truth);
        assert_eq!(fit(&v[..3]), Err(CalibError::TooFewSamples));
    }

    #[test]
    fn b4_velserve_rank_q_hand_value() {
        let r: Vec<i64> = (1..=100).rev().collect();
        // 5% share: j = ceil(0.95 * 100) = 95, so Q = 95th smallest = 95.
        assert_eq!(tail_q(&r, 50_000), Ok(95));
        // 0% share: the maximum.
        assert_eq!(tail_q(&r, 0), Ok(100));
        // eta example from the design: beta 1, alpha 0.99, k 0, o_bar 100 -> 100 ppm.
        assert_eq!(eta_ppm(1_000_000, 990_000, 0, 100), Ok(100));
        // f_min: residuals above 90 are 91..=100, i.e. 10% of 100.
        assert_eq!(f_min_ppm(&r, 90), 100_000);
        assert_eq!(tail_q(&r, 1_000_000), Err(CalibError::BadShare));
    }

    #[test]
    fn b4_velserve_nstar_monotone_and_infeasible() {
        let m = CostModel { a_us: 0, c_p_us: 10, c_d_us: 0, g_us: 0 };
        // t(N) = 10 N for b_ref 0; SLO 1000 us, no margin: N* = 100.
        assert_eq!(n_star(&m, 0, 0, 0, 1_000, 512), Ok(Budget { n_star: 100, infeasible: false }));
        // A margin of 500 us halves the budget.
        assert_eq!(n_star(&m, 0, 0, 500, 1_000, 512).unwrap().n_star, 50);
        // Even the minimum misses the SLO: infeasible, N* at the minimum.
        let m2 = CostModel { a_us: 2_000, ..m };
        assert_eq!(n_star(&m2, 0, 0, 0, 1_000, 512), Ok(Budget { n_star: 0, infeasible: true }));
        let neg = CostModel { c_p_us: -1, ..m };
        assert_eq!(n_star(&neg, 0, 0, 0, 1_000, 512), Err(CalibError::BadParams));
    }

    #[test]
    fn b4_velserve_calibrate_end_to_end_is_deterministic() {
        let truth = CostModel { a_us: 12_000, c_p_us: 600, c_d_us: 0, g_us: 1 };
        let mut v = Vec::new();
        for p in [0i64, 128, 256, 512] {
            for b in [1i64, 8] {
                for ctx in [1_000i64, 8_000, 16_000] {
                    v.push(s(p, b, ctx, truth.predict(p, b, ctx)));
                }
            }
        }
        let a = calibrate(&v, 1_000_000, 990_000, 0, 100, 95_000, 8, 8_000, 512).unwrap();
        let b = calibrate(&v, 1_000_000, 990_000, 0, 100, 95_000, 8, 8_000, 512).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.0, truth);
        assert!(!a.1.infeasible);
        // Roughly (95000 - 12000 - 8000) / 600 prefill tokens plus 8 decode slots.
        assert!(a.1.n_star > 8 && a.1.n_star < 512);
    }
}

/// B4 item (e): split memory M between the KV pool and the recurrent-state pool
/// (makespan Eqs. 5-7): M_kv = M * F_kv / (F_kv + F_state), rounded down; M_state = the
/// rest; C = floor(M / (F_kv + F_state)) trajectories. Integer arithmetic only.
pub fn memory_split(m: i64, f_kv: i64, f_state: i64) -> Result<(i64, i64, i64), CalibError> {
    let total = f_kv.checked_add(f_state).ok_or(CalibError::BadParams)?;
    if m < 0 || f_kv < 0 || f_state < 0 || total == 0 {
        return Err(CalibError::BadParams);
    }
    let m_kv = ((i128::from(m) * i128::from(f_kv)) / i128::from(total)) as i64;
    Ok((m_kv, m - m_kv, m / total))
}

#[cfg(test)]
mod b4_memsplit_tests {
    use super::*;

    #[test]
    fn b4_memsplit_makespan_worked_example() {
        assert_eq!(memory_split(3_000_000, 1000, 500).unwrap(), (2_000_000, 1_000_000, 2000));
    }

    #[test]
    fn b4_memsplit_rejects_bad_params() {
        assert!(matches!(memory_split(-1, 1000, 500), Err(CalibError::BadParams)));
        assert!(matches!(memory_split(10, 0, 0), Err(CalibError::BadParams)));
    }
}
