//! The gated feed-forward block as rows per unit, the linear top-k reads over
//! it and over a fitted single-key table, and a meter of the rows a read
//! touched (ONE_MIND.md §3.7.10 part 2; packet TC-0).
//!
//! Provenance: written in this repository (2026-12-23, packet TC-0; card
//! evidence/review/tc-r22.txt); no source counterpart. Callers:
//! `om-ffread score` (packet T-6), tests/ff_read.rs.
//!
//! §3.7.10 reads a feed-forward block as a memory of keys and values and asks
//! whether a read of a few of them can stand in for the block at fewer bytes
//! a token. That question has a kill line in bytes, and the counts it was
//! compared with ([`crate::mind_read`]) are formulas for a two-matrix block
//! that no read path feeds. The served block is gated: three matrices. This
//! module states the block as it is, gives the reads that could replace it,
//! and counts every row where the read uses it, so the kill line is read off
//! the code path.
//!
//! A gated block has, per unit `j`, a gate row, an up row and a value row
//! (column `j` of the output projection). Its coefficient is
//! `a_j = silu(gate_j . h) * (up_j . h)` and its output is the sum of
//! `a_j * value_j`. The coefficients are signed and unnormalised, which a
//! softmax read cannot be: its output is a convex combination of value rows.
//!
//! Nothing here says a read is close to the block on a real hidden state.
//! No shape of a served model is a constant in this file.

/// Why a call was refused. The name is the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// The hidden state had length 0, or the table had no unit.
    Empty,
    /// A row, a table or a bias of the wrong length.
    DimMismatch,
    /// `k` was 0 or above the unit count.
    TopK,
    /// A scalar, a score or an output element was not finite.
    Input,
    /// A row cost with 0 bits, more than 32 bits or a group of 0, or a count
    /// that leaves `u64`.
    Cost,
}

/// One gated block, one row per unit. `value[j]` is column `j` of the output
/// projection, held as a row of length `d`.
#[derive(Clone, Copy, Debug)]
pub struct Gated<'a> {
    pub gate: &'a [Vec<f64>],
    pub up: &'a [Vec<f64>],
    pub value: &'a [Vec<f64>],
}

/// A fitted single-key table (the transcoder form): one key row and bias per
/// feature, one value row per feature, and an output bias.
#[derive(Clone, Copy, Debug)]
pub struct Keyed<'a> {
    pub key: &'a [Vec<f64>],
    pub key_bias: &'a [f64],
    pub value: &'a [Vec<f64>],
    pub out_bias: &'a [f64],
}

/// Which units a gated read keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select {
    /// Every unit: the block itself.
    All,
    /// The `k` units with the largest `|silu(gate_j . h)|`. The up row is read
    /// for the kept units only.
    GateTopK(usize),
    /// The `k` units with the largest `|a_j|`. Every gate and up row is read.
    CoefTopK(usize),
}

/// Rows and scalars one read touched, the entry checks left out. Incremented
/// where a row is used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Touched {
    pub key_rows: u64,
    pub value_rows: u64,
    pub scalars: u64,
}

/// What a row costs in a store: codes of `bits` bits, and `side` bytes for
/// every group of `group` elements (a scale and a bias, say).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowCost {
    pub bits: u8,
    pub group: u32,
    pub side: u32,
}

/// Every row and scalar the arithmetic of a read uses goes through this, so
/// the counts are of what the read needed and are not computed from the sizes
/// afterwards. They are not every byte the call looked at: the entry checks
/// ([`rows_fit`]) read every row once, to refuse a scalar that is not finite
/// even in a row the read then does not need, and that pass is not counted.
/// A store that vouches for its rows does not need it.
#[derive(Default)]
struct Meter {
    touched: Touched,
}

impl Meter {
    fn key<'a>(&mut self, row: &'a [f64]) -> &'a [f64] {
        self.touched.key_rows += 1;
        row
    }

    fn value<'a>(&mut self, row: &'a [f64]) -> &'a [f64] {
        self.touched.value_rows += 1;
        row
    }

    fn scalar(&mut self, x: f64) -> f64 {
        self.touched.scalars += 1;
        x
    }
}

/// Sum in index order, no re-association (as `mind_read` sums).
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn finite(x: f64) -> Result<f64, Refuse> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Refuse::Input)
    }
}

fn rows_fit(rows: &[Vec<f64>], units: usize, d: usize) -> Result<(), Refuse> {
    if rows.len() != units || rows.iter().any(|r| r.len() != d) {
        return Err(Refuse::DimMismatch);
    }
    if rows.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Refuse::Input);
    }
    Ok(())
}

/// The `k` indices with the largest scores, ties to the lower index, returned
/// in ascending index order.
fn top(scores: &[f64], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
    order.truncate(k);
    order.sort_unstable();
    order
}

fn add_scaled(y: &mut [f64], coefficient: f64, row: &[f64]) {
    for (out, v) in y.iter_mut().zip(row) {
        *out += coefficient * v;
    }
}

fn checked(y: Vec<f64>, touched: Touched) -> Result<(Vec<f64>, Touched), Refuse> {
    if y.iter().any(|x| !x.is_finite()) {
        return Err(Refuse::Input);
    }
    Ok((y, touched))
}

/// A read of a gated block. `All` is the block: `y = sum over j ascending of
/// a_j * value[j]`. `GateTopK(k)` and `CoefTopK(k)` keep `k` units by the
/// magnitude of their score, ties to the lower index, and sum the kept units
/// in ascending index, so at `k = n` both equal `All` bit for bit.
///
/// Rows touched: `All` reads `(2n, n)` key and value rows, `GateTopK(k)`
/// `(n + k, k)`, `CoefTopK(k)` `(2n, k)`.
pub fn read_gated(
    h: &[f64],
    ff: &Gated<'_>,
    select: Select,
) -> Result<(Vec<f64>, Touched), Refuse> {
    let (d, n) = (h.len(), ff.gate.len());
    if d == 0 || n == 0 {
        return Err(Refuse::Empty);
    }
    rows_fit(ff.gate, n, d)?;
    rows_fit(ff.up, n, d)?;
    rows_fit(ff.value, n, d)?;
    if h.iter().any(|x| !x.is_finite()) {
        return Err(Refuse::Input);
    }
    if let Select::GateTopK(k) | Select::CoefTopK(k) = select {
        if k == 0 || k > n {
            return Err(Refuse::TopK);
        }
    }
    let mut m = Meter::default();
    let mut y = vec![0.0; d];
    let mut gates = Vec::with_capacity(n);
    for row in ff.gate {
        gates.push(finite(silu(dot(m.key(row), h)))?);
    }
    let kept: Vec<(usize, f64)> = match select {
        Select::GateTopK(k) => {
            let scores: Vec<f64> = gates.iter().map(|g| g.abs()).collect();
            let mut kept = Vec::with_capacity(k);
            for j in top(&scores, k) {
                kept.push((j, finite(gates[j] * dot(m.key(&ff.up[j]), h))?));
            }
            kept
        }
        Select::All | Select::CoefTopK(_) => {
            let mut coefficients = Vec::with_capacity(n);
            for (j, g) in gates.iter().enumerate() {
                coefficients.push(finite(g * dot(m.key(&ff.up[j]), h))?);
            }
            match select {
                Select::CoefTopK(k) => {
                    let scores: Vec<f64> = coefficients.iter().map(|a| a.abs()).collect();
                    top(&scores, k)
                        .into_iter()
                        .map(|j| (j, coefficients[j]))
                        .collect()
                }
                _ => coefficients.into_iter().enumerate().collect(),
            }
        }
    };
    for (j, a) in kept {
        add_scaled(&mut y, a, m.value(&ff.value[j]));
    }
    checked(y, m.touched)
}

/// A read of a fitted single-key table. `p_i = key[i] . h + key_bias[i]` for
/// every feature; the `top_k` largest `p_i` (signed) are kept, ties to the
/// lower index; a kept feature's coefficient is `max(p_i, 0)`, and one whose
/// coefficient is 0 reads no value row.
/// `y = out_bias + sum over kept i ascending of coefficient * value[i]`.
///
/// Rows touched: every key row, the value rows of kept features with
/// `p_i > 0`, and `m + d` scalars (the biases).
pub fn read_keyed(h: &[f64], ff: &Keyed<'_>, top_k: usize) -> Result<(Vec<f64>, Touched), Refuse> {
    let (d, features) = (h.len(), ff.key.len());
    if d == 0 || features == 0 {
        return Err(Refuse::Empty);
    }
    rows_fit(ff.key, features, d)?;
    rows_fit(ff.value, features, d)?;
    if ff.key_bias.len() != features || ff.out_bias.len() != d {
        return Err(Refuse::DimMismatch);
    }
    let scalars = h.iter().chain(ff.key_bias).chain(ff.out_bias);
    if scalars.into_iter().any(|x| !x.is_finite()) {
        return Err(Refuse::Input);
    }
    if top_k == 0 || top_k > features {
        return Err(Refuse::TopK);
    }
    let mut m = Meter::default();
    let mut scores = Vec::with_capacity(features);
    for (row, bias) in ff.key.iter().zip(ff.key_bias) {
        scores.push(finite(dot(m.key(row), h) + m.scalar(*bias))?);
    }
    let mut y: Vec<f64> = ff.out_bias.iter().map(|b| m.scalar(*b)).collect();
    for i in top(&scores, top_k) {
        if scores[i] > 0.0 {
            add_scaled(&mut y, scores[i], m.value(&ff.value[i]));
        }
    }
    checked(y, m.touched)
}

impl RowCost {
    /// `ceil(len * bits / 8) + ceil(len / group) * side`.
    pub fn row_bytes(self, len: usize) -> Result<u64, Refuse> {
        if self.bits == 0 || self.bits > 32 || self.group == 0 {
            return Err(Refuse::Cost);
        }
        let len = u64::try_from(len).map_err(|_| Refuse::Cost)?;
        let codes = len
            .checked_mul(u64::from(self.bits))
            .ok_or(Refuse::Cost)?
            .div_ceil(8);
        let groups = len.div_ceil(u64::from(self.group));
        groups
            .checked_mul(u64::from(self.side))
            .and_then(|side| side.checked_add(codes))
            .ok_or(Refuse::Cost)
    }
}

impl Touched {
    /// The bytes these rows cost: key and value rows of length `d` at their
    /// own costs, and `scalar_bytes` a scalar.
    pub fn bytes(
        self,
        d: usize,
        key: RowCost,
        value: RowCost,
        scalar_bytes: u32,
    ) -> Result<u64, Refuse> {
        let keys = self.key_rows.checked_mul(key.row_bytes(d)?);
        let values = self.value_rows.checked_mul(value.row_bytes(d)?);
        let scalars = self.scalars.checked_mul(u64::from(scalar_bytes));
        keys.zip(values)
            .zip(scalars)
            .and_then(|((k, v), s)| k.checked_add(v)?.checked_add(s))
            .ok_or(Refuse::Cost)
    }
}

/// The bytes one token reads from a block's own weights in the checkpoint's
/// layout: `units` rows of length `d` for the up matrix, as many again for the
/// gate matrix when the block is gated, and `d` rows of length `units` for the
/// output projection. It equals [`Touched::bytes`] of the whole block only
/// where both `d` and `units` are multiples of the cost's group: a partial
/// group is paid for along the rows as they are stored.
pub fn block_bytes(d: usize, units: usize, gated: bool, cost: RowCost) -> Result<u64, Refuse> {
    if d == 0 || units == 0 {
        return Err(Refuse::Empty);
    }
    let units_u = u64::try_from(units).map_err(|_| Refuse::Cost)?;
    let d_u = u64::try_from(d).map_err(|_| Refuse::Cost)?;
    let inward = units_u
        .checked_mul(if gated { 2 } else { 1 })
        .and_then(|rows| rows.checked_mul(cost.row_bytes(d).ok()?));
    let outward = d_u.checked_mul(cost.row_bytes(units)?);
    inward
        .zip(outward)
        .and_then(|(a, b)| a.checked_add(b))
        .ok_or(Refuse::Cost)
}

/// The widest fitted table a dense scan can read for fewer bytes than the
/// block: the largest `m >= k` with
/// `m * (key.row_bytes(d) + scalar_bytes) + k * value.row_bytes(d) + d * scalar_bytes < block`.
/// `None` when there is none.
pub fn break_even_width(
    d: usize,
    k: usize,
    block: u64,
    key: RowCost,
    value: RowCost,
    scalar_bytes: u32,
) -> Result<Option<u64>, Refuse> {
    if d == 0 {
        return Err(Refuse::Empty);
    }
    if k == 0 {
        return Err(Refuse::TopK);
    }
    let k = u64::try_from(k).map_err(|_| Refuse::Cost)?;
    let d_u = u64::try_from(d).map_err(|_| Refuse::Cost)?;
    let scalar = u64::from(scalar_bytes);
    let per_feature = key.row_bytes(d)?.checked_add(scalar).ok_or(Refuse::Cost)?;
    let fixed = k
        .checked_mul(value.row_bytes(d)?)
        .zip(d_u.checked_mul(scalar))
        .and_then(|(a, b)| a.checked_add(b))
        .ok_or(Refuse::Cost)?;
    // m * per_feature < block - fixed, in integers.
    let Some(room) = block.checked_sub(fixed).and_then(|r| r.checked_sub(1)) else {
        return Ok(None);
    };
    let widest = room / per_feature;
    Ok((widest >= k).then_some(widest))
}
