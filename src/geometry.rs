//! Relative projection residual in a learned evidence span, plus a signed nearest-neighbor check.
use nalgebra::{linalg::SVD, DMatrix};
use rayon::prelude::*;
use wide::f64x4;

type Result<T> = std::result::Result<T, &'static str>;
pub const MAX_DOCS: usize = 128;
pub const MAX_DIM: usize = 8192;

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a4, ar) = a.as_chunks::<4>();
    let (b4, br) = b.as_chunks::<4>();
    let (blocks_a, tail_a) = a4.as_chunks::<4>();
    let (blocks_b, tail_b) = b4.as_chunks::<4>();
    // Independent accumulators reduce the dependency chain on long rows.
    let mut partial = [f64x4::splat(0.); 4];
    for (x, y) in blocks_a.iter().zip(blocks_b) {
        for lane in 0..4 {
            partial[lane] += f64x4::from_array(x[lane]) * f64x4::from_array(y[lane]);
        }
    }
    let mut acc = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    for (&x, &y) in tail_a.iter().zip(tail_b) {
        acc += f64x4::from_array(x) * f64x4::from_array(y);
    }
    ar.iter()
        .zip(br)
        .fold(acc.reduce_add(), |s, (x, y)| s + x * y)
}

fn unit(mut v: Vec<f64>, d: usize) -> Result<Vec<f64>> {
    if v.len() != d || d == 0 || d > MAX_DIM {
        return Err("invalid embedding dimension");
    }
    // Fast path when the squared norm is representable. Retry with scaling for
    // subnormals and overflow. Non-finite inputs cannot enter this fast path.
    let sq = dot(&v, &v);
    if sq.is_normal() && sq > 0. {
        let factor = 1. / sq.sqrt();
        for x in &mut v {
            *x *= factor;
        }
        return Ok(v);
    }
    if !v.iter().all(|x| x.is_finite()) {
        return Err("non-finite embedding");
    }
    // Scaling before squaring also handles magnitudes near f64::MAX and subnormals.
    let scale = v.iter().map(|x| x.abs()).fold(0., f64::max);
    if scale == 0. {
        return Err("a zero vector has no direction");
    }
    for x in &mut v {
        *x /= scale;
    }
    let n = dot(&v, &v).sqrt();
    for x in &mut v {
        *x /= n;
    }
    Ok(v)
}

#[derive(Debug)]
pub struct Space {
    docs: Vec<Vec<f64>>,
    basis: Vec<Vec<f64>>,
    pub retained: f64,
    inverse_columns: Option<Vec<Vec<f64>>>,
}

#[derive(Debug)]
pub struct Score {
    pub residual: f64,
    pub cosine: f64,
    pub nearest: usize,
}

impl Space {
    pub fn fit(rows: Vec<Vec<f64>>, limit: usize, rtol: f64) -> Result<Self> {
        if rows.is_empty() || rows.len() > MAX_DOCS {
            return Err("expected 1 to 128 evidence vectors");
        }
        if limit == 0 || !(0.0..1.0).contains(&rtol) {
            return Err("rank must be positive and rtol in [0,1)");
        }
        let dim = rows[0].len();
        let docs = rows
            .into_iter()
            .map(|v| unit(v, dim))
            .collect::<Result<Vec<_>>>()?;
        let matrix = DMatrix::from_iterator(dim, docs.len(), docs.iter().flatten().copied());
        // Recover the retained span from the original columns. Accumulating U
        // directly can mix a discarded near-null direction into the projection.
        let svd = SVD::try_new(matrix.clone(), false, true, f64::EPSILON * 5., 4096)
            .ok_or("SVD did not converge")?;
        let vt = svd.v_t.ok_or("missing right singular vectors")?;
        let s = svd.singular_values;
        let threshold = s[0] * rtol.max(dim.max(docs.len()) as f64 * f64::EPSILON);
        let rank = s.iter().take(limit).take_while(|&&x| x > threshold).count();
        if rank == 0 || rank > vt.nrows() || !s.iter().chain(vt.iter()).all(|x| x.is_finite()) {
            return Err("unstable decomposition");
        }
        let span = if rank == docs.len() {
            matrix
        } else {
            matrix * vt.rows(0, rank).transpose()
        };
        let qr = span.qr();
        if qr
            .r()
            .diagonal()
            .iter()
            .any(|x| !x.is_finite() || x.abs() < threshold * 0.5)
        {
            return Err("dependent retained directions");
        }
        // Full rank, well-conditioned, tall A = QR: reuse A^T x (cosines)
        // to obtain Q^T x via R^{-T}. Keep the direct path for unstable spans.
        let inverse_columns = if rank == docs.len() && dim >= 4 * rank && s[0] <= 4.0 * s[rank - 1]
        {
            qr.r()
                .try_inverse()
                .filter(|r| r.iter().all(|x| x.is_finite()))
                .map(|r| {
                    (0..rank)
                        .map(|i| r.column(i).as_slice()[..=i].to_vec())
                        .collect()
                })
        } else {
            None
        };
        let u = qr.q();
        if !u.iter().all(|x| x.is_finite()) {
            return Err("unstable orthogonal basis");
        }
        let basis = (0..rank).map(|i| u.column(i).as_slice().to_vec()).collect();
        let retained =
            (s.iter().take(rank).map(|x| x * x).sum::<f64>() / s.norm_squared()).clamp(0., 1.);
        Ok(Self {
            docs,
            inverse_columns,
            basis,
            retained,
        })
    }
    pub fn dimension(&self) -> usize {
        self.docs[0].len()
    }
    pub fn rank(&self) -> usize {
        self.basis.len()
    }
    /// Score independent queries in parallel. A malformed row rejects the batch.
    pub fn score_batch(&self, rows: Vec<Vec<f64>>) -> Result<Vec<Score>> {
        if rows.is_empty() || rows.len() > 65536 || rows.len() * self.dimension() > 8 * 1024 * 1024
        {
            return Err("invalid batch size");
        }
        rows.into_par_iter()
            .with_min_len(32)
            .map(|x| self.score(x))
            .collect()
    }
    pub fn score(&self, vector: Vec<f64>) -> Result<Score> {
        let x = unit(vector, self.docs[0].len())?;
        let mut cosines = [0.; MAX_DOCS];
        for (value, doc) in cosines.iter_mut().zip(&self.docs) {
            *value = dot(doc, &x);
        }
        Ok(self.finish(x, &cosines))
    }

    #[cfg(feature = "pyo3")]
    pub(crate) fn score_tile(&self, rows: Vec<Vec<f64>>) -> Result<Vec<Score>> {
        if rows.len() != 4 || self.dimension() < 128 || !self.dimension().is_multiple_of(16) {
            return rows.into_iter().map(|row| self.score(row)).collect();
        }
        let rows: [Vec<f64>; 4] = rows
            .into_iter()
            .map(|row| unit(row, self.dimension()))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| "invalid tile size")?;
        let mut dots = [[0.; MAX_DOCS]; 4];
        for (j, doc) in self.docs.iter().enumerate() {
            let mut sums = [[f64x4::splat(0.); 4]; 4];
            let (chunks, tail) = doc.as_chunks::<16>();
            let parts = rows.each_ref().map(|r| r.as_chunks::<16>());
            for (i, chunk) in chunks.iter().enumerate() {
                for (lane, block) in chunk.as_chunks::<4>().0.iter().enumerate() {
                    let d = f64x4::from_array(*block);
                    for k in 0..4 {
                        sums[k][lane] +=
                            d * f64x4::from_array(parts[k].0[i].as_chunks::<4>().0[lane]);
                    }
                }
            }
            for k in 0..4 {
                let [a, b, c, d] = sums[k];
                dots[k][j] = tail
                    .iter()
                    .zip(parts[k].1)
                    .fold(((a + b) + (c + d)).reduce_add(), |acc, (u, v)| acc + u * v);
            }
        }
        Ok(rows
            .into_iter()
            .zip(&dots)
            .map(|(x, c)| self.finish(x, c))
            .collect())
    }

    fn finish(&self, x: Vec<f64>, cosines: &[f64; MAX_DOCS]) -> Score {
        let (mut cosine, mut nearest) = (f64::NEG_INFINITY, 0);
        for (i, &c) in cosines[..self.docs.len()].iter().enumerate() {
            if c > cosine {
                cosine = c;
                nearest = i;
            }
        }
        // Pythagoras avoids a second matrix pass. Near the span, subtract
        // directly because 1 - ||U^T x||² suffers catastrophic cancellation.
        let energy: f64 = match &self.inverse_columns {
            Some(cols) => cols
                .iter()
                .map(|col| dot(col, &cosines[..col.len()]).powi(2))
                .sum(),
            None => self.basis.iter().map(|b| dot(b, &x).powi(2)).sum(),
        };
        let residual = if energy < 1.0 - 1e-6 {
            (1.0 - energy).sqrt()
        } else {
            let mut err = x.clone();
            for b in &self.basis {
                let w = dot(b, &x);
                for (r, y) in err.iter_mut().zip(b) {
                    *r -= w * y;
                }
            }
            dot(&err, &err).sqrt().min(1.)
        };
        Score {
            residual,
            cosine: cosine.clamp(-1., 1.),
            nearest,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordered_batch() -> Result<()> {
        let space = Space::fit(vec![vec![1., 0.], vec![0., 1.]], 2, 1e-6)?;
        let rows = space.score_batch(vec![vec![0., 1.], vec![1., 0.]])?;
        assert_eq!(rows.iter().map(|s| s.nearest).collect::<Vec<_>>(), [1, 0]);
        assert!(space.score_batch(vec![vec![0., 0.]]).is_err());
        Ok(())
    }
    #[test]
    fn simd_and_scalar_agree_with_tails() {
        for n in [1, 2, 3, 4, 7, 16, 127, 769, 8192] {
            let v: Vec<_> = (0..n).map(|i| (i as f64).sin()).collect();
            let w: Vec<_> = (0..n).map(|i| (i as f64).cos()).collect();
            let expected: f64 = v.iter().zip(&w).map(|(a, b)| a * b).sum();
            assert!((expected - dot(&v, &w)).abs() < 1e-11);
        }
    }
    #[test]
    fn direction_and_scale() {
        let space = Space::fit(vec![vec![f64::MAX, 0.], vec![1e-300, 0.]], 2, 1e-10).unwrap();
        assert_eq!(space.rank(), 1);
        let s = space.score(vec![-1., 0.]).unwrap();
        assert!(s.residual < 1e-12 && s.cosine < 0.);
        assert_eq!(
            space.score(vec![0., f64::from_bits(1)]).unwrap().residual,
            1.
        );
    }
}
