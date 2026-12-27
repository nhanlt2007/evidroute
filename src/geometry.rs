//! Relative projection residual in a learned evidence span, plus a signed nearest-neighbor check.
use nalgebra::{linalg::SVD, DMatrix};
use wide::f64x4;

type Result<T> = std::result::Result<T, &'static str>;
pub const MAX_DOCS: usize = 128;
pub const MAX_DIM: usize = 8192;

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let (a4, ar) = a.as_chunks::<4>();
    let (b4, br) = b.as_chunks::<4>();
    let mut acc = f64x4::splat(0.);
    for (&x, &y) in a4.iter().zip(b4) {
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
        // Thin left singular vectors of [doc_1, ..., doc_n]. Never form a d-by-d projector.
        let svd = SVD::try_new(matrix, true, false, f64::EPSILON * 5., 4096)
            .ok_or("SVD did not converge")?;
        let u = svd.u.ok_or("missing basis")?;
        let s = svd.singular_values;
        let threshold = s[0] * rtol.max(dim.max(docs.len()) as f64 * f64::EPSILON);
        let rank = s.iter().take(limit).take_while(|&&x| x > threshold).count();
        if rank == 0 || !s.iter().chain(u.iter()).all(|x| x.is_finite()) {
            return Err("unstable decomposition");
        }
        let basis = (0..rank).map(|i| u.column(i).as_slice().to_vec()).collect();
        let retained =
            (s.iter().take(rank).map(|x| x * x).sum::<f64>() / s.norm_squared()).clamp(0., 1.);
        Ok(Self {
            docs,
            basis,
            retained,
        })
    }
    pub fn rank(&self) -> usize {
        self.basis.len()
    }
    pub fn score(&self, vector: Vec<f64>) -> Result<Score> {
        let x = unit(vector, self.docs[0].len())?;
        let (mut cosine, mut nearest) = (f64::NEG_INFINITY, 0);
        for (i, d) in self.docs.iter().enumerate() {
            let c = dot(d, &x);
            if c > cosine {
                cosine = c;
                nearest = i;
            }
        }
        // Direct subtraction avoids cancellation in sqrt(1 - ||U^T x||²) near zero.
        let mut err = x.clone();
        for b in &self.basis {
            let w = dot(b, &x);
            for (r, y) in err.iter_mut().zip(b) {
                *r -= w * y;
            }
        }
        Ok(Score {
            residual: dot(&err, &err).sqrt().min(1.),
            cosine: cosine.clamp(-1., 1.),
            nearest,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
