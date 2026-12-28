//! Relative projection residual in a learned evidence span, plus a signed nearest-neighbor check.
use nalgebra::{linalg::SVD, DMatrix};
use rayon::prelude::*;
use wide::{f64x2, f64x4};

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

pub(crate) fn unit(mut v: Vec<f64>, d: usize) -> Result<Vec<f64>> {
    normalize(&mut v, d)?;
    Ok(v)
}

pub(crate) fn normalize(v: &mut [f64], d: usize) -> Result<()> {
    if v.len() != d || d == 0 || d > MAX_DIM {
        return Err("invalid embedding dimension");
    }
    // Fast path when the squared norm is representable. Retry with scaling for
    // subnormals and overflow. Non-finite inputs cannot enter this fast path.
    let sq = dot(v, v);
    if sq.is_normal() && sq > 0. {
        let factor = 1. / sq.sqrt();
        for x in v.iter_mut() {
            *x *= factor;
        }
        return Ok(());
    }
    if !v.iter().all(|x| x.is_finite()) {
        return Err("non-finite embedding");
    }
    // Scaling before squaring also handles magnitudes near f64::MAX and subnormals.
    let scale = v.iter().map(|x| x.abs()).fold(0., f64::max);
    if scale == 0. {
        return Err("a zero vector has no direction");
    }
    for x in v.iter_mut() {
        *x /= scale;
    }
    let n = dot(v, v).sqrt();
    for x in v.iter_mut() {
        *x /= n;
    }
    Ok(())
}

// The scalar and batch paths use the same lanes and summation order.
#[inline]
fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (x, l) = a.as_chunks::<2>();
    let (y, r) = b.as_chunks::<2>();
    let acc = x.iter().zip(y).fold(f64x2::splat(0.), |acc, (u, v)| {
        f64x2::from_array(*u).mul_add(f64x2::from_array(*v), acc)
    });
    l.iter()
        .zip(r)
        .fold(acc.reduce_add(), |s, (a, b)| s + a * b)
}

#[cfg(feature = "pyo3")]
#[inline]
fn tile_dot<const K: usize>(docs: &[Vec<f64>; K], queries: [&Vec<f64>; 4]) -> [[f64; K]; 4] {
    let parts = queries.map(|r| r.as_chunks::<2>());
    let sources = docs.each_ref().map(|r| r.as_chunks::<2>());
    // Slice once before the multiply loop so each lane has a common bound.
    let len = sources[0].0.len();
    let src = sources.map(|v| &v.0[..len]);
    let x = parts.map(|v| &v.0[..len]);
    let mut dots = [[f64x2::splat(0.); K]; 4];
    for i in 0..len {
        let columns = src.map(|d| f64x2::from_array(d[i]));
        for (row, part) in dots.iter_mut().zip(x) {
            let q = f64x2::from_array(part[i]);
            for (sum, column) in row.iter_mut().zip(columns) {
                *sum = column.mul_add(q, *sum);
            }
        }
    }
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            sources[j]
                .1
                .iter()
                .zip(parts[i].1)
                .fold(dots[i][j].reduce_add(), |s, (a, b)| s + a * b)
        })
    })
}

/// Nonzero query coordinates only. The dense row remains available for the
/// direct residual path. A dense batch exits after scanning part of one row.
#[cfg(feature = "pyo3")]
pub(crate) struct ActiveColumns(Vec<Vec<(u16, f64)>>);

#[cfg(feature = "pyo3")]
impl ActiveColumns {
    pub(crate) fn detect(rows: &[Vec<f64>]) -> Option<Self> {
        let mut columns = Vec::with_capacity(rows.len());
        for row in rows {
            if row.len() < 128 {
                return None;
            }
            let mut ids = Vec::new();
            for (k, &val) in row.iter().enumerate() {
                if val != 0. {
                    // MAX_DIM fits in a u16. Cap auxiliary storage and work.
                    if ids.len() >= row.len() / 32 {
                        return None;
                    }
                    ids.push((k as u16, val));
                }
            }
            columns.push(ids);
        }
        Some(Self(columns))
    }
}

#[derive(Debug)]
pub struct Space {
    #[cfg(feature = "pyo3")]
    by_feature: std::sync::OnceLock<Vec<f64>>,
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
            #[cfg(feature = "pyo3")]
            by_feature: Default::default(),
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
            *value = cosine(doc, &x);
        }
        Ok(self.finish(&x, &cosines))
    }

    /// Score an immutable normalized matrix. No projection or result is cached.
    #[cfg(feature = "pyo3")]
    pub(crate) fn prepared(&self, rows: &[Vec<f64>]) -> Vec<(f64, f64, usize)> {
        let mut out = vec![(0., 0., 0); rows.len()];
        if rows.len() <= 4 {
            self.write_tile(rows, &mut out);
            return out;
        }
        rows.par_chunks(4)
            .zip(out.par_chunks_mut(4))
            .with_min_len(4)
            .for_each(|(tile, output)| self.write_tile(tile, output));
        out
    }

    /// Packed native-endian triples. Each worker writes only to its own output slice.
    #[cfg(feature = "pyo3")]
    pub(crate) fn packed(&self, rows: &[Vec<f64>], active: Option<&ActiveColumns>) -> Vec<u8> {
        // Build a feature-major cache only when the sparse kernel actually needs it.
        let sparse = active
            .filter(|_| self.inverse_columns.is_some())
            .map(|columns| {
                let table = self.by_feature.get_or_init(|| {
                    let mut table = Vec::with_capacity(self.dimension() * self.docs.len());
                    for k in 0..self.dimension() {
                        table.extend(self.docs.iter().map(|doc| doc[k]));
                    }
                    table
                });
                (columns, table.as_slice())
            });
        let mut out = vec![0u8; rows.len() * 24];
        // No parallel work to schedule for a single dense tile.
        if sparse.is_none() && rows.len() <= 4 {
            let mut scores = [(0., 0., 0); 4];
            self.write_tile(rows, &mut scores[..rows.len()]);
            Self::store_tile(&mut out, scores);
            return out;
        }

        rows.par_chunks(4)
            .zip(out.par_chunks_mut(4 * 24))
            .with_min_len(if sparse.is_some() { 4 } else { 12 })
            .enumerate()
            .for_each(|(id, (tile, dest))| {
                let mut scores = [(0., 0., 0); 4];
                if let Some((columns, table)) = sparse {
                    for ((row, ids), score) in
                        tile.iter().zip(&columns.0[id * 4..]).zip(&mut scores)
                    {
                        *score = self.sparse_score(row, ids, table);
                    }
                } else {
                    self.write_tile(tile, &mut scores[..tile.len()]);
                }
                Self::store_tile(dest, scores);
            });
        out
    }

    #[cfg(feature = "pyo3")]
    #[inline]
    fn store_tile(dest: &mut [u8], scores: [(f64, f64, usize); 4]) {
        for (row, (residual, cosine, index)) in dest.as_chunks_mut::<24>().0.iter_mut().zip(scores)
        {
            row[..8].copy_from_slice(&residual.to_ne_bytes());
            row[8..16].copy_from_slice(&cosine.to_ne_bytes());
            row[16..].copy_from_slice(&(index as f64).to_ne_bytes());
        }
    }

    #[cfg(feature = "pyo3")]
    #[inline]
    fn sparse_score(&self, row: &[f64], ids: &[(u16, f64)], table: &[f64]) -> (f64, f64, usize) {
        let n = self.docs.len();
        let paired = row.len() & !1;
        let tail = if paired != row.len() { row[paired] } else { 0. };
        // Keep cosine's two independent accumulators and add any odd tail last.
        let normal = ids.split_last().map_or(ids, |(&(last, _), rest)| {
            if usize::from(last) == paired {
                rest
            } else {
                ids
            }
        });
        let mut c = [0.; MAX_DOCS];
        // Broadcast a nonzero only once for each block of eight documents.
        let mut offset = 0;
        while offset + 8 <= n {
            let mut lo = [f64x4::splat(0.); 2];
            let mut hi = lo;
            for &(index, value) in normal {
                let k = usize::from(index);
                let start = k * n + offset;
                let data = &table[start..start + 8];
                let v = f64x4::splat(value);
                let a = f64x4::from_array([data[0], data[1], data[2], data[3]]);
                let b = f64x4::from_array([data[4], data[5], data[6], data[7]]);
                lo[k & 1] = a.mul_add(v, lo[k & 1]);
                hi[k & 1] = b.mul_add(v, hi[k & 1]);
            }
            c[offset..offset + 4].copy_from_slice(&(lo[0] + lo[1]).to_array());
            c[offset + 4..offset + 8].copy_from_slice(&(hi[0] + hi[1]).to_array());
            offset += 8;
        }
        if offset + 4 <= n {
            let mut acc = [f64x4::splat(0.); 2];
            for &(index, value) in normal {
                let k = usize::from(index);
                let start = k * n + offset;
                let d = &table[start..start + 4];
                let a = f64x4::from_array([d[0], d[1], d[2], d[3]]);
                acc[k & 1] = a.mul_add(f64x4::splat(value), acc[k & 1]);
            }
            c[offset..offset + 4].copy_from_slice(&(acc[0] + acc[1]).to_array());
            offset += 4;
        }
        for (j, dest) in c[offset..n].iter_mut().enumerate() {
            let mut acc = [f64x2::splat(0.); 2];
            for &(index, value) in normal {
                let k = usize::from(index);
                let a = table[n * k + offset + j];
                acc[k & 1] = f64x2::splat(a).mul_add(f64x2::splat(value), acc[k & 1]);
            }
            *dest = (acc[0] + acc[1]).to_array()[0];
        }
        if tail != 0. {
            for (sum, doc) in c.iter_mut().zip(&self.docs) {
                *sum += tail * doc[paired];
            }
        }
        let s = self.finish(row, &c);
        (s.residual, s.cosine, s.nearest)
    }

    #[cfg(feature = "pyo3")]
    #[inline]
    pub(crate) fn write_tile(&self, tile: &[Vec<f64>], output: &mut [(f64, f64, usize)]) {
        if let ([a, b, c, d], Ok(docs)) = (tile, <&[Vec<f64>; 5]>::try_from(self.docs.as_slice())) {
            // The common five-source path never needs the 128-column scratch tile.
            let cos = tile_dot(docs, [a, b, c, d]);
            for ((x, row), dest) in tile.iter().zip(&cos).zip(output) {
                let s = self.finish(x, row);
                *dest = (s.residual, s.cosine, s.nearest);
            }
            return;
        }
        // Bound the active scratch area for medium-sized retrieval pools.
        if self.docs.len() <= 32 {
            self.write_block::<32>(tile, output)
        } else {
            self.write_block::<MAX_DOCS>(tile, output)
        }
    }

    #[cfg(feature = "pyo3")]
    #[inline]
    fn write_block<const N: usize>(&self, tile: &[Vec<f64>], output: &mut [(f64, f64, usize)]) {
        let mut cosines = [[0.; N]; 4];
        if let [a, b, c, d] = tile {
            let (blocks, rest) = self.docs.as_chunks::<4>();
            for (j, docs) in blocks.iter().enumerate() {
                let scores = tile_dot(docs, [a, b, c, d]);
                for (row, s) in cosines.iter_mut().zip(scores) {
                    row[4 * j..4 * j + 4].copy_from_slice(&s);
                }
            }
            for (offset, doc) in rest.iter().enumerate() {
                for (row, x) in cosines.iter_mut().zip(tile) {
                    row[4 * blocks.len() + offset] = cosine(doc, x);
                }
            }
        } else {
            for (r, x) in tile.iter().enumerate() {
                for (j, doc) in self.docs.iter().enumerate() {
                    cosines[r][j] = cosine(doc, x);
                }
            }
        }
        for ((x, c), dest) in tile.iter().zip(&cosines).zip(output) {
            let s = self.finish(x, c);
            *dest = (s.residual, s.cosine, s.nearest);
        }
    }

    #[inline]
    fn finish(&self, x: &[f64], cosines: &[f64]) -> Score {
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
            Some(cols) if cols.len() == 5 => {
                // Constant bounds remove the general triangular reduction loop.
                let term = |i: usize| dot(&cols[i], &cosines[..=i]).powi(2);
                term(0) + term(1) + term(2) + term(3) + term(4)
            }
            Some(cols) => cols
                .iter()
                .map(|col| dot(col, &cosines[..col.len()]).powi(2))
                .sum(),
            None => self.basis.iter().map(|b| dot(b, x).powi(2)).sum(),
        };
        let residual = if energy < 1.0 - 1e-6 {
            (1.0 - energy).sqrt()
        } else {
            let mut err = x.to_vec();
            for b in &self.basis {
                let w = dot(b, x);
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
