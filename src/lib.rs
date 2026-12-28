#![forbid(unsafe_code)]
#![deny(clippy::panic, clippy::expect_used)]
pub mod conformal;
pub mod context;
pub mod geometry;
pub mod monitor;
pub mod routing;
#[cfg(feature = "pyo3")]
mod bindings {
    use super::{conformal, geometry, monitor, routing};
    use rayon::prelude::*;

    use geometry::Space;
    use monitor::{Config, Monitor};
    use pyo3::{exceptions::PyValueError, prelude::*};

    // Snapshots of native-endian float buffers. No pointer casts or borrowed
    // mutable arrays cross the Python boundary. Validate lengths before decoding.
    fn decode(data: &[u8], width: usize) -> PyResult<Vec<f64>> {
        match width {
            8 if data.len().is_multiple_of(8) => Ok(data
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(f64::from_ne_bytes)
                .collect()),
            4 if data.len().is_multiple_of(4) => Ok(data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(|b| f64::from(f32::from_ne_bytes(b)))
                .collect()),
            _ => Err(PyValueError::new_err("invalid float buffer")),
        }
    }

    /// Own a bounded immutable snapshot. Normalization is independent of the corpus.
    #[pyclass(frozen, module = "evidroute._native")]
    struct QueryBatch {
        rows: Vec<Vec<f64>>,
        active: Option<geometry::ActiveColumns>,
        dimension: usize,
    }
    #[pymethods]
    impl QueryBatch {
        #[new]
        fn new(py: Python<'_>, data: &[u8], dimension: usize, width: usize) -> PyResult<Self> {
            if !(1..=geometry::MAX_DIM).contains(&dimension)
                || !matches!(width, 4 | 8)
                || data.is_empty()
                || data.len() / width > 8 * 1024 * 1024
                || !data.len().is_multiple_of(dimension * width)
                || data.len() / (width * dimension) > 65536
            {
                return Err(PyValueError::new_err("invalid prepared batch"));
            }
            let rows = py.detach(|| {
                data.par_chunks_exact(width * dimension)
                    .with_min_len(16)
                    .map(|b| {
                        geometry::unit(decode(b, width)?, dimension).map_err(PyValueError::new_err)
                    })
                    .collect::<PyResult<Vec<_>>>()
            })?;
            let active = py.detach(|| geometry::ActiveColumns::detect(&rows));
            Ok(Self {
                rows,
                dimension,
                active,
            })
        }
    }

    #[pyclass(frozen, module = "evidroute._native")]
    struct Subspace(Space);

    #[pymethods]
    impl Subspace {
        #[new]
        fn new(py: Python<'_>, docs: Vec<Vec<f64>>, rank: usize, rtol: f64) -> PyResult<Self> {
            py.detach(move || Space::fit(docs, rank, rtol))
                .map(Self)
                .map_err(PyValueError::new_err)
        }
        #[staticmethod]
        fn from_buffer(
            py: Python<'_>,
            data: &[u8],
            d: usize,
            width: usize,
            rank: usize,
            rtol: f64,
        ) -> PyResult<Self> {
            if !(1..=geometry::MAX_DIM).contains(&d)
                || !matches!(width, 4 | 8)
                || data.is_empty()
                || !data.len().is_multiple_of(d * width)
                || data.len() > geometry::MAX_DOCS * d * width
            {
                return Err(PyValueError::new_err("invalid embedding buffer shape"));
            }
            let rows = data
                .chunks_exact(d * width)
                .map(|row| decode(row, width))
                .collect::<PyResult<Vec<_>>>()?;
            Self::new(py, rows, rank, rtol)
        }
        fn score_buffer(&self, data: &[u8], width: usize) -> PyResult<(f64, f64, usize)> {
            if !matches!(width, 4 | 8) || data.len() != width * self.0.dimension() {
                return Err(PyValueError::new_err("wrong query buffer length"));
            }
            self.score(decode(data, width)?)
        }
        fn score_prepared(
            &self,
            py: Python<'_>,
            batch: &QueryBatch,
        ) -> PyResult<Vec<(f64, f64, usize)>> {
            if batch.dimension != self.0.dimension() {
                return Err(PyValueError::new_err("wrong query dimension"));
            }
            Ok(py.detach(|| self.0.prepared(&batch.rows)))
        }
        fn score_packed<'py>(
            &self,
            py: Python<'py>,
            batch: &QueryBatch,
        ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
            if batch.dimension != self.0.dimension() {
                return Err(PyValueError::new_err("wrong query dimension"));
            }
            let packed = py.detach(|| self.0.packed(&batch.rows, batch.active.as_ref()));
            Ok(pyo3::types::PyBytes::new(py, &packed))
        }
        fn score_batch(
            &self,
            py: Python<'_>,
            data: &[u8],
            width: usize,
        ) -> PyResult<Vec<(f64, f64, usize)>> {
            if !matches!(width, 4 | 8) || data.is_empty() || data.len() > 64 * 1024 * 1024 {
                return Err(PyValueError::new_err("invalid batch size or type"));
            }
            let stride = self.0.dimension() * width;
            if !data.len().is_multiple_of(stride) || data.len() / stride > 65536 {
                return Err(PyValueError::new_err("invalid row count"));
            }
            py.detach(|| {
                let mut out = vec![(0., 0., 0); data.len() / stride];
                data.par_chunks(stride * 4)
                    .zip(out.par_chunks_mut(4))
                    .with_min_len(4)
                    .try_for_each_init(
                        || {
                            std::array::from_fn::<_, 4, _>(|_| {
                                Vec::with_capacity(self.0.dimension())
                            })
                        },
                        |scratch, (block, output)| -> PyResult<()> {
                            let rows = &mut scratch[..output.len()];
                            for (row, bytes) in rows.iter_mut().zip(block.chunks_exact(stride)) {
                                row.clear();
                                if width == 8 {
                                    row.extend(
                                        bytes
                                            .as_chunks::<8>()
                                            .0
                                            .iter()
                                            .copied()
                                            .map(f64::from_ne_bytes),
                                    );
                                } else {
                                    row.extend(
                                        bytes
                                            .as_chunks::<4>()
                                            .0
                                            .iter()
                                            .copied()
                                            .map(|x| f64::from(f32::from_ne_bytes(x))),
                                    );
                                }
                                geometry::normalize(row, self.0.dimension())
                                    .map_err(PyValueError::new_err)?;
                            }
                            self.0.write_tile(rows, output);
                            Ok(())
                        },
                    )?;
                Ok(out)
            })
        }
        #[getter]
        fn rank(&self) -> usize {
            self.0.rank()
        }
        #[getter]
        fn retained(&self) -> f64 {
            self.0.retained
        }
        fn score(&self, x: Vec<f64>) -> PyResult<(f64, f64, usize)> {
            let s = self.0.score(x).map_err(PyValueError::new_err)?;
            Ok((s.residual, s.cosine, s.nearest))
        }
    }

    #[pyclass(module = "evidroute._native")]
    struct Tracker(Monitor);
    type Update = (&'static str, &'static str, f64, f64, f64, u64, u64);

    #[pymethods]
    impl Tracker {
        #[new]
        #[allow(clippy::too_many_arguments)]
        fn new(
            process: f64,
            noise: f64,
            threshold: f64,
            max_std: f64,
            min_reliability: f64,
            max_steps: u64,
            budget: u64,
            max_retries: u32,
            repeats: usize,
        ) -> PyResult<Self> {
            Monitor::new(Config {
                process,
                noise,
                threshold,
                max_std,
                min_reliability,
                max_steps,
                budget,
                max_retries,
                repeats,
            })
            .map(Self)
            .map_err(PyValueError::new_err)
        }
        fn step(
            &mut self,
            key: String,
            cost: u64,
            signal: Option<f64>,
            outcome: Option<bool>,
        ) -> PyResult<Update> {
            let s = self
                .0
                .step(key, signal, outcome, cost)
                .map_err(PyValueError::new_err)?;
            Ok((
                s.action,
                s.reason,
                s.mean,
                s.std,
                s.reliability,
                s.steps,
                s.remaining,
            ))
        }
    }

    #[pyfunction]
    fn allocate(
        py: Python<'_>,
        rows: Vec<routing::Pair>,
        budget: u64,
        deadline: u64,
        floor: u32,
    ) -> PyResult<(Vec<bool>, u64, u64, f64)> {
        let p = py
            .detach(move || routing::plan(&rows, budget, deadline, floor))
            .map_err(PyValueError::new_err)?;
        Ok((p.large, p.cost, p.utility, p.upper))
    }

    #[pyfunction]
    fn prune(
        scores: Vec<f64>,
        lengths: Vec<u64>,
        gap: f64,
        budget: u64,
    ) -> PyResult<(Vec<usize>, u64)> {
        super::context::select(&scores, &lengths, gap, budget).map_err(PyValueError::new_err)
    }
    #[pyclass(frozen, module = "evidroute._native")]
    struct NullGuard(conformal::Calibration);

    #[pymethods]
    impl NullGuard {
        #[new]
        fn new(rows: Vec<(f64, f64)>, alpha: f64) -> PyResult<Self> {
            conformal::Calibration::fit(&rows, alpha)
                .map(Self)
                .map_err(PyValueError::new_err)
        }
        #[getter]
        fn energy_floor(&self) -> f64 {
            self.0.energy_floor
        }
        fn decide(&self, r: f64, c: f64) -> PyResult<(bool, f64, f64)> {
            let (state, p, e) = self.0.decide(r, c).map_err(PyValueError::new_err)?;
            Ok((state == conformal::Verdict::Supported, p, e))
        }
    }
    #[pymodule]
    fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(prune, m)?)?;
        m.add_class::<Subspace>()?;
        m.add_class::<QueryBatch>()?;
        m.add_class::<Tracker>()?;
        m.add_class::<NullGuard>()?;
        m.add_function(wrap_pyfunction!(allocate, m)?)?;
        Ok(())
    }
}
