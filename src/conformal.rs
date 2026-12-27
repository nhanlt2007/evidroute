//! One-sided, split conformal test of the null "this query lacks support".
//! Larger signed similarity is more surprising under the null.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    NoEvidence,
    Supported,
}

pub struct Calibration {
    null: Vec<f64>,
    pub alpha: f64,
    pub energy_floor: f64,
}

fn energy(r: f64, c: f64) -> Result<f64, &'static str> {
    if !(0.0..=1.0).contains(&r) || !(-1.0..=1.0).contains(&c) {
        return Err("invalid residual or cosine");
    }
    Ok((1.0 - r) * (1.0 + r))
}

impl Calibration {
    pub fn fit(rows: &[(f64, f64)], alpha: f64) -> Result<Self, &'static str> {
        if !(0.0 < alpha && alpha < 1.0) || rows.is_empty() || rows.len() > 1_000_000 {
            return Err("need 1..1000000 null samples and 0 < alpha < 1");
        }
        let mut null = Vec::with_capacity(rows.len());
        let mut energies = Vec::with_capacity(rows.len());
        for &(r, c) in rows {
            energies.push(energy(r, c)?);
            null.push(c);
        }
        null.sort_unstable_by(f64::total_cmp);
        energies.sort_unstable_by(f64::total_cmp);
        // The smallest attainable p is 1/(n+1). When it exceeds alpha,
        // even perfect alignment cannot reject the null.
        let n = rows.len();
        let allowed = ((n + 1) as f64 * alpha).floor() as usize;
        let energy_floor = if allowed == 0 {
            1.0
        } else {
            energies[n - allowed.min(n)]
        };
        Ok(Self {
            null,
            alpha,
            energy_floor,
        })
    }

    pub fn decide(&self, r: f64, c: f64) -> Result<(Verdict, f64, f64), &'static str> {
        let e = energy(r, c)?;
        let n = self.null.len();
        let ge = n - self.null.partition_point(|x| *x < c);
        let p = (1 + ge) as f64 / (n + 1) as f64;
        // Strict energy comparison and positive signed support can only
        // shrink the set of conformal rejections. Never release on a tie.
        let verdict = if p <= self.alpha && e > self.energy_floor && c > 0.0 {
            Verdict::Supported
        } else {
            Verdict::NoEvidence
        };
        Ok((verdict, p, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_sample_boundary() -> Result<(), &'static str> {
        let g = Calibration::fit(&[(0.8, 0.5); 19], 0.05)?;
        assert_eq!(g.decide(0.1, 0.9)?.0, Verdict::Supported);
        assert_eq!(g.decide(0.1, 0.5)?.1, 1.0);
        assert_eq!(g.decide(0.8, 0.9)?.0, Verdict::NoEvidence);
        assert_eq!(g.decide(0.0, -1.0)?.0, Verdict::NoEvidence);
        let tiny = Calibration::fit(&[(1., 0.); 18], 0.05)?;
        assert_eq!(tiny.decide(0., 1.)?.0, Verdict::NoEvidence);
        Ok(())
    }
    #[test]
    fn exchangeable_rank_bound() -> Result<(), &'static str> {
        let points: Vec<_> = (0..100)
            .map(|i| (1.0 - i as f64 / 100., i as f64 / 100.))
            .collect();
        let mut released = 0;
        for i in 0..points.len() {
            let mut null = points.clone();
            let (r, c) = null.remove(i);
            let g = Calibration::fit(&null, 0.05)?;
            released += usize::from(g.decide(r, c)?.0 == Verdict::Supported);
        }
        assert_eq!(released, 5);
        Ok(())
    }
}
