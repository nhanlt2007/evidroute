//! Prefix pruning with an absolute score gap and an integer token cap.
pub fn select(
    scores: &[f64],
    lengths: &[u64],
    gap: f64,
    budget: u64,
) -> Result<(Vec<usize>, u64), &'static str> {
    if scores.len() != lengths.len() || !(1..=4096).contains(&scores.len()) {
        return Err("expected 1 to 4096 aligned scores and lengths");
    }
    if gap < 0. || !gap.is_finite() || !scores.iter().all(|x| x.is_finite()) || lengths.contains(&0)
    {
        return Err("expected finite scores, a finite nonnegative gap and positive token counts");
    }
    let mut indices: Vec<usize> = (0..scores.len()).collect();
    indices.sort_by(|&l, &r| {
        scores[r]
            .partial_cmp(&scores[l])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut used = 0;
    let best = scores[indices[0]];
    let mut count = 0;
    for &i in &indices {
        if best - scores[i] > gap || lengths[i] > budget - used {
            break;
        }
        used += lengths[i];
        count += 1;
    }
    indices.truncate(count);
    Ok((indices, used))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_is_checked_before_addition() {
        let (ids, total) = select(&[1., 1.], &[u64::MAX, 2], 0., u64::MAX).unwrap();
        assert_eq!(ids, [0]);
        assert_eq!(total, u64::MAX);
    }
}
