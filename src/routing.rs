//! Binary assignment. Solve the linear relaxation for an upper bound and the
//! integer problem for the dispatch. All objective comparisons use fixed point.
type Result<T> = std::result::Result<T, &'static str>;
pub type Offer = (u64, u64, u32); // cost, predicted latency, success in millionths
pub type Pair = (Offer, Offer);
const MAX_CELLS: usize = 8_000_000;

pub struct Plan {
    pub large: Vec<bool>,
    pub cost: u64,
    pub utility: u64,
    pub upper: f64,
}
#[derive(Clone, Copy)]
struct Upgrade {
    index: usize,
    cost: u64,
    gain: u64,
}

fn gcd(mut x: u64, mut y: u64) -> u64 {
    while y != 0 {
        (x, y) = (y, x % y);
    }
    x
}

pub fn plan(rows: &[Pair], budget: u64, deadline: u64, floor: u32) -> Result<Plan> {
    if rows.is_empty() || rows.len() > 4096 || floor > 1_000_000 {
        return Err("invalid batch length or quality floor");
    }
    let mut chosen = vec![false; rows.len()];
    let mut base = 0_u64;
    let mut quality = 0_u64;
    let mut upgrades = Vec::new();
    for (i, &(a, b)) in rows.iter().enumerate() {
        if a.2 > 1_000_000 || b.2 > 1_000_000 {
            return Err("quality outside [0, 1]");
        }
        let feasible = |o: Offer| o.1 <= deadline && o.2 >= floor;
        let use_large = match (feasible(a), feasible(b)) {
            (false, false) => return Err("no offer meets deadline and quality floor"),
            (true, false) => false,
            (false, true) => true,
            (true, true) => b.0 < a.0 || (b.0 == a.0 && b.2 > a.2),
        };
        chosen[i] = use_large;
        let (cheap, other) = if use_large { (b, a) } else { (a, b) };
        base = base.checked_add(cheap.0).ok_or("total cost overflow")?;
        quality += u64::from(cheap.2);
        if feasible(other) && other.2 > cheap.2 {
            upgrades.push(Upgrade {
                index: i,
                cost: other.0 - cheap.0,
                gain: (other.2 - cheap.2).into(),
            });
        }
    }
    let remaining = budget
        .checked_sub(base)
        .ok_or("insufficient budget for required assignments")?;
    // Fractional knapsack is the exact continuous relaxation after subtracting the baseline.
    upgrades
        .sort_by(|l, r| (r.gain as u128 * l.cost as u128).cmp(&(l.gain as u128 * r.cost as u128)));
    let mut free = remaining;
    let mut upper = quality as f64;
    for u in &upgrades {
        let n = free.min(u.cost);
        upper += u.gain as f64 * (n as f64 / u.cost as f64);
        free -= n;
        if free == 0 {
            break;
        }
    }
    upgrades.retain(|u| u.cost <= remaining);
    if upgrades.iter().map(|u| u.cost as u128).sum::<u128>() <= remaining as u128 {
        for u in upgrades {
            chosen[u.index] = !chosen[u.index];
            base += u.cost;
            quality += u.gain;
        }
        return Ok(Plan {
            large: chosen,
            cost: base,
            utility: quality,
            upper,
        });
    }
    let unit = upgrades.iter().fold(0, |g, u| gcd(g, u.cost));
    let width = usize::try_from(remaining / unit)
        .ok()
        .and_then(|n| n.checked_add(1))
        .filter(|w| *w <= MAX_CELLS / upgrades.len())
        .ok_or("routing table too large; use coarser cost units or smaller batches")?;
    let mut best = vec![0_u64; width];
    let mut take = vec![false; width * upgrades.len()];
    for (i, u) in upgrades.iter().enumerate() {
        let cost = (u.cost / unit) as usize;
        for j in (cost..width).rev() {
            let candidate = best[j - cost] + u.gain;
            if candidate > best[j] {
                best[j] = candidate;
                take[i * width + j] = true;
            }
        }
    }
    let target = best[width - 1];
    let mut j = best.partition_point(|&value| value < target);
    for (i, u) in upgrades.iter().enumerate().rev() {
        if take[i * width + j] {
            chosen[u.index] = !chosen[u.index];
            base += u.cost;
            quality += u.gain;
            j -= (u.cost / unit) as usize;
        }
    }
    Ok(Plan {
        large: chosen,
        cost: base,
        utility: quality,
        upper,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn greedy_rounding_would_be_wrong() {
        let rows = [
            ((0, 1, 0), (6, 2, 7)),
            ((0, 1, 0), (5, 2, 5)),
            ((0, 1, 0), (5, 2, 5)),
        ];
        let p = plan(&rows, 10, 2, 0).unwrap();
        assert_eq!(p.large, [false, true, true]);
        assert_eq!(p.cost, 10);
        assert_eq!(p.upper, 11.);
        assert_eq!(p.utility, 10);
    }
    #[test]
    fn no_overflow() {
        let row = ((u64::MAX, 1, 5), (u64::MAX, 1, 3));
        assert!(plan(&[row, row], u64::MAX, 1, 0).is_err());
    }
}
