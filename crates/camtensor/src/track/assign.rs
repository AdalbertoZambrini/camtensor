//! Linear assignment with a cost limit: optimal (Hungarian, run per
//! connected component of the feasible pairs) or greedy.

/// A feasible pair `(row, col, cost)`.
pub(crate) type Edge = (usize, usize, f64);

/// Matches rows to columns minimising the total cost of the matched pairs,
/// where leaving a row or a column unmatched costs `limit / 2` (so a pair is
/// matched only when its cost is below `limit`, like `lap.lapjv` with
/// `cost_limit`). Only `edges` (pairs with `cost <= limit`) can match.
/// Returns the matched `(row, col)` pairs.
pub(crate) fn hungarian(
    n_rows: usize,
    n_cols: usize,
    edges: &[Edge],
    limit: f64,
) -> Vec<(usize, usize)> {
    if edges.is_empty() {
        return Vec::new();
    }
    // Connected components of the bipartite graph (rows 0..n, cols n..n+m):
    // crowded scenes split into many small problems.
    let mut uf = UnionFind::new(n_rows + n_cols);
    for &(r, c, _) in edges {
        uf.union(r, n_rows + c);
    }
    type Group = (Vec<usize>, Vec<usize>, Vec<Edge>);
    let mut groups: std::collections::HashMap<usize, Group> = std::collections::HashMap::new();
    for &(r, c, cost) in edges {
        groups.entry(uf.find(r)).or_default().2.push((r, c, cost));
    }
    let mut out = Vec::new();
    for (_, (mut rows, mut cols, es)) in groups {
        for &(r, c, _) in &es {
            rows.push(r);
            cols.push(c);
        }
        rows.sort_unstable();
        rows.dedup();
        cols.sort_unstable();
        cols.dedup();
        if es.len() == 1 {
            out.push((es[0].0, es[0].1));
            continue;
        }
        // Augmented square problem: [C, L/2; L/2, 0].
        let (n, m) = (rows.len(), cols.len());
        let size = n + m;
        let big = limit.max(1.0) * 1e6;
        let mut a = vec![vec![0.0f64; size]; size];
        for (i, row) in a.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = match (i < n, j < m) {
                    (true, true) => big,
                    (false, false) => 0.0,
                    _ => limit / 2.0,
                };
            }
        }
        for &(r, c, cost) in &es {
            let i = rows.binary_search(&r).expect("row");
            let j = cols.binary_search(&c).expect("col");
            a[i][j] = cost;
        }
        let assign = solve_square(&a);
        for (i, &j) in assign.iter().enumerate().take(n) {
            if j < m && a[i][j] <= limit {
                out.push((rows[i], cols[j]));
            }
        }
    }
    out.sort_unstable();
    out
}

/// Greedy matching: cheapest feasible pairs first.
pub(crate) fn greedy(n_rows: usize, n_cols: usize, edges: &[Edge]) -> Vec<(usize, usize)> {
    let mut es = edges.to_vec();
    es.sort_by(|a, b| a.2.total_cmp(&b.2));
    let (mut used_r, mut used_c) = (vec![false; n_rows], vec![false; n_cols]);
    let mut out = Vec::new();
    for (r, c, _) in es {
        if !used_r[r] && !used_c[c] {
            used_r[r] = true;
            used_c[c] = true;
            out.push((r, c));
        }
    }
    out.sort_unstable();
    out
}

/// Hungarian algorithm (potentials, O(n^3)) on a square matrix; returns the
/// column assigned to every row.
fn solve_square(a: &[Vec<f64>]) -> Vec<usize> {
    let n = a.len();
    let inf = f64::INFINITY;
    let (mut u, mut v) = (vec![0.0f64; n + 1], vec![0.0f64; n + 1]);
    let (mut p, mut way) = (vec![0usize; n + 1], vec![0usize; n + 1]);
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![inf; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = inf;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = a[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut ans = vec![0usize; n];
    for j in 1..=n {
        if p[j] != 0 {
            ans[p[j] - 1] = j - 1;
        }
    }
    ans
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self { parent: (0..n).collect() }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.parent[ra] = rb;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimal_beats_greedy() {
        // Greedy takes (0,0)=0.1 and then (1,1)=0.9; optimal takes
        // (0,1)=0.2 + (1,0)=0.3.
        let edges = vec![(0, 0, 0.1), (0, 1, 0.2), (1, 0, 0.3), (1, 1, 0.9)];
        assert_eq!(hungarian(2, 2, &edges, 1.0), vec![(0, 1), (1, 0)]);
        assert_eq!(greedy(2, 2, &edges), vec![(0, 0), (1, 1)]);
    }

    #[test]
    fn cost_limit_and_rectangular() {
        // Row 2 has no feasible pair; column 3 is free.
        let edges = vec![(0, 0, 0.5), (1, 0, 0.4), (1, 1, 0.6), (0, 2, 0.7)];
        let m = hungarian(3, 4, &edges, 0.8);
        // Optimal: (0,0)+(1,1) = 1.1 vs (1,0)+(0,2) = 1.1 vs (1,0) + (0,?)...
        let total: f64 = m
            .iter()
            .map(|&(r, c)| edges.iter().find(|e| e.0 == r && e.1 == c).unwrap().2)
            .sum::<f64>()
            + (3 + 4 - 2 * m.len()) as f64 * 0.4;
        assert!(total <= 1.1 + 0.4 * 3.0 + 1e-9, "{m:?}");
        assert_eq!(m.len(), 2);
        // A single pair above half the limit pair still matches (cost < limit).
        assert_eq!(hungarian(1, 1, &[(0, 0, 0.79)], 0.8), vec![(0, 0)]);
    }

    #[test]
    fn independent_components() {
        let mut edges = Vec::new();
        for k in 0..50 {
            edges.push((k, k, 0.1));
            edges.push((k, (k + 1) % 50, 0.5));
        }
        let m = hungarian(50, 50, &edges, 0.8);
        assert_eq!(m, (0..50).map(|k| (k, k)).collect::<Vec<_>>());
    }
}
