use crate::rng::Rng;

/// Exact zero-dependency solver for small dense linear least squares `min_c ||A c - b||_2`
/// where `A` has `m` rows (`n_dim = 20`) and `k` columns (`k = 5`), via Householder QR.
pub fn lstsq_residual_norm(cols: &[Vec<f64>], target: &[f64]) -> f64 {
    let k = cols.len();
    let m = target.len();
    // Copy A (column-major: a[col][row]) and b (length m)
    let mut a: Vec<Vec<f64>> = cols.to_vec();
    let mut b: Vec<f64> = target.to_vec();

    for j in 0..k.min(m) {
        // Compute Householder vector v on a[j][j..m]
        let mut norm_sq = 0.0;
        for i in j..m {
            norm_sq += a[j][i] * a[j][i];
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-14 {
            continue;
        }
        let sign = if a[j][j] >= 0.0 { 1.0 } else { -1.0 };
        let u0 = a[j][j] + sign * norm;
        let mut v = vec![0.0; m - j];
        v[0] = u0;
        for i in (j + 1)..m {
            v[i - j] = a[j][i];
        }
        let v_norm_sq: f64 = v.iter().map(|x| x * x).sum();
        if v_norm_sq < 1e-28 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply reflector H = I - beta v v^T to columns j..k of A
        for col in j..k {
            let mut dot = 0.0;
            for i in j..m {
                dot += v[i - j] * a[col][i];
            }
            let scale = beta * dot;
            for i in j..m {
                a[col][i] -= scale * v[i - j];
            }
        }
        // Apply reflector to b
        let mut dot_b = 0.0;
        for i in j..m {
            dot_b += v[i - j] * b[i];
        }
        let scale_b = beta * dot_b;
        for i in j..m {
            b[i] -= scale_b * v[i - j];
        }
    }

    // Residual norm is the L2 norm of b[k..m] (orthogonal complement of column space).
    let res_sq: f64 = b[k.min(m)..m].iter().map(|x| x * x).sum();
    res_sq.sqrt()
}

fn normalize(v: &mut [f64]) {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Weighted sampling of `k` distinct indices without replacement, matching `np.random.choice(..., replace=False, p=probs)`.
fn sample_weighted_without_replacement(probs: &[f64], k: usize, rng: &mut Rng) -> Vec<usize> {
    let mut rem_p: Vec<f64> = probs.to_vec();
    let mut selected = Vec::with_capacity(k);
    for _ in 0..k {
        let total: f64 = rem_p.iter().sum();
        let mut u = rng.next_f64() * total;
        let mut chosen = rem_p.len() - 1;
        for (i, &p) in rem_p.iter().enumerate() {
            if p <= 0.0 {
                continue;
            }
            if u <= p {
                chosen = i;
                break;
            }
            u -= p;
        }
        selected.push(chosen);
        rem_p[chosen] = 0.0;
    }
    selected
}

/// Uniform sampling of `k` distinct indices without replacement (partial Fisher-Yates).
fn sample_uniform_without_replacement(n: usize, k: usize, rng: &mut Rng) -> Vec<usize> {
    let mut pool: Vec<usize> = (0..n).collect();
    for i in 0..k {
        let j = i + rng.gen_range_usize(n - i);
        pool.swap(i, j);
    }
    pool.truncate(k);
    pool
}

pub struct CodeFormationRun {
    pub n_dim: usize,
    pub n_paths: usize,
    pub n_trials: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub adaptive_weights: Vec<f64>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub adaptive_usage: Vec<usize>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub discrete_usage: Vec<usize>,
    pub adaptive_successes: usize,
    pub discrete_successes: usize,
    pub weight_concentration: f64,
    pub top5_weight_share: f64,
    pub top10_adaptive_usage_share: f64,
    pub top10_discrete_on_adaptive_idx_share: f64,
    pub top10_discrete_self_sorted_share: f64,
    pub weight_participation_ratio: f64,
    pub adaptive_usage_participation_ratio: f64,
    pub discrete_usage_participation_ratio: f64,
}

pub fn participation_ratio_slice(xs: &[f64]) -> f64 {
    let s1: f64 = xs.iter().sum();
    let s2: f64 = xs.iter().map(|x| x * x).sum();
    if s2 > 0.0 { (s1 * s1) / s2 } else { 0.0 }
}

/// Mirrors `code/code_formation_simulation.py::run_simulation(n_trials=100)` with fixed seed.
pub fn run_code_formation(n_dim: usize, n_paths: usize, n_trials: usize, n_clusters: usize, seed: u64) -> CodeFormationRun {
    let mut rng = Rng::new(seed);

    // Generate shared unit-norm pathway matrix (n_paths x n_dim)
    let mut paths: Vec<Vec<f64>> = Vec::with_capacity(n_paths);
    for _ in 0..n_paths {
        let mut p: Vec<f64> = (0..n_dim).map(|_| rng.normal()).collect();
        normalize(&mut p);
        paths.push(p);
    }

    // Generate clustered tasks
    let mut clusters: Vec<Vec<f64>> = Vec::with_capacity(n_clusters);
    for _ in 0..n_clusters {
        let mut c: Vec<f64> = (0..n_dim).map(|_| rng.normal()).collect();
        normalize(&mut c);
        clusters.push(c);
    }
    let mut tasks: Vec<Vec<f64>> = Vec::with_capacity(n_trials);
    for _ in 0..n_trials {
        let cid = rng.gen_range_usize(n_clusters);
        let mut t: Vec<f64> = clusters[cid]
            .iter()
            .map(|&v| v + rng.normal() * 0.3)
            .collect();
        normalize(&mut t);
        tasks.push(t);
    }

    let mut weights = vec![1.0 / (n_paths as f64); n_paths];
    let mut adaptive_usage = vec![0usize; n_paths];
    let mut discrete_usage = vec![0usize; n_paths];
    let mut adaptive_successes = 0usize;
    let mut discrete_successes = 0usize;

    let learning_rate = 0.05;
    let err_thresh = 0.8;
    let select_k = 5;
    let max_attempts = 100;

    for (trial, task) in tasks.iter().enumerate() {
        // 1. Adaptive system
        let temp = (2.0 * (1.0 - (trial as f64) / (n_trials as f64))).max(0.5);
        let mut logits = Vec::with_capacity(n_paths);
        let mut max_logit = f64::NEG_INFINITY;
        for i in 0..n_paths {
            let l = (dot(&paths[i], task) * weights[i]) / temp;
            if l > max_logit {
                max_logit = l;
            }
            logits.push(l);
        }
        let mut probs: Vec<f64> = logits.iter().map(|&l| (l - max_logit).exp()).collect();
        let p_sum: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= p_sum;
        }
        let selected = sample_weighted_without_replacement(&probs, select_k, &mut rng);
        for &idx in &selected {
            adaptive_usage[idx] += 1;
        }
        let cols: Vec<Vec<f64>> = selected.iter().map(|&idx| paths[idx].clone()).collect();
        let err = lstsq_residual_norm(&cols, task);
        if err < err_thresh {
            adaptive_successes += 1;
            for &idx in &selected {
                weights[idx] += learning_rate * (1.0 - weights[idx]);
            }
            let w_sum: f64 = weights.iter().sum();
            for w in &mut weights {
                *w /= w_sum;
            }
        }

        // 2. Discrete enumerative baseline (uniform random selection, up to 100 attempts)
        let mut best_err = f64::INFINITY;
        let mut best_sel: Vec<usize> = Vec::new();
        let mut found = false;
        for _ in 0..max_attempts {
            let sel = sample_uniform_without_replacement(n_paths, select_k, &mut rng);
            let cols_d: Vec<Vec<f64>> = sel.iter().map(|&idx| paths[idx].clone()).collect();
            let err_d = lstsq_residual_norm(&cols_d, task);
            if err_d < best_err {
                best_err = err_d;
                best_sel = sel.clone();
            }
            if err_d < err_thresh {
                for &idx in &sel {
                    discrete_usage[idx] += 1;
                }
                discrete_successes += 1;
                found = true;
                break;
            }
        }
        if !found {
            for &idx in &best_sel {
                discrete_usage[idx] += 1;
            }
        }
    }

    let w_mean = weights.iter().sum::<f64>() / (n_paths as f64);
    let w_max = weights.iter().copied().fold(0.0_f64, f64::max);
    let weight_concentration = w_max / w_mean;

    let mut w_sorted = weights.clone();
    w_sorted.sort_by(|a, b| b.total_cmp(a));
    let top5_weight_share: f64 = w_sorted.iter().take(5).sum();

    let mut idx_by_adaptive: Vec<usize> = (0..n_paths).collect();
    idx_by_adaptive.sort_by(|&a, &b| adaptive_usage[b].cmp(&adaptive_usage[a]).then(a.cmp(&b)));

    let a_total: usize = adaptive_usage.iter().sum();
    let d_total: usize = discrete_usage.iter().sum();

    let top10_adaptive_usage_share = idx_by_adaptive
        .iter()
        .take(10)
        .map(|&i| adaptive_usage[i])
        .sum::<usize>() as f64
        / (a_total as f64);

    // Matches `figure1_regenerate.py` lines 108-110 & 228 (evaluates discrete on adaptive's top-10 indices!)
    let top10_discrete_on_adaptive_idx_share = idx_by_adaptive
        .iter()
        .take(10)
        .map(|&i| discrete_usage[i])
        .sum::<usize>() as f64
        / (d_total as f64);

    // Self-sorted top-10 of discrete usage (fair order-statistic comparison)
    let mut d_sorted = discrete_usage.clone();
    d_sorted.sort_by(|a, b| b.cmp(a));
    let top10_discrete_self_sorted_share =
        d_sorted.iter().take(10).sum::<usize>() as f64 / (d_total as f64);

    let a_usage_f: Vec<f64> = adaptive_usage.iter().map(|&u| u as f64).collect();
    let d_usage_f: Vec<f64> = discrete_usage.iter().map(|&u| u as f64).collect();

    CodeFormationRun {
        n_dim,
        n_paths,
        n_trials,
        weight_participation_ratio: participation_ratio_slice(&weights),
        adaptive_usage_participation_ratio: participation_ratio_slice(&a_usage_f),
        discrete_usage_participation_ratio: participation_ratio_slice(&d_usage_f),
        adaptive_weights: weights,
        adaptive_usage,
        discrete_usage,
        adaptive_successes,
        discrete_successes,
        weight_concentration,
        top5_weight_share,
        top10_adaptive_usage_share,
        top10_discrete_on_adaptive_idx_share,
        top10_discrete_self_sorted_share,
    }
}
