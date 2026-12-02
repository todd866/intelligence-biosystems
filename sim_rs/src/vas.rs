use crate::rng::Rng;
use std::collections::{HashSet, VecDeque};
use std::f64::consts::TAU;

/// N-dimensional discrete Vector Addition System with independent unit transitions (±e_i),
/// matching `code/vas_scaling_simulation.py::DiscreteVAS`.
#[derive(Clone)]
pub struct DiscreteVas {
    pub n_dim: usize,
    pub state: Vec<f64>,
    pub target: Vec<f64>,
    pub collision_count: usize,
    pub steps_taken: usize,
    pub trajectory: Vec<Vec<f64>>,
}

impl DiscreteVas {
    pub fn new(initial: Vec<f64>, target: Vec<f64>) -> Self {
        assert_eq!(initial.len(), target.len());
        let n_dim = initial.len();
        let trajectory = vec![initial.clone()];
        Self {
            n_dim,
            state: initial,
            target,
            collision_count: 0,
            steps_taken: 0,
            trajectory,
        }
    }

    pub fn step(&mut self) {
        for i in 0..self.n_dim {
            let diff = self.target[i] - self.state[i];
            if diff.abs() > 0.5 {
                if diff > 0.0 {
                    self.state[i] += 1.0;
                } else if self.state[i] > 0.0 {
                    self.state[i] -= 1.0;
                }
                self.collision_count += 1;
            }
        }
        self.steps_taken += 1;
        self.trajectory.push(self.state.clone());
    }

    pub fn distance_l2(&self) -> f64 {
        self.state
            .iter()
            .zip(&self.target)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
    }

    pub fn distance_linf(&self) -> f64 {
        self.state
            .iter()
            .zip(&self.target)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
    }

    pub fn converged_l2(&self, tol: f64) -> bool {
        self.distance_l2() < tol
    }

    pub fn converged_linf(&self, tol: f64) -> bool {
        self.distance_linf() <= tol
    }

    /// Mirrors `DiscreteVAS.run(max_steps)` from Python: stops when L2 < 0.5 or max_steps reached.
    /// Note: on continuous Uniform[0,3] -> Uniform[3,8] targets for n >= 5, L2 distance after
    /// nearest-integer rounding is ~sqrt(n/12) > 0.5, so we also cap pointless zero-update loops
    /// once no coordinate changes (preserving exact `collision_count` and `distance_l2`).
    pub fn run(&mut self, max_steps: usize) -> bool {
        let mut steps = 0;
        while !self.converged_l2(0.5) && steps < max_steps {
            let prev = self.collision_count;
            self.step();
            steps += 1;
            if self.collision_count == prev {
                // State is stationary under the `|diff| > 0.5` rule; remaining iterations up to
                // `max_steps` in Python perform zero updates.
                break;
            }
        }
        self.converged_l2(0.5)
    }
}

/// N-dimensional continuous phase-coupled oscillator relaxation model,
/// matching `code/vas_scaling_simulation.py::ContinuousVAS`.
#[derive(Clone)]
pub struct ContinuousVas {
    pub n_dim: usize,
    pub n_osc: usize,
    pub target: Vec<f64>,
    pub max_val: f64,
    pub target_phases: Vec<f64>,
    /// Flat array of size `n_dim * n_osc`, row-major `(d * n_osc + j)`.
    pub phases: Vec<f64>,
    /// Optional per-oscillator active mask (all true by default; used for deactivation probes).
    pub active: Vec<bool>,
    /// Optional per-oscillator coupling multiplier (all 1.0 by default; used for coupling-noise probes).
    pub coupling_scale: Vec<f64>,
    pub tau: f64,
    pub coupling: f64,
    pub noise_strength: f64,
    pub collisions_during_evolution: usize,
    pub collisions_including_readout: usize,
    pub steps_taken: usize,
    pub trajectory: Vec<Vec<f64>>,
}

impl ContinuousVas {
    pub fn new(
        initial: Vec<f64>,
        target: Vec<f64>,
        n_osc: usize,
        rng: &mut Rng,
        record_trajectory: bool,
    ) -> Self {
        assert_eq!(initial.len(), target.len());
        let n_dim = target.len();
        let max_val = target.iter().copied().fold(1.0_f64, f64::max);
        let target_phases: Vec<f64> = target.iter().map(|&t| TAU * t / (max_val + 2.0)).collect();
        let mut phases = Vec::with_capacity(n_dim * n_osc);
        for _ in 0..(n_dim * n_osc) {
            phases.push(rng.uniform(0.0, TAU));
        }
        let active = vec![true; n_dim * n_osc];
        let coupling_scale = vec![1.0; n_dim * n_osc];
        let mut s = Self {
            n_dim,
            n_osc,
            target,
            max_val,
            target_phases,
            phases,
            active,
            coupling_scale,
            tau: 0.01,
            coupling: 2.0,
            noise_strength: 0.03,
            collisions_during_evolution: 0,
            collisions_including_readout: 1,
            steps_taken: 0,
            trajectory: Vec::new(),
        };
        if record_trajectory {
            let st = s.get_state();
            s.trajectory.push(st);
        }
        s
    }

    pub fn mean_phase_dim(&self, d: usize) -> f64 {
        let base = d * self.n_osc;
        let mut sum_c = 0.0;
        let mut sum_s = 0.0;
        let mut count = 0usize;
        for j in 0..self.n_osc {
            if self.active[base + j] {
                let phi = self.phases[base + j];
                sum_c += phi.cos();
                sum_s += phi.sin();
                count += 1;
            }
        }
        if count == 0 {
            return 0.0;
        }
        let inv = 1.0 / (count as f64);
        (sum_s * inv).atan2(sum_c * inv)
    }

    pub fn get_state(&self) -> Vec<f64> {
        let mut state = vec![0.0; self.n_dim];
        for d in 0..self.n_dim {
            let mp = self.mean_phase_dim(d).rem_euclid(TAU);
            state[d] = (self.max_val + 2.0) * mp / TAU;
        }
        state
    }

    pub fn step(&mut self, dt: f64, rng: &mut Rng, record_trajectory: bool) {
        let ratio = dt / self.tau;
        for d in 0..self.n_dim {
            let mp = self.mean_phase_dim(d);
            let tp = self.target_phases[d];
            let base = d * self.n_osc;
            for j in 0..self.n_osc {
                if !self.active[base + j] {
                    continue;
                }
                let phi = self.phases[base + j];
                let grad = -(phi - tp).sin();
                let coup = self.coupling * self.coupling_scale[base + j] * (mp - phi).sin();
                let noise = if self.noise_strength > 0.0 {
                    self.noise_strength * rng.normal()
                } else {
                    0.0
                };
                self.phases[base + j] = (phi + ratio * (grad + coup + noise)).rem_euclid(TAU);
            }
        }
        self.steps_taken += 1;
        if record_trajectory {
            let st = self.get_state();
            self.trajectory.push(st);
        }
    }

    pub fn distance_l2(&self) -> f64 {
        let st = self.get_state();
        st.iter()
            .zip(&self.target)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
    }

    pub fn converged(&self, tol: f64) -> bool {
        self.distance_l2() < tol
    }

    pub fn run(&mut self, max_steps: usize, dt: f64, tol: f64, rng: &mut Rng, record_trajectory: bool) -> bool {
        let mut steps = 0;
        while !self.converged(tol) && steps < max_steps {
            self.step(dt, rng, record_trajectory);
            steps += 1;
        }
        self.converged(tol)
    }

    pub fn all_finite(&self) -> bool {
        self.phases.iter().all(|x| x.is_finite()) && self.target_phases.iter().all(|x| x.is_finite())
    }
}

/// Exact BFS and greedy solver for the paper's §3.4–3.5 2D constrained VAS:
/// start `(0,0)`, target `(5,5)`, transitions `[(0,2), (0,-1), (1,0), (1,-1)]`.
pub struct Vas2DResult {
    pub bfs_min_steps: Option<usize>,
    pub bfs_path: Vec<(i32, i32)>,
    pub greedy_converged: bool,
    pub greedy_steps: usize,
    pub greedy_path: Vec<(i32, i32)>,
}

pub fn solve_paper_2d_vas() -> Vas2DResult {
    let transitions: [(i32, i32); 4] = [(0, 2), (0, -1), (1, 0), (1, -1)];
    let start = (0_i32, 0_i32);
    let target = (5_i32, 5_i32);
    let bound = 30_i32;

    // 1. Exact BFS shortest path on nonnegative lattice [0..bound]^2
    let mut visited: HashSet<(i32, i32)> = HashSet::new();
    let mut queue: VecDeque<((i32, i32), Vec<(i32, i32)>)> = VecDeque::new();
    visited.insert(start);
    queue.push_back((start, vec![start]));
    let mut bfs_min_steps = None;
    let mut bfs_path = Vec::new();
    while let Some((cur, path)) = queue.pop_front() {
        if cur == target {
            bfs_min_steps = Some(path.len() - 1);
            bfs_path = path;
            break;
        }
        for &(dx, dy) in &transitions {
            let nx = cur.0 + dx;
            let ny = cur.1 + dy;
            if nx >= 0 && ny >= 0 && nx <= bound && ny <= bound && visited.insert((nx, ny)) {
                let mut np = path.clone();
                np.push((nx, ny));
                queue.push_back(((nx, ny), np));
            }
        }
    }

    // 2. Greedy Euclidean-distance heuristic (§3.5 prose description)
    let mut cur = start;
    let mut greedy_path = vec![cur];
    let mut greedy_converged = false;
    for _ in 0..100 {
        if cur == target {
            greedy_converged = true;
            break;
        }
        let mut best_next = None;
        let mut best_d2 = i32::MAX;
        for &(dx, dy) in &transitions {
            let nx = cur.0 + dx;
            let ny = cur.1 + dy;
            if nx >= 0 && ny >= 0 {
                let d2 = (target.0 - nx) * (target.0 - nx) + (target.1 - ny) * (target.1 - ny);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_next = Some((nx, ny));
                }
            }
        }
        if let Some(nxt) = best_next {
            cur = nxt;
            greedy_path.push(cur);
            if cur == target {
                greedy_converged = true;
                break;
            }
        } else {
            break;
        }
    }

    Vas2DResult {
        bfs_min_steps,
        bfs_path,
        greedy_converged,
        greedy_steps: greedy_path.len() - 1,
        greedy_path,
    }
}

/// Ordinary least squares linear fit `y ≈ slope * x + intercept`, returning `(slope, intercept, r2)`.
pub fn linear_fit(xs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    assert_eq!(xs.len(), ys.len());
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for (&x, &y) in xs.iter().zip(ys) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    let intercept = my - slope * mx;
    let ss_res: f64 = xs
        .iter()
        .zip(ys)
        .map(|(&x, &y)| {
            let r = y - (slope * x + intercept);
            r * r
        })
        .sum();
    let r2 = if syy > 0.0 { 1.0 - ss_res / syy } else { 1.0 };
    (slope, intercept, r2)
}

pub fn mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    let m = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - m) * (v - m)).sum::<f64>() / n;
    (m, var.sqrt())
}
