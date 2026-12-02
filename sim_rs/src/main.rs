mod code_formation;
mod rng;
mod vas;

use code_formation::run_code_formation;
use rng::Rng;
use std::env;
use std::fs;
use std::path::PathBuf;
use vas::{linear_fit, mean_std, solve_paper_2d_vas, ContinuousVas, DiscreteVas};

fn out_dir(args: &[String]) -> PathBuf {
    for a in args {
        if let Some(v) = a.strip_prefix("out=") {
            return PathBuf::from(v);
        }
    }
    PathBuf::from("../results")
}

/// Reproduce Table 1 (`tab:vas_scaling`, §3.5) and linear scaling fit (`3.95n + 0.6`, R^2 = 0.9996).
fn assay_vas_scaling() -> String {
    let dimensions = [2usize, 5, 10, 20, 30, 50, 100];
    let n_trials = 20usize;
    let published_means = [8.2, 19.2, 39.3, 79.3, 119.5, 202.3, 397.4];
    let published_stds = [2.4, 3.7, 6.2, 7.2, 6.3, 11.4, 11.9];

    let mut rows = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();

    for (idx, &n) in dimensions.iter().enumerate() {
        let mut d_colls = Vec::with_capacity(n_trials);
        let mut c_colls = Vec::with_capacity(n_trials);
        let mut d_l2_ok = 0usize;
        let mut d_linf_ok = 0usize;
        let mut c_l2_ok = 0usize;
        let mut c_steps = Vec::with_capacity(n_trials);
        let mut d_final_l2 = Vec::with_capacity(n_trials);
        let mut c_final_l2 = Vec::with_capacity(n_trials);

        for trial in 0..n_trials {
            // Same per-trial deterministic seeding structure as Python: 1000 + n*100 + trial
            let seed = (1000 + n * 100 + trial) as u64;
            let mut rng = Rng::new(seed);
            let initial: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 3.0)).collect();
            let target: Vec<f64> = (0..n).map(|_| rng.uniform(3.0, 8.0)).collect();

            let mut discrete = DiscreteVas::new(initial.clone(), target.clone());
            let ok_l2 = discrete.run(20_000);
            if ok_l2 {
                d_l2_ok += 1;
            }
            if discrete.converged_linf(0.5) {
                d_linf_ok += 1;
            }
            d_colls.push(discrete.collision_count as f64);
            d_final_l2.push(discrete.distance_l2());

            let mut cont = ContinuousVas::new(initial, target, 100, &mut rng, false);
            let ok_c = cont.run(500 + n * 10, 0.01, 1.0, &mut rng, false);
            assert!(cont.all_finite());
            if ok_c {
                c_l2_ok += 1;
            }
            c_colls.push(cont.collisions_including_readout as f64);
            c_steps.push(cont.steps_taken as f64);
            c_final_l2.push(cont.distance_l2());
        }

        let (dm, ds) = mean_std(&d_colls);
        let (cm, cs) = mean_std(&c_colls);
        let (csm, _) = mean_std(&c_steps);
        let (dl2m, _) = mean_std(&d_final_l2);
        let (cl2m, _) = mean_std(&c_final_l2);

        xs.push(n as f64);
        ys.push(dm);

        rows.push(format!(
            "    {{\"n\": {n}, \"discrete_collisions_mean\": {dm:.4}, \"discrete_collisions_std\": {ds:.4}, \
             \"published_discrete_mean\": {:.1}, \"published_discrete_std\": {:.1}, \
             \"continuous_collisions_mean\": {cm:.4}, \"continuous_collisions_std\": {cs:.4}, \
             \"cost_ratio\": {dm:.4}, \
             \"discrete_l2_converged_rate\": {:.4}, \"discrete_linf_converged_rate\": {:.4}, \
             \"discrete_final_l2_mean\": {dl2m:.4}, \
             \"continuous_l2_converged_rate\": {:.4}, \"continuous_steps_mean\": {csm:.2}, \
             \"continuous_final_l2_mean\": {cl2m:.4}}}",
            published_means[idx],
            published_stds[idx],
            (d_l2_ok as f64) / (n_trials as f64),
            (d_linf_ok as f64) / (n_trials as f64),
            (c_l2_ok as f64) / (n_trials as f64),
        ));
    }

    let (slope, intercept, r2) = linear_fit(&xs, &ys);

    // High-N asymptotic check (200 trials/dim) to verify theoretical E[round(U(3,8)-U(0,3))] = 4.0*n
    let mut ys_200 = Vec::new();
    for &n in &dimensions {
        let mut vals = Vec::with_capacity(200);
        for trial in 0..200usize {
            let mut rng = Rng::new((100_000 + n * 1000 + trial) as u64);
            let initial: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 3.0)).collect();
            let target: Vec<f64> = (0..n).map(|_| rng.uniform(3.0, 8.0)).collect();
            let mut d = DiscreteVas::new(initial, target);
            d.run(20_000);
            vals.push(d.collision_count as f64);
        }
        ys_200.push(mean_std(&vals).0);
    }
    let (slope_200, intercept_200, r2_200) = linear_fit(&xs, &ys_200);

    format!(
        "{{\n\
         \"assay\": \"vas_scaling\",\n\
         \"n_trials\": {n_trials},\n\
         \"published_fit\": {{\"slope\": 3.95, \"intercept\": 0.6, \"r2\": 0.9996}},\n\
         \"rust_fit_20_trials\": {{\"slope\": {slope:.6}, \"intercept\": {intercept:.6}, \"r2\": {r2:.6}}},\n\
         \"rust_fit_200_trials\": {{\"slope\": {slope_200:.6}, \"intercept\": {intercept_200:.6}, \"r2\": {r2_200:.6}}},\n\
         \"theoretical_exact_slope\": 4.0,\n\
         \"rows\": [\n{}\n  ]\n\
         }}\n",
        rows.join(",\n")
    )
}

/// Reproduce Figure 1 Panels A, B, C and §3.4–3.5 2D constrained VAS check.
fn assay_fig1_and_2d_vas() -> String {
    // Panel A & B: 20D fixed displacement 0 -> 5
    let n20 = 20usize;
    let init20 = vec![0.0; n20];
    let targ20 = vec![5.0; n20];
    let mut d20 = DiscreteVas::new(init20.clone(), targ20.clone());
    let d20_ok = d20.run(500);

    let mut rng20 = Rng::new(123);
    let mut c20 = ContinuousVas::new(init20, targ20, 100, &mut rng20, true);
    let c20_ok = c20.run(500, 0.01, 1.0, &mut rng20, true);

    // Panel C: Fixed-displacement scaling [10, 25, 50, 100, 150, 250, 500]
    let panel_c_dims = [10usize, 25, 50, 100, 150, 250, 500];
    let mut c_rows = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for &n in &panel_c_dims {
        let init = vec![0.0; n];
        let targ = vec![5.0; n];
        let mut d = DiscreteVas::new(init.clone(), targ.clone());
        let d_ok = d.run(500);

        let mut rng_c = Rng::new((42 + n) as u64);
        let mut c = ContinuousVas::new(init, targ, 100, &mut rng_c, false);
        let c_ok = c.run(500 + n * 10, 0.01, 1.0, &mut rng_c, false);

        xs.push(n as f64);
        ys.push(d.collision_count as f64);
        c_rows.push(format!(
            "    {{\"n\": {n}, \"discrete_collisions\": {}, \"discrete_converged\": {d_ok}, \
             \"continuous_collisions\": {}, \"continuous_converged_tol1\": {c_ok}, \
             \"continuous_steps\": {}, \"continuous_final_l2\": {:.4}}}",
            d.collision_count,
            c.collisions_including_readout,
            c.steps_taken,
            c.distance_l2()
        ));
    }
    let (slope_c, intercept_c, r2_c) = linear_fit(&xs, &ys);

    // 2D constrained VAS from §3.4–3.5: (0,0) -> (5,5), transitions [(0,2),(0,-1),(1,0),(1,-1)]
    let v2 = solve_paper_2d_vas();
    let bfs_path_str: Vec<String> = v2.bfs_path.iter().map(|(x, y)| format!("[{x},{y}]")).collect();
    let greedy_path_str: Vec<String> = v2.greedy_path.iter().map(|(x, y)| format!("[{x},{y}]")).collect();

    format!(
        "{{\n\
         \"assay\": \"fig1_vas_and_2d\",\n\
         \"panel_a_20d_discrete\": {{\n\
           \"n_dim\": 20, \"collisions\": {}, \"published_collisions\": 100, \
           \"steps\": {}, \"converged\": {d20_ok}, \"final_l2\": {:.6}\n\
         }},\n\
         \"panel_b_20d_continuous\": {{\n\
           \"n_dim\": 20, \"n_oscillators\": 100, \"collisions_during\": {}, \"collisions_readout\": {}, \
           \"steps\": {}, \"converged_tol1\": {c20_ok}, \"final_l2\": {:.6}\n\
         }},\n\
         \"panel_c_scaling\": {{\n\
           \"fit\": {{\"slope\": {slope_c:.6}, \"intercept\": {intercept_c:.6}, \"r2\": {r2_c:.6}}},\n\
           \"published_slope\": 5.0,\n\
           \"rows\": [\n{}\n    ]\n\
         }},\n\
         \"vas_2d_paper_section_3_4\": {{\n\
           \"start\": [0, 0], \"target\": [5, 5],\n\
           \"transitions\": [[0,2],[0,-1],[1,0],[1,-1]],\n\
           \"published_discrete_transitions\": 4,\n\
           \"exact_bfs_min_steps\": {},\n\
           \"exact_bfs_path\": [{}],\n\
           \"greedy_converged\": {},\n\
           \"greedy_steps\": {},\n\
           \"greedy_path\": [{}]\n\
         }}\n\
         }}\n",
        d20.collision_count,
        d20.steps_taken,
        d20.distance_l2(),
        c20.collisions_during_evolution,
        c20.collisions_including_readout,
        c20.steps_taken,
        c20.distance_l2(),
        c_rows.join(",\n"),
        v2.bfs_min_steps.unwrap_or(0),
        bfs_path_str.join(", "),
        v2.greedy_converged,
        v2.greedy_steps,
        greedy_path_str.join(", ")
    )
}

/// Reproduce §3.6 & Figure 1 Panel D code formation statistics (single seed 42 + 50-seed ensemble).
fn assay_code_formation() -> String {
    let single = run_code_formation(20, 50, 100, 5, 42);

    let n_seeds = 50usize;
    let mut concs = Vec::with_capacity(n_seeds);
    let mut top5w = Vec::with_capacity(n_seeds);
    let mut top10a = Vec::with_capacity(n_seeds);
    let mut top10d_on_a = Vec::with_capacity(n_seeds);
    let mut top10d_self = Vec::with_capacity(n_seeds);
    let mut a_succ = Vec::with_capacity(n_seeds);
    let mut d_succ = Vec::with_capacity(n_seeds);
    let mut w_pr = Vec::with_capacity(n_seeds);
    let mut a_pr = Vec::with_capacity(n_seeds);
    let mut d_pr = Vec::with_capacity(n_seeds);

    for s in 0..n_seeds {
        let r = run_code_formation(20, 50, 100, 5, 1000 + s as u64);
        concs.push(r.weight_concentration);
        top5w.push(r.top5_weight_share);
        top10a.push(r.top10_adaptive_usage_share);
        top10d_on_a.push(r.top10_discrete_on_adaptive_idx_share);
        top10d_self.push(r.top10_discrete_self_sorted_share);
        a_succ.push((r.adaptive_successes as f64) / 100.0);
        d_succ.push((r.discrete_successes as f64) / 100.0);
        w_pr.push(r.weight_participation_ratio);
        a_pr.push(r.adaptive_usage_participation_ratio);
        d_pr.push(r.discrete_usage_participation_ratio);
    }

    // Null-hypothesis Monte Carlo: purely uniform selection of 5-of-50 over 100 trials (500 draws)
    let mut null_top10_self = Vec::with_capacity(n_seeds);
    for s in 0..n_seeds {
        let mut rng = Rng::new(9000 + s as u64);
        let mut counts = vec![0usize; 50];
        for _ in 0..100 {
            let mut pool: Vec<usize> = (0..50).collect();
            for i in 0..5 {
                let j = i + rng.gen_range_usize(50 - i);
                pool.swap(i, j);
            }
            for &idx in &pool[..5] {
                counts[idx] += 1;
            }
        }
        counts.sort_by(|a, b| b.cmp(a));
        null_top10_self.push(counts.iter().take(10).sum::<usize>() as f64 / 500.0);
    }

    let (cm, cs) = mean_std(&concs);
    let (t5m, t5s) = mean_std(&top5w);
    let (t10am, t10as) = mean_std(&top10a);
    let (t10dam, t10das) = mean_std(&top10d_on_a);
    let (t10dsm, t10dss) = mean_std(&top10d_self);
    let (asm, ass) = mean_std(&a_succ);
    let (dsm, dss) = mean_std(&d_succ);
    let (wprm, wprs) = mean_std(&w_pr);
    let (aprm, aprs) = mean_std(&a_pr);
    let (dprm, dprs) = mean_std(&d_pr);
    let (nullm, nulls) = mean_std(&null_top10_self);

    format!(
        "{{\n\
         \"assay\": \"code_formation\",\n\
         \"params\": {{\"n_dim\": {}, \"n_paths\": {}, \"n_trials\": {}}},\n\
         \"published\": {{\n\
           \"weight_concentration\": 4.0,\n\
           \"top5_weight_share\": 0.30,\n\
           \"top10_adaptive_usage_share\": 0.29,\n\
           \"top10_discrete_usage_share_figure1d\": 0.17\n\
         }},\n\
         \"seed_42\": {{\n\
           \"weight_concentration\": {:.4},\n\
           \"top5_weight_share\": {:.4},\n\
           \"top10_adaptive_usage_share\": {:.4},\n\
           \"top10_discrete_on_adaptive_idx_share\": {:.4},\n\
           \"top10_discrete_self_sorted_share\": {:.4},\n\
           \"adaptive_success_rate\": {:.4},\n\
           \"discrete_success_rate\": {:.4},\n\
           \"weight_participation_ratio\": {:.4},\n\
           \"adaptive_usage_participation_ratio\": {:.4},\n\
           \"discrete_usage_participation_ratio\": {:.4}\n\
         }},\n\
         \"ensemble_50_seeds\": {{\n\
           \"weight_concentration_mean\": {cm:.4}, \"weight_concentration_std\": {cs:.4},\n\
           \"top5_weight_share_mean\": {t5m:.4}, \"top5_weight_share_std\": {t5s:.4},\n\
           \"top10_adaptive_usage_share_mean\": {t10am:.4}, \"top10_adaptive_usage_share_std\": {t10as:.4},\n\
           \"top10_discrete_on_adaptive_idx_mean\": {t10dam:.4}, \"top10_discrete_on_adaptive_idx_std\": {t10das:.4},\n\
           \"top10_discrete_self_sorted_mean\": {t10dsm:.4}, \"top10_discrete_self_sorted_std\": {t10dss:.4},\n\
           \"uniform_null_top10_self_sorted_mean\": {nullm:.4}, \"uniform_null_top10_self_sorted_std\": {nulls:.4},\n\
           \"adaptive_success_rate_mean\": {asm:.4}, \"adaptive_success_rate_std\": {ass:.4},\n\
           \"discrete_success_rate_mean\": {dsm:.4}, \"discrete_success_rate_std\": {dss:.4},\n\
           \"weight_participation_ratio_mean\": {wprm:.4}, \"weight_participation_ratio_std\": {wprs:.4},\n\
           \"adaptive_usage_participation_ratio_mean\": {aprm:.4}, \"adaptive_usage_participation_ratio_std\": {aprs:.4},\n\
           \"discrete_usage_participation_ratio_mean\": {dprm:.4}, \"discrete_usage_participation_ratio_std\": {dprs:.4}\n\
         }}\n\
         }}\n",
        single.n_dim,
        single.n_paths,
        single.n_trials,
        single.weight_concentration,
        single.top5_weight_share,
        single.top10_adaptive_usage_share,
        single.top10_discrete_on_adaptive_idx_share,
        single.top10_discrete_self_sorted_share,
        (single.adaptive_successes as f64) / 100.0,
        (single.discrete_successes as f64) / 100.0,
        single.weight_participation_ratio,
        single.adaptive_usage_participation_ratio,
        single.discrete_usage_participation_ratio,
    )
}

/// Probe §3.8 perturbation claims (no released Python code existed for §3.8) on ContinuousVAS (20D, 50 trials).
fn assay_perturbation_probes() -> String {
    let n_dim = 20usize;
    let n_osc = 100usize;
    let n_trials = 50usize;
    let max_steps = 700usize;
    let dt = 0.01;
    let tol = 1.0;

    let mut base_ok = 0usize;
    let mut base_steps = Vec::new();
    let mut zero_noise_ok = 0usize;
    let mut zero_noise_steps = Vec::new();
    let mut coup_noise_ok = 0usize;
    let mut coup_noise_steps = Vec::new();
    let mut deact_ok = 0usize;
    let mut deact_steps = Vec::new();
    let mut shift_ok = 0usize;
    let mut shift_steps = Vec::new();

    for t in 0..n_trials {
        let seed = 50_000 + t as u64;
        let mut rng_prob = Rng::new(seed);
        let init: Vec<f64> = (0..n_dim).map(|_| rng_prob.uniform(0.0, 3.0)).collect();
        let targ: Vec<f64> = (0..n_dim).map(|_| rng_prob.uniform(3.0, 8.0)).collect();

        // Baseline (noise = 0.03)
        let mut r1 = Rng::new(seed + 1);
        let mut c1 = ContinuousVas::new(init.clone(), targ.clone(), n_osc, &mut r1, false);
        if c1.run(max_steps, dt, tol, &mut r1, false) {
            base_ok += 1;
            base_steps.push(c1.steps_taken as f64);
        }

        // Zero thermal noise (noise = 0.0)
        let mut r2 = Rng::new(seed + 1);
        let mut c2 = ContinuousVas::new(init.clone(), targ.clone(), n_osc, &mut r2, false);
        c2.noise_strength = 0.0;
        if c2.run(max_steps, dt, tol, &mut r2, false) {
            zero_noise_ok += 1;
            zero_noise_steps.push(c2.steps_taken as f64);
        }

        // ±20% coupling perturbation
        let mut r3 = Rng::new(seed + 1);
        let mut c3 = ContinuousVas::new(init.clone(), targ.clone(), n_osc, &mut r3, false);
        let mut r_pert = Rng::new(seed + 777);
        for s in &mut c3.coupling_scale {
            *s = r_pert.uniform(0.8, 1.2);
        }
        if c3.run(max_steps, dt, tol, &mut r3, false) {
            coup_noise_ok += 1;
            coup_noise_steps.push(c3.steps_taken as f64);
        }

        // 15% oscillator deactivation
        let mut r4 = Rng::new(seed + 1);
        let mut c4 = ContinuousVas::new(init.clone(), targ.clone(), n_osc, &mut r4, false);
        let mut r_deact = Rng::new(seed + 888);
        for a in &mut c4.active {
            if r_deact.next_f64() < 0.15 {
                *a = false;
            }
        }
        if c4.run(max_steps, dt, tol, &mut r4, false) {
            deact_ok += 1;
            deact_steps.push(c4.steps_taken as f64);
        }

        // ±15% target shift mid-run (after 3 steps)
        let mut r5 = Rng::new(seed + 1);
        let mut c5 = ContinuousVas::new(init.clone(), targ.clone(), n_osc, &mut r5, false);
        for _ in 0..3 {
            c5.step(dt, &mut r5, false);
        }
        let mut r_sh = Rng::new(seed + 999);
        let shifted: Vec<f64> = targ
            .iter()
            .map(|&v| v * r_sh.uniform(0.85, 1.15))
            .collect();
        let max_v = shifted.iter().copied().fold(1.0_f64, f64::max).max(c5.max_val);
        c5.target = shifted;
        c5.max_val = max_v;
        c5.target_phases = c5
            .target
            .iter()
            .map(|&v| std::f64::consts::TAU * v / (max_v + 2.0))
            .collect();
        if c5.run(max_steps, dt, tol, &mut r5, false) {
            shift_ok += 1;
            shift_steps.push(c5.steps_taken as f64);
        }
    }

    let bs = if base_steps.is_empty() { 0.0 } else { mean_std(&base_steps).0 };
    let zs = if zero_noise_steps.is_empty() { 0.0 } else { mean_std(&zero_noise_steps).0 };
    let cs = if coup_noise_steps.is_empty() { 0.0 } else { mean_std(&coup_noise_steps).0 };
    let ds = if deact_steps.is_empty() { 0.0 } else { mean_std(&deact_steps).0 };
    let ss = if shift_steps.is_empty() { 0.0 } else { mean_std(&shift_steps).0 };
    let shift_slowdown = if bs > 0.0 { ss / bs } else { 0.0 };

    format!(
        "{{\n\
         \"assay\": \"perturbation_probes_sec_3_8\",\n\
         \"note\": \"Section 3.8 numbers have no released Python script in code/; these probe ContinuousVAS (20D, 100 osc, 50 trials) directly.\",\n\
         \"baseline_noise_0.03\": {{\"success_rate\": {:.4}, \"mean_steps\": {bs:.2}}},\n\
         \"zero_noise\": {{\"success_rate\": {:.4}, \"mean_steps\": {zs:.2}, \"published_noise_improvement\": \"15-25%\"}},\n\
         \"coupling_noise_pm20pct\": {{\"success_rate\": {:.4}, \"mean_steps\": {cs:.2}, \"published_success\": \"85-92%\"}},\n\
         \"oscillator_deactivation_15pct\": {{\"success_rate\": {:.4}, \"mean_steps\": {ds:.2}, \"published_success\": \"70-80%\"}},\n\
         \"target_shift_pm15pct\": {{\"success_rate\": {:.4}, \"mean_steps\": {ss:.2}, \"slowdown_ratio\": {shift_slowdown:.3}, \"published_slowdown\": \"2-3x\"}}\n\
         }}\n",
        (base_ok as f64) / (n_trials as f64),
        (zero_noise_ok as f64) / (n_trials as f64),
        (coup_noise_ok as f64) / (n_trials as f64),
        (deact_ok as f64) / (n_trials as f64),
        (shift_ok as f64) / (n_trials as f64),
    )
}

/// Deterministic floating-point check of all worked-example & Landauer numbers in the manuscript.
fn assay_cortex_numbers() -> String {
    let kb = 1.380649e-23_f64;
    let temp = 310.0_f64;
    let ln2 = std::f64::consts::LN_2;
    let landauer_bit = kb * temp * ln2;
    let p_landauer_100 = landauer_bit * 100.0;
    let max_bit_rate_20w = 20.0 / landauer_bit;
    let delta_i_100 = 100.0_f64.log2();
    let e_min_collapse = landauer_bit * delta_i_100;

    let d_eff_meg = 0.3 * 250.0 * 4.0;
    let d_crit_mid = (100.0 * 0.1) / (1.0 * 2.0);
    let d_crit_lo = (10.0 * 0.1) / (0.9 * 2.0);
    let d_crit_hi = (100.0 * 0.1) / (0.9 * 2.0);
    let h_dyn_meg = 0.9 * 2.0 * d_eff_meg / 0.1;

    format!(
        "{{\n\
         \"assay\": \"cortex_and_landauer_numbers\",\n\
         \"D_eff_MEG\": {d_eff_meg:.1},\n\
         \"D_crit_mid\": {d_crit_mid:.4},\n\
         \"D_crit_range\": [{d_crit_lo:.6}, {d_crit_hi:.6}],\n\
         \"ratio_range\": [{:.4}, {:.4}],\n\
         \"H_dyn_MEG_bits_per_s\": {h_dyn_meg:.1},\n\
         \"kB_T_ln2_J_at_310K\": {landauer_bit:.6e},\n\
         \"P_Landauer_100bps_W\": {p_landauer_100:.6e},\n\
         \"max_Landauer_bitrate_at_20W\": {max_bit_rate_20w:.6e},\n\
         \"collapse_delta_I_log2_100_bits\": {delta_i_100:.6},\n\
         \"collapse_E_min_J\": {e_min_collapse:.6e},\n\
         \"published_collapse_E_min_J\": 1.9e-20\n\
         }}\n",
        d_eff_meg / d_crit_hi,
        d_eff_meg / d_crit_lo,
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let rest = if args.len() > 2 { &args[2..] } else { &args[0..0] };
    let dir = out_dir(rest);
    fs::create_dir_all(&dir).expect("create results dir");

    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    match cmd {
        "vas_scaling" => {
            fs::write(dir.join("vas_scaling.json"), assay_vas_scaling()).unwrap();
        }
        "fig1_vas" => {
            fs::write(dir.join("fig1_vas.json"), assay_fig1_and_2d_vas()).unwrap();
        }
        "code_formation" => {
            fs::write(dir.join("code_formation.json"), assay_code_formation()).unwrap();
        }
        "perturbation" => {
            fs::write(dir.join("perturbation_probes.json"), assay_perturbation_probes()).unwrap();
        }
        "cortex" => {
            fs::write(dir.join("cortex_numbers.json"), assay_cortex_numbers()).unwrap();
        }
        "all" => {
            fs::write(dir.join("vas_scaling.json"), assay_vas_scaling()).unwrap();
            fs::write(dir.join("fig1_vas.json"), assay_fig1_and_2d_vas()).unwrap();
            fs::write(dir.join("code_formation.json"), assay_code_formation()).unwrap();
            fs::write(dir.join("perturbation_probes.json"), assay_perturbation_probes()).unwrap();
            fs::write(dir.join("cortex_numbers.json"), assay_cortex_numbers()).unwrap();
        }
        other => {
            eprintln!("unknown assay: {other}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_formation::{lstsq_residual_norm, participation_ratio_slice};

    #[test]
    fn rng_exact_replay() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        for _ in 0..100 {
            let x = a.normal();
            let y = b.normal();
            assert!(x.is_finite());
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn discrete_vas_nonnegative_and_exact_replay() {
        let init = vec![0.0, 2.0, 1.0, 0.0];
        let targ = vec![5.0, 0.0, 4.0, 3.0];
        let mut a = DiscreteVas::new(init.clone(), targ.clone());
        let mut b = DiscreteVas::new(init, targ);
        assert!(a.run(100));
        assert!(b.run(100));
        assert_eq!(a.collision_count, b.collision_count);
        assert_eq!(a.state, b.state);
        for st in &a.trajectory {
            for &v in st {
                assert!(v.is_finite() && v >= 0.0);
            }
        }
        // Engine invariant: collision_count equals sum of integer coordinate displacements on integer inputs.
        assert_eq!(a.collision_count, 5 + 2 + 3 + 3);
    }

    #[test]
    fn continuous_vas_finite_bounded_and_exact_replay() {
        let init = vec![1.0; 10];
        let targ = vec![5.0; 10];
        let mut ra = Rng::new(77);
        let mut rb = Rng::new(77);
        let mut ca = ContinuousVas::new(init.clone(), targ.clone(), 50, &mut ra, false);
        let mut cb = ContinuousVas::new(init, targ, 50, &mut rb, false);
        for _ in 0..50 {
            ca.step(0.01, &mut ra, false);
            cb.step(0.01, &mut rb, false);
        }
        assert!(ca.all_finite());
        assert_eq!(ca.phases.len(), 500);
        for (&pa, &pb) in ca.phases.iter().zip(&cb.phases) {
            assert_eq!(pa.to_bits(), pb.to_bits());
            assert!((0.0..std::f64::consts::TAU).contains(&pa));
        }
        for &v in &ca.get_state() {
            assert!(v.is_finite() && v >= 0.0 && v <= ca.max_val + 2.0 + 1e-12);
        }
    }

    #[test]
    fn lstsq_exact_on_known_projection() {
        // Columns e0, e1 in R^4; target = [3, 4, 5, 12] -> residual = sqrt(5^2 + 12^2) = 13
        let cols = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
        let targ = vec![3.0, 4.0, 5.0, 12.0];
        let err = lstsq_residual_norm(&cols, &targ);
        assert!((err - 13.0).abs() < 1e-12);
    }

    #[test]
    fn code_formation_simplex_and_replay_invariants() {
        let a = run_code_formation(20, 50, 100, 5, 42);
        let b = run_code_formation(20, 50, 100, 5, 42);
        assert_eq!(a.adaptive_usage, b.adaptive_usage);
        assert_eq!(a.discrete_usage, b.discrete_usage);
        // Exact total activations = n_trials * select_k = 500
        assert_eq!(a.adaptive_usage.iter().sum::<usize>(), 500);
        assert_eq!(a.discrete_usage.iter().sum::<usize>(), 500);
        // Weights stay on the probability simplex
        let wsum: f64 = a.adaptive_weights.iter().sum();
        assert!((wsum - 1.0).abs() < 1e-12);
        for &w in &a.adaptive_weights {
            assert!(w.is_finite() && w > 0.0 && w <= 1.0);
        }
        // Participation ratio lies in [1, n_paths]
        let pr = participation_ratio_slice(&a.adaptive_weights);
        assert!(pr >= 1.0 - 1e-12 && pr <= 50.0 + 1e-12);
    }

    #[test]
    fn bfs_2d_vas_path_is_legal_and_nonnegative() {
        let res = solve_paper_2d_vas();
        let allowed = [(0, 2), (0, -1), (1, 0), (1, -1)];
        assert!(!res.bfs_path.is_empty());
        assert_eq!(*res.bfs_path.first().unwrap(), (0, 0));
        assert_eq!(*res.bfs_path.last().unwrap(), (5, 5));
        for w in res.bfs_path.windows(2) {
            let (x0, y0) = w[0];
            let (x1, y1) = w[1];
            assert!(x1 >= 0 && y1 >= 0);
            let delta = (x1 - x0, y1 - y0);
            assert!(allowed.contains(&delta));
        }
    }
}
