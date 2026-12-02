/-
  Formal layer for "Intelligence as High-Dimensional Coherence: The Observable Dimensionality
  Bound and Computational Tractability" (Ian Todd, BioSystems 260, 105704, 2026).

  Core Lean 4 only (no Mathlib, no lake, every statement proved, no extra axioms).
  Every theorem is audited at the bottom of the file with `#print axioms`.

  Scope:
  * Exact algebraic / rational-order statements over `Rat` (Observable Dimensionality Bound,
    worked-example arithmetic, participation ratio bounds, Kuramoto order-parameter rational
    shadow, power/feasibility bounds, information density, Hebbian update step).
  * Exact finite combinatorics / pigeonhole shadows for Proposition 1 (measurement-bandwidth
    tracking bound), irreducibility, Bayesian hypothesis space, Proposition 2 (code formation),
    and the Temporal Registration Bound.
  * Exact discrete Vector Addition System (VAS) reachability theorems, including four formal
    counterexamples / discrepancies with the published prose (documented in FORMAL.md):
      1. Prop 1 Part 1 (bandwidth alone is necessary, not sufficient without an injective readout).
      2. 2D VAS example (§3.4–3.5): reaching (5,5) from (0,0) with the listed transitions requires
         at least 8 transitions (not 4 as stated in §3.5), and 8 is achievable.
      3. Target-centered potential vs VAS reachability (§3.4 Eq. 15 / §3.5): unreachable states
         (e.g. odd coordinates under even transitions) remain minima of a target-only potential.
      4. Feasibility Conditions 1 & 2 (§5.1): Sigma_eff ≤ H_reg and L*H_reg < P_avail imply
         L*(Sigma_eff + H_reg) < 2*P_avail, not < P_avail.
-/

namespace Intelligence

universe u v w

/-! ## 0. Small `Rat` arithmetic helpers (core Lean stdlib only) -/

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (Rat.inv_pos.mpr hb)

private theorem rat_div_lt_div_right {a b c : Rat} (hab : a < b) (hc : 0 < c) : a / c < b / c := by
  rw [Rat.div_def, Rat.div_def]
  exact Rat.mul_lt_mul_of_pos_right hab (Rat.inv_pos.mpr hc)

private theorem rat_div_le_div_right {a b c : Rat} (hab : a ≤ b) (hc : 0 < c) : a / c ≤ b / c := by
  rw [Rat.div_def, Rat.div_def]
  exact Rat.mul_le_mul_of_nonneg_right hab (Rat.le_of_lt (Rat.inv_pos.mpr hc))

private theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hneg : 0 ≤ -x := by grind
    have hmul : 0 ≤ (-x) * (-x) := Rat.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := by grind
    grind

private theorem rat_natCast_nonneg (n : Nat) : (0 : Rat) ≤ (n : Rat) := by
  induction n with
  | zero => grind
  | succ k ih =>
    have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by grind
    grind

private theorem rat_natCast_pos {n : Nat} (h : 0 < n) : (0 : Rat) < (n : Rat) := by
  cases n with
  | zero => cases h
  | succ k =>
    have hnn := rat_natCast_nonneg k
    have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by grind
    grind


/-! ## 1. Observable Dimensionality Bound & Intrinsic Dynamics Rate (§1.2, §2.3, Prop 1) -/

/-- Positive parameters for the Observable Dimensionality Bound (§1.2, Eq. 1). -/
structure ObsParams where
  C_commit : Rat
  τ_e      : Rat
  α        : Rat
  h_track  : Rat
  hC       : 0 < C_commit
  hτ       : 0 < τ_e
  hα       : 0 < α
  hα1      : α ≤ 1
  hh       : 0 < h_track

/-- Critical observable dimensionality `D_crit = C_commit * τ_e / (α * h_track)` (Eq. 1, 7, 11). -/
def D_crit (p : ObsParams) : Rat :=
  (p.C_commit * p.τ_e) / (p.α * p.h_track)

/-- Intrinsic dynamics information rate `H_dyn = α * h_track * D_eff / τ_e` (§1.2). -/
def H_dyn (p : ObsParams) (D_eff : Rat) : Rat :=
  (p.α * p.h_track * D_eff) / p.τ_e

/-- Effective information required to track `D_target` modes over `τ_e` with compressibility `α`
    (§1.6.2 Eq. 8; note §1.6.1 Eq. 5 omits `α` while Eq. 7 includes `α` in the denominator). -/
def I_eff (p : ObsParams) (D_target : Rat) : Rat :=
  p.α * D_target * p.h_track

/-- Maximum bits observable through channel `C_commit` over coherence window `τ_e` (Eq. 6). -/
def I_obs (p : ObsParams) : Rat :=
  p.C_commit * p.τ_e

theorem D_crit_pos (p : ObsParams) : 0 < D_crit p := by
  unfold D_crit
  exact rat_div_pos (Rat.mul_pos p.hC p.hτ) (Rat.mul_pos p.hα p.hh)

/-- Operational equivalence (Eq. 2): `D_eff > D_crit ↔ H_dyn > C_commit`. -/
theorem timing_inaccessible_iff (p : ObsParams) (D_eff : Rat) :
    D_crit p < D_eff ↔ p.C_commit < H_dyn p D_eff := by
  unfold D_crit H_dyn
  have hτ := p.hτ
  have hαh : 0 < p.α * p.h_track := Rat.mul_pos p.hα p.hh
  constructor
  · intro h
    have h1 := Rat.mul_lt_mul_of_pos_right h hαh
    have hc1 : (p.C_commit * p.τ_e) / (p.α * p.h_track) * (p.α * p.h_track) = p.C_commit * p.τ_e := by
      grind
    have h2 : p.C_commit * p.τ_e < p.α * p.h_track * D_eff := by grind
    have h3 := rat_div_lt_div_right h2 hτ
    have hc2 : p.C_commit * p.τ_e / p.τ_e = p.C_commit := by grind
    grind
  · intro h
    have h1 := Rat.mul_lt_mul_of_pos_right h hτ
    have hc1 : (p.α * p.h_track * D_eff) / p.τ_e * p.τ_e = p.α * p.h_track * D_eff := by grind
    have h2 : p.C_commit * p.τ_e < D_eff * (p.α * p.h_track) := by grind
    have h3 := rat_div_lt_div_right h2 hαh
    have hc2 : D_eff * (p.α * p.h_track) / (p.α * p.h_track) = D_eff := by grind
    grind

/-- Algebraic bridge for Proposition 1: `D_target ≤ D_crit ↔ I_eff ≤ I_obs`. -/
theorem accessible_iff_info_le (p : ObsParams) (D_target : Rat) :
    D_target ≤ D_crit p ↔ I_eff p D_target ≤ I_obs p := by
  unfold D_crit I_eff I_obs
  have hαh : 0 < p.α * p.h_track := Rat.mul_pos p.hα p.hh
  constructor
  · intro h
    have h1 := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt hαh)
    have hc : (p.C_commit * p.τ_e) / (p.α * p.h_track) * (p.α * p.h_track) = p.C_commit * p.τ_e := by
      grind
    grind
  · intro h
    have h1 : D_target * (p.α * p.h_track) ≤ p.C_commit * p.τ_e := by grind
    have h2 := rat_div_le_div_right h1 hαh
    have hc : D_target * (p.α * p.h_track) / (p.α * p.h_track) = D_target := by grind
    grind

/-- Algebraic bridge for Proposition 1 Part 2: `D_target > D_crit ↔ I_eff > I_obs`. -/
theorem inaccessible_iff_info_gt (p : ObsParams) (D_target : Rat) :
    D_crit p < D_target ↔ I_obs p < I_eff p D_target := by
  have h := accessible_iff_info_le p D_target
  grind

/-- Monotonicity of `D_crit` in `C_commit` (§1.2, §2.5). -/
theorem D_crit_mono_C (p₁ p₂ : ObsParams)
    (hC : p₁.C_commit < p₂.C_commit) (hτ : p₁.τ_e = p₂.τ_e)
    (hα : p₁.α = p₂.α) (hh : p₁.h_track = p₂.h_track) :
    D_crit p₁ < D_crit p₂ := by
  unfold D_crit
  rw [hτ, hα, hh]
  exact rat_div_lt_div_right (Rat.mul_lt_mul_of_pos_right hC p₂.hτ) (Rat.mul_pos p₂.hα p₂.hh)

/-- Monotonicity of `D_crit` in `τ_e` (§2.5 sensitivity analysis). -/
theorem D_crit_mono_tau (p₁ p₂ : ObsParams)
    (hC : p₁.C_commit = p₂.C_commit) (hτ : p₁.τ_e < p₂.τ_e)
    (hα : p₁.α = p₂.α) (hh : p₁.h_track = p₂.h_track) :
    D_crit p₁ < D_crit p₂ := by
  unfold D_crit
  rw [hC, hα, hh]
  exact rat_div_lt_div_right (Rat.mul_lt_mul_of_pos_left hτ p₂.hC) (Rat.mul_pos p₂.hα p₂.hh)

/-- Anti-monotonicity of `D_crit` in `h_track` (§2.5: finer phase bins tighten the bound). -/
theorem D_crit_anti_h (p₁ p₂ : ObsParams)
    (hC : p₁.C_commit = p₂.C_commit) (hτ : p₁.τ_e = p₂.τ_e)
    (hα : p₁.α = p₂.α) (hh : p₁.h_track < p₂.h_track) :
    D_crit p₂ < D_crit p₁ := by
  unfold D_crit
  rw [hC, hτ, hα]
  have hnum : 0 < p₂.C_commit * p₂.τ_e := Rat.mul_pos p₂.hC p₂.hτ
  have hd1 : 0 < p₂.α * p₁.h_track := Rat.mul_pos p₂.hα p₁.hh
  have hd2 : 0 < p₂.α * p₂.h_track := Rat.mul_pos p₂.hα p₂.hh
  have hprod : 0 < (p₂.α * p₁.h_track) * (p₂.α * p₂.h_track) := Rat.mul_pos hd1 hd2
  have hdl : p₂.α * p₁.h_track < p₂.α * p₂.h_track := Rat.mul_lt_mul_of_pos_left hh p₂.hα
  have hmul : (p₂.C_commit * p₂.τ_e) * (p₂.α * p₁.h_track) <
              (p₂.C_commit * p₂.τ_e) * (p₂.α * p₂.h_track) :=
    Rat.mul_lt_mul_of_pos_left hdl hnum
  have hdiv := rat_div_lt_div_right hmul hprod
  have hl : (p₂.C_commit * p₂.τ_e) * (p₂.α * p₁.h_track) / ((p₂.α * p₁.h_track) * (p₂.α * p₂.h_track)) =
            (p₂.C_commit * p₂.τ_e) / (p₂.α * p₂.h_track) := by grind
  have hr : (p₂.C_commit * p₂.τ_e) * (p₂.α * p₂.h_track) / ((p₂.α * p₁.h_track) * (p₂.α * p₂.h_track)) =
            (p₂.C_commit * p₂.τ_e) / (p₂.α * p₁.h_track) := by grind
  grind

/-- Anti-monotonicity of `D_crit` in `α`: smaller `α ∈ (0,1]` (higher compressibility) INCREASES
    `D_crit`, confirming `α` acts as a compressibility factor rather than coding overhead. -/
theorem D_crit_anti_alpha (p₁ p₂ : ObsParams)
    (hC : p₁.C_commit = p₂.C_commit) (hτ : p₁.τ_e = p₂.τ_e)
    (hα : p₁.α < p₂.α) (hh : p₁.h_track = p₂.h_track) :
    D_crit p₂ < D_crit p₁ := by
  unfold D_crit
  rw [hC, hτ, hh]
  have hnum : 0 < p₂.C_commit * p₂.τ_e := Rat.mul_pos p₂.hC p₂.hτ
  have hd1 : 0 < p₁.α * p₂.h_track := Rat.mul_pos p₁.hα p₂.hh
  have hd2 : 0 < p₂.α * p₂.h_track := Rat.mul_pos p₂.hα p₂.hh
  have hprod : 0 < (p₁.α * p₂.h_track) * (p₂.α * p₂.h_track) := Rat.mul_pos hd1 hd2
  have hdl : p₁.α * p₂.h_track < p₂.α * p₂.h_track := Rat.mul_lt_mul_of_pos_right hα p₂.hh
  have hmul : (p₂.C_commit * p₂.τ_e) * (p₁.α * p₂.h_track) <
              (p₂.C_commit * p₂.τ_e) * (p₂.α * p₂.h_track) :=
    Rat.mul_lt_mul_of_pos_left hdl hnum
  have hdiv := rat_div_lt_div_right hmul hprod
  have hl : (p₂.C_commit * p₂.τ_e) * (p₁.α * p₂.h_track) / ((p₁.α * p₂.h_track) * (p₂.α * p₂.h_track)) =
            (p₂.C_commit * p₂.τ_e) / (p₂.α * p₂.h_track) := by grind
  have hr : (p₂.C_commit * p₂.τ_e) * (p₂.α * p₂.h_track) / ((p₁.α * p₂.h_track) * (p₂.α * p₂.h_track)) =
            (p₂.C_commit * p₂.τ_e) / (p₁.α * p₂.h_track) := by grind
  grind

/-- Scaling `C_commit` by `s > 0` scales `D_crit` proportionally (§2.5). -/
theorem D_crit_scale_C (p : ObsParams) (s : Rat) (hs : 0 < s) :
    D_crit { p with C_commit := s * p.C_commit, hC := Rat.mul_pos hs p.hC } = s * D_crit p := by
  unfold D_crit
  have hαh : 0 < p.α * p.h_track := Rat.mul_pos p.hα p.hh
  grind

/-- Scaling `τ_e` by `s > 0` scales `D_crit` proportionally (§2.5). -/
theorem D_crit_scale_tau (p : ObsParams) (s : Rat) (hs : 0 < s) :
    D_crit { p with τ_e := s * p.τ_e, hτ := Rat.mul_pos hs p.hτ } = s * D_crit p := by
  unfold D_crit
  have hαh : 0 < p.α * p.h_track := Rat.mul_pos p.hα p.hh
  grind


/-! ## 2. Proposition 1: Finite Combinatorial / Pigeonhole Shadow & Sufficiency Gap (§1.6.1) -/

/-- An observer `(obs, pred)` tracks event map `ev` if `pred (obs x) = ev x` for every state `x`. -/
def Tracks {X : Type u} {O : Type v} {E : Type w}
    (obs : X → O) (pred : O → E) (ev : X → E) : Prop :=
  ∀ x, pred (obs x) = ev x

/-- Identifiability (Prop 1 Assumption 2): distinct target states induce distinct events at resolution `ε`. -/
def Identifiable {X : Type u} {E : Type w} (ev : X → E) : Prop :=
  ∀ x y, ev x = ev y → x = y

theorem nodup_of_map_nodup {α : Type u} {β : Type v} (g : α → β) (l : List α)
    (h : (l.map g).Nodup) : l.Nodup := by
  unfold List.Nodup at *
  rw [List.pairwise_map] at h
  exact List.Pairwise.imp (fun {a b} hab e => hab (congrArg g e)) h

/-- Pigeonhole tracking obstruction: no channel with `M` distinguishable messages can track a
    system that exhibits more than `M` distinct output events. -/
theorem no_tracker_below_states {X : Type u} {E : Type w} (ev : X → E) (M : Nat)
    (xs : List X) (hdist : (xs.map ev).Nodup) (hlen : M < xs.length) :
    ¬ ∃ (obs : X → Fin M) (pred : Fin M → E), Tracks obs pred ev := by
  intro ⟨obs, pred, htr⟩
  have hmap : xs.map ev = (xs.map obs).map pred := by
    rw [List.map_map]
    exact List.map_congr_left (fun x _ => (htr x).symm)
  rw [hmap] at hdist
  have hnd : (xs.map obs).Nodup := nodup_of_map_nodup pred _ hdist
  have hsub : xs.map obs ⊆ List.finRange M := fun a _ => List.mem_finRange a
  have hle := List.Nodup.length_le_of_subset hnd hsub
  rw [List.length_map, List.length_finRange] at hle
  exact Nat.lt_irrefl _ (Nat.lt_of_lt_of_le hlen hle)

theorem pow_two_lt_of_lt {a b : Nat} (h : a < b) : 2 ^ a < 2 ^ b :=
  Nat.pow_lt_pow_right (by decide : 1 < 2) h

theorem pow_two_le_of_le {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b :=
  Nat.pow_le_pow_right (by decide : 0 < 2) h

theorem map_nodup_of_injective {α : Type u} {β : Type v} (f : α → β)
    (hinj : ∀ x y, f x = f y → x = y) (l : List α) (h : l.Nodup) : (l.map f).Nodup := by
  unfold List.Nodup at *
  rw [List.pairwise_map]
  exact List.Pairwise.imp (fun {a b} hab e => hab (hinj a b e)) h

/-- Proposition 1 (Part 2, combinatorial shadow): If a target has `D` modes at `b` bits/mode
    (`2^(D*b)` identifiable states) and the observation channel carries `B` bits (`2^B` messages)
    with `D * b > B`, no observer can track the target without error. -/
theorem prop1_impossibility_bits {E : Type w} (D b B : Nat) (hgt : B < D * b)
    (ev : Fin (2 ^ (D * b)) → E) (hid : Identifiable ev) :
    ¬ ∃ (obs : Fin (2 ^ (D * b)) → Fin (2 ^ B)) (pred : Fin (2 ^ B) → E), Tracks obs pred ev := by
  apply no_tracker_below_states ev (2 ^ B) (List.finRange (2 ^ (D * b)))
  · exact map_nodup_of_injective ev hid _ (List.nodup_finRange _)
  · rw [List.length_finRange]
    exact pow_two_lt_of_lt hgt

/-- Discrepancy in Proposition 1 (Part 1): Bandwidth `D * b ≤ B` alone is NOT sufficient for
    observational accessibility; a non-injective measurement map still fails to track an
    identifiable target even when channel capacity strictly exceeds `D * b`. -/
theorem prop1_necessary_not_sufficient :
    let D := 1
    let b := 1
    let B := 2
    let obs : Fin (2 ^ (D * b)) → Fin (2 ^ B) := fun _ => ⟨0, by decide⟩
    let ev  : Fin (2 ^ (D * b)) → Fin (2 ^ (D * b)) := id
    (D * b ≤ B) ∧ Identifiable ev ∧ ¬ ∃ pred : Fin (2 ^ B) → Fin (2 ^ (D * b)), Tracks obs pred ev := by
  refine ⟨by decide, fun _ _ h => h, ?_⟩
  intro ⟨pred, htr⟩
  have h0 : pred ⟨0, by decide⟩ = ⟨0, by decide⟩ := htr ⟨0, by decide⟩
  have h1 : pred ⟨0, by decide⟩ = ⟨1, by decide⟩ := htr ⟨1, by decide⟩
  rw [h0] at h1
  cases h1

/-- Proposition 1 (Part 1, corrected sufficiency): When `D * b ≤ B`, there EXISTS an injective
    channel encoding and decoder that tracks any event map `ev`. -/
theorem prop1_sufficient_with_injective_obs {E : Type w} (D b B : Nat) (hle : D * b ≤ B)
    (ev : Fin (2 ^ (D * b)) → E) :
    ∃ (obs : Fin (2 ^ (D * b)) → Fin (2 ^ B)) (pred : Fin (2 ^ B) → E), Tracks obs pred ev := by
  have hpow : 2 ^ (D * b) ≤ 2 ^ B := pow_two_le_of_le hle
  let obs : Fin (2 ^ (D * b)) → Fin (2 ^ B) := fun x => ⟨x.val, Nat.lt_of_lt_of_le x.isLt hpow⟩
  let pred : Fin (2 ^ B) → E := fun y =>
    if hy : y.val < 2 ^ (D * b) then ev ⟨y.val, hy⟩
    else ev ⟨0, Nat.pow_pos (by decide : 0 < 2)⟩
  refine ⟨obs, pred, ?_⟩
  intro x
  simp only [obs, pred, x.isLt, dite_true]

/-- Embodiment Corollary (§1.6.1): An embodied substrate uses its own state directly (`obs = id`),
    so it tracks any internal event map without passing through a reduced external channel. -/
theorem embodiment_self_tracks {X : Type u} {E : Type w} (ev : X → E) :
    Tracks (id : X → X) ev ev :=
  fun _ => rfl

/-- Operational definition of irreducibility (§1.6.1): if `D` modes of `k ≥ 2` states each are
    identifiable, any projection into `d < D` modes (`k^d` states) cannot support error-free
    prediction. -/
theorem irreducibility_projection_fails {E : Type w} (k D d : Nat) (hk : 2 ≤ k) (hd : d < D)
    (ev : Fin (k ^ D) → E) (hid : Identifiable ev) :
    ¬ ∃ (π : Fin (k ^ D) → Fin (k ^ d)) (pred : Fin (k ^ d) → E), Tracks π pred ev := by
  apply no_tracker_below_states ev (k ^ d) (List.finRange (k ^ D))
  · exact map_nodup_of_injective ev hid _ (List.nodup_finRange _)
  · rw [List.length_finRange]
    exact Nat.pow_lt_pow_right (Nat.lt_of_lt_of_le (by decide : 1 < 2) hk) hd


/-! ## 3. Bayesian Hypothesis Space & Proposition 2: Code Formation (§1.6, §1.6.2) -/

/-- Curse of dimensionality: discrete hypothesis space `k^n` grows strictly with `n` for `k ≥ 2`. -/
theorem bayesian_space_strict_mono (k n : Nat) (hk : 2 ≤ k) : k ^ n < k ^ (n + 1) :=
  Nat.pow_lt_pow_right (Nat.lt_of_lt_of_le (by decide : 1 < 2) hk) (Nat.lt_succ_self n)

/-- Exponential beats linear: `n < k^n` for all `n` when `k ≥ 2`. -/
theorem bayesian_space_gt_dim (k n : Nat) (hk : 2 ≤ k) : n < k ^ n := by
  induction n with
  | zero => simp
  | succ m ih =>
    have h1 : k ^ (m + 1) = k ^ m * k := Nat.pow_succ k m
    have h2 : k ^ m * 2 ≤ k ^ m * k := Nat.mul_le_mul_left (k ^ m) hk
    omega

/-- Bayesian compression (§1.6.2): a structured codebook with `N_codes` regions and `D_res`
    residual modes strictly shrinks the hypothesis space whenever `N_codes < k^(D_B - D_res)`. -/
theorem codebook_prior_shrinks_space (k D_B D_res N_codes : Nat) (hk : 1 ≤ k)
    (hle : D_res ≤ D_B) (hN : N_codes < k ^ (D_B - D_res)) :
    N_codes * k ^ D_res < k ^ D_B := by
  have hpos : 0 < k ^ D_res := Nat.pow_pos (Nat.lt_of_lt_of_le (by decide : 0 < 1) hk)
  have hmul : N_codes * k ^ D_res < k ^ (D_B - D_res) * k ^ D_res :=
    Nat.mul_lt_mul_of_pos_right hN hpos
  rw [← Nat.pow_add, Nat.sub_add_cancel hle] at hmul
  exact hmul

/-- Proposition 2 (rational inequality form, Eqs. 8–10): when raw tracking exceeds channel
    capacity while coded tracking fits within it, codes strictly separate feasible from infeasible. -/
theorem prop2_raw_impossible_code_feasible (p : ObsParams) (D_B I_code : Rat)
    (hraw : I_obs p < I_eff p D_B) (hcode : I_code ≤ I_obs p) :
    D_crit p < D_B ∧ I_code < I_eff p D_B :=
  ⟨(inaccessible_iff_info_gt p D_B).mpr hraw, by grind⟩

/-- Proposition 2 (combinatorial necessity of compression): any map from `2^R` raw states into a
    `B_link`-bit channel with `B_link < R` must merge at least two distinct raw states into the
    same symbol (equivalence-class / code formation in the weak sense). -/
theorem prop2_coordination_forces_compression (R B_link : Nat) (h : B_link < R)
    (enc : Fin (2 ^ R) → Fin (2 ^ B_link)) :
    ∃ x y : Fin (2 ^ R), x ≠ y ∧ enc x = enc y := by
  by_cases hcol : ∃ x y : Fin (2 ^ R), x ≠ y ∧ enc x = enc y
  · exact hcol
  · exfalso
    have hinj : ∀ x y, enc x = enc y → x = y := by
      intro x y hxy
      by_cases hne : x = y
      · exact hne
      · exact absurd ⟨x, y, hne, hxy⟩ hcol
    have hnd : ((List.finRange (2 ^ R)).map enc).Nodup :=
      map_nodup_of_injective enc hinj _ (List.nodup_finRange _)
    have hsub : (List.finRange (2 ^ R)).map enc ⊆ List.finRange (2 ^ B_link) :=
      fun a _ => List.mem_finRange a
    have hle := List.Nodup.length_le_of_subset hnd hsub
    rw [List.length_map, List.length_finRange, List.length_finRange] at hle
    exact Nat.lt_irrefl _ (Nat.lt_of_lt_of_le (pow_two_lt_of_lt h) hle)

/-- Proposition 2 (sufficiency under structured recurrence): if relevant responses factor through
    `N_codes > 0` regions and `M_res > 0` residual states with `N_codes * M_res ≤ 2^B_link`, then
    a coded protocol over the `B_link`-bit link achieves exact coordination. -/
theorem prop2_codebook_tracks_clustered_states {X : Type u} {A : Type v}
    (N_codes M_res B_link : Nat) (hN : 0 < N_codes) (hM : 0 < M_res)
    (hcap : N_codes * M_res ≤ 2 ^ B_link)
    (region : X → Fin N_codes) (resid : X → Fin M_res)
    (act : X → A) (decode : Fin N_codes → Fin M_res → A)
    (hfac : ∀ x, act x = decode (region x) (resid x)) :
    ∃ (enc : X → Fin (2 ^ B_link)) (pred : Fin (2 ^ B_link) → A), Tracks enc pred act := by
  let enc : X → Fin (2 ^ B_link) := fun x =>
    ⟨(region x).val * M_res + (resid x).val, by
      have hr : (region x).val + 1 ≤ N_codes := (region x).isLt
      have h1 : (region x).val * M_res + (resid x).val < (region x).val * M_res + M_res :=
        Nat.add_lt_add_left (resid x).isLt _
      have h2 : (region x).val * M_res + M_res = ((region x).val + 1) * M_res := by
        rw [Nat.add_mul, Nat.one_mul]
      have h3 : ((region x).val + 1) * M_res ≤ N_codes * M_res :=
        Nat.mul_le_mul_right M_res hr
      exact Nat.lt_of_lt_of_le (by omega) hcap⟩
  let pred : Fin (2 ^ B_link) → A := fun c =>
    let q := c.val / M_res
    let r := c.val % M_res
    if hq : q < N_codes then decode ⟨q, hq⟩ ⟨r, Nat.mod_lt c.val hM⟩
    else decode ⟨0, hN⟩ ⟨0, hM⟩
  refine ⟨enc, pred, ?_⟩
  intro x
  have hdiv : ((region x).val * M_res + (resid x).val) / M_res = (region x).val := by
    rw [Nat.mul_comm, Nat.mul_add_div hM, Nat.div_eq_of_lt (resid x).isLt, Nat.add_zero]
  have hmod : ((region x).val * M_res + (resid x).val) % M_res = (resid x).val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (resid x).isLt]
  simp only [enc, pred, hdiv, hmod, (region x).isLt, dite_true, Fin.eta]
  exact (hfac x).symm

/-- Code amortization (§1.6.2): encoding cost `C_enc` amortizes below per-use savings `s > 0`
    once reuse count `m > 0` satisfies `C_enc < m * s`. -/
theorem code_amortization_beat (C_enc s m : Rat) (hm : 0 < m) (h : C_enc < m * s) :
    C_enc / m < s := by
  have h1 := rat_div_lt_div_right h hm
  have hcancel : m * s / m = s := by grind
  grind

/-- Single-step Hebbian pathway update (`code_formation_simulation.py` line 52):
    `w' = w + η * (1 - w)` strictly increases weight while staying in `(0, 1]`. -/
theorem hebbian_update_increases (w η : Rat) (hw1 : w < 1)
    (hη0 : 0 < η) (hη1 : η ≤ 1) :
    w < w + η * (1 - w) ∧ w + η * (1 - w) ≤ 1 := by
  have h1w : 0 < 1 - w := by grind
  have hpos : 0 < η * (1 - w) := Rat.mul_pos hη0 h1w
  have hle : η * (1 - w) ≤ 1 * (1 - w) := Rat.mul_le_mul_of_nonneg_right hη1 (Rat.le_of_lt h1w)
  grind


/-! ## 4. Worked Example: Human Cortex & MEG Arithmetic (§2.5, §4.3) -/

/-- MEG effective dimensionality estimate (Eq. 12): `0.3 * 250 * 4 = 300`. -/
theorem meg_D_eff_val : ((3 : Rat) / 10) * 250 * 4 = 300 := by grind

/-- Mid-range cortical `D_crit` (Eq. 13): `100 * 0.1 / (1 * 2) = 5`. -/
theorem cortex_D_crit_mid :
    D_crit ⟨100, (1 : Rat) / 10, 1, 2, by grind, by grind, by grind, by grind, by grind⟩ = 5 := by
  unfold D_crit; grind

/-- Full parameter range endpoints (Eq. 14): `D_crit = 5/9` at `C = 10` and `50/9` at `C = 100`. -/
theorem cortex_D_crit_range :
    D_crit ⟨10, (1 : Rat) / 10, (9 : Rat) / 10, 2, by grind, by grind, by grind, by grind, by grind⟩ = 5 / 9 ∧
    D_crit ⟨100, (1 : Rat) / 10, (9 : Rat) / 10, 2, by grind, by grind, by grind, by grind, by grind⟩ = 50 / 9 := by
  unfold D_crit; grind

/-- Ratio `D_eff^MEG / D_crit ∈ [54, 540]` (Eq. 15). -/
theorem cortex_ratio_range :
    (300 : Rat) / (50 / 9) = 54 ∧ (300 : Rat) / (5 / 9) = 540 := by
  grind

/-- Intrinsic MEG dynamics rate `H_dyn^MEG = 5400` bits/s and `54×` gap over `100` bits/s (§2.5). -/
theorem cortex_H_dyn_meg :
    let p : ObsParams := ⟨100, (1 : Rat) / 10, (9 : Rat) / 10, 2, by grind, by grind, by grind, by grind, by grind⟩
    H_dyn p 300 = 5400 ∧ H_dyn p 300 / p.C_commit = 54 := by
  unfold H_dyn; grind

/-- Sensitivity analysis (§2.5): 10× higher `C_commit` and 20× longer `τ_e` still leave `D_crit < 300`. -/
theorem cortex_sensitivity_robust :
    D_crit ⟨1000, (1 : Rat) / 10, (9 : Rat) / 10, 2, by grind, by grind, by grind, by grind, by grind⟩ = 500 / 9 ∧
    (500 : Rat) / 9 < 300 ∧
    D_crit ⟨100, 2, (9 : Rat) / 10, 2, by grind, by grind, by grind, by grind, by grind⟩ = 1000 / 9 ∧
    (1000 : Rat) / 9 < 300 := by
  unfold D_crit; grind

/-- Collapse information change shadow (§4.3 Prediction 3): `D_pre / D_post = 1000 / 10 = 100`
    satisfies `2^6 < 100 < 2^7` (so `log_2(100) ∈ (6, 7)`, matching `≈ 6.6` bits). -/
theorem collapse_delta_I_bounds :
    (1000 : Nat) / 10 = 100 ∧ 2 ^ 6 < 100 ∧ 100 < 2 ^ 7 := by
  decide


/-! ## 5. Participation Ratio `D_eff = (Tr[C])^2 / Tr[C^2]` (§2.2 Eq. 10, §4.2 Eq. 22) -/

def sumRat : List Rat → Rat
  | [] => 0
  | x :: xs => x + sumRat xs

def sumSqRat : List Rat → Rat
  | [] => 0
  | x :: xs => x * x + sumSqRat xs

/-- Covariance participation ratio over a list of eigenvalues `λ_1, …, λ_m`. -/
def participationRatio (l : List Rat) : Rat :=
  (sumRat l * sumRat l) / sumSqRat l

theorem sumRat_nonneg (l : List Rat) (h : ∀ x ∈ l, (0 : Rat) ≤ x) : 0 ≤ sumRat l := by
  induction l with
  | nil => simp [sumRat]
  | cons a t ih =>
    simp only [sumRat]
    have ha : 0 ≤ a := h a (by simp)
    have ht : 0 ≤ sumRat t := ih (fun x hx => h x (by simp [hx]))
    grind

theorem sumSqRat_nonneg (l : List Rat) : 0 ≤ sumSqRat l := by
  induction l with
  | nil => simp [sumSqRat]
  | cons a t ih =>
    simp only [sumSqRat]
    have ha : 0 ≤ a * a := rat_sq_nonneg a
    grind

/-- For nonnegative eigenvalues, `∑ λ_i^2 ≤ (∑ λ_i)^2`. -/
theorem sumSq_le_sq_sum (l : List Rat) (h : ∀ x ∈ l, (0 : Rat) ≤ x) :
    sumSqRat l ≤ sumRat l * sumRat l := by
  induction l with
  | nil => simp [sumRat, sumSqRat]
  | cons a t ih =>
    simp only [sumRat, sumSqRat]
    have ha : 0 ≤ a := h a (by simp)
    have ht : 0 ≤ sumRat t := sumRat_nonneg t (fun x hx => h x (by simp [hx]))
    have hih := ih (fun x hx => h x (by simp [hx]))
    have hcross : 0 ≤ a * sumRat t := Rat.mul_nonneg ha ht
    grind

/-- Auxiliary identity for finite Cauchy-Schwarz: `2*a*sum t ≤ n*a^2 + sumSq t`. -/
private theorem cs_step (a : Rat) (t : List Rat) :
    2 * a * sumRat t ≤ (t.length : Rat) * (a * a) + sumSqRat t := by
  induction t with
  | nil =>
    simp only [sumRat, sumSqRat, List.length_nil]
    grind
  | cons b r ih =>
    simp only [sumRat, sumSqRat, List.length_cons]
    have hsq : 0 ≤ (a - b) * (a - b) := rat_sq_nonneg (a - b)
    have hcast : ((r.length + 1 : Nat) : Rat) = (r.length : Rat) + 1 := by grind
    grind

/-- Finite Cauchy-Schwarz over `Rat`: `(∑_{i=1}^m x_i)^2 ≤ m * ∑_{i=1}^m x_i^2`. -/
theorem cauchy_schwarz_list (l : List Rat) :
    sumRat l * sumRat l ≤ (l.length : Rat) * sumSqRat l := by
  induction l with
  | nil => simp [sumRat, sumSqRat]
  | cons a t ih =>
    simp only [sumRat, sumSqRat, List.length_cons]
    have hstep := cs_step a t
    have hcast : ((t.length + 1 : Nat) : Rat) = (t.length : Rat) + 1 := by grind
    grind

/-- Participation ratio lower bound: `1 ≤ D_eff` for any nonnegative spectrum with nonzero trace. -/
theorem participationRatio_ge_one (l : List Rat) (hnn : ∀ x ∈ l, (0 : Rat) ≤ x)
    (hpos : 0 < sumSqRat l) : 1 ≤ participationRatio l := by
  unfold participationRatio
  have hle := sumSq_le_sq_sum l hnn
  have hdiv := rat_div_le_div_right hle hpos
  have hone : sumSqRat l / sumSqRat l = 1 := by grind
  grind

/-- Participation ratio upper bound: `D_eff ≤ m` (feature/rank count). -/
theorem participationRatio_le_len (l : List Rat) (hpos : 0 < sumSqRat l) :
    participationRatio l ≤ (l.length : Rat) := by
  unfold participationRatio
  have hcs := cauchy_schwarz_list l
  have hdiv := rat_div_le_div_right hcs hpos
  have hcancel : (l.length : Rat) * sumSqRat l / sumSqRat l = (l.length : Rat) := by grind
  grind

theorem sumRat_replicate (m : Nat) (c : Rat) :
    sumRat (List.replicate m c) = (m : Rat) * c := by
  induction m with
  | zero => simp [sumRat]
  | succ k ih =>
    simp only [List.replicate_succ, sumRat] at *
    have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by grind
    grind

theorem sumSqRat_replicate (m : Nat) (c : Rat) :
    sumSqRat (List.replicate m c) = (m : Rat) * (c * c) := by
  induction m with
  | zero => simp [sumSqRat]
  | succ k ih =>
    simp only [List.replicate_succ, sumSqRat] at *
    have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by grind
    grind

/-- Uniform spectrum achieves maximum participation ratio `D_eff = m`. -/
theorem participationRatio_uniform (m : Nat) (c : Rat) (hm : 0 < m) (hc : 0 < c) :
    participationRatio (List.replicate m c) = (m : Rat) := by
  unfold participationRatio
  rw [sumRat_replicate, sumSqRat_replicate]
  have hm' : (0 : Rat) < (m : Rat) := rat_natCast_pos hm
  have hc2 : 0 < c * c := Rat.mul_pos hc hc
  have hden : 0 < (m : Rat) * (c * c) := Rat.mul_pos hm' hc2
  grind

/-- Rank-1 spectrum (`c` followed by `k` zeros) achieves minimum participation ratio `D_eff = 1`. -/
theorem participationRatio_rank_one (c : Rat) (k : Nat) (hc : 0 < c) :
    participationRatio (c :: List.replicate k 0) = 1 := by
  unfold participationRatio
  simp only [sumRat, sumSqRat, sumRat_replicate, sumSqRat_replicate]
  have hc2 : 0 < c * c := Rat.mul_pos hc hc
  grind

theorem sumRat_scale (s : Rat) (l : List Rat) :
    sumRat (l.map (fun x => s * x)) = s * sumRat l := by
  induction l with
  | nil => simp [sumRat]
  | cons a t ih =>
    simp only [List.map_cons, sumRat] at *
    grind

theorem sumSqRat_scale (s : Rat) (l : List Rat) :
    sumSqRat (l.map (fun x => s * x)) = (s * s) * sumSqRat l := by
  induction l with
  | nil => simp [sumSqRat]
  | cons a t ih =>
    simp only [List.map_cons, sumSqRat] at *
    grind

/-- Participation ratio is invariant under positive uniform rescaling of all eigenvalues. -/
theorem participationRatio_scale_invariant (s : Rat) (l : List Rat) (hs : 0 < s)
    (hpos : 0 < sumSqRat l) :
    participationRatio (l.map (fun x => s * x)) = participationRatio l := by
  unfold participationRatio
  rw [sumRat_scale, sumSqRat_scale]
  have hs2 : 0 < s * s := Rat.mul_pos hs hs
  have hden : 0 < (s * s) * sumSqRat l := Rat.mul_pos hs2 hpos
  grind


/-! ## 6. Kuramoto Order Parameter Rational Shadow (§2.2 Eq. 9) -/

/-- Squared Kuramoto order parameter `r^2 = ((∑ c_j)/N)^2 + ((∑ s_j)/N)^2` for unit 2D vectors. -/
def kuramotoRSq (l : List (Rat × Rat)) : Rat :=
  let n : Rat := (l.length : Rat)
  let cx := sumRat (l.map Prod.fst) / n
  let sy := sumRat (l.map Prod.snd) / n
  cx * cx + sy * sy

theorem sumSq_unit_pairs (l : List (Rat × Rat))
    (hunit : ∀ p ∈ l, p.1 * p.1 + p.2 * p.2 = 1) :
    sumSqRat (l.map Prod.fst) + sumSqRat (l.map Prod.snd) = (l.length : Rat) := by
  induction l with
  | nil => simp [sumSqRat]; grind
  | cons p t ih =>
    simp only [List.map_cons, sumSqRat, List.length_cons] at *
    have hp := hunit p (by simp)
    have ht := ih (fun q hq => hunit q (by simp [hq]))
    have hcast : ((t.length + 1 : Nat) : Rat) = (t.length : Rat) + 1 := by grind
    grind

/-- Kuramoto order parameter bound (`r^2 ≤ 1` for unit-circle oscillators, Eq. 9). -/
theorem kuramoto_rSq_le_one (l : List (Rat × Rat)) (hne : 0 < l.length)
    (hunit : ∀ p ∈ l, p.1 * p.1 + p.2 * p.2 = 1) :
    kuramotoRSq l ≤ 1 := by
  unfold kuramotoRSq
  have hcs1 := cauchy_schwarz_list (l.map Prod.fst)
  have hcs2 := cauchy_schwarz_list (l.map Prod.snd)
  rw [List.length_map] at hcs1 hcs2
  have hu := sumSq_unit_pairs l hunit
  have hn : (0 : Rat) < (l.length : Rat) := rat_natCast_pos hne
  have hn2 : (0 : Rat) < (l.length : Rat) * (l.length : Rat) := Rat.mul_pos hn hn
  have hmul : (l.length : Rat) * sumSqRat (l.map Prod.fst) +
              (l.length : Rat) * sumSqRat (l.map Prod.snd) =
              (l.length : Rat) * (l.length : Rat) := by
    have hdist : (l.length : Rat) * (sumSqRat (l.map Prod.fst) + sumSqRat (l.map Prod.snd)) =
                 (l.length : Rat) * sumSqRat (l.map Prod.fst) +
                 (l.length : Rat) * sumSqRat (l.map Prod.snd) := by grind
    rw [← hdist, hu]
  have hsum : sumRat (l.map Prod.fst) * sumRat (l.map Prod.fst) +
              sumRat (l.map Prod.snd) * sumRat (l.map Prod.snd) ≤
              (l.length : Rat) * (l.length : Rat) := by grind
  have hdiv := rat_div_le_div_right hsum hn2
  have heq : (sumRat (l.map Prod.fst) / (l.length : Rat)) * (sumRat (l.map Prod.fst) / (l.length : Rat)) +
             (sumRat (l.map Prod.snd) / (l.length : Rat)) * (sumRat (l.map Prod.snd) / (l.length : Rat)) =
             (sumRat (l.map Prod.fst) * sumRat (l.map Prod.fst) +
              sumRat (l.map Prod.snd) * sumRat (l.map Prod.snd)) / ((l.length : Rat) * (l.length : Rat)) := by
    grind
  have hone : ((l.length : Rat) * (l.length : Rat)) / ((l.length : Rat) * (l.length : Rat)) = 1 := by
    grind
  grind

/-- Full synchronization (`all phases equal`) achieves `r^2 = 1`. -/
theorem kuramoto_rSq_eq_one_sync (m : Nat) (c s : Rat) (hm : 0 < m)
    (hunit : c * c + s * s = 1) :
    kuramotoRSq (List.replicate m (c, s)) = 1 := by
  unfold kuramotoRSq
  have hf : (List.replicate m (c, s)).map Prod.fst = List.replicate m c := by
    simp [List.map_replicate]
  have hs : (List.replicate m (c, s)).map Prod.snd = List.replicate m s := by
    simp [List.map_replicate]
  rw [hf, hs, sumRat_replicate, sumRat_replicate, List.length_replicate]
  have hm' : (0 : Rat) < (m : Rat) := rat_natCast_pos hm
  grind


/-! ## 7. Power Scaling, Landauer Floor, Feasibility Bounds & Information Density (§1.3, §3.7, §5) -/

/-- Minimum collision power `P_min = (L / η) * H_reg` where `L = k_B T ln 2` (Eq. 3). -/
def P_min (L η H_reg : Rat) : Rat := (L / η) * H_reg

theorem power_min_mono_Hreg (L η H₁ H₂ : Rat) (hL : 0 < L) (hη : 0 < η) (hH : H₁ < H₂) :
    P_min L η H₁ < P_min L η H₂ := by
  unfold P_min
  exact Rat.mul_lt_mul_of_pos_left hH (rat_div_pos hL hη)

/-- Total power lower bound (Eq. 27): `P_maint ≥ L*Sigma_eff` and `P_coll ≥ L*H_reg` imply
    `P_maint + P_coll ≥ L*(Sigma_eff + H_reg)`. -/
theorem power_total_floor (L P_maint P_coll Sigma_eff H_reg : Rat)
    (hm : L * Sigma_eff ≤ P_maint) (hc : L * H_reg ≤ P_coll) :
    L * (Sigma_eff + H_reg) ≤ P_maint + P_coll := by
  grind

/-- Feasibility Conditions 1 & 2 (§5.1 Eqs. 23–24) imply the total floor is strictly below `2 * P_avail`. -/
theorem feasibility_total_floor_bound (L Sigma_eff H_reg P_avail : Rat) (hL : 0 < L)
    (hc1 : Sigma_eff ≤ H_reg) (hc2 : L * H_reg < P_avail) :
    L * (Sigma_eff + H_reg) ≤ 2 * (L * H_reg) ∧ L * (Sigma_eff + H_reg) < 2 * P_avail := by
  have h1 : L * Sigma_eff ≤ L * H_reg := Rat.mul_le_mul_of_nonneg_left hc1 (Rat.le_of_lt hL)
  grind

/-- Discrepancy note (§5.1 Eqs. 23–24 vs Eq. 27): Conditions 1 (`Sigma_eff ≤ H_reg`) and 2
    (`L * H_reg < P_avail`) alone do NOT guarantee `L * (Sigma_eff + H_reg) < P_avail`
    (witness: `L = 1, Sigma_eff = H_reg = 3/4, P_avail = 1`). -/
theorem feasibility_conditions_gap_counterexample :
    ∃ L Sigma_eff H_reg P_avail : Rat,
      0 < L ∧ Sigma_eff ≤ H_reg ∧ L * H_reg < P_avail ∧ P_avail < L * (Sigma_eff + H_reg) :=
  ⟨1, 3 / 4, 3 / 4, 1, by grind, by grind, by grind, by grind⟩

/-- Information density `η = I_task / D_eff` (§3.7 Eq. 17) strictly increases when task
    information rises and effective dimension compresses. -/
theorem info_density_improves (I₁ I₂ D₁ D₂ : Rat)
    (hI1 : 0 < I₁) (hI : I₁ < I₂) (hD2 : 0 < D₂) (hD : D₂ < D₁) :
    I₁ / D₁ < I₂ / D₂ := by
  have hD1 : 0 < D₁ := by grind
  have hI2 : 0 < I₂ := by grind
  have hprod : 0 < D₁ * D₂ := Rat.mul_pos hD1 hD2
  have h1 : I₁ * D₂ < I₂ * D₂ := Rat.mul_lt_mul_of_pos_right hI hD2
  have h2 : I₂ * D₂ < I₂ * D₁ := Rat.mul_lt_mul_of_pos_left hD hI2
  have h3 : I₁ * D₂ < I₂ * D₁ := by grind
  have hdiv := rat_div_lt_div_right h3 hprod
  have hl : I₁ * D₂ / (D₁ * D₂) = I₁ / D₁ := by grind
  have hr : I₂ * D₁ / (D₁ * D₂) = I₂ / D₂ := by grind
  grind

/-- Power scaling equation (§5.2 Eq. 30): `P_total = c_m * N * f_c + c_c * (N / τ_c) * L`
    increases with `N`. -/
def P_total_eq30 (c_m c_c L N f_c τ_c : Rat) : Rat :=
  c_m * N * f_c + c_c * (N / τ_c) * L

theorem power_eq30_mono_N (c_m c_c L N₁ N₂ f_c τ_c : Rat)
    (hcm : 0 < c_m) (hcc : 0 < c_c) (hL : 0 < L) (hf : 0 < f_c) (hτ : 0 < τ_c)
    (hN : N₁ < N₂) :
    P_total_eq30 c_m c_c L N₁ f_c τ_c < P_total_eq30 c_m c_c L N₂ f_c τ_c := by
  unfold P_total_eq30
  have h1 : c_m * N₁ * f_c < c_m * N₂ * f_c :=
    Rat.mul_lt_mul_of_pos_right (Rat.mul_lt_mul_of_pos_left hN hcm) hf
  have h2 : N₁ / τ_c < N₂ / τ_c := rat_div_lt_div_right hN hτ
  have h3 : c_c * (N₁ / τ_c) * L < c_c * (N₂ / τ_c) * L :=
    Rat.mul_lt_mul_of_pos_right (Rat.mul_lt_mul_of_pos_left h2 hcc) hL
  grind

/-- Monotonicity shadow of heuristic `I_gain(r) = -log_2(1 - r^2)` (§5.2 Eq. 29):
    for `0 ≤ r₁ < r₂ < 1`, `0 < 1 - r₂^2 < 1 - r₁^2`. -/
theorem igain_arg_anti_mono (r₁ r₂ : Rat) (h0 : 0 ≤ r₁) (h12 : r₁ < r₂) (h2 : r₂ < 1) :
    0 < 1 - r₂ * r₂ ∧ 1 - r₂ * r₂ < 1 - r₁ * r₁ := by
  have hr2 : 0 < r₂ := by grind
  have ha : r₁ * r₁ ≤ r₁ * r₂ := Rat.mul_le_mul_of_nonneg_left (Rat.le_of_lt h12) h0
  have hb : r₁ * r₂ < r₂ * r₂ := Rat.mul_lt_mul_of_pos_right h12 hr2
  have hc : r₂ * r₂ < r₂ * 1 := Rat.mul_lt_mul_of_pos_left h2 hr2
  grind


/-! ## 8. Vector Addition Systems (VAS): Exact Reachability & Discrepancies (§3.1, §3.4–3.5) -/

/-- A single legal 2D VAS transition `(dx, dy)` moving `s → t` while preserving nonnegativity. -/
def Vas2Step (ts : List (Int × Int)) (s t : Nat × Nat) : Prop :=
  ∃ d ∈ ts, (s.1 : Int) + d.1 = (t.1 : Int) ∧ (s.2 : Int) + d.2 = (t.2 : Int)

/-- `Vas2Reach ts k s t`: state `t` is reachable from `s` in exactly `k` legal transitions. -/
inductive Vas2Reach (ts : List (Int × Int)) : Nat → (Nat × Nat) → (Nat × Nat) → Prop
  | zero (s : Nat × Nat) : Vas2Reach ts 0 s s
  | step {k : Nat} {s u t : Nat × Nat} :
      Vas2Reach ts k s u → Vas2Step ts u t → Vas2Reach ts (k + 1) s t

/-- The four 2D VAS transitions listed in §3.4 (line 623):
    `T1 = (0,+2), T2 = (0,-1), T3 = (+1,0), T4 = (+1,-1)`. -/
def paperVas2Transitions : List (Int × Int) :=
  [(0, 2), (0, -1), (1, 0), (1, -1)]

/-- Linear invariant for `paperVas2Transitions`: every transition increases `2x + y` by at most `2`. -/
theorem vas2_paper_invariant {k : Nat} {s t : Nat × Nat}
    (h : Vas2Reach paperVas2Transitions k s t) :
    2 * t.1 + t.2 ≤ 2 * s.1 + s.2 + 2 * k := by
  induction h with
  | zero => omega
  | step _ hstep ih =>
    rcases hstep with ⟨d, hd, hdx, hdy⟩
    simp only [paperVas2Transitions, List.mem_cons, List.not_mem_nil, or_false] at hd
    rcases hd with rfl | rfl | rfl | rfl <;> omega

/-- Discrepancy in §3.5 (line 657): Reaching `(5, 5)` from `(0, 0)` using the paper's §3.4
    transitions `T1..T4` requires AT LEAST 8 discrete transitions (never 4). -/
theorem vas_2d_paper_min_steps_ge_8 {k : Nat}
    (h : Vas2Reach paperVas2Transitions k (0, 0) (5, 5)) : 8 ≤ k := by
  have hinv := vas2_paper_invariant h
  omega

/-- Tightness: `(5, 5)` IS legally reachable from `(0, 0)` in exactly 8 transitions
    (`T1, T1, T1, T3, T3, T3, T3, T4`). -/
theorem vas_2d_paper_reachable_in_8 :
    Vas2Reach paperVas2Transitions 8 (0, 0) (5, 5) := by
  have s0 : Vas2Reach paperVas2Transitions 0 (0, 0) (0, 0) := .zero _
  have s1 : Vas2Reach paperVas2Transitions 1 (0, 0) (0, 2) :=
    .step s0 ⟨(0, 2), by simp [paperVas2Transitions], by omega, by omega⟩
  have s2 : Vas2Reach paperVas2Transitions 2 (0, 0) (0, 4) :=
    .step s1 ⟨(0, 2), by simp [paperVas2Transitions], by omega, by omega⟩
  have s3 : Vas2Reach paperVas2Transitions 3 (0, 0) (0, 6) :=
    .step s2 ⟨(0, 2), by simp [paperVas2Transitions], by omega, by omega⟩
  have s4 : Vas2Reach paperVas2Transitions 4 (0, 0) (1, 6) :=
    .step s3 ⟨(1, 0), by simp [paperVas2Transitions], by omega, by omega⟩
  have s5 : Vas2Reach paperVas2Transitions 5 (0, 0) (2, 6) :=
    .step s4 ⟨(1, 0), by simp [paperVas2Transitions], by omega, by omega⟩
  have s6 : Vas2Reach paperVas2Transitions 6 (0, 0) (3, 6) :=
    .step s5 ⟨(1, 0), by simp [paperVas2Transitions], by omega, by omega⟩
  have s7 : Vas2Reach paperVas2Transitions 7 (0, 0) (4, 6) :=
    .step s6 ⟨(1, 0), by simp [paperVas2Transitions], by omega, by omega⟩
  exact .step s7 ⟨(1, -1), by simp [paperVas2Transitions], by omega, by omega⟩

/-- Counterexample to target-centered potential encoding VAS reachability (§3.4 Eq. 15 & §3.5):
    with even transitions `{(2,0), (0,2)}` from `(0,0)`, every reachable state has even
    coordinates, so `(5,5)` is unreachable in any number of steps, even though the target-only
    potential `E(φ) = -(cos(φ_x - 5Δ) + cos(φ_y - 5Δ))` still has a global minimum at `(5Δ, 5Δ)`. -/
def evenVas2Transitions : List (Int × Int) := [(2, 0), (0, 2)]

theorem vas_even_parity_invariant {k : Nat} {s t : Nat × Nat}
    (h : Vas2Reach evenVas2Transitions k s t) :
    t.1 % 2 = s.1 % 2 ∧ t.2 % 2 = s.2 % 2 := by
  induction h with
  | zero => exact ⟨rfl, rfl⟩
  | step _ hstep ih =>
    rcases hstep with ⟨d, hd, hdx, hdy⟩
    simp only [evenVas2Transitions, List.mem_cons, List.not_mem_nil, or_false] at hd
    rcases hd with rfl | rfl <;> omega

theorem vas_even_target_5_5_unreachable (k : Nat) :
    ¬ Vas2Reach evenVas2Transitions k (0, 0) (5, 5) := by
  intro h
  have ⟨hx, _⟩ := vas_even_parity_invariant h
  omega

/-- L1 distance between two `n`-dimensional discrete VAS states (`List Nat` of equal length). -/
def l1Dist : List Nat → List Nat → Nat
  | [], [] => 0
  | a :: as, b :: bs => (if a ≥ b then a - b else b - a) + l1Dist as bs
  | _, _ => 0

/-- Single-coordinate unit update `±1` at one index (matching `DiscreteVAS` collision accounting). -/
inductive UnitStep : List Nat → List Nat → Prop
  | here_inc (a : Nat) (tl : List Nat) : UnitStep (a :: tl) ((a + 1) :: tl)
  | here_dec (a : Nat) (tl : List Nat) : UnitStep ((a + 1) :: tl) (a :: tl)
  | tail {a : Nat} {l₁ l₂ : List Nat} : UnitStep l₁ l₂ → UnitStep (a :: l₁) (a :: l₂)

/-- Multi-step independent-transition VAS reachability counting single-coordinate collisions. -/
inductive IndepReach : Nat → List Nat → List Nat → Prop
  | zero (s : List Nat) : IndepReach 0 s s
  | step {k : Nat} {s u t : List Nat} : IndepReach k s u → UnitStep u t → IndepReach (k + 1) s t

theorem unitStep_l1_change {u v target : List Nat} (h : UnitStep u v) :
    l1Dist u target ≤ l1Dist v target + 1 := by
  induction h generalizing target with
  | here_inc a tl =>
    cases target with
    | nil => simp [l1Dist]
    | cons b bt => simp only [l1Dist]; split <;> split <;> omega
  | here_dec a tl =>
    cases target with
    | nil => simp [l1Dist]
    | cons b bt => simp only [l1Dist]; split <;> split <;> omega
  | tail _ ih =>
    cases target with
    | nil => simp [l1Dist]
    | cons b bt =>
      simp only [l1Dist]
      have := ih (target := bt)
      omega

theorem l1Dist_self (s : List Nat) : l1Dist s s = 0 := by
  induction s with
  | nil => simp [l1Dist]
  | cons a t ih => simp [l1Dist, ih]

/-- Exact collision lower bound for `DiscreteVAS`: reaching `target` from `init` via single-
    coordinate unit transitions requires at least `l1Dist init target` collisions. -/
theorem vas_independent_min_collisions {k : Nat} {init target : List Nat}
    (h : IndepReach k init target) : l1Dist init target ≤ k := by
  suffices ∀ {m : Nat} {s u : List Nat}, IndepReach m s u → l1Dist s target ≤ l1Dist u target + m by
    have h0 := this h
    rw [l1Dist_self] at h0
    omega
  intro m s u hr
  induction hr with
  | zero => omega
  | step _ hstep ih =>
    have hc := unitStep_l1_change (target := target) hstep
    omega

/-- Figure 1A / 1C exact displacement check: `l1Dist (0,…,0) (5,…,5) = 5 * n`. -/
theorem l1Dist_zero_to_five (n : Nat) :
    l1Dist (List.replicate n 0) (List.replicate n 5) = 5 * n := by
  induction n with
  | zero => simp [l1Dist]
  | succ m ih =>
    simp only [List.replicate_succ, l1Dist, ih]
    split <;> omega


/-! ## 9. Temporal Registration Bound: Factorial Counting Shadow (§1.6.1 Remark) -/

def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

/-- Factorial counting shadow of the Temporal Registration Bound (Remark, line 320):
    recording which of `M!` temporal orderings occurred requires at least `B` bits with `M! ≤ 2^B`;
    e.g., for `M = 4` bins, `4! = 24 > 16 = 2^4`, so 4 bits cannot distinguish all orders. -/
theorem temporal_registration_4_bins_exceeds_4_bits : 2 ^ 4 < fact 4 := by decide

theorem temporal_registration_no_encoder (M B : Nat) (h : 2 ^ B < fact M) :
    ¬ ∃ (enc : Fin (fact M) → Fin (2 ^ B)) (dec : Fin (2 ^ B) → Fin (fact M)),
      Tracks enc dec id := by
  apply no_tracker_below_states id (2 ^ B) (List.finRange (fact M))
  · simp [List.nodup_finRange]
  · rw [List.length_finRange]; exact h

end Intelligence

#print axioms Intelligence.D_crit_pos
#print axioms Intelligence.timing_inaccessible_iff
#print axioms Intelligence.accessible_iff_info_le
#print axioms Intelligence.inaccessible_iff_info_gt
#print axioms Intelligence.D_crit_mono_C
#print axioms Intelligence.D_crit_mono_tau
#print axioms Intelligence.D_crit_anti_h
#print axioms Intelligence.D_crit_anti_alpha
#print axioms Intelligence.D_crit_scale_C
#print axioms Intelligence.D_crit_scale_tau
#print axioms Intelligence.nodup_of_map_nodup
#print axioms Intelligence.no_tracker_below_states
#print axioms Intelligence.pow_two_lt_of_lt
#print axioms Intelligence.pow_two_le_of_le
#print axioms Intelligence.map_nodup_of_injective
#print axioms Intelligence.prop1_impossibility_bits
#print axioms Intelligence.prop1_necessary_not_sufficient
#print axioms Intelligence.prop1_sufficient_with_injective_obs
#print axioms Intelligence.embodiment_self_tracks
#print axioms Intelligence.irreducibility_projection_fails
#print axioms Intelligence.bayesian_space_strict_mono
#print axioms Intelligence.bayesian_space_gt_dim
#print axioms Intelligence.codebook_prior_shrinks_space
#print axioms Intelligence.prop2_raw_impossible_code_feasible
#print axioms Intelligence.prop2_coordination_forces_compression
#print axioms Intelligence.prop2_codebook_tracks_clustered_states
#print axioms Intelligence.code_amortization_beat
#print axioms Intelligence.hebbian_update_increases
#print axioms Intelligence.meg_D_eff_val
#print axioms Intelligence.cortex_D_crit_mid
#print axioms Intelligence.cortex_D_crit_range
#print axioms Intelligence.cortex_ratio_range
#print axioms Intelligence.cortex_H_dyn_meg
#print axioms Intelligence.cortex_sensitivity_robust
#print axioms Intelligence.collapse_delta_I_bounds
#print axioms Intelligence.sumRat_nonneg
#print axioms Intelligence.sumSqRat_nonneg
#print axioms Intelligence.sumSq_le_sq_sum
#print axioms Intelligence.cauchy_schwarz_list
#print axioms Intelligence.participationRatio_ge_one
#print axioms Intelligence.participationRatio_le_len
#print axioms Intelligence.sumRat_replicate
#print axioms Intelligence.sumSqRat_replicate
#print axioms Intelligence.participationRatio_uniform
#print axioms Intelligence.participationRatio_rank_one
#print axioms Intelligence.sumRat_scale
#print axioms Intelligence.sumSqRat_scale
#print axioms Intelligence.participationRatio_scale_invariant
#print axioms Intelligence.sumSq_unit_pairs
#print axioms Intelligence.kuramoto_rSq_le_one
#print axioms Intelligence.kuramoto_rSq_eq_one_sync
#print axioms Intelligence.power_min_mono_Hreg
#print axioms Intelligence.power_total_floor
#print axioms Intelligence.feasibility_total_floor_bound
#print axioms Intelligence.feasibility_conditions_gap_counterexample
#print axioms Intelligence.info_density_improves
#print axioms Intelligence.power_eq30_mono_N
#print axioms Intelligence.igain_arg_anti_mono
#print axioms Intelligence.vas2_paper_invariant
#print axioms Intelligence.vas_2d_paper_min_steps_ge_8
#print axioms Intelligence.vas_2d_paper_reachable_in_8
#print axioms Intelligence.vas_even_parity_invariant
#print axioms Intelligence.vas_even_target_5_5_unreachable
#print axioms Intelligence.unitStep_l1_change
#print axioms Intelligence.l1Dist_self
#print axioms Intelligence.vas_independent_min_collisions
#print axioms Intelligence.l1Dist_zero_to_five
#print axioms Intelligence.temporal_registration_4_bins_exceeds_4_bits
#print axioms Intelligence.temporal_registration_no_encoder
