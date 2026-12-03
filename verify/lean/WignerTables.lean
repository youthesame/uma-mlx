/-!
The index tables of the Metal kernels (src/uma_mlx/kernels.py), derived from the (l, m) orderings
of fairchem's `CoefficientMapping(lmax = 2, mmax = 2)`, the properties the kernels rely on, and
the adjoint identity behind the `rotate_scatter` / `edge_degree` VJPs. Lean 4 core only.
`lean --run verify/lean/WignerTables.lean` checks the proofs and prints the tables as JSON
(compared with kernels.py by tests/test_lean_tables.py).
-/

/-- l-ordered coefficients (l, m): l = 0, 1, 2 and m = -l .. l. -/
def lOrder : List (Nat × Int) :=
  (List.range 3).flatMap fun l => (List.range (2 * l + 1)).map fun (k : Nat) => (l, (k : Int) - (l : Int))

/-- m-ordered coefficients (`CoefficientMapping.to_m`): for m = 0, 1, 2 the coefficients of order m
by l, then (m > 0) those of order -m. -/
def mOrder : List (Nat × Int) :=
  (List.range 3).flatMap fun (m : Nat) =>
    lOrder.filter (·.2 = (m : Int)) ++ if m = 0 then [] else lOrder.filter (·.2 = -(m : Int))

/-- TO_M[i]: l-ordered index of the m-ordered coefficient i. -/
def toM : List Nat := mOrder.map lOrder.idxOf

/-- L_M[i]: l of the m-ordered coefficient i. -/
def lM : List Nat := mOrder.map (·.1)

/-- KROW[i]: radial row of the m-ordered coefficient i, one row per (l, |m|) in m order. -/
def kRow : List Nat :=
  let key (c : Nat × Int) := (c.1, c.2.natAbs)
  mOrder.map fun c => ((mOrder.map key).eraseDups).idxOf (key c)

/-- PAIRS[k] = (i, j): the stored Wigner entry k is wig[i, j] = D[TO_M[i], j], over the
l = 0, 1, 2 blocks of D (first index s = l * l, size n = 2 l + 1), row-major. -/
def pairs : List (Nat × Nat) :=
  (List.range 3).flatMap fun l =>
    let s := l * l
    (List.range (2 * l + 1)).flatMap fun r =>
      (List.range (2 * l + 1)).map fun c => (toM.idxOf (s + r), s + c)

/-- P0: the pairs acting on the m = 0 rows. -/
def p0 : List Nat := (List.range pairs.length).filter fun k => (mOrder[pairs[k]!.1]!).2 = 0

def lOf (n : Nat) : Nat := (lOrder[n]!).1
def absM (i : Nat) : Nat := (mOrder[i]!).2.natAbs

theorem toM_bijection : toM.length = 9 ∧ toM.Nodup ∧ ∀ j, j < 9 → j ∈ toM := by decide

theorem lM_consistent : lM.length = 9 ∧ ∀ i, i < 9 → lM[i]! = lOf toM[i]! := by decide

/-- Exactly the 35 entries of the block-diagonal l = 0, 1, 2 parts of D, each once. -/
theorem pairs_block_diagonal :
    pairs.length = 35 ∧ pairs.Nodup ∧
      ∀ i, i < 9 → ∀ j, j < 9 → ((i, j) ∈ pairs ↔ lOf toM[i]! = lOf j) := by decide

/-- The first three m-ordered rows are the m = 0 ones, and P0 is exactly the 9 pairs on them. -/
theorem p0_m0 :
    (∀ i, i < 9 → (i < 3 ↔ (mOrder[i]!).2 = 0)) ∧ p0.length = 9 ∧
      ∀ k, k < 35 → (k ∈ p0 ↔ pairs[k]!.1 < 3) := by decide

/-- Coefficients share a radial row exactly when they share (l, |m|); there are 6 rows. -/
theorem kRow_shared :
    kRow.length = 9 ∧ (∀ i, i < 9 → kRow[i]! < 6) ∧
      ∀ i, i < 9 → ∀ j, j < 9 → (kRow[i]! = kRow[j]! ↔ (lM[i]!, absM i) = (lM[j]!, absM j)) := by
  decide

/-! ## Adjoint identity

A sparse 9 × 9 matrix is a list of entries (weight, row, column). `mulVec es v` is W v
(`gather_rotate`'s rotation), `mulVecT es u` is Wᵀ u (`rotate_scatter`'s rotation back). -/

abbrev Entries := List (Int × Nat × Nat)

def sum9 (f : Nat → Int) : Int := f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8

def mulVec (es : Entries) (v : Nat → Int) (i : Nat) : Int :=
  (es.map fun e => if e.2.1 = i then e.1 * v e.2.2 else 0).sum

def mulVecT (es : Entries) (u : Nat → Int) (j : Nat) : Int :=
  (es.map fun e => if e.2.2 = j then e.1 * u e.2.1 else 0).sum

/-- The bilinear form as a sum over the stored entries. -/
def form (es : Entries) (u v : Nat → Int) : Int := (es.map fun e => e.1 * u e.2.1 * v e.2.2).sum

theorem sum9_add (f g : Nat → Int) : sum9 (fun j => f j + g j) = sum9 f + sum9 g := by
  simp only [sum9]; omega

theorem sum9_single (f : Nat → Int) (c : Nat) (hc : c < 9) :
    sum9 (fun j => if c = j then f j else 0) = f c := by
  have : c = 0 ∨ c = 1 ∨ c = 2 ∨ c = 3 ∨ c = 4 ∨ c = 5 ∨ c = 6 ∨ c = 7 ∨ c = 8 := by omega
  rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [sum9]

theorem sum9_zero : sum9 (fun _ => 0) = 0 := by simp [sum9]

/-- ⟨v, Wᵀ u⟩ = Σ_k w_k u(row k) v(col k). -/
theorem dot_mulVecT (es : Entries) (u v : Nat → Int) (h : ∀ e ∈ es, e.2.2 < 9) :
    sum9 (fun j => v j * mulVecT es u j) = form es u v := by
  induction es with
  | nil => simp [mulVecT, form, sum9_zero]
  | cons e es ih =>
    have hs : sum9 (fun j => v j * mulVecT (e :: es) u j)
        = sum9 (fun j => if e.2.2 = j then e.1 * u e.2.1 * v j else 0)
          + sum9 (fun j => v j * mulVecT es u j) := by
      rw [← sum9_add]
      congr 1; funext j
      simp only [mulVecT, List.map_cons, List.sum_cons, Int.mul_add]
      congr 1
      split <;> simp [Int.mul_comm, Int.mul_left_comm]
    rw [hs, ih (fun e' he' => h e' (List.mem_cons_of_mem e he')),
      sum9_single (fun j => e.1 * u e.2.1 * v j) e.2.2 (h e (List.mem_cons_self ..))]
    simp [form]

/-- ⟨u, W v⟩ = Σ_k w_k u(row k) v(col k). -/
theorem dot_mulVec (es : Entries) (u v : Nat → Int) (h : ∀ e ∈ es, e.2.1 < 9) :
    sum9 (fun i => u i * mulVec es v i) = form es u v := by
  induction es with
  | nil => simp [mulVec, form, sum9_zero]
  | cons e es ih =>
    have hs : sum9 (fun i => u i * mulVec (e :: es) v i)
        = sum9 (fun i => if e.2.1 = i then e.1 * u i * v e.2.2 else 0)
          + sum9 (fun i => u i * mulVec es v i) := by
      rw [← sum9_add]
      congr 1; funext i
      simp only [mulVec, List.map_cons, List.sum_cons, Int.mul_add]
      congr 1
      split <;> simp [Int.mul_comm, Int.mul_left_comm]
    rw [hs, ih (fun e' he' => h e' (List.mem_cons_of_mem e he')),
      sum9_single (fun i => e.1 * u i * v e.2.2) e.2.1 (h e (List.mem_cons_self ..))]
    simp [form, Int.mul_assoc]

/-- The stored Wigner entries with weights w. -/
def wig (w : Nat → Int) : Entries := (List.range 35).map fun k => (w k, pairs[k]!.1, pairs[k]!.2)

theorem pairs_bounds : ∀ k, k < 35 → pairs[k]!.1 < 9 ∧ pairs[k]!.2 < 9 := by decide

theorem wig_bounds (w : Nat → Int) : ∀ e ∈ wig w, e.2.1 < 9 ∧ e.2.2 < 9 := by
  intro e he
  simp only [wig, List.mem_map, List.mem_range] at he
  obtain ⟨k, hk, rfl⟩ := he
  exact pairs_bounds k hk

/-- `rotate_scatter`'s VJP: with out = Wᵀ o and cotangent g, ⟨g, Wᵀ o⟩ = ⟨W g, o⟩, so do = W g
(the kernel's wig @ g); the form is Σ_k w_k o(i_k) g(j_k), so dw_k = o(i_k) g(j_k). -/
theorem rotate_scatter_adjoint (w o g : Nat → Int) :
    sum9 (fun j => g j * mulVecT (wig w) o j) = sum9 (fun i => o i * mulVec (wig w) g i) ∧
      sum9 (fun j => g j * mulVecT (wig w) o j) = form (wig w) o g := by
  have h1 := dot_mulVecT (wig w) o g fun e he => (wig_bounds w e he).2
  exact ⟨h1.trans (dot_mulVec (wig w) o g fun e he => (wig_bounds w e he).1).symm, h1⟩

/-- Entries on rows ≥ 3 do not act on a vector that is zero there. -/
theorem mulVecT_m0 (es : Entries) (o : Nat → Int) (ho : ∀ i, 3 ≤ i → o i = 0) (j : Nat) :
    mulVecT es o j = mulVecT (es.filter (·.2.1 < 3)) o j := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    by_cases hr : e.2.1 < 3
    · simp [mulVecT, hr] at ih ⊢; rw [ih]
    · simp [mulVecT, hr, ho e.2.1 (by omega)] at ih ⊢; exact ih

/-- P0 lists exactly the stored entries on the m = 0 rows, in storage order. -/
theorem p0_entries : p0.map (pairs[·]!) = pairs.filter (·.1 < 3) := by decide

/-- `edge_degree` is `rotate_scatter` with o1 = o2 = 0: only the P0 entries act, the same adjoint
identity gives its VJP, and dw_k = o(i_k) g(j_k) = 0 for k outside P0. -/
theorem edge_degree_restriction (w o g : Nat → Int) (ho : ∀ i, 3 ≤ i → o i = 0) :
    (∀ j, mulVecT (wig w) o j = mulVecT ((wig w).filter (·.2.1 < 3)) o j) ∧
      ∀ k, k < 35 → k ∉ p0 → o pairs[k]!.1 * g pairs[k]!.2 = 0 := by
  refine ⟨mulVecT_m0 _ o ho, fun k hk hp => ?_⟩
  have h3 : 3 ≤ pairs[k]!.1 := Nat.le_of_not_lt fun h => hp ((p0_m0.2.2 k hk).2 h)
  rw [ho _ h3, Int.zero_mul]

def json (xs : List Nat) : String := toString xs

def main : IO Unit :=
  IO.println <| "{" ++ String.intercalate ", " [
    s!"\"TO_M\": {json toM}",
    s!"\"L_M\": {json lM}",
    s!"\"PAIRS\": {toString (pairs.map fun p => [p.1, p.2])}",
    s!"\"P0\": {json p0}",
    s!"\"KROW\": {json kRow}"] ++ "}"
