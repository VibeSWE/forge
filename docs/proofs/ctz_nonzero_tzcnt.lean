/-
  Forge x86-64: `bsf` -> `tzcnt` for bit scans of a nonzero input (BMI1 targets).
  Lean 4.37.1 core only: no Mathlib, no sorry, no custom axioms, no native_decide.

  Patch: `crates/forge-x86_64/src/lower/ops.rs`, two sites that emitted `CtzNonZero` (`bsf`):
    A. `UnaryOp::Ctz` guarded by `nonzero_at` (32/64-bit, or a narrow value scanned as 32-bit);
    B. narrow `ctz` through the sentinel `or t, x, 1 << w`.
  The two `CtzNonZero` sites in `lower/switch.rs` are NOT patched: §5 shows why.

  Hardware model (Intel SDM Vol. 2, BSF / TZCNT). Everything the SDM leaves undefined
  is an arbitrary value of the relation, so no theorem can depend on it.
-/
namespace CtzNonZero

-- §1. Operand sizes, trailing-zero count, lowest set bit -----------------------------------

inductive Sz where
  | L | Q
  deriving DecidableEq, Repr

def Sz.bits : Sz → Nat
  | .L => 32
  | .Q => 64

/-- Trailing zeros of the low `w` bits of `m`; `w` when they are all zero (IR `ctz`, TZCNT). -/
def ctz : Nat → Nat → Nat
  | 0, _ => 0
  | w + 1, m => if m % 2 = 1 then 0 else 1 + ctz w (m / 2)

/-- `i` is the index of the lowest set bit of `m` (what BSF returns). -/
def IsLowest (m i : Nat) : Prop := m.testBit i = true ∧ ∀ j, j < i → m.testBit j = false

theorem ctz_le : ∀ w m, ctz w m ≤ w
  | 0, _ => Nat.le_refl 0
  | w + 1, m => by
      have := ctz_le w (m / 2)
      simp only [ctz]; split <;> omega

theorem ctz_of_lowest : ∀ w m i, i < w → IsLowest m i → ctz w m = i
  | 0, _, _, h, _ => absurd h (Nat.not_lt_zero _)
  | w + 1, m, 0, _, h => by
      have h0 := h.1
      simp only [Nat.testBit_zero, decide_eq_true_eq] at h0
      simp [ctz, h0]
  | w + 1, m, i + 1, hi, h => by
      have h0 := h.2 0 (by omega)
      simp only [Nat.testBit_zero, decide_eq_false_iff_not] at h0
      have ih := ctz_of_lowest w (m / 2) i (by omega)
        ⟨by rw [← Nat.testBit_succ]; exact h.1,
         fun j hj => by rw [← Nat.testBit_succ]; exact h.2 (j + 1) (by omega)⟩
      simp only [ctz, ite_eq_right h0, ih]; omega

/-- All `w` low bits zero gives exactly `w`: the IR's defined `ctz(0)`. -/
theorem ctz_zero : ∀ w, ctz w 0 = w
  | 0 => rfl
  | w + 1 => by simp only [ctz, Nat.zero_mod, Nat.zero_div, ctz_zero w]; simp; omega

/-- `ctz w` reads only the low `w` bits. -/
theorem ctz_mod : ∀ w m, ctz w (m % 2 ^ w) = ctz w m
  | 0, _ => rfl
  | w + 1, m => by
      have h1 : m % 2 ^ (w + 1) % 2 = m % 2 :=
        Nat.mod_mod_of_dvd m ⟨2 ^ w, by rw [Nat.pow_succ, Nat.mul_comm]⟩
      have h2 : m % 2 ^ (w + 1) / 2 = m / 2 % 2 ^ w := by
        rw [Nat.pow_succ, Nat.mul_comm, Nat.mod_mul_right_div_self]
      simp only [ctz, h1, h2, ctz_mod w (m / 2)]

/-- A set bit among the low `w`: scanning further gives the same answer, whatever is above. -/
theorem ctz_widen : ∀ w k m, m % 2 ^ w ≠ 0 → ctz (w + k) m = ctz w m
  | 0, _, m, h => absurd (by simp [Nat.mod_one]) h
  | w + 1, k, m, h => by
      rw [show w + 1 + k = (w + k) + 1 by omega]
      simp only [ctz]
      by_cases ho : m % 2 = 1
      · simp [ho]
      · have h2 : m % 2 ^ (w + 1) = 2 * (m / 2 % 2 ^ w) + m % 2 := by
          rw [Nat.pow_succ, Nat.mul_comm, Nat.mod_mul]; omega
        have : m / 2 % 2 ^ w ≠ 0 := by intro hz; rw [hz] at h2; omega
        simp only [ite_eq_right ho, ctz_widen w k (m / 2) this]

/-- Setting bit `w` as a sentinel makes a wider scan return the `w`-bit count, `w` for zero. -/
theorem ctz_sentinel : ∀ w k m, ctz (w + k + 1) (m ||| 2 ^ w) = ctz w m
  | 0, k, m => by
      have : (m ||| 2 ^ 0) % 2 = 1 := by
        simp
      simp [ctz, this]
  | w + 1, k, m => by
      have hd : (m ||| 2 ^ (w + 1)) / 2 = m / 2 ||| 2 ^ w := by
        rw [Nat.or_div_two, Nat.pow_succ, Nat.mul_div_cancel _ (by omega : 0 < 2)]
      have hm : ((m ||| 2 ^ (w + 1)) % 2 = 1) ↔ (m % 2 = 1) := by
        have h := Nat.testBit_or m (2 ^ (w + 1)) 0
        have hp : (2 ^ (w + 1)) % 2 = 0 := by rw [Nat.pow_succ]; exact Nat.mul_mod_left _ _
        simp only [Nat.testBit_zero, hp] at h
        simp
      have unfold1 : ∀ v n, ctz (v + 1) n = if n % 2 = 1 then 0 else 1 + ctz v (n / 2) :=
        fun _ _ => rfl
      rw [show w + 1 + k + 1 = (w + k + 1) + 1 by omega, unfold1 (w + k + 1), unfold1 w, hd,
        ctz_sentinel w k (m / 2)]
      by_cases ho : m % 2 = 1
      · simp [ho, hm.mpr ho]
      · have : ¬ (m ||| 2 ^ (w + 1)) % 2 = 1 := fun h => ho (hm.mp h)
        simp only [ite_eq_right ho, ite_eq_right this]

-- §2. The two instructions -----------------------------------------------------------------

/-- CF and ZF are the flags TZCNT defines; `rest` stands for OF, SF, PF, AF. -/
structure Flags where
  cf : Bool
  zf : Bool
  rest : BitVec 4
  deriving DecidableEq, Repr

/-- The operand: the low `sz` bits of a 64-bit register. -/
def src (sz : Sz) (r : BitVec 64) : Nat := r.toNat % 2 ^ sz.bits

/-- BSF: nonzero source gives the lowest set bit (zero-extended to 64 bits) and ZF = 0.
    Zero source gives ZF = 1 and says nothing about the destination. CF and the rest are free. -/
def Bsf (sz : Sz) (r : BitVec 64) (d : BitVec 64) (f : Flags) : Prop :=
  if src sz r = 0 then f.zf = true
  else f.zf = false ∧ ∃ i, IsLowest (src sz r) i ∧ d = BitVec.ofNat 64 i

/-- TZCNT: always defined; CF = (source is 0), ZF = (result is 0). The rest are free. -/
def Tzcnt (sz : Sz) (r : BitVec 64) (d : BitVec 64) (f : Flags) : Prop :=
  d = BitVec.ofNat 64 (ctz sz.bits (src sz r)) ∧
  f.cf = decide (src sz r = 0) ∧ f.zf = decide (ctz sz.bits (src sz r) = 0)

theorem lowest_lt {m i n : Nat} (hm : m < 2 ^ n) (h : IsLowest m i) : i < n := by
  apply Nat.lt_of_not_le
  intro hle
  have := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hm (Nat.pow_le_pow_right (by omega) hle))
  rw [h.1] at this; cases this

theorem src_lt (sz : Sz) (r : BitVec 64) : src sz r < 2 ^ sz.bits :=
  Nat.mod_lt _ (Nat.two_pow_pos _)

/-- T1. For a nonzero operand both write the same whole 64-bit register. -/
theorem tzcnt_eq_bsf (sz : Sz) (r d d' : BitVec 64) (f f' : Flags)
    (hnz : src sz r ≠ 0) (hb : Bsf sz r d f) (ht : Tzcnt sz r d' f') : d' = d := by
  simp only [Bsf, ite_eq_right hnz] at hb
  obtain ⟨_, i, hi, rfl⟩ := hb
  rw [ht.1, ctz_of_lowest _ _ _ (lowest_lt (src_lt sz r) hi) hi]

/-- T2. `F3 0F BC` on a CPU without BMI1 runs as BSF. Even then a nonzero scan is right, so a
    wrongly enabled feature cannot change the value at these sites. -/
theorem no_bmi1_cpu_same_value (sz : Sz) (r d : BitVec 64) (f : Flags)
    (hnz : src sz r ≠ 0) (hb : Bsf sz r d f) :
    d = BitVec.ofNat 64 (ctz sz.bits (src sz r)) :=
  (tzcnt_eq_bsf sz r d _ f ⟨decide (src sz r = 0), decide (ctz sz.bits (src sz r) = 0), 0⟩
    hnz hb ⟨rfl, rfl, rfl⟩).symm

/-- T3. The result fits 7 bits for every input, zero included: the bound `unsigned_result`
    and `u8_regs` in `emit.rs` assume for `MInst::Bit`. -/
theorem tzcnt_lt_128 (sz : Sz) (r d : BitVec 64) (f : Flags) (h : Tzcnt sz r d f) :
    d.toNat < 128 := by
  have hle := ctz_le sz.bits (src sz r)
  have : sz.bits ≤ 64 := by cases sz <;> decide
  rw [h.1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]; omega

/-- Not vacuous: both relations hold of a real execution (`x = 8`, result 3). -/
theorem model_inhabited :
    Bsf .L 8#64 3#64 ⟨false, false, 0⟩ ∧ Tzcnt .L 8#64 3#64 ⟨false, false, 0⟩ := by
  refine ⟨?_, by decide, by decide, by decide⟩
  have hs : src .L 8#64 = 8 := by decide
  rw [Bsf, hs]
  exact ⟨rfl, 3, ⟨by decide, by decide⟩, by decide⟩

-- §3. The patched sites compute the IR's `ctz` ------------------------------------------------

/-- T4 (site A). The register's low `w` bits hold the value, anything may be above them, and the
    value is nonzero: the scan is `ctz.w`. Covers i32/i64 (`w = sz.bits`) and i8/i16 on `L`. -/
theorem site_nonzero (sz : Sz) (w : Nat) (hw : w ≤ sz.bits) (r d : BitVec 64) (f : Flags)
    (hnz : r.toNat % 2 ^ w ≠ 0) (h : Tzcnt sz r d f) :
    d = BitVec.ofNat 64 (ctz w (r.toNat % 2 ^ w)) := by
  rw [h.1, src, ctz_mod, ctz_mod]
  have := ctz_widen w (sz.bits - w) r.toNat hnz
  rw [show w + (sz.bits - w) = sz.bits by omega] at this
  rw [this]

/-- The operand of site A is nonzero whenever its value is, so T1 applies there. -/
theorem site_nonzero_src (sz : Sz) (w : Nat) (hw : w ≤ sz.bits) (r : BitVec 64)
    (hnz : r.toNat % 2 ^ w ≠ 0) : src sz r ≠ 0 := by
  intro h0
  apply hnz
  have hd : 2 ^ w ∣ 2 ^ sz.bits := Nat.pow_dvd_pow 2 hw
  rw [← Nat.mod_mod_of_dvd r.toNat hd]
  show src sz r % 2 ^ w = 0
  rw [h0, Nat.zero_mod]

/-- `or t32, x32, 1 << w`: a 32-bit operation, upper half cleared. -/
def orSentinel (w : Nat) (r : BitVec 64) : BitVec 64 :=
  BitVec.ofNat 64 (r.toNat % 2 ^ 32 ||| 2 ^ w)

theorem src_orSentinel (w : Nat) (hw : w < 32) (r : BitVec 64) :
    src .L (orSentinel w r) = r.toNat % 2 ^ 32 ||| 2 ^ w := by
  have h : r.toNat % 2 ^ 32 ||| 2 ^ w < 2 ^ 32 :=
    Nat.or_lt_two_pow (Nat.mod_lt _ (by decide)) (Nat.pow_lt_pow_right (by omega) hw)
  simp only [src, orSentinel, Sz.bits, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (Nat.lt_trans h (by decide)), Nat.mod_eq_of_lt h]

/-- T5 (site B). With the sentinel the scan is `ctz.w` for EVERY input, `w` for zero. -/
theorem site_sentinel (w : Nat) (hw : w < 32) (r d : BitVec 64) (f : Flags)
    (h : Tzcnt .L (orSentinel w r) d f) :
    d = BitVec.ofNat 64 (ctz w (r.toNat % 2 ^ w)) := by
  rw [h.1, src_orSentinel w hw]
  have hs := ctz_sentinel w (31 - w) (r.toNat % 2 ^ 32)
  rw [show w + (31 - w) + 1 = Sz.L.bits by simp only [Sz.bits]; omega] at hs
  rw [hs, ← ctz_mod w (r.toNat % 2 ^ 32),
    Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (by omega : w ≤ 32))]

/-- The sentinel operand is never zero, so T1 applies at site B too. -/
theorem site_sentinel_src (w : Nat) (hw : w < 32) (r : BitVec 64) :
    src .L (orSentinel w r) ≠ 0 := by
  rw [src_orSentinel w hw]
  intro h
  have hb := Nat.testBit_or (r.toNat % 2 ^ 32) (2 ^ w) w
  rw [h, Nat.testBit_two_pow_self] at hb
  simp at hb

/-- T6. The `nonzero_at` arms that need an argument. (`x != 0` and a branch on `x` itself state it
    outright; `NonNull` is the IR's own promise and is not proved here.) -/
theorem guard_ugt {w} (x b : BitVec w) (h : b < x) : x ≠ 0 := by
  intro h0; subst h0; simp [BitVec.lt_def] at h
theorem guard_uge {w} (x k : BitVec w) (hk : k ≠ 0) (h : k ≤ x) : x ≠ 0 := by
  intro h0; subst h0; apply hk; apply BitVec.eq_of_toNat_eq
  simp [BitVec.le_def] at h; simp [h]
theorem guard_eq {w} (x k : BitVec w) (hk : k ≠ 0) (h : x = k) : x ≠ 0 := h ▸ hk
theorem guard_or {w} (x k : BitVec w) (hk : k ≠ 0) : x ||| k ≠ 0 := by
  intro h; apply hk; apply BitVec.eq_of_getLsbD_eq; intro i hi
  have := congrArg (fun v => v.getLsbD i) h
  simp at this; simp [this.2]

-- §4. Flags: whole-program simulation when they are dead ---------------------------------------

structure State where
  regs : Fin 16 → BitVec 64
  flags : Flags

/-- The rest of the program does not observe the flags left by the scan. -/
def FlagsDead {α : Type} (k : State → α) : Prop :=
  ∀ regs f f', k ⟨regs, f⟩ = k ⟨regs, f'⟩

def setReg (regs : Fin 16 → BitVec 64) (rd : Fin 16) (d : BitVec 64) : Fin 16 → BitVec 64 :=
  fun q => if q = rd then d else regs q

/-- T7. Replacing BSF by TZCNT is invisible to any continuation that ignores the flags,
    for any registers (`rd = rn` included). -/
theorem replace_simulates {α : Type} (k : State → α) (hk : FlagsDead k) (sz : Sz)
    (regs : Fin 16 → BitVec 64) (rd rn : Fin 16) (d d' : BitVec 64) (f f' : Flags)
    (hnz : src sz (regs rn) ≠ 0) (hb : Bsf sz (regs rn) d f) (ht : Tzcnt sz (regs rn) d' f') :
    k ⟨setReg regs rd d', f'⟩ = k ⟨setReg regs rd d, f⟩ := by
  rw [tzcnt_eq_bsf sz (regs rn) d d' f f' hnz hb ht]; exact hk _ _ _

-- §5. Why `switch.rs` must keep BSF --------------------------------------------------------------

/-- `pow2_exponent`: scan; `cmove k, ~0`; then `~0` unless `x & (x - 1) = 0`. -/
def pow2Exponent (zf : Bool) (x d : Nat) : Nat :=
  let k := if zf then 2 ^ 32 - 1 else d
  if x &&& (x - 1) = 0 then k else 2 ^ 32 - 1

/-- T8. For x = 1 BSF gives exponent 0; TZCNT sets ZF (its result is 0) and gives `~0`,
    so `match x { 1 => .. }` would take the default arm. -/
theorem switch_bsf_one (d : BitVec 64) (f : Flags) (h : Bsf .L 1#64 d f) :
    pow2Exponent f.zf 1 d.toNat = 0 := by
  have hs : src .L 1#64 = 1 := by decide
  have hnz : src .L 1#64 ≠ 0 := by rw [hs]; decide
  have hd := no_bmi1_cpu_same_value .L 1#64 d f hnz h
  simp only [Bsf, ite_eq_right hnz] at h
  rw [hd, h.1, hs]; decide
theorem switch_tzcnt_one_wrong (d : BitVec 64) (f : Flags) (h : Tzcnt .L 1#64 d f) :
    pow2Exponent f.zf 1 d.toNat = 2 ^ 32 - 1 := by
  have hz : f.zf = true := by rw [h.2.2]; decide
  rw [hz]; simp [pow2Exponent]
/-- T9. For x = 0 TZCNT leaves ZF clear, so the index is 32 and not the `~0` BSF gives. -/
theorem switch_bsf_zero (d : BitVec 64) (f : Flags) (h : Bsf .L 0#64 d f) :
    pow2Exponent f.zf 0 d.toNat = 2 ^ 32 - 1 := by
  have hs : src .L 0#64 = 0 := by decide
  simp only [Bsf, ite_eq_left hs] at h
  rw [h]; simp [pow2Exponent]
theorem switch_tzcnt_zero_differs (d : BitVec 64) (f : Flags) (h : Tzcnt .L 0#64 d f) :
    pow2Exponent f.zf 0 d.toNat = 32 := by
  have hz : f.zf = false := by rw [h.2.2]; decide
  rw [hz, h.1]; decide

end CtzNonZero

#print axioms CtzNonZero.tzcnt_eq_bsf
#print axioms CtzNonZero.no_bmi1_cpu_same_value
#print axioms CtzNonZero.tzcnt_lt_128
#print axioms CtzNonZero.site_nonzero
#print axioms CtzNonZero.site_nonzero_src
#print axioms CtzNonZero.site_sentinel
#print axioms CtzNonZero.site_sentinel_src
#print axioms CtzNonZero.guard_ugt
#print axioms CtzNonZero.guard_uge
#print axioms CtzNonZero.guard_eq
#print axioms CtzNonZero.guard_or
#print axioms CtzNonZero.replace_simulates
#print axioms CtzNonZero.switch_bsf_one
#print axioms CtzNonZero.switch_tzcnt_one_wrong
#print axioms CtzNonZero.switch_bsf_zero
#print axioms CtzNonZero.switch_tzcnt_zero_differs
#print axioms CtzNonZero.model_inhabited
