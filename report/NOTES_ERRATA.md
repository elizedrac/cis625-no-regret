# Notes errata

The handwritten notes in this folder are included as reference. A few slips in them are listed below; the report (`main.tex`) uses the corrected versions.

## `notes_setup_proofs_bandit.png`

1. **E(p,q):** B and C are swapped. Correct: `E(p,q) = A pq + B(1-p)q + C p(1-q) + D(1-p)(1-q)`.
2. **Equilibrium algebra (intermediate lines):** the final lines `.61p = .23` and `.61q = .25` are right, but the steps before them should read:
   - Kicker: `.94 - .36p = .71 + .25p`
   - Goalie: `.96 - .38q = .71 + .23q`
3. **q\*:** `25/65` should be `25/61` (the 40.98% shown is the 25/61 value).

## `notes_mw_omw_spiral.png`

4. **Kicker losses:** `l_L = qA + (1-q)C` is the kicker's scoring chance, not their loss (loss = 1 - score). This flips the signs of both `l_R - l_L` lines and of alpha. Correct:
   - `l_R - l_L = -(B + C - A - D)(q - q*)`
   - `l'_R - l'_L = (B + C - A - D)(p - p*)`
   - `alpha = p*(1-p*)(B + C - A - D)`, `beta = q*(1-q*)(B + C - A - D)` (both positive)

   Everything after (`Δx ≈ -η α y`, `Δy ≈ η β x`, `E_new = (1 + η² α β) E`) is unchanged.
5. **Outward growth rate:** `(E_new - E)/E = η² α β` is `O(η²)` per round.
