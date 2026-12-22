package lbdcoala.beast.structured;
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.inference.Operator;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
/**
 * XkTmodelDeltaOperator — Joint (x_k, T_model_k, Δ_k) rescaling for clone k.
 *
 * Problem solved
 * --------------
 * The LBD coalescent model has a near-degeneracy in (x_k, T_model, Δ):
 *   coal_times_model = T_phys / x_k
 *   coal/T_model     = (T_phys_MRCA/x_k) / (T_model) = T_phys_MRCA / (T_model×x_k)
 *                    = T_phys_MRCA / T_phys_origin = CONSTANT (x_k-independent!)
 *
 * Because the coal/T ratio is the same for ANY x_k (as long as T_model = T_phys/x_k),
 * the LBD density is approximately invariant to x_k. The DeltaExchange on x_k makes
 * small moves but the posterior is flat → chain gets stuck at wrong x_k.
 *
 * The GT16 likelihood depends only on T_phys = T_model × x_k.
 * So we need to change x_k WITHOUT changing T_phys (GT16 unchanged).
 *
 * Solution
 * --------
 * For clone k, sample scale factor s = exp(σ·(U−½)):
 *   x_k_new     = s · x_k_old        [rescale Ne proportion]
 *   T_model_new = T_model_old / s     [keep T_phys = T_model·x_k constant]
 *   Δ_new       = Δ_old · s          [compensate LBD: Δ·T_model ≈ constant]
 *
 * Effect:
 *   T_phys = T_model_new × x_k_new = (T_model/s)×(s·x_k) = T_phys_old ✓  (GT16 unchanged)
 *   coal_times_model_new = T_phys_MRCA / x_k_new = coal_times_model_old / s
 *   T_model_new = T_model_old / s
 *   coal/T_model = (coal/s) / (T/s) = coal/T ✓  (LBD structure preserved)
 *
 * The move is approximately invariant to the LBD density (coal/T ratio fixed, Δ·T fixed),
 * so the acceptance is driven mainly by the PRIOR on x_k (Dirichlet restoring force)
 * and the residual LBD K_approx/Δ correction. This gives efficient x_k exploration.
 *
 * Other x slots (x_j for j≠k) are rescaled to maintain Σx = constant:
 *   x_j_new = x_j_old × (1 - x_k_new) / (1 - x_k_old)   for K=2
 * This keeps the simplex constraint.
 *
 * Hastings ratio
 * --------------
 * Transform: (x_k, T_model_k, Δ_k) → (s·x_k, T_model_k/s, s·Δ_k)
 * Jacobian: s × (1/s) × s = s
 *
 * HR = s × (Dirichlet prior ratio) × (Exp T prior ratio) × (Exp Δ prior ratio)
 *
 * Note: the Dirichlet and Exp prior ratios provide the signal to find the correct
 * x_k: when x_k is far from the prior mean n_k/n_total, the Dirichlet pushes it back.
 */
@Description("Joint (x_k, T_model_k, Δ_k) rescaling operator to efficiently explore Ne proportions.")
public class XkTmodelDeltaOperator extends Operator {
    public final Input<IntegerParameter> activeKInput = new Input<>(
        "activeK", "Number of active clones.", Input.Validate.REQUIRED);
    public final Input<RealParameter> popSizeProportionsInput = new Input<>(
        "popSizeProportions", "Ne-scaling simplex x_k.", Input.Validate.REQUIRED);
    public final Input<RealParameter> timeOriginsInput = new Input<>(
        "timeOrigins", "Per-clone T_origin (model time).", Input.Validate.REQUIRED);
    public final Input<RealParameter> scaledGrowthRatesInput = new Input<>(
        "scaledGrowthRates", "Per-clone Δ.", Input.Validate.REQUIRED);
    public final Input<Double> scaleFactorInput = new Input<>(
        "scaleFactor", "σ for log-normal proposal: s = exp(σ·(U-0.5)). Default 0.5.", 0.5);
    // tRate and deltaRate inputs are kept for XML back-compatibility but are no
    // longer used in proposal() — prior ratios must not be added to the HR
    // because BEAST2 evaluates them as part of the posterior calculation.
    public final Input<Double> tRateInput = new Input<>(
        "tRate", "Unused (kept for XML compatibility). Default 0.2.", 0.2);
    public final Input<Double> deltaMinInput = new Input<>(
        "deltaMin", "lower bound of Delta_k; must equal StructuredLBDCoalescentTreePrior.deltaMin "
        + "(default 0.5)", 0.5);
    public final Input<Double> deltaRateInput = new Input<>(
        "deltaRate", "Unused (kept for XML compatibility). Default 0.05.", 0.05);
    public final Input<IntegerParameter> cloneAssignmentInput = new Input<>(
        "cloneAssignment",
        "Cell-to-clone assignment vector (kept for XML compatibility, no longer used in HR).",
        (IntegerParameter) null);
    private IntegerParameter activeK;
    private RealParameter    popSizeProportions;
    private RealParameter    timeOrigins;
    private RealParameter    scaledGrowthRates;
    private double           scaleFactor;
    private double deltaMin = 0.5;
    @Override
    public void initAndValidate() {
        activeK            = activeKInput.get();
        popSizeProportions = popSizeProportionsInput.get();
        timeOrigins        = timeOriginsInput.get();
        scaledGrowthRates  = scaledGrowthRatesInput.get();
        scaleFactor        = scaleFactorInput.get();
        deltaMin           = deltaMinInput.get();
        // tRate, deltaRate, cloneAssignment: accepted but ignored
    }
    @Override
    public double proposal() {
        int K = activeK.getValue();
        if (K < 2) return Double.NEGATIVE_INFINITY;
        // Select clone k to rescale uniformly
        int k = Randomizer.nextInt(K);
        double x_k   = popSizeProportions.getValue(k);
        double T_k   = timeOrigins.getValue(k);
        double D_k   = scaledGrowthRates.getValue(k);
        if (x_k <= 0 || T_k <= 0 || D_k <= 0) return Double.NEGATIVE_INFINITY;
        // Sample scale factor
        double logS = scaleFactor * (Randomizer.nextDouble() - 0.5);
        double s    = Math.exp(logS);
        // ── Propose new values ────────────────────────────────────────────────
        double x_k_new = s * x_k;
        double T_k_new = T_k / s;
        double D_k_new = D_k * s;
        // ── Hard bounds to prevent numerical overflow in lbdIntensityIntegral ──
        // When Δ×T → 0: (K_approx/Δ) → ∞ → POSITIVE_INFINITY in formula → crash
        // When Δ×T → ∞ (> 700): exp(-Δ×T) underflows → exp(Δ×t) overflows float64
        // Minimum Δ: the deltaMin input (default 0.5; must match the tree prior)
        final double MIN_DELTA   = deltaMin;
        final double MAX_DELTA   = 1000.0;
        final double MIN_T_MODEL = 1e-4;
        final double MAX_DELTA_T = 650.0;   // keep Δ×T < 700 for float64 safety
        if (D_k_new < MIN_DELTA || D_k_new > MAX_DELTA) return Double.NEGATIVE_INFINITY;
        if (T_k_new < MIN_T_MODEL)                       return Double.NEGATIVE_INFINITY;
        if (D_k_new * T_k_new > MAX_DELTA_T)             return Double.NEGATIVE_INFINITY;
        // Validity: x_k_new must be in (0, 1)
        if (x_k_new <= 0 || x_k_new >= 1.0) return Double.NEGATIVE_INFINITY;
        // T_model must remain positive
        if (T_k_new <= 0) return Double.NEGATIVE_INFINITY;
        // Δ must remain positive
        if (D_k_new <= 0) return Double.NEGATIVE_INFINITY;
        // Rescale remaining x_j (j≠k) proportionally to maintain Σx = constant.
        // KEY FIX: also rescale T_model_j and Δ_j for j≠k to keep T_phys_j constant:
        //   x_j_new = x_j_old × R      (x changes)
        //   T_j_new = T_j_old / R      (T_phys_j = T_j×x_j unchanged → GT16 invariant)
        //   Δ_j_new = Δ_j_old × R      (keeps Δ_j×T_j constant → LBD structure invariant)
        // Without updating T_j and Δ_j: T_phys_j changes → GT16 likelihood jumps →
        // almost every proposal rejected. This was causing x_k to stay stuck.
        double sum_others_old = 1.0 - x_k;
        double sum_others_new = 1.0 - x_k_new;
        if (sum_others_old <= 0 || sum_others_new <= 0) return Double.NEGATIVE_INFINITY;
        double rescale_others = sum_others_new / sum_others_old;
        // Pre-check: all other (x_j, T_j, Δ_j) must remain in valid bounds after rescaling
        for (int j = 0; j < K; j++) {
            if (j == k) continue;
            double x_j_new = popSizeProportions.getValue(j) * rescale_others;
            double T_j_new = timeOrigins.getValue(j) / rescale_others;
            double D_j_new = scaledGrowthRates.getValue(j) * rescale_others;
            if (x_j_new <= 0 || x_j_new >= 1.0) return Double.NEGATIVE_INFINITY;
            if (T_j_new < MIN_T_MODEL)           return Double.NEGATIVE_INFINITY;
            if (D_j_new < MIN_DELTA || D_j_new > MAX_DELTA) return Double.NEGATIVE_INFINITY;
            // Note: D_j_new × T_j_new = (D_j×R) × (T_j/R) = D_j×T_j — unchanged, no check needed
        }
        // ── Apply changes ─────────────────────────────────────────────────────
        popSizeProportions.setValue(k, x_k_new);
        timeOrigins.setValue(k, T_k_new);
        scaledGrowthRates.setValue(k, D_k_new);
        for (int j = 0; j < K; j++) {
            if (j == k) continue;
            double x_j_old = popSizeProportions.getValue(j);
            double T_j_old = timeOrigins.getValue(j);
            double D_j_old = scaledGrowthRates.getValue(j);
            popSizeProportions.setValue(j, x_j_old * rescale_others);
            timeOrigins.setValue(j, T_j_old / rescale_others);
            scaledGrowthRates.setValue(j, D_j_old * rescale_others);
        }
        // ── Hastings ratio (log-Jacobian only) ───────────────────────────────
        // BEAST2 evaluates log π(x') − log π(x) (all priors + likelihood)
        // separately.  This method returns ONLY log|J| to avoid double-counting.
        //
        // Independent variables for K clones (simplex has K−1 free x's):
        //   x_k,   T_k,  Δ_k        (clone k, scaled by s, 1/s, s)
        //   x_j,   T_j,  Δ_j        (K−2 free other clones, scaled by R, 1/R, R)
        //   x_K is NOT independent — fixed by Σ x_j = 1 → no Jacobian contribution
        //   T_K,   Δ_K               (T/Δ of last clone, scaled by 1/R, R)
        //
        // Diagonal of Jacobian:
        //   x_k:  s           → contributes s
        //   T_k, Δ_k: 1/s, s → cancel (product = 1)
        //   each free x_j (K−2 terms): R → contributes R each
        //   all T_j, Δ_j pairs: 1/R, R → cancel (product = 1 per pair)
        //
        // det J = s × R^(K−2)
        // log|J| = logS + (K−2)·logR
        //
        // For K=2: logS + 0 = logS  (x_2=1−x_1 is not free; all T/Δ cancel).
        double logR  = Math.log(rescale_others);
        return logS + (K - 2) * logR;
    }
}
