package lbdcoala.beast.structured;
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.inference.Distribution;
import beast.base.inference.State;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.inference.parameter.RealParameter;
import java.util.List;
import java.util.Random;
/**
 * CloneCountPrior
 * ===============
 * Prior distribution on the number of clones K.
 *
 * Supported prior families:
 *
 * 1. Poisson(λ):
 *      P(K=k) ∝ λ^k / k!   for k = 1,2,...,K_max
 *      log P(K) = k·log(λ) − log(k!) − logZ
 *    where logZ = log Σ_{k=1}^{K_max} λ^k / k!
 *
 * 2. Geometric(p):
 *      P(K=k) = (1-p)^{k-1} · p   for k = 1,2,...
 *      log P(K) = (k-1)·log(1-p) + log(p)
 *
 * 3. Uniform on {1,...,K_max}:
 *      log P(K) = -log(K_max)
 *
 * The prior must assign probability 0 to K=0 (no empty model).
 *
 * Usage in BEAST XML:
 *   <distribution id="cloneCountPrior"
 *       spec="lbdcoala.beast.structured.CloneCountPrior"
 *       scaledGrowthRates="@deltaParams"
 *       priorFamily="poisson"
 *       poissonMean="2.0"/>
 */
@Description("Prior on number of clones K: Poisson, Geometric, or Uniform")
public class CloneCountPrior extends Distribution {
    public enum PriorFamily { poisson, geometric, uniform }
    public final Input<IntegerParameter> activeKInput = new Input<>(
        "activeK",
        "Active clone count state node (shared with SplitCloneOperator and "
        + "MergeCloneOperator). If absent, falls back to scaledGrowthRates.getDimension().",
        (IntegerParameter) null);
    public final Input<RealParameter> scaledGrowthRatesInput = new Input<>(
        "scaledGrowthRates",
        "Per-clone Δ parameters — used only when activeK is absent",
        Input.Validate.OPTIONAL);
    public final Input<String> priorFamilyInput = new Input<>(
        "priorFamily",
        "Prior family: 'poisson' (default), 'geometric', or 'uniform'",
        "poisson");
    public final Input<Double> poissonMeanInput = new Input<>(
        "poissonMean",
        "Mean of Poisson prior (λ, default 2.0)", 2.0);
    public final Input<Double> geometricSuccessInput = new Input<>(
        "geometricSuccess",
        "Success probability p of Geometric prior (default 0.5)", 0.5);
    public final Input<Integer> maxClonesInput = new Input<>(
        "maxClones",
        "K_max for Poisson/Uniform truncation (default 10)", 10);
    private RealParameter scaledGrowthRates;
    private PriorFamily family;
    private double lambda;
    private double p;
    private int K_max;
    private double logZ; // normalisation constant for truncated Poisson
    private IntegerParameter activeKParam;
    @Override
    public void initAndValidate() {
        activeKParam      = activeKInput.get();
        scaledGrowthRates = scaledGrowthRatesInput.get();
        family = PriorFamily.valueOf(priorFamilyInput.get().toLowerCase());
        lambda = poissonMeanInput.get();
        p      = geometricSuccessInput.get();
        K_max  = maxClonesInput.get();
        // Precompute log normalisation for truncated Poisson (k=1,...,K_max)
        if (family == PriorFamily.poisson) {
            double Z = 0.0;
            double logLambda = Math.log(lambda);
            double logFact = 0.0; // log(k!)
            for (int k = 1; k <= K_max; k++) {
                logFact += Math.log(k);
                Z += Math.exp(k * logLambda - logFact);
            }
            logZ = Math.log(Z);
        }
    }
    /** Returns the current active clone count. */
    private int currentK() {
        if (activeKParam != null) return activeKParam.getValue();
        if (scaledGrowthRates != null) return scaledGrowthRates.getDimension();
        throw new IllegalStateException("CloneCountPrior: either activeK or scaledGrowthRates must be provided");
    }
    @Override
    public double calculateLogP() {
        int K = currentK();
        if (K < 1) { logP = Double.NEGATIVE_INFINITY; return logP; }
        switch (family) {
            case poisson: {
                if (K > K_max) { logP = Double.NEGATIVE_INFINITY; return logP; }
                double logFact = 0.0;
                for (int k = 2; k <= K; k++) logFact += Math.log(k);
                logP = K * Math.log(lambda) - logFact - logZ;
                return logP;
            }
            case geometric: {
                logP = (K - 1) * Math.log(1.0 - p) + Math.log(p);
                return logP;
            }
            case uniform:
            default: {
                if (K > K_max) { logP = Double.NEGATIVE_INFINITY; return logP; }
                logP = -Math.log(K_max);
                return logP;
            }
        }
    }
    @Override
    public List<String> getArguments() { return null; }
    @Override
    public List<String> getConditions() { return null; }
    @Override
    public void sample(State state, Random random) {
        throw new UnsupportedOperationException("Direct sampling from CloneCountPrior not implemented");
    }
}
