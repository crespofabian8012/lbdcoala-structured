package lbdcoala.beast.structured;

import java.util.Collections;
import java.util.List;
import java.util.Random;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.inference.Distribution;
import beast.base.inference.State;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.inference.parameter.RealParameter;
import org.apache.commons.math3.special.Gamma;

/**
 * Prior on the per-clone parameters of the ACTIVE clones only (k = 0..K-1).
 *
 *   Delta_k ~ Exp(deltaRate)
 *   T_k     ~ LBD marginal f(T | Delta_k)            (originPrior = "lbd", default)
 *             or Exp(tRate)                           (originPrior = "exp")
 *   (x_0..x_{K-1}) ~ Dirichlet(alpha, ..., alpha)     (K > 1)
 *
 * Why: a BEAST Prior on the whole pre-allocated vector also evaluates the
 * inactive slots (value 0). For an Exp prior the density at 0 is its rate, so
 * every birth move gains the wrong factor 1/rate per parameter (x20 for Delta
 * with rate 0.05, x3.3 for T with mean 3.3) and the chain over-weights K+1.
 * Here inactive slots contribute nothing, so the reversible-jump prior ratio is
 * the density of the new parameters, as SplitCloneOperator / MergeCloneOperator
 * assume.
 *
 * LBD marginal (Crespo et al. 2021, Appendix B), with u = e^{-Delta T}:
 *   log f(T | Delta) = 2 log Delta - Delta T - 2 log(1 - u) - Delta u / (1 - u)
 */
@Description("Priors on Delta_k, T_k and x_k for the active clones of the structured LBD coalescent.")
public class ActiveClonePrior extends Distribution {

    public final Input<IntegerParameter> activeKInput = new Input<>(
        "activeK", "number of active clones K", Validate.REQUIRED);
    public final Input<RealParameter> deltaInput = new Input<>(
        "scaledGrowthRates", "per-clone Delta (pre-allocated to K_max)", Validate.REQUIRED);
    public final Input<RealParameter> tInput = new Input<>(
        "timeOrigins", "per-clone origin time T (LBD model time)", Validate.REQUIRED);
    public final Input<RealParameter> xInput = new Input<>(
        "popSizeProportions", "per-clone Ne proportions x_k (simplex over active clones)");
    public final Input<Double> deltaRateInput = new Input<>(
        "deltaRate", "rate of the Exponential prior on Delta_k", 0.05);
    public final Input<Double> deltaMinInput = new Input<>(
        "deltaMin", "lower bound of Delta_k enforced by StructuredLBDCoalescentTreePrior; "
        + "the Exponential prior is renormalised to Delta >= deltaMin", 0.5);
    public final Input<String> originPriorInput = new Input<>(
        "originPrior", "'lbd' (LBD marginal f(T|Delta)) or 'exp' (Exponential with tRate)", "lbd");
    public final Input<Double> tRateInput = new Input<>(
        "tRate", "rate of the Exponential prior on T_k when originPrior='exp'", 1.0);
    public final Input<Double> alphaInput = new Input<>(
        "dirichletAlpha", "concentration of the Dirichlet prior on active x_k", 1.0);
    public final Input<Double> sumTolInput = new Input<>(
        "simplexTolerance", "tolerance for sum of active x_k = 1", 1e-6);

    private boolean lbdOrigin;

    @Override
    public void initAndValidate() {
        String op = originPriorInput.get().toLowerCase();
        if (!op.equals("lbd") && !op.equals("exp"))
            throw new IllegalArgumentException("originPrior must be 'lbd' or 'exp'");
        lbdOrigin = op.equals("lbd");
    }

    static double logLBDOrigin(double T, double delta) {
        double dT = delta * T;
        double one_minus_u = -Math.expm1(-dT);              // 1 - e^{-dT}
        if (one_minus_u <= 0) return Double.NEGATIVE_INFINITY;
        double u = Math.exp(-dT);
        return 2 * Math.log(delta) - dT - 2 * Math.log(one_minus_u) - delta * u / one_minus_u;
    }

    @Override
    public double calculateLogP() {
        logP = 0.0;
        int K = activeKInput.get().getValue();
        RealParameter D = deltaInput.get(), T = tInput.get();
        double rate = deltaRateInput.get();
        for (int k = 0; k < K; k++) {
            double d = D.getValue(k), t = T.getValue(k);
            if (!(d > 0) || !(t > 0)) { logP = Double.NEGATIVE_INFINITY; return logP; }
            // Exponential truncated to Delta >= deltaMin (v3.2): the tree prior
            // rejects Delta < deltaMin, so renormalise by P(Delta >= deltaMin)
            // = exp(-rate * deltaMin); otherwise each extra clone pays 0.975.
            double dmin = deltaMinInput.get();
            if (d < dmin) { logP = Double.NEGATIVE_INFINITY; return logP; }
            logP += Math.log(rate) - rate * (d - dmin);
            if (lbdOrigin) logP += logLBDOrigin(t, d);
            else           logP += Math.log(tRateInput.get()) - tRateInput.get() * t;
        }
        RealParameter X = xInput.get();
        if (X != null && K > 1) {
            double a = alphaInput.get(), sum = 0.0, slog = 0.0;
            for (int k = 0; k < K; k++) {
                double x = X.getValue(k);
                if (!(x > 0)) { logP = Double.NEGATIVE_INFINITY; return logP; }
                sum += x; slog += Math.log(x);
            }
            if (Math.abs(sum - 1.0) > sumTolInput.get()) { logP = Double.NEGATIVE_INFINITY; return logP; }
            logP += Gamma.logGamma(K * a) - K * Gamma.logGamma(a) + (a - 1.0) * slog;
        }
        if (Double.isNaN(logP)) logP = Double.NEGATIVE_INFINITY;
        return logP;
    }

    @Override public List<String> getArguments()  { return Collections.emptyList(); }
    @Override public List<String> getConditions() { return Collections.emptyList(); }
    @Override public void sample(State state, Random random) {
        throw new UnsupportedOperationException("sample() not implemented for ActiveClonePrior");
    }
}
