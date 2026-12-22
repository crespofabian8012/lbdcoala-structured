package lbdcoala.beast.structured;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.inference.Operator;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;

/**
 * Swaps the labels of two active clones i != j (chosen uniformly): exchanges
 * Delta, T, x (and parentClone, if given) between slots i and j and relabels
 * the cells i <-> j. The structured LBD posterior is invariant under label
 * permutations, so the move is a deterministic involution with
 * log HR = 0 and is always accepted.
 *
 * Why (v3.3): SplitCloneOperator always creates the new clone in the last slot
 * and MergeCloneOperator only removes the last slot. Without this move the
 * K = 2 states whose founder sits in slot 1 (half of the K = 2 mass) are never
 * visited, which halves P(K = 2) relative to P(K = 1) -- exactly the factor
 * 0.50 seen in the sampleFromPrior check (0.214 vs 0.426).
 */
@Description("Label-swap move for the structured LBD clones (log HR = 0).")
public class SwapCloneLabelsOperator extends Operator {
    public final Input<IntegerParameter> activeKInput = new Input<>("activeK", "active K", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> zInput = new Input<>("cloneAssignment", "cell labels", Input.Validate.REQUIRED);
    public final Input<RealParameter> dInput = new Input<>("scaledGrowthRates", "Delta", Input.Validate.REQUIRED);
    public final Input<RealParameter> tInput = new Input<>("timeOrigins", "T", Input.Validate.REQUIRED);
    public final Input<RealParameter> xInput = new Input<>("popSizeProportions", "x", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> pcInput = new Input<>("parentClone", "optional parentClone", (IntegerParameter) null);

    @Override public void initAndValidate() {}

    private static void swap(RealParameter p, int i, int j) {
        double a = p.getValue(i); p.setValue(i, p.getValue(j)); p.setValue(j, a);
    }

    @Override
    public double proposal() {
        int K = activeKInput.get().getValue();
        if (K < 2) return Double.NEGATIVE_INFINITY;
        int i = Randomizer.nextInt(K), j = Randomizer.nextInt(K - 1);
        if (j >= i) j++;
        swap(dInput.get(), i, j); swap(tInput.get(), i, j); swap(xInput.get(), i, j);
        IntegerParameter z = zInput.get();
        for (int c = 0; c < z.getDimension(); c++) {
            int v = z.getValue(c);
            if (v == i) z.setValue(c, j); else if (v == j) z.setValue(c, i);
        }
        IntegerParameter pc = pcInput.get();
        if (pc != null) {
            int a = pc.getValue(i); pc.setValue(i, pc.getValue(j)); pc.setValue(j, a);
            for (int k = 0; k < pc.getDimension(); k++) {
                int v = pc.getValue(k);
                if (v == i) pc.setValue(k, j); else if (v == j) pc.setValue(k, i);
            }
        }
        return 0.0;
    }
}
