package lbdcoala.beast.structured;
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.inference.Operator;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.inference.parameter.RealParameter;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.util.Randomizer;
import java.util.*;
/**
 * GibbsCloneAssignmentOperator
 * ============================
 * Gibbs sampler for cell-to-clone assignments z_i.
 *
 * For fixed tree topology (CellPhy ML tree), fixed K, and fixed parameters
 * (Δ_1:K, T_1:K, x_1:K), the full conditional distribution over z_i is:
 *
 *   P(z_i = k | rest) ∝ ΔlogL_k(i) × P(z_i = k)
 *
 * where ΔlogL_k(i) = change in LBD log-likelihood for clone k when cell i
 * moves from its current clone to clone k.
 *
 * Because the LBD coalescent for a clone k changes only when cell i joins or
 * leaves it, the update is LOCAL: only clone k_old and clone k_new are affected.
 *
 * Algorithm
 * ---------
 * 1. Pick cell i uniformly from {0,...,N-1}
 * 2. k_old = z_i (current clone)
 * 3. For each candidate clone k ∈ {0,...,K-1}:
 *      ΔlogL_k = logL(subtree_k ∪ {i} | Δ_k, T_k, x_k)
 *               − logL(subtree_k     | Δ_k, T_k, x_k)   if k ≠ k_old
 *              (and the analogous removal term for k_old)
 *    log w_k = ΔlogL_k + log(n_k + α)  [CRP prior]
 * 4. Sample k_new ∝ exp(log w_k) (log-sum-exp normalised)
 * 5. Set z_i = k_new  (always accept — Gibbs step, HR = 1)
 *
 * Subtree LBD likelihood
 * -----------------------
 * For a given set of leaves assigned to clone k, the coalescent event heights
 * are extracted from the ML tree by post-order traversal (same algorithm as
 * StructuredLBDCoalescentTreePrior.collectCloneCoalTimes). The LBD density is
 * then evaluated using the lbdDensity kernel.
 *
 * Monophyletic constraint
 * -----------------------
 * If cell i belongs to a non-monophyletic clone after the move, that
 * configuration yields log-likelihood = −∞, so the Gibbs sampler naturally
 * avoids it. No explicit constraint is needed.
 */
@Description("Gibbs update for cell-to-clone assignments in structured LBD "
    + "with CellPhy fixed tree topology")
public class GibbsCloneAssignmentOperator extends Operator {
    public final Input<Tree> treeInput = new Input<>(
        "tree", "The CellPhy ML tree (fixed topology)", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> cloneAssignmentInput = new Input<>(
        "cloneAssignment", "Cell-to-clone assignment vector", Input.Validate.REQUIRED);
    public final Input<RealParameter> scaledGrowthRatesInput = new Input<>(
        "scaledGrowthRates", "Per-clone Δ in LBD model time", Input.Validate.REQUIRED);
    public final Input<RealParameter> timeOriginsInput = new Input<>(
        "timeOrigins", "Per-clone T_origin in LBD model time", Input.Validate.REQUIRED);
    public final Input<RealParameter> popSizeProportionsInput = new Input<>(
        "popSizeProportions",
        "Ne-scaling simplex x_k: t_physical = t_model_k × x_k",
        Input.Validate.REQUIRED);
    public final Input<IntegerParameter> activeKInput = new Input<>(
        "activeK",
        "Number of active clones (shared state node). "
        + "Gibbs evaluates only slots {0,...,activeK-1}.",
        (IntegerParameter) null);
    public final Input<RealParameter> sharedThetaInput = new Input<>(
        "theta",
        "Shared effective population size theta — ONE scalar for all clones.",
        Input.Validate.REQUIRED);
    public final Input<Double> concentrationInput = new Input<>(
        "concentration",
        "Dirichlet concentration α for CRP prior on clone sizes (default 1.0)", 1.0);
    private static final double K_APPROX = 0.8;
    private Tree             tree;
    private IntegerParameter activeKParam;
    private IntegerParameter cloneAssignment;
    private RealParameter    scaledGrowthRates;
    private RealParameter    timeOrigins;
    private RealParameter    popSizeProportions;
    private RealParameter    sharedTheta;
    private double           alpha;
    // Cached leaf-descendant arrays (rebuilt per proposal)
    private int[][] leafDescendants;
    @Override
    public void initAndValidate() {
        tree               = treeInput.get();
        activeKParam       = activeKInput.get();
        cloneAssignment    = cloneAssignmentInput.get();
        scaledGrowthRates  = scaledGrowthRatesInput.get();
        timeOrigins        = timeOriginsInput.get();
        popSizeProportions = popSizeProportionsInput.get();
        sharedTheta        = sharedThetaInput.get();
        alpha              = concentrationInput.get();
        buildLeafDescendantCache();
    }
    /** Returns the number of active clones. */
    private int activeK() {
        return activeKParam != null
            ? activeKParam.getValue()
            : scaledGrowthRates.getDimension();
    }
    @Override
    public double proposal() {
        int K = activeK();
        int N = cloneAssignment.getDimension();
        // 1. Pick a cell uniformly
        int cellIdx = Randomizer.nextInt(N);
        int k_old   = cloneAssignment.getValue(cellIdx);
        // 2. Build per-clone membership lists (excluding cell i for each clone)
        @SuppressWarnings("unchecked")
        List<Integer>[] members = new List[K];
        int[] cloneSizes = new int[K];
        for (int k = 0; k < K; k++) members[k] = new ArrayList<>();
        for (int i = 0; i < N; i++) {
            int k = cloneAssignment.getValue(i);
            if (i != cellIdx) members[k].add(i);
            cloneSizes[k]++;
        }
        // 3. Compute log weights for each candidate clone k
        // log w_k = logL(clone_k WITH cell i) + log(n_k_without_i + alpha)
        // x_k: used only for physical→model time conversion; NOT in the LBD density.
        double[] logWeights = new double[K];
        for (int k = 0; k < K; k++) {
            double delta_k = scaledGrowthRates.getValue(k);
            double T_k     = timeOrigins.getValue(k);
            double x_k     = popSizeProportions.getValue(k);  // time conversion only
            List<Integer> membersWithI = new ArrayList<>(members[k]);
            membersWithI.add(cellIdx);
            // LBD log-L for clone k WITH cell i (x_k used only for t_model = t_phys/x_k)
            double logLWith = lbdLogL(membersWithI, T_k, delta_k, x_k);
            // CRP-style prior: log(n_k_without_i + alpha)
            int nk = (k == k_old) ? cloneSizes[k] - 1 : cloneSizes[k];
            double logPrior = Math.log(nk + alpha);
            logWeights[k] = logLWith + logPrior;
        }
        // 4. Sample k_new ∝ exp(log w_k) using log-sum-exp normalisation
        double logMax = Double.NEGATIVE_INFINITY;
        for (double lw : logWeights) if (lw > logMax) logMax = lw;
        double sumExp = 0.0;
        double[] weights = new double[K];
        for (int k = 0; k < K; k++) {
            weights[k] = Math.exp(logWeights[k] - logMax);
            sumExp += weights[k];
        }
        double u = Randomizer.nextDouble() * sumExp;
        int k_new = K - 1;
        double cumul = 0.0;
        for (int k = 0; k < K; k++) {
            cumul += weights[k];
            if (u <= cumul) { k_new = k; break; }
        }
        // 5. Update assignment
        cloneAssignment.setValue(cellIdx, k_new);
        // FIX (v2): these weights are NOT the full conditional of z_i (they use
        // only clone k's LBD density, a monophyletic event rule and a CRP-style
        // term that is not the model prior), so returning 0 made the chain target
        // the wrong distribution. The weights depend only on z_{-i}, which is the
        // same before and after the move, so the proposal is an independence
        // proposal for z_i with
        //   log HR = log q(k_old | z_{-i}) - log q(k_new | z_{-i})
        //          = logWeights[k_old] - logWeights[k_new].
        // BEAST2 then applies the exact posterior ratio.
        if (k_new == k_old) return 0.0;
        return logWeights[k_old] - logWeights[k_new];
    }
    // ── LBD log-likelihood for a leaf set ────────────────────────────────────
    /**
     * LBD log-likelihood for a given leaf set.
     * x_k used ONLY for physical→model time conversion; NOT in the density kernel.
     */
    private double lbdLogL(List<Integer> members, double T_model, double delta, double x_k) {
        int n = members.size();
        if (n < 2) return 0.0;
        int N = cloneAssignment.getDimension();
        boolean[] mask = new boolean[N];
        for (int leaf : members) mask[leaf] = true;
        List<Double> coalTimesPhys = new ArrayList<>();
        collectCloneCoalTimes(tree.getRoot(), mask, coalTimesPhys);
        if (coalTimesPhys.size() != n - 1) return Double.NEGATIVE_INFINITY;
        Collections.sort(coalTimesPhys);
        double[] tModel = new double[n - 1];
        for (int i = 0; i < n - 1; i++) {
            // x_k: time conversion only
            tModel[i] = coalTimesPhys.get(i) / x_k;
            if (tModel[i] <= 0 || tModel[i] >= T_model) return Double.NEGATIVE_INFINITY;
        }
        // x_k: time conversion above; Jacobian of t_model = t_phys / x_k (v2)
        return lbdDensity(tModel, n, delta, T_model) - (n - 1) * Math.log(x_k);
    }
    // ── Subtree extraction (same as StructuredLBDCoalescentTreePrior) ─────────
    private void buildLeafDescendantCache() {
        leafDescendants = new int[tree.getNodeCount()][];
        postOrderFillLeaves(tree.getRoot());
    }
    private int[] postOrderFillLeaves(Node node) {
        if (node.isLeaf()) {
            int[] s = {node.getNr()};
            leafDescendants[node.getNr()] = s;
            return s;
        }
        List<int[]> childLeaves = new ArrayList<>();
        int total = 0;
        for (Node child : node.getChildren()) {
            int[] cl = postOrderFillLeaves(child);
            childLeaves.add(cl);
            total += cl.length;
        }
        int[] merged = new int[total];
        int pos = 0;
        for (int[] cl : childLeaves) {
            System.arraycopy(cl, 0, merged, pos, cl.length);
            pos += cl.length;
        }
        java.util.Arrays.sort(merged);
        leafDescendants[node.getNr()] = merged;
        return merged;
    }
    private void collectCloneCoalTimes(Node node, boolean[] memberMask,
                                        List<Double> coalTimes) {
        if (node.isLeaf()) return;
        for (Node child : node.getChildren())
            collectCloneCoalTimes(child, memberMask, coalTimes);
        int[] desc = leafDescendants[node.getNr()];
        if (desc.length < 2) return;
        for (int leaf : desc)
            if (leaf < memberMask.length && !memberMask[leaf]) return;
        coalTimes.add(node.getHeight());
    }
    // ── LBD density (identical to StructuredLBDCoalescentTreePrior) ──────────
    private double lbdDensity(double[] coalTimesModel, int nLeaves,
                               double delta, double T_model) {
        double theta = sharedTheta.getValue();  // ONE shared theta for all clones
        if (theta <= 0) return Double.NEGATIVE_INFINITY;
        double logP = 0.0, tPrev = 0.0;
        int alive = nLeaves;
        for (double t : coalTimesModel) {
            double rate = alive * (alive - 1) / 2.0;
            double dL   = lbdIntensityIntegral(tPrev, t, delta, T_model, theta);
            double logR = -Math.log(theta) - logH(t, T_model, delta);
            if (!Double.isFinite(dL) || !Double.isFinite(logR))
                return Double.NEGATIVE_INFINITY;
            logP += Math.log(rate) + logR - rate * dL;
            tPrev = t; alive--;
        }
        return logP;
    }
    private double lbdIntensityIntegral(double from, double to,
                                         double delta, double T, double theta) {
        if (to <= from) return 0.0;
        double c = Math.exp(-delta * T);
        double d = 1.0 - c;
        double a = (K_APPROX / delta) * d - c;
        double b = 1.0 - (K_APPROX / delta) * d;
        double ef = Math.exp(Math.min(delta * from, 700.0));
        double et = Math.exp(Math.min(delta * to,   700.0));
        double df = 1.0 - c * ef, dt = 1.0 - c * et;
        double nf = a * ef + b, nt = a * et + b;
        if (df <= 0 || dt <= 0 || nf <= 0 || nt <= 0)
            return Double.POSITIVE_INFINITY;
        return (1.0 / (theta * K_APPROX)) * Math.log((nt * df) / (nf * dt));
    }
    private double logH(double t, double T, double delta) {
        double c  = Math.exp(-delta * T);
        double ct = Math.exp(-delta * (T - t));
        double e  = Math.exp(-delta * t);
        double dT = 1.0 - c, dTt = 1.0 - ct, dt = 1.0 - e;
        if (dT <= 0) return Double.NEGATIVE_INFINITY;
        double h = e * dTt * dTt / (dT * dT) + (K_APPROX / delta) * dTt * dt / dT;
        if (h <= 0) return Double.NEGATIVE_INFINITY;
        return Math.log(h);
    }
}
