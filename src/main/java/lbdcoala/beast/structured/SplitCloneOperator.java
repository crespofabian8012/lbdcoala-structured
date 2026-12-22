package lbdcoala.beast.structured;
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.inference.Operator;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.inference.parameter.RealParameter;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.util.Randomizer;
import java.util.ArrayList;
import java.util.List;
/**
 * SplitCloneOperator — RJMCMC Birth Move (K → K+1): Branch-Origin Proposal
 * ============================================================================
 * Implements the structured-coalescent RJMCMC birth move where the origin of
 * the new clone is placed uniformly on a random branch of the current tree.
 *
 * Algorithm (K → K+1)
 * -------------------
 * 1. Enumerate ELIGIBLE BRANCHES: for each active clone k, collect all tree
 *    branches whose lower-endpoint subtree has ALL descendants in clone k.
 *    Weight each branch by its length (upper_height − lower_height).
 *
 * 2. Select branch b with probability ∝ branch_length(b).
 *
 * 3. Sample the new clone's ORIGIN TIME uniformly on the selected branch:
 *      T_new_phys ~ Uniform[ h_lower(b), h_upper(b) ]
 *    This guarantees T_new_phys > TMRCA of the sub-clade → always valid.
 *
 * 4. NEW CLONE = all cells descending from branch b's lower node (in clone k).
 *    PARENT CLONE = all remaining cells in clone k (paraphyletic, handled by
 *    collectCloneCoalTimesParaphyletic in StructuredLBDCoalescentTreePrior).
 *
 * 5. x_new ~ Uniform(ε, x_k − ε), x_k ← x_k − x_new.
 *    T_new_model = T_new_phys / x_new.
 *    Δ_new ~ Exp(deltaRate) (prior proposal; terms cancel with BEAST2 prior ratio).
 *
 * Hastings ratio (v2)
 * -------------------
 *   q_fwd = (1/W) × 1/(x_k − 2 min_x) × x_new × q_Δ(Δ_new | Δ_k)
 *           [branch ∝ length and uniform T_phys on it: 1/W; uniform x_new;
 *            Jacobian of T_model = T_phys / x_new]
 *   q_rev = 1  (MergeCloneOperator deterministically merges the last clone)
 *   proposal() = log W + log(x_k − 2 min_x) − log x_new − log q_Δ(Δ_new | Δ_k)
 *
 * With prior Δ proposal (q_Δ = p_prior_Δ), the Δ terms cancel with BEAST2's
 * prior ratio → acceptance ≈ StructuredLBD(K+1) − StructuredLBD(K) + topology.
 *
 * References
 * ----------
 * User specification (Oct 2026): branch-origin proposal for structured LBD RJMCMC
 * Green (1995) Biometrika — RJMCMC
 */
@Description("RJMCMC birth move: branch-origin proposal (K → K+1).")
public class SplitCloneOperator extends Operator {
    public final Input<Tree> treeInput = new Input<>(
        "tree", "The phylogenetic tree.", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> activeKInput = new Input<>(
        "activeK", "Current active clone count.", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> cloneAssignmentInput = new Input<>(
        "cloneAssignment", "Cell-to-clone assignment vector.", Input.Validate.REQUIRED);
    public final Input<RealParameter> scaledGrowthRatesInput = new Input<>(
        "scaledGrowthRates", "Per-clone Δ (maxClones slots).", Input.Validate.REQUIRED);
    public final Input<RealParameter> timeOriginsInput = new Input<>(
        "timeOrigins", "Per-clone T_origin in LBD model time.", Input.Validate.REQUIRED);
    public final Input<RealParameter> popSizeProportionsInput = new Input<>(
        "popSizeProportions", "Ne-scaling x_k (simplex).", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> parentCloneInput = new Input<>(
        "parentClone", "Parent population index per clone.", (IntegerParameter) null);
    public final Input<Double> deltaRateInput = new Input<>(
        "deltaRate", "Rate of Exp prior on Δ (default 0.05).", 0.05);
    public final Input<Double> sigmaDeltaInput = new Input<>(
        "sigmaDelta", "Log-SD for empirical LN Δ proposal (0 = prior Exp).", 0.0);
    public final Input<Double> tRateInput = new Input<>(
        "tRate", "Rate of Exp prior on T (= 1/mean, default 0.2).", 0.2);
    public final Input<Integer> minCellsPerCloneInput = new Input<>(
        "minCellsPerClone", "Min cells per daughter clone.", 2);
    private static final double K_APPROX = 0.8;
    private Tree             tree;
    private IntegerParameter activeK;
    private IntegerParameter cloneAssignment;
    private RealParameter    scaledGrowthRates;
    private RealParameter    timeOrigins;
    private RealParameter    popSizeProportions;
    private IntegerParameter parentClone;
    private double           deltaRate;
    private double           sigmaDelta;
    private double           tRate;
    private int              minCells;
    private int[][]          leafDescendants;
    @Override
    public void initAndValidate() {
        tree               = treeInput.get();
        activeK            = activeKInput.get();
        cloneAssignment    = cloneAssignmentInput.get();
        scaledGrowthRates  = scaledGrowthRatesInput.get();
        timeOrigins        = timeOriginsInput.get();
        popSizeProportions = popSizeProportionsInput.get();
        parentClone        = parentCloneInput.get();
        deltaRate          = deltaRateInput.get();
        sigmaDelta         = sigmaDeltaInput.get();
        tRate              = tRateInput.get();
        minCells           = minCellsPerCloneInput.get();
        buildLeafDescendantCache();
    }
    // ── Leaf cache ────────────────────────────────────────────────────────────
    private void buildLeafDescendantCache() {
        int totalNodes = tree.getNodeCount();
        leafDescendants = new int[totalNodes][];
        postOrderFillLeaves(tree.getRoot());
    }
    private int[] postOrderFillLeaves(Node node) {
        if (node.isLeaf()) {
            int[] s = {node.getNr()};
            leafDescendants[node.getNr()] = s;
            return s;
        }
        java.util.List<int[]> childLeaves = new java.util.ArrayList<>();
        int total = 0;
        for (Node child : node.getChildren()) {
            int[] cl = postOrderFillLeaves(child);
            childLeaves.add(cl); total += cl.length;
        }
        int[] merged = new int[total];
        int pos = 0;
        for (int[] cl : childLeaves) { System.arraycopy(cl, 0, merged, pos, cl.length); pos += cl.length; }
        java.util.Arrays.sort(merged);
        leafDescendants[node.getNr()] = merged;
        return merged;
    }
    // ── Δ proposal helpers ────────────────────────────────────────────────────
    double sampleDeltaProposal(double deltaCenter) {
        if (sigmaDelta > 0 && deltaCenter > 0)
            return deltaCenter * Math.exp(sigmaDelta * Randomizer.nextGaussian());
        return -Math.log(Randomizer.nextDouble()) / deltaRate;
    }
    double logDeltaProposal(double delta, double deltaCenter) {
        if (sigmaDelta > 0 && deltaCenter > 0) {
            double logMu = Math.log(deltaCenter);
            double z = (Math.log(delta) - logMu) / sigmaDelta;
            return -Math.log(delta) - Math.log(sigmaDelta) - 0.5 * Math.log(2 * Math.PI) - 0.5 * z * z;
        }
        return Math.log(deltaRate) - deltaRate * delta;
    }
    private double logPriorDelta(double delta) {
        return Math.log(deltaRate) - deltaRate * delta;
    }
    /** log f(T|Δ) — kept for reference but not used in branch-origin Hastings. */
    @SuppressWarnings("unused")
    private double logLBDPriorT(double T, double delta) {
        double e = Math.exp(-delta * T); double d = 1.0 - e;
        if (d <= 0) return Double.NEGATIVE_INFINITY;
        return 2.0 * Math.log(delta) - delta * T - 2.0 * Math.log(d) - delta * e / d;
    }
    /** Exact sampler for f(T|Δ) via v~Exp(1) transformation — kept for reference. */
    static double[] sampleTFromLBDPriorExact(double delta, double T_model_min) {
        double v, logProbTrunc = 0.0;
        if (T_model_min > 0) {
            double eTmin = Math.exp(-delta * T_model_min);
            double dTmin = 1.0 - eTmin;
            if (dTmin < 1e-15) return new double[]{Double.NaN, Double.NaN, Double.NaN};
            double v_max = delta * eTmin / dTmin;
            double pMax = -Math.expm1(-v_max);
            if (pMax < 1e-15) return new double[]{Double.NaN, Double.NaN, Double.NaN};
            logProbTrunc = Math.log(pMax);
            double u = Randomizer.nextDouble() * pMax;
            v = -Math.log1p(-u);
        } else {
            v = -Math.log(Randomizer.nextDouble());
        }
        if (v <= 0 || !Double.isFinite(v)) return new double[]{Double.NaN, Double.NaN, Double.NaN};
        double T = Math.log1p(delta / v) / delta;
        if (T <= 0 || !Double.isFinite(T)) return new double[]{Double.NaN, Double.NaN, Double.NaN};
        double e = Math.exp(-delta * T); double d = 1.0 - e;
        if (d <= 0) return new double[]{Double.NaN, Double.NaN, Double.NaN};
        double logDensity = 2.0 * Math.log(delta) - delta * T - 2.0 * Math.log(d) - delta * e / d;
        return new double[]{T, logDensity, logProbTrunc};
    }
    static double computeH(double t, double T, double delta) {
        if (t <= 0) return 1.0; if (t >= T) return 0.0;
        double c = Math.exp(-delta * T); double dT = 1.0 - c;
        double dTt = 1.0 - Math.exp(-delta * (T - t));
        double dt = 1.0 - Math.exp(-delta * t);
        double e = Math.exp(-delta * t);
        if (dT <= 0) return 0.0;
        double h = e * dTt * dTt / (dT * dT) + (K_APPROX / delta) * dTt * dt / dT;
        return Math.max(h, 0.0);
    }
    // ── Main proposal ─────────────────────────────────────────────────────────
    @Override
    public double proposal() {
        int K    = activeK.getValue();
        int maxK = scaledGrowthRates.getDimension();
        int N    = cloneAssignment.getDimension();
        if (K >= maxK) return Double.NEGATIVE_INFINITY;
        buildLeafDescendantCache();
        int[] parentsBefore = (K >= 2) ? CloneGenealogy.parents(tree, cloneAssignment, timeOrigins, popSizeProportions, K) : null;
        // ── 1. Build clone membership ──────────────────────────────────────────
        int[] cloneSizes = new int[K];
        boolean[][] masks = new boolean[K][N];
        for (int i = 0; i < N; i++) {
            int ci = cloneAssignment.getValue(i);
            if (ci >= 0 && ci < K) { cloneSizes[ci]++; masks[ci][i] = true; }
        }
        // ── 2. Enumerate eligible branches ────────────────────────────────────
        // Eligible: internal branch (non-root) whose lower-endpoint subtree has
        // ALL descendants in some clone k AND ≥ minCells cells.
        // Weight = branch length (upper_height − lower_height).
        List<int[]>  eligible = new ArrayList<>();   // {clone_idx, node_nr}
        List<Double> weights  = new ArrayList<>();
        double totalWeight    = 0.0;
        for (int k = 0; k < K; k++) {
            if (cloneSizes[k] < 2 * minCells) continue;
            boolean[] mask = masks[k];
            for (int nodeIdx = N; nodeIdx < tree.getNodeCount(); nodeIdx++) {
                Node n = tree.getNode(nodeIdx);
                if (n == null || n.getParent() == null) continue; // skip root
                int[] desc = leafDescendants[nodeIdx];
                if (desc == null) continue;
                int inClone = 0;
                boolean allIn = true;
                for (int leaf : desc) {
                    if (leaf < N && mask[leaf]) inClone++;
                    else if (leaf < N && !mask[leaf]) { allIn = false; break; }
                }
                if (!allIn || inClone < minCells) continue;
                int remaining = cloneSizes[k] - inClone;
                if (remaining < minCells) continue;
                double branchLength = n.getParent().getHeight() - n.getHeight();
                if (branchLength <= 0) continue;
                eligible.add(new int[]{k, nodeIdx});
                weights.add(branchLength);
                totalWeight += branchLength;
            }
        }
        if (eligible.isEmpty()) return Double.NEGATIVE_INFINITY;
        // ── 3. Select branch proportional to length ───────────────────────────
        double r = Randomizer.nextDouble() * totalWeight;
        double cum = 0.0; int chosen = eligible.size() - 1;
        for (int i = 0; i < weights.size(); i++) {
            cum += weights.get(i);
            if (r <= cum) { chosen = i; break; }
        }
        int k           = eligible.get(chosen)[0];
        int nodeIdx     = eligible.get(chosen)[1];
        Node lowerNode  = tree.getNode(nodeIdx);
        double h_lower  = lowerNode.getHeight();
        double h_upper  = lowerNode.getParent().getHeight();
        double branchLen = weights.get(chosen);
        // ── 4. Sample T_new uniformly on the selected branch (physical time) ──
        // T_new_phys ∈ [h_lower, h_upper] → automatically T_new_phys > TMRCA ✓
        double T_new_phys = h_lower + Randomizer.nextDouble() * branchLen;
        // ── 5. Partition cells: sub-clade → new clone K ───────────────────────
        boolean[] inSubClade = new boolean[N];
        for (int leaf : leafDescendants[nodeIdx])
            if (leaf < N && masks[k][leaf]) inSubClade[leaf] = true;
        int n_new = 0, n_remain = 0;
        for (int i = 0; i < N; i++) if (masks[k][i]) {
            if (inSubClade[i]) n_new++; else n_remain++;
        }
        // ── 6. x split ────────────────────────────────────────────────────────
        double min_x = 1e-4;
        double x_k   = popSizeProportions.getValue(k);
        if (x_k <= 2 * min_x) return Double.NEGATIVE_INFINITY;
        double x_new = min_x + Randomizer.nextDouble() * (x_k - 2 * min_x);
        double x_remain = x_k - x_new;
        if (x_new <= 0 || x_remain <= 0) return Double.NEGATIVE_INFINITY;
        // ── 7. Compute T_new_model = T_new_phys / x_new ───────────────────────
        double T_new_model = T_new_phys / x_new;
        if (T_new_model <= 0 || !Double.isFinite(T_new_model))
            return Double.NEGATIVE_INFINITY;
        // ── 8. Sample Δ_new from proposal ─────────────────────────────────────
        double Δ_k = scaledGrowthRates.getValue(k);
        double Δ_new = sampleDeltaProposal(Δ_k);
        if (Δ_new <= 0) return Double.NEGATIVE_INFINITY;
        // ── 9. Write to state ─────────────────────────────────────────────────
        // T_parent (timeOrigins[k]) is NOT changed here — it is updated by the
        // separate MoveCloneOriginOperator (Move 4 in struct_coal_lbd.pdf).
        // The x vector change (x_parent → x_remain) is also handled separately
        // by the DeltaExchangeOperator in BEAST2.
        // Here we only set the new clone's parameters and update x.
        scaledGrowthRates.setValue(K, Δ_new);
        timeOrigins.setValue(K, T_new_model);
        popSizeProportions.setValue(K, x_new);
        popSizeProportions.setValue(k, x_remain);
        for (int i = 0; i < N; i++)
            if (masks[k][i] && inSubClade[i])
                cloneAssignment.setValue(i, K);
        // ── 10. Parent of the new clone ──────────────────────────────────────
        // FIX (v2): the new clone's cells are taken from clone k, so its parent is
        // k. The previous version drew the parent at random among older clones;
        // MergeCloneOperator returns the cells to parentClone[b], so a parent
        // other than k made the merge a non-reverse of the split.
        if (parentClone != null) parentClone.setValue(K, k);
        activeK.setValue(K + 1);
        // v3.3: MergeCloneOperator merges the last clone into its tree-prior
        // parent. Reject splits after which that parent is not k (e.g. when the
        // node above the chosen branch belongs to another clone), and splits that
        // change the parent of an existing clone -- the merge could not undo them.
        {
            int[] par = CloneGenealogy.parents(tree, cloneAssignment, timeOrigins, popSizeProportions, K + 1);
            if (par == null || par[K] != k) return Double.NEGATIVE_INFINITY;
            for (int j = 0; j < K; j++) if (par[j] == K) return Double.NEGATIVE_INFINITY;
            if (parentsBefore != null)
                for (int j = 0; j < K; j++) if (par[j] != parentsBefore[j]) return Double.NEGATIVE_INFINITY;
        }
        // ── 11. Hastings ratio (FIX v2) ───────────────────────────────────────
        // Forward proposal density of the new variables:
        //   branch b with prob L_b/W, T_phys ~ U(branch)      -> 1/W
        //   x_new ~ U(min_x, x_k - min_x)                     -> 1/(x_k - 2 min_x)
        //   T_model = T_phys / x_new  (Jacobian dT_phys/dT_model = x_new)
        //   Δ_new ~ q_Δ(· | Δ_k)
        //   (x_k, x_new) -> (x_k - x_new, x_new) has unit Jacobian.
        // The reverse move (MergeCloneOperator) deterministically merges the
        // LAST clone (index K) back into its parent, so q_rev = 1.
        //   log HR = log W + log(x_k - 2 min_x) - log x_new - log q_Δ(Δ_new | Δ_k)
        // Prior and likelihood ratios are added by BEAST2.
        // (Previously: -log(K+1) assumed a uniform merge over all clones,
        //  the x proposal density and the T_model Jacobian were missing, and the
        //  parent-selection probability was added with the wrong sign.)
        double logQFwd = -Math.log(totalWeight)
                       - Math.log(x_k - 2 * min_x)
                       + Math.log(x_new)
                       + logDeltaProposal(Δ_new, Δ_k);
        return -logQFwd;
    }
}
