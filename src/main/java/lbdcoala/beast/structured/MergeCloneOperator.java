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
 * MergeCloneOperator — RJMCMC Death Move (K+1 → K): Branch-Origin Reverse
 * =========================================================================
 * Exact time-reversal of the branch-origin SplitCloneOperator.
 *
 * Algorithm (K+1 → K)
 * --------------------
 * 1. Select a clone k_b uniformly from the K+1 active clones.
 *    (Any clone can be merged back into its parent.)
 *
 * 2. Identify clone k_b's parent clone k_a (from parentClone[k_b], or the
 *    oldest remaining clone if not stored).
 *
 * 3. Restore: cells of k_b → k_a; x_k_a += x_k_b; deactivate k_b slot.
 *
 * 4. The split's T_new_phys = T_model_k_b × x_k_b (branch position).
 *    No new random parameters drawn for T or Δ — they are deterministic
 *    in the merge (the split placed them, we just remove them).
 *
 * Hastings ratio
 * --------------
 *   q_fwd = 1/(K+1)                            ← uniform selection
 *   q_rev = branch_length(b) / total_weight    ← split would select this branch
 *           × 1/branch_length(b)               ← uniform T on that branch
 *           × q_Δ(Δ_k_b)                       ← split's Δ proposal
 *         = q_Δ(Δ_k_b) / total_weight
 *
 *   proposal() = log q_rev − log q_fwd
 *              = log(total_weight) − log q_Δ(Δ_k_b) + log(K+1)
 *
 * Combined with BEAST2's prior ratio (−log p(T_k_b) − log p(Δ_k_b) for
 * destroyed parameters) and split's Δ term, detailed balance is maintained.
 */
@Description("RJMCMC death move: branch-origin merge (K+1 → K).")
public class MergeCloneOperator extends Operator {
    public final Input<Tree> treeInput = new Input<>(
        "tree", "The phylogenetic tree.", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> activeKInput = new Input<>(
        "activeK", "Current active clone count.", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> cloneAssignmentInput = new Input<>(
        "cloneAssignment", "Cell-to-clone assignment vector.", Input.Validate.REQUIRED);
    public final Input<RealParameter> scaledGrowthRatesInput = new Input<>(
        "scaledGrowthRates", "Per-clone Δ.", Input.Validate.REQUIRED);
    public final Input<RealParameter> timeOriginsInput = new Input<>(
        "timeOrigins", "Per-clone T_origin in LBD model time.", Input.Validate.REQUIRED);
    public final Input<RealParameter> popSizeProportionsInput = new Input<>(
        "popSizeProportions", "Ne-scaling x_k.", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> parentCloneInput = new Input<>(
        "parentClone", "Parent population index per clone.", (IntegerParameter) null);
    public final Input<Double> deltaRateInput = new Input<>(
        "deltaRate", "Rate of Exp prior on Δ (must match SplitCloneOperator).", 0.05);
    public final Input<Double> sigmaDeltaInput = new Input<>(
        "sigmaDelta", "Log-SD for empirical LN Δ proposal (must match Split).", 0.0);
    public final Input<Double> tRateInput = new Input<>(
        "tRate", "Rate of Exp prior on T (must match Split).", 0.2);
    public final Input<Integer> minCellsPerCloneInput = new Input<>(
        "minCellsPerClone", "Min cells per clone.", 2);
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
    private void buildLeafDescendantCache() {
        int totalNodes = tree.getNodeCount();
        leafDescendants = new int[totalNodes][];
        postOrder(tree.getRoot());
    }
    private int[] postOrder(Node node) {
        if (node.isLeaf()) {
            int[] s = {node.getNr()}; leafDescendants[node.getNr()] = s; return s;
        }
        List<int[]> childLeaves = new ArrayList<>(); int total = 0;
        for (Node child : node.getChildren()) {
            int[] cl = postOrder(child); childLeaves.add(cl); total += cl.length;
        }
        int[] merged = new int[total]; int pos = 0;
        for (int[] cl : childLeaves) { System.arraycopy(cl, 0, merged, pos, cl.length); pos += cl.length; }
        java.util.Arrays.sort(merged);
        leafDescendants[node.getNr()] = merged;
        return merged;
    }
    private double logDeltaProposal(double delta, double deltaCenter) {
        if (sigmaDelta > 0 && deltaCenter > 0) {
            double logMu = Math.log(deltaCenter);
            double z = (Math.log(delta) - logMu) / sigmaDelta;
            return -Math.log(delta) - Math.log(sigmaDelta) - 0.5 * Math.log(2 * Math.PI) - 0.5 * z * z;
        }
        return Math.log(deltaRate) - deltaRate * delta;
    }
    @Override
    public double proposal() {
        // FIX (v2): exact reverse of SplitCloneOperator.
        //  * The split always creates the new clone in the LAST slot (index K) and
        //    its parent is the clone it was split from. The merge therefore removes
        //    the LAST active clone b = K-1 and returns its cells to parentClone[b].
        //    (Previously any clone, including the founder, could be chosen and
        //    slots were swapped, so most merges had no reverse split.)
        //  * The merge is only proposed if the split could have produced the
        //    current state: clone b's cells must be exactly the leaves below an
        //    eligible branch of the merged state, with T_b_phys on that branch.
        //  * log HR = log q_split(new vars) = −log W' − log(x_a' − 2 min_x)
        //             + log x_b + log q_Δ(Δ_b | Δ_a),   W' = split weight in the
        //    merged state, x_a' = x_a + x_b.
        int K = activeK.getValue();
        int N = cloneAssignment.getDimension();
        if (K < 2) return Double.NEGATIVE_INFINITY;
        buildLeafDescendantCache();
        final double min_x = 1e-4;          // must match SplitCloneOperator
        int k_b = K - 1;
        // v3.3: the target clone is the parent of b IN THE TREE PRIOR (clone of
        // the node above b's MRCA), not the parentClone state node, which no
        // fixed-K operator keeps up to date. SplitCloneOperator only accepts
        // splits whose new clone has this parent, so the pair is reversible.
        int[] par = CloneGenealogy.parents(tree, cloneAssignment, timeOrigins, popSizeProportions, K);
        if (par == null) return Double.NEGATIVE_INFINITY;
        int k_a = par[k_b];
        if (k_a < 0) return Double.NEGATIVE_INFINITY;   // b is the founder
        // b must have no daughter clones of its own (a split creates a leaf clone)
        for (int j = 0; j < K; j++) if (par[j] == k_b) return Double.NEGATIVE_INFINITY;
        double Δ_b = scaledGrowthRates.getValue(k_b);
        double T_b = timeOrigins.getValue(k_b);
        double x_b = popSizeProportions.getValue(k_b);
        double x_a = popSizeProportions.getValue(k_a);
        if (Δ_b <= 0 || T_b <= 0 || x_b <= 0 || x_a <= 0) return Double.NEGATIVE_INFINITY;
        double T_b_phys = T_b * x_b;
        double x_a_new  = x_a + x_b;
        if (x_b < min_x || x_a < min_x) return Double.NEGATIVE_INFINITY;

        // Cells of b and of a (pre-merge)
        boolean[] inB = new boolean[N];
        int n_b = 0, n_a = 0;
        for (int i = 0; i < N; i++) {
            int ci = cloneAssignment.getValue(i);
            if (ci == k_b) { inB[i] = true; n_b++; }
            else if (ci == k_a) n_a++;
        }
        // ── Reversibility check: is there a branch whose leaf set equals b's
        //    cells, eligible in the merged state, containing T_b_phys? ────────
        boolean found = false;
        int n_merged = n_a + n_b;
        if (n_merged >= 2 * minCells && n_b >= minCells && n_a >= minCells) {
            for (int nodeIdx = tree.getLeafNodeCount(); nodeIdx < tree.getNodeCount() && !found; nodeIdx++) {
                Node n = tree.getNode(nodeIdx);
                if (n == null || n.getParent() == null) continue;
                int[] desc = leafDescendants[nodeIdx];
                if (desc == null) continue;
                int cnt = 0; boolean ok = true;
                for (int leaf : desc) {
                    if (leaf >= N) continue;
                    if (!inB[leaf]) { ok = false; break; }
                    cnt++;
                }
                if (!ok || cnt != n_b) continue;
                double lo = n.getHeight(), hi = n.getParent().getHeight();
                if (T_b_phys >= lo && T_b_phys <= hi && hi > lo) found = true;
            }
        }
        if (!found) return Double.NEGATIVE_INFINITY;

        // ── Merged state ──────────────────────────────────────────────────────
        for (int i = 0; i < N; i++)
            if (inB[i]) cloneAssignment.setValue(i, k_a);
        popSizeProportions.setValue(k_a, x_a_new);
        scaledGrowthRates.setValue(k_b, 0.0);
        timeOrigins.setValue(k_b, 0.0);
        popSizeProportions.setValue(k_b, 0.0);
        if (parentClone != null) parentClone.setValue(k_b, -1);
        activeK.setValue(K - 1);
        // v3.3: the reverse split rejects if it changes the parent of an existing
        // clone, so the merge must not change them either.
        if (K - 1 >= 2) {
            int[] parM = CloneGenealogy.parents(tree, cloneAssignment, timeOrigins, popSizeProportions, K - 1);
            if (parM == null) return Double.NEGATIVE_INFINITY;
            for (int j = 0; j < K - 1; j++) if (parM[j] != par[j]) return Double.NEGATIVE_INFINITY;
        }

        // ── Split weight W' in the merged state (as SplitCloneOperator) ───────
        int Km = K - 1;
        int[] sizes = new int[Km];
        boolean[][] masks = new boolean[Km][N];
        for (int i = 0; i < N; i++) {
            int ci = cloneAssignment.getValue(i);
            if (ci >= 0 && ci < Km) { sizes[ci]++; masks[ci][i] = true; }
        }
        double W = 0.0;
        for (int k = 0; k < Km; k++) {
            if (sizes[k] < 2 * minCells) continue;
            for (int nodeIdx = N; nodeIdx < tree.getNodeCount(); nodeIdx++) {
                Node n = tree.getNode(nodeIdx);
                if (n == null || n.getParent() == null) continue;
                int[] desc = leafDescendants[nodeIdx];
                if (desc == null) continue;
                int inClone = 0; boolean allIn = true;
                for (int leaf : desc) {
                    if (leaf < N && masks[k][leaf]) inClone++;
                    else if (leaf < N && !masks[k][leaf]) { allIn = false; break; }
                }
                if (!allIn || inClone < minCells) continue;
                if (sizes[k] - inClone < minCells) continue;
                double bl = n.getParent().getHeight() - n.getHeight();
                if (bl > 0) W += bl;
            }
        }
        if (W <= 0) return Double.NEGATIVE_INFINITY;
        double Δ_a = scaledGrowthRates.getValue(k_a);
        double logQSplit = -Math.log(W) - Math.log(x_a_new - 2 * min_x)
                         + Math.log(x_b) + logDeltaProposal(Δ_b, Δ_a);
        return logQSplit;
    }
}
