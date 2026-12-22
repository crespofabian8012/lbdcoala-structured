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
 * MoveCloneOriginOperator - Fixed-K move: slide T_i to a neighbouring branch
 * ===========================================================================
 * Implements Move 4 from Crespo et al. (struct_coal_lbd.pdf): moves the time
 * of origin T_i of clone i to one of three NEIGHBOUR BRANCHES of the current
 * branch, selected proportionally to branch length.
 *
 * This is the KEY fixed-K operator that efficiently explores T positions on
 * the tree without changing K, x, or Δ. It resolves the convergence problem
 * where ScaleOperator is too slow to move T_i from a suboptimal initial value
 * to the optimal branch before the MergeClone operator fires.
 *
 * Algorithm
 * ---------
 * 1. For each active clone k: find the branch b(k) = (lower_node, upper_node)
 *    on which T_k_phys = T_k x x_k currently lies.
 *
 * 2. Select a clone k uniformly.
 *
 * 3. Find the THREE neighbour branches of b(k):
 *      L_up    = branch from upper_node to upper_node.parent (if exists)
 *      L_left  = branch from left_child(lower_node) to lower_node
 *      L_right = branch from right_child(lower_node) to lower_node
 *    (branches may not exist if at root or at leaf)
 *    Sum = L + L_up + L_left + L_right  (including current branch L)
 *
 * 4. Draw a random value in (0, Sum); select the corresponding branch L*.
 *
 * 5. Place new T*_phys uniformly on L*:
 *      T*_phys ~ Uniform[h_lower(L_new), h_upper(L_new)]
 *
 * 6. New T*_model = T*_phys / x_k  (same x_k, only T changes)
 *
 * 7. New cell assignments: all cells that are descendants of lower_node(L_new)
 *    (and in the current total clone group) → assigned to clone k.
 *
 * Hastings Ratio (eq. 20 in struct_coal_lbd.pdf):
 *   q(T given T_new) / q(T_new given T) = (L/L_n1) / (L_new/L_n2)
 *   where L_n1 = sum of neighbours of b(k), L_n2 = sum of neighbours of b_new(k)
 *   Since we include the current branch in the selection pool:
 *   L_n1 = total_weight(current)  (L + all neighbors of L)
 *   L_n2 = total_weight(new)      (L_new + all neighbors of L_new)
 *
 *   HR = (L_new/L_n2) / (L/L_n1)   [q_rev/q_fwd]
 *      = (L_new x L_n1) / (L x L_n2)
 *
 * References
 * ----------
 * Crespo et al. 2026 (struct_coal_lbd.pdf) - Move 4, eq. 20-21
 */
@Description("Fixed-K move: slide clone origin to a neighbouring branch (Move 4).")
public class MoveCloneOriginOperator extends Operator {
    public final Input<Tree> treeInput = new Input<>(
        "tree", "The phylogenetic tree.", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> activeKInput = new Input<>(
        "activeK", "Current active clone count.", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> cloneAssignmentInput = new Input<>(
        "cloneAssignment", "Cell-to-clone assignment vector.", Input.Validate.REQUIRED);
    public final Input<RealParameter> timeOriginsInput = new Input<>(
        "timeOrigins", "Per-clone T_origin in LBD model time.", Input.Validate.REQUIRED);
    public final Input<RealParameter> popSizeProportionsInput = new Input<>(
        "popSizeProportions", "Ne-scaling x_k.", Input.Validate.REQUIRED);
    private Tree             tree;
    private IntegerParameter activeK;
    private IntegerParameter cloneAssignment;
    private RealParameter    timeOrigins;
    private RealParameter    popSizeProportions;
    private int[][]          leafDescendants;
    @Override
    public void initAndValidate() {
        tree               = treeInput.get();
        activeK            = activeKInput.get();
        cloneAssignment    = cloneAssignmentInput.get();
        timeOrigins        = timeOriginsInput.get();
        popSizeProportions = popSizeProportionsInput.get();
        buildLeafDescendantCache();
    }
    private void buildLeafDescendantCache() {
        int n = tree.getNodeCount();
        leafDescendants = new int[n][];
        postOrder(tree.getRoot());
    }
    private int[] postOrder(Node node) {
        if (node.isLeaf()) {
            int[] s = {node.getNr()}; leafDescendants[node.getNr()] = s; return s;
        }
        List<int[]> cl = new ArrayList<>(); int tot = 0;
        for (Node c : node.getChildren()) { int[] a = postOrder(c); cl.add(a); tot += a.length; }
        int[] m = new int[tot]; int pos = 0;
        for (int[] a : cl) { System.arraycopy(a, 0, m, pos, a.length); pos += a.length; }
        Arrays.sort(m);
        leafDescendants[node.getNr()] = m;
        return m;
    }
    // ── helpers (v2) ──────────────────────────────────────────────────────────
    /** MRCA of the cells assigned to clone k under assignment z (null if none). */
    private Node cloneMRCA(int[] z, int k) {
        int N = z.length, size = 0;
        for (int v : z) if (v == k) size++;
        if (size == 0) return null;
        Node best = null;
        for (int idx = 0; idx < tree.getNodeCount(); idx++) {
            Node n = tree.getNode(idx);
            int[] desc = leafDescendants[n.getNr()];
            int c = 0;
            for (int leaf : desc) if (leaf < N && z[leaf] == k) c++;
            if (c == size && (best == null || n.getHeight() < best.getHeight())) best = n;
        }
        return best;
    }

    /** Lower node of the branch on clone k's ancestral path that contains T_phys. */
    private Node locateBranch(int[] z, int k, double T_phys) {
        Node n = cloneMRCA(z, k);
        if (n == null || T_phys < n.getHeight()) return null;
        while (n.getParent() != null) {
            if (T_phys >= n.getHeight() && T_phys < n.getParent().getHeight()) return n;
            n = n.getParent();
        }
        return null;                         // above the root
    }

    /** Branches (given by their lower node) neighbouring the branch above 'lower'. */
    private List<Node> neighbours(Node lower) {
        List<Node> out = new ArrayList<>();
        out.add(lower);
        Node up = lower.getParent();
        if (up != null && up.getParent() != null) out.add(up);
        if (!lower.isLeaf())
            for (Node c : lower.getChildren())
                if (lower.getHeight() > c.getHeight()) out.add(c);
        return out;
    }

    /** Deterministic reassignment used by the move (same rule as before). */
    private int[] reassign(int[] z, int k, Node oldLower, Node newLower, int K) {
        int N = z.length;
        int[] out = z.clone();
        if (K <= 1) return out;
        boolean[] inOld = new boolean[N], inNew = new boolean[N];
        for (int leaf : leafDescendants[oldLower.getNr()]) if (leaf < N) inOld[leaf] = true;
        for (int leaf : leafDescendants[newLower.getNr()]) if (leaf < N) inNew[leaf] = true;
        int parentClone = -1; double maxT = 0.0;
        for (int j = 0; j < K; j++) {
            if (j == k) continue;
            double Tj = timeOrigins.getValue(j) * popSizeProportions.getValue(j);
            if (Tj > maxT) { maxT = Tj; parentClone = j; }
        }
        if (parentClone < 0) parentClone = (k == 0) ? 1 : 0;
        for (int i = 0; i < N; i++) {
            if (inNew[i] && z[i] != k) out[i] = k;
            if (inOld[i] && !inNew[i] && z[i] == k) out[i] = parentClone;
        }
        return out;
    }

    @Override
    public double proposal() {
        // FIX (v2):
        //  * The current branch is located on the ancestral path of clone k's MRCA.
        //    (Before, the first branch in node-index order spanning T_phys was used;
        //    several lineages span any given height, so the branch was arbitrary
        //    and the Hastings ratio did not correspond to the actual move.)
        //  * The cell reassignment is deterministic; the move is proposed only if
        //    the reverse move (same rule, from the new state) restores the old
        //    assignment and finds the same branch, so every accepted move has its
        //    exact reverse. Otherwise it is rejected.
        //  * All checks are done before the state is modified.
        int K = activeK.getValue();
        int N = cloneAssignment.getDimension();
        if (K < 1) return Double.NEGATIVE_INFINITY;
        buildLeafDescendantCache();

        int k = Randomizer.nextInt(K);
        double x_k = popSizeProportions.getValue(k);
        double T_k = timeOrigins.getValue(k);
        if (x_k <= 0 || T_k <= 0) return Double.NEGATIVE_INFINITY;
        double T_k_phys = T_k * x_k;

        int[] zOld = new int[N];
        for (int i = 0; i < N; i++) zOld[i] = cloneAssignment.getValue(i);

        Node curLower = locateBranch(zOld, k, T_k_phys);
        if (curLower == null) return Double.NEGATIVE_INFINITY;

        List<Node> nb = neighbours(curLower);
        double L_n1 = 0.0;
        for (Node b : nb) L_n1 += b.getParent().getHeight() - b.getHeight();
        if (L_n1 <= 0) return Double.NEGATIVE_INFINITY;

        // Target branch ∝ length, new T_phys uniform on it
        double r = Randomizer.nextDouble() * L_n1, cum = 0.0;
        Node newLower = nb.get(nb.size() - 1);
        for (Node b : nb) {
            cum += b.getParent().getHeight() - b.getHeight();
            if (r <= cum) { newLower = b; break; }
        }
        double h_lo = newLower.getHeight(), h_hi = newLower.getParent().getHeight();
        double T_new_phys = h_lo + Randomizer.nextDouble() * (h_hi - h_lo);
        double T_new_model = T_new_phys / x_k;
        if (!(T_new_model > 0) || !Double.isFinite(T_new_model)) return Double.NEGATIVE_INFINITY;

        int[] zNew = (newLower == curLower) ? zOld.clone()
                                            : reassign(zOld, k, curLower, newLower, K);

        // Reversibility checks
        Node backLower = locateBranch(zNew, k, T_new_phys);
        if (backLower != newLower) return Double.NEGATIVE_INFINITY;
        if (newLower != curLower) {
            int[] zBack = reassign(zNew, k, newLower, curLower, K);
            if (!Arrays.equals(zBack, zOld)) return Double.NEGATIVE_INFINITY;
        }
        List<Node> nb2 = neighbours(newLower);
        if (!nb2.contains(curLower)) return Double.NEGATIVE_INFINITY;
        double L_n2 = 0.0;
        for (Node b : nb2) L_n2 += b.getParent().getHeight() - b.getHeight();
        if (L_n2 <= 0) return Double.NEGATIVE_INFINITY;

        // Apply
        for (int i = 0; i < N; i++)
            if (zNew[i] != zOld[i]) cloneAssignment.setValue(i, zNew[i]);
        timeOrigins.setValue(k, T_new_model);

        // q_fwd = 1/L_n1, q_rev = 1/L_n2 (x_k unchanged: the T_model Jacobian cancels)
        return Math.log(L_n1) - Math.log(L_n2);
    }
}
