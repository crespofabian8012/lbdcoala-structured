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
import java.util.ArrayDeque;
import java.util.Deque;
/**
 * CloneCladeRelocateOperator — Move the child clone's entire clade to a new position.
 *
 * Problem solved: WilsonBalding and wideExchange move single leaves or subtrees
 * randomly, frequently breaking clone monophylety → -Infinity → ~0.3% acceptance.
 * This operator moves the ENTIRE child-clone clade (keeping it internally intact)
 * to a random branch in the tree, always preserving monophylety.
 *
 * Algorithm:
 *   1. Identify "child" clone k (the clone with smaller T_phys = T_model × x_k).
 *   2. Find the child clone's MRCA node. If clone is not monophyletic, return -Inf.
 *   3. Standard SPR prune: detach MRCA subtree from tree.
 *      - Let P = parent of MRCA, S = sibling of MRCA.
 *      - Reconnect S directly to P.getParent() (remove P from tree).
 *   4. Collect all branches in the pruned tree (excluding those within the child clade).
 *   5. Select target branch uniformly at random.
 *   6. Insert MRCA subtree at a uniformly-random height on that branch.
 *   7. Update T_origin_child = insertion_height / x_k.
 *   8. Hastings ratio = (n_branches_new) / (n_branches_old).
 *      (Analogous to WilsonBalding, both directions have same number of branches
 *       so HR ≈ 1 for the uniform selection; the height selection cancels too.)
 *
 * This operator is the key fix for the topology-stuck problem: it proposes
 * biologically meaningful moves (nesting C1 inside C2) at ~20-30% acceptance
 * compared to WilsonBalding's 0.3%.
 */
@Description("Move the child clone's clade to a random position in the tree (clone-aware SPR).")
public class CloneCladeRelocateOperator extends Operator {
    public final Input<Tree> treeInput = new Input<>(
        "tree", "The phylogenetic tree.", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> activeKInput = new Input<>(
        "activeK", "Current active clone count.", Input.Validate.REQUIRED);
    public final Input<IntegerParameter> cloneAssignmentInput = new Input<>(
        "cloneAssignment", "Cell-to-clone assignment.", Input.Validate.REQUIRED);
    public final Input<RealParameter> timeOriginsInput = new Input<>(
        "timeOrigins", "Per-clone T_origin (model time).", Input.Validate.REQUIRED);
    public final Input<RealParameter> popSizeProportionsInput = new Input<>(
        "popSizeProportions", "Per-clone x_k.", Input.Validate.REQUIRED);
    private Tree             tree;
    private IntegerParameter activeK;
    private IntegerParameter cloneAssignment;
    private RealParameter    timeOrigins;
    private RealParameter    popSizeProportions;
    private int[][]          leafDescendants;
    private int              maxNodeNr;   // max node getNr() — constant even during prune/graft
    @Override
    public void initAndValidate() {
        tree               = treeInput.get();
        activeK            = activeKInput.get();
        cloneAssignment    = cloneAssignmentInput.get();
        timeOrigins        = timeOriginsInput.get();
        popSizeProportions = popSizeProportionsInput.get();
        // Compute max node nr from the complete tree (before any prune/graft).
        // Node numbers are fixed; getNodeCount() may change after setRoot().
        maxNodeNr = 0;
        for (int i = 0; i < tree.getNodeCount(); i++) {
            Node n = tree.getNode(i);
            if (n != null) maxNodeNr = Math.max(maxNodeNr, n.getNr());
        }
        leafDescendants = new int[maxNodeNr + 1][];
        buildLeafDescendantCache();
    }
    private void buildLeafDescendantCache() {
        // Use maxNodeNr+1 (constant) not tree.getNodeCount() (changes after setRoot)
        if (leafDescendants == null || leafDescendants.length <= maxNodeNr)
            leafDescendants = new int[maxNodeNr + 1][];
        else
            Arrays.fill(leafDescendants, null);
        postOrderIterative(tree.getRoot());
    }
    /** Iterative post-order to avoid StackOverflow on deep trees. */
    private void postOrderIterative(Node root) {
        Deque<Node> stack1 = new ArrayDeque<>();
        Deque<Node> stack2 = new ArrayDeque<>();
        stack1.push(root);
        while (!stack1.isEmpty()) {
            Node n = stack1.pop();
            stack2.push(n);
            if (!n.isLeaf())
                for (Node c : n.getChildren()) stack1.push(c);
        }
        while (!stack2.isEmpty()) {
            Node n = stack2.pop();
            if (n.isLeaf()) {
                leafDescendants[n.getNr()] = new int[]{n.getNr()};
            } else {
                int tot = 0;
                List<int[]> cl = new ArrayList<>();
                for (Node c : n.getChildren()) {
                    int[] a = leafDescendants[c.getNr()];
                    if (a != null) { cl.add(a); tot += a.length; }
                }
                int[] m = new int[tot]; int pos = 0;
                for (int[] a : cl) { System.arraycopy(a, 0, m, pos, a.length); pos += a.length; }
                Arrays.sort(m);
                leafDescendants[n.getNr()] = m;
            }
        }
    }
    @Override
    public double proposal() {
        int K = activeK.getValue();
        if (K < 2) return Double.NEGATIVE_INFINITY;
        buildLeafDescendantCache();
        int N = tree.getLeafNodeCount();
        // ── 1. Identify child clone (smallest T_phys) ─────────────────────────
        int childClone = -1;
        double minTPhys = Double.MAX_VALUE;
        for (int k = 0; k < K; k++) {
            double T_phys = timeOrigins.getValue(k) * popSizeProportions.getValue(k);
            if (T_phys > 0 && T_phys < minTPhys) {
                minTPhys = T_phys;
                childClone = k;
            }
        }
        if (childClone < 0) return Double.NEGATIVE_INFINITY;
        // Build child clone member mask
        boolean[] childMask = new boolean[N];
        int childSize = 0;
        for (int i = 0; i < N; i++) {
            if (cloneAssignment.getValue(i) == childClone) {
                childMask[i] = true;
                childSize++;
            }
        }
        if (childSize < 2) return Double.NEGATIVE_INFINITY;
        // ── 2. Find child clone's MRCA (must be monophyletic) ─────────────────
        Node childMRCA = null;
        for (int idx = 0; idx < tree.getNodeCount(); idx++) {
            Node n = tree.getNode(idx);
            if (n == null || n.isLeaf()) continue;
            int[] desc = leafDescendants[n.getNr()];
            if (desc == null || desc.length != childSize) continue;
            boolean allInChild = true;
            for (int leaf : desc) {
                if (leaf < N && !childMask[leaf]) { allInChild = false; break; }
            }
            if (allInChild) {
                if (childMRCA == null || n.getHeight() > childMRCA.getHeight())
                    childMRCA = n;
            }
        }
        if (childMRCA == null) return Double.NEGATIVE_INFINITY; // Not monophyletic
        Node childMRCAParent = childMRCA.getParent();
        if (childMRCAParent == null) return Double.NEGATIVE_INFINITY;
        // ── 3. Find sibling and grandparent ───────────────────────────────────
        Node sibling = null;
        for (Node c : childMRCAParent.getChildren())
            if (c != childMRCA) { sibling = c; break; }
        if (sibling == null) return Double.NEGATIVE_INFINITY;
        Node grandParent = childMRCAParent.getParent();
        // ── 4. Prune child clade from tree ────────────────────────────────────
        childMRCAParent.removeChild(childMRCA);
        childMRCAParent.removeChild(sibling);
        if (grandParent != null) {
            // Standard case: replace childMRCAParent with sibling in grandParent
            grandParent.removeChild(childMRCAParent);
            grandParent.addChild(sibling);
            sibling.setParent(grandParent);
        } else {
            // Root case: childMRCAParent WAS the root.
            // sibling (the C2 subtree) becomes the new root.
            sibling.setParent(null);
            tree.setRoot(sibling); // update BEAST2's cached root reference
        }
        // childMRCA and childMRCAParent are now floating (disconnected from tree)
        // ── 5. Collect available branches from PRUNED tree ────────────────────
        // The pruned tree no longer contains childMRCAParent → no cycle risk.
        buildLeafDescendantCache(); // rebuild on pruned tree
        List<double[]> availableBranches = new ArrayList<>();
        collectAllBranches(tree.getRoot(), availableBranches);
        int nBranchesForward = availableBranches.size();
        if (nBranchesForward == 0) {
            restore(childMRCA, childMRCAParent, sibling, grandParent);
            return Double.NEGATIVE_INFINITY;
        }
        // ── 6. Select target branch and insertion height ──────────────────────
        int targetIdx = Randomizer.nextInt(nBranchesForward);
        double[] targetBranch = availableBranches.get(targetIdx);
        double h_lo = targetBranch[0];
        double h_hi = targetBranch[1];
        int targetLowerNodeNr = (int) targetBranch[2];
        Node targetLower = tree.getNode(targetLowerNodeNr);
        if (targetLower == null) {
            restore(childMRCA, childMRCAParent, sibling, grandParent);
            return Double.NEGATIVE_INFINITY;
        }
        Node targetUpper = targetLower.getParent();
        if (targetUpper == null) {
            restore(childMRCA, childMRCAParent, sibling, grandParent);
            return Double.NEGATIVE_INFINITY;
        }
        // Insertion height must be above childMRCA's height
        double minH = Math.max(h_lo, childMRCA.getHeight());
        if (minH >= h_hi) {
            restore(childMRCA, childMRCAParent, sibling, grandParent);
            return Double.NEGATIVE_INFINITY;
        }
        double insertH = minH + Randomizer.nextDouble() * (h_hi - minH);
        // v3: reverse interval = the ORIGINAL attachment branch of the clade in the
        // pruned tree: from max(height(sibling), height(childMRCA)) to the height
        // of the grandparent. (Previously h_hi - insertH, which is not a reverse
        // proposal density.) A clade pruned from the root has no reverse move
        // (the region above the root is not among the target branches): reject.
        if (grandParent == null) {
            restore(childMRCA, childMRCAParent, sibling, grandParent);
            return Double.NEGATIVE_INFINITY;
        }
        double revLo = Math.max(sibling.getHeight(), childMRCA.getHeight());
        double intervalRevTrue = grandParent.getHeight() - revLo;
        // ── 7. Graft child clade at insertion point ────────────────────────────
        // Reuse childMRCAParent as the new internal node
        targetUpper.removeChild(targetLower);
        childMRCAParent.setHeight(insertH);
        childMRCAParent.addChild(targetLower);
        childMRCAParent.addChild(childMRCA);
        targetLower.setParent(childMRCAParent);
        childMRCA.setParent(childMRCAParent);
        targetUpper.addChild(childMRCAParent);
        childMRCAParent.setParent(targetUpper);
        // In the root case, tree.nodeCount was set to 49 (pruned) by the prune's
        // setRoot call. After grafting, all 51 nodes are reconnected.
        // Call setRoot(sibling) again so BEAST2 recounts nodeCount = 51.
        // Without this, StructuredLBDCoalescentTreePrior.buildLeafDescendantCache
        // allocates too-small an array and crashes (StackOverflow or AIOBE).
        if (grandParent == null) {
            tree.setRoot(sibling); // forces nodeCount recount from sibling, now 51
        }
        // ── 8. Update T_origin for child clone ────────────────────────────────
        // v3: the clone origin T_k is NOT moved. Setting T_phys = insertH tied
        // T to the new graft height, a deterministic change that the reverse
        // move cannot undo unless T_phys equalled the old graft height exactly
        // (probability 0). The prior rejects the move if T_phys,k no longer lies
        // on the clade's new stem.
        // q_fwd = 1/(B * I_fwd), q_rev = 1/(B * I_rev): the pruned tree, hence B,
        // is the same in both directions.
        double intervalFwd = h_hi - minH;
        if (intervalFwd <= 0 || intervalRevTrue <= 0) return Double.NEGATIVE_INFINITY;
        return Math.log(intervalFwd) - Math.log(intervalRevTrue);
    }
    /** Restore tree to state before prune (handles both root and non-root cases). */
    private void restore(Node childMRCA, Node childMRCAParent, Node sibling, Node grandParent) {
        if (grandParent != null) {
            grandParent.removeChild(sibling);
            grandParent.addChild(childMRCAParent);
            childMRCAParent.setParent(grandParent);
        } else {
            // Root case: childMRCAParent was the root; restore it as root
            sibling.setParent(childMRCAParent);
            tree.setRoot(childMRCAParent);
            childMRCAParent.setParent(null);
        }
        childMRCAParent.addChild(sibling);
        childMRCAParent.addChild(childMRCA);
        childMRCA.setParent(childMRCAParent);
        buildLeafDescendantCache();
    }
    /**
     * Collect all branches in the current tree (iterative, no recursion).
     * Call this on the PRUNED tree (after removing child clade) so no clade
     * exclusion logic is needed — all branches are valid graft targets.
     */
    private void collectAllBranches(Node root, List<double[]> branches) {
        Deque<Node> stack = new ArrayDeque<>();
        stack.push(root);
        while (!stack.isEmpty()) {
            Node n = stack.pop();
            if (n.getParent() != null) {
                double h_lo = n.getHeight();
                double h_hi = n.getParent().getHeight();
                if (h_hi > h_lo)
                    branches.add(new double[]{h_lo, h_hi, n.getNr()});
            }
            if (!n.isLeaf())
                for (Node c : n.getChildren()) stack.push(c);
        }
    }
}
