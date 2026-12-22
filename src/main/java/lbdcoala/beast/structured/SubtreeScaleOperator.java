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
 * SubtreeScaleOperator — Scale the internal branch lengths of the CHILD clone clade.
 *
 * Problem addressed
 * -----------------
 * After the CloneCladeRelocateOperator moves C1 to a nested position inside C2,
 * the C1 clade's internal branch lengths come from the UPGMA starting tree.
 * UPGMA trees have gradual (non-star-like) internal structure, giving Δ_C1 ≈ 28.
 * The true C1 clade should be STAR-LIKE (all coalescent events near T_C1 = 0.057),
 * giving Δ_C1 ≈ 97.
 *
 * This operator scales ALL internal node heights WITHIN the child (C1) clade by
 * a random factor s. Compression (s < 1) pushes all C1 coalescent events toward
 * the root (T_C1), making the clade more star-like and rewarding higher Δ_C1.
 * Expansion (s > 1) spreads the events out.
 *
 * The global tree scaler (treeScaler) can't do this selectively — it scales all
 * branches together, keeping the ratio coal_time/T_C1 constant. This operator
 * changes that ratio.
 *
 * Algorithm
 * ---------
 * 1. Identify child clone k (smallest T_phys = T_model × x_k).
 * 2. Find the MRCA of the child clone. If not monophyletic → return -Infinity.
 * 3. Collect all INTERNAL nodes within the child clade (excludes the C1 MRCA node
 *    itself if its parent branch would be affected — we DON'T scale the MRCA height).
 *    Actually we DO scale all 12 internal nodes including MRCA.
 * 4. Sample s = exp(scaleFactor × (U − 0.5)),  U ~ Uniform[0,1].
 * 5. Validity check: s × max_internal_height ≤ T_phys_child AND
 *                     s × MRCA_height ≤ parent_of_MRCA_height
 * 6. Scale: for each internal node n in clade: n.height ← s × n.height.
 *    Do NOT scale T_model (T stays fixed; gap between coal-times and T changes).
 * 7. Hastings ratio: log(s^n_scaled) = n_scaled × log(s).
 *    This is the standard log-scale proposal Jacobian for n simultaneous scalings.
 *
 * The key effect: s < 1 compresses internal branches → more star-like → higher Δ_C1
 * acceptable to the LBD density → chain can move toward Δ_C1 ≈ 97.
 */
@Description("Scale the internal branch lengths of the child clone clade to improve Δ_C1 mixing.")
public class SubtreeScaleOperator extends Operator {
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
    public final Input<Double> scaleFactorInput = new Input<>(
        "scaleFactor", "Size of log-scale move: s = exp(scaleFactor × (U-0.5)). "
        + "Default 0.5 gives s in [exp(-0.25), exp(0.25)] ≈ [0.78, 1.28].",
        0.5);
    private Tree             tree;
    private IntegerParameter activeK;
    private IntegerParameter cloneAssignment;
    private RealParameter    timeOrigins;
    private RealParameter    popSizeProportions;
    private double           scaleFactor;
    private int              maxNodeNr;
    private int[][]          leafDescendants;
    @Override
    public void initAndValidate() {
        tree               = treeInput.get();
        activeK            = activeKInput.get();
        cloneAssignment    = cloneAssignmentInput.get();
        timeOrigins        = timeOriginsInput.get();
        popSizeProportions = popSizeProportionsInput.get();
        scaleFactor        = scaleFactorInput.get();
        maxNodeNr = 0;
        for (int i = 0; i < tree.getNodeCount(); i++) {
            Node n = tree.getNode(i);
            if (n != null) maxNodeNr = Math.max(maxNodeNr, n.getNr());
        }
        leafDescendants = new int[maxNodeNr + 1][];
        buildLeafDescendantCache();
    }
    private void buildLeafDescendantCache() {
        if (leafDescendants == null || leafDescendants.length <= maxNodeNr)
            leafDescendants = new int[maxNodeNr + 1][];
        else
            Arrays.fill(leafDescendants, null);
        postOrderIterative(tree.getRoot());
    }
    private void postOrderIterative(Node root) {
        Deque<Node> s1 = new ArrayDeque<>(), s2 = new ArrayDeque<>();
        s1.push(root);
        while (!s1.isEmpty()) {
            Node n = s1.pop(); s2.push(n);
            if (!n.isLeaf()) for (Node c : n.getChildren()) s1.push(c);
        }
        while (!s2.isEmpty()) {
            Node n = s2.pop();
            int nr = n.getNr();
            if (nr >= leafDescendants.length) {
                leafDescendants = Arrays.copyOf(leafDescendants, nr + 1);
            }
            if (n.isLeaf()) {
                leafDescendants[nr] = new int[]{nr};
            } else {
                int tot = 0;
                List<int[]> cl = new ArrayList<>();
                for (Node c : n.getChildren()) {
                    int cnr = c.getNr();
                    int[] a = (cnr < leafDescendants.length) ? leafDescendants[cnr] : null;
                    if (a != null) { cl.add(a); tot += a.length; }
                }
                int[] m = new int[tot]; int pos = 0;
                for (int[] a : cl) { System.arraycopy(a, 0, m, pos, a.length); pos += a.length; }
                Arrays.sort(m);
                leafDescendants[nr] = m;
            }
        }
    }
    @Override
    public double proposal() {
        int K = activeK.getValue();
        if (K < 1) return Double.NEGATIVE_INFINITY;
        buildLeafDescendantCache();
        int N = tree.getLeafNodeCount();
        // ── 1. Identify child clone (smallest T_phys) ─────────────────────────
        int childClone = -1;
        double minTPhys = Double.MAX_VALUE;
        for (int k = 0; k < K; k++) {
            double T_phys = timeOrigins.getValue(k) * popSizeProportions.getValue(k);
            if (T_phys > 0 && T_phys < minTPhys) { minTPhys = T_phys; childClone = k; }
        }
        if (childClone < 0) return Double.NEGATIVE_INFINITY;
        // Build child mask
        boolean[] childMask = new boolean[N];
        int childSize = 0;
        for (int i = 0; i < N; i++) {
            if (cloneAssignment.getValue(i) == childClone) { childMask[i] = true; childSize++; }
        }
        if (childSize < 2) return Double.NEGATIVE_INFINITY;
        // ── 2. Find child MRCA (monophyletic required) ─────────────────────────
        Node childMRCA = null;
        for (int idx = 0; idx < tree.getNodeCount(); idx++) {
            Node n = tree.getNode(idx);
            if (n == null || n.isLeaf()) continue;
            int nr = n.getNr();
            if (nr >= leafDescendants.length || leafDescendants[nr] == null) continue;
            int[] desc = leafDescendants[nr];
            if (desc.length != childSize) continue;
            boolean allChild = true;
            for (int leaf : desc) { if (leaf < N && !childMask[leaf]) { allChild = false; break; } }
            if (allChild && (childMRCA == null || n.getHeight() > childMRCA.getHeight()))
                childMRCA = n;
        }
        if (childMRCA == null) return Double.NEGATIVE_INFINITY; // not monophyletic
        // ── 3. Collect all internal nodes in child clade ──────────────────────
        // Traversal from childMRCA downward (includes childMRCA itself).
        List<Node> internalNodes = new ArrayList<>();
        Deque<Node> stack = new ArrayDeque<>();
        stack.push(childMRCA);
        while (!stack.isEmpty()) {
            Node n = stack.pop();
            if (!n.isLeaf()) {
                internalNodes.add(n);
                for (Node c : n.getChildren()) stack.push(c);
            }
        }
        int nScaled = internalNodes.size(); // = childSize - 1 = 12 for 13 C1 cells
        if (nScaled == 0) return Double.NEGATIVE_INFINITY;
        // ── 4. Sample scale factor ─────────────────────────────────────────────
        double logS = scaleFactor * (Randomizer.nextDouble() - 0.5);
        double s    = Math.exp(logS);
        // ── 5. Validity checks ─────────────────────────────────────────────────
        // a) All scaled heights must be > 0
        if (s <= 0) return Double.NEGATIVE_INFINITY;
        // b) s × MRCA_height must be < parent.height (tree topology validity)
        Node mrcaParent = childMRCA.getParent();
        if (mrcaParent != null) {
            double maxAllowed = mrcaParent.getHeight();
            if (s * childMRCA.getHeight() >= maxAllowed) return Double.NEGATIVE_INFINITY;
        }
        // c) s × MRCA_height must be < T_phys_child (T_origin constraint)
        //    (T_origin must be above the clone's MRCA)
        double T_phys_child = timeOrigins.getValue(childClone) * popSizeProportions.getValue(childClone);
        if (s * childMRCA.getHeight() >= T_phys_child) return Double.NEGATIVE_INFINITY;
        // d) All internal node heights must remain > their highest-child height after scaling.
        //    Since we scale ALL internal nodes together, the relative proportions stay the same.
        //    h_parent_new = s * h_parent  >  s * h_child  = h_child_new  (since h_parent > h_child)
        //    Guaranteed! Scaling preserves ordering. Skip check.
        // ── 6. Apply scale to all internal nodes in child clade ───────────────
        for (Node n : internalNodes) {
            n.setHeight(s * n.getHeight());
        }
        // ── 7. Hastings ratio ──────────────────────────────────────────────────
        // Jacobian of simultaneous scaling of nScaled parameters.
        return nScaled * logS;
    }
}
