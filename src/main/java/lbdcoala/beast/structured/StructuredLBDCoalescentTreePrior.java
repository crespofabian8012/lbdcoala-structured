package lbdcoala.beast.structured;
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.inference.Distribution;
import beast.base.inference.State;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.inference.parameter.RealParameter;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import java.util.*;
/**
 * StructuredLBDCoalescentTreePrior
 * =================================
 * BEAST2 tree prior for the STRUCTURED Limit Birth-Death (LBD) coalescent
 * with K subpopulations (tumour clones).
 *
 * Time-scale model (matching Stan N-population model)
 * ---------------------------------------------------
 * Each clone k has its own LBD model time axis [0, T_model_k], and there is a
 * SHARED physical time axis (the BEAST2 tree's time unit, matching CellPhy output).
 *
 *   t_physical = t_model_k × x_k        (conversion formula)
 *   T_phys_k   = T_model_k × x_k
 *
 * where x_k = popSizeProportions[k] is the per-clone Ne-scaling factor
 * (K-dimensional simplex, Σ x_k = 1). Corresponds to pop_sizes_proportion in
 * the Stan N-population model.
 *
 * LBD coalescent log-density for clone k
 * ----------------------------------------
 * Given the BEAST2 tree (physical time = CellPhy branch-length units):
 *
 *   1. Extract the n_k−1 coalescent event heights for clone k's subtree
 *      by post-order traversal of the ML tree (fixed topology from CellPhy).
 *   2. Convert to model time: t_model[j] = t_phys[j] / x_k
 *   3. Evaluate the LBD log-density (Crespo et al. 2021, Eq. 2):
 *
 *      log p = Σ_j [ log C(n_j,2) + log λ(t_j | Δ_k, T_model_k)
 *                    − C(n_j,2) × (Λ(t_j) − Λ(t_{j-1})) ]
 *
 *      where λ(t) = dΛ/dt is the LBD instantaneous rate and
 *      Λ(t) = (1/(x_k × K)) × log((a e^{Δt}+b) / (1−e^{−Δ(T−t)}))
 *      with a,b defined by (Δ, T_model_k).
 *
 * CellPhy integration
 * --------------------
 * The tree topology is fixed from CellPhy's ML tree (newick file).
 * Load it in the BEAST XML using BEAST2's built-in TreeParser:
 *   <tree id="tree" spec="beast.util.TreeParser"
 *         fileName="cellphy.bestTree" adjustTipHeights="false"/>
 * Then disable topology operators and run only:
 *   - ScaleOperator on branch lengths (rates the physical time scale)
 *   - GibbsCloneAssignmentOperator (resample cell assignments)
 *   - SplitCloneOperator / MergeCloneOperator (RJMCMC K)
 *   - ScaleOperator on deltaParams, TParams, xParams per clone
 *
 * Model parameters
 * ----------------
 *   Δ_k     scaledGrowthRates[k]   — LBD growth rate (model time)
 *   T_k     timeOrigins[k]          — clone origin in LBD MODEL time
 *   x_k     popSizeProportions[k]   — Ne-scaling, physical = model × x_k
 *   K_approx = 0.8 (shared LBD approximation constant)
 *
 * References
 * ----------
 * Crespo, Posada & Wiuf (2021) Theor. Pop. Biol.
 * Green (1995) Biometrika — Reversible jump MCMC
 * Stan N-population model (this project) — time-scale derivation
 */
@Description("Structured LBD coalescent tree prior for K tumour subpopulations "
    + "with topology from CellPhy ML tree and per-clone time-scale")
public class StructuredLBDCoalescentTreePrior extends Distribution {
    // ── Inputs ────────────────────────────────────────────────────────────────
    public final Input<Tree> treeInput = new Input<>(
        "tree", "The phylogenetic tree (CellPhy ML topology)", Validate.REQUIRED);
    public final Input<IntegerParameter> cloneAssignmentInput = new Input<>(
        "cloneAssignment",
        "Integer vector z_i ∈ {0,...,K-1}: clone assignment for each leaf",
        Validate.REQUIRED);
    public final Input<RealParameter> scaledGrowthRatesInput = new Input<>(
        "scaledGrowthRates",
        "Δ = (Δ_1,...,Δ_K): LBD growth rates in MODEL time units",
        Validate.REQUIRED);
    public final Input<RealParameter> timeOriginsInput = new Input<>(
        "timeOrigins",
        "T = (T_1,...,T_K): clone origin times in LBD MODEL time",
        Validate.REQUIRED);
    public final Input<RealParameter> popSizeProportionsInput = new Input<>(
        "popSizeProportions",
        "x = (x_1,...,x_K) simplex: t_physical = t_model × x_k. "
        + "Stan equivalent: pop_sizes_proportion.",
        Validate.REQUIRED);
    public final Input<Double> K_approxInput = new Input<>(
        "K_approx", "LBD approximation parameter K (default 0.8)", 0.8);
    public final Input<Double> deltaMinInput = new Input<>(
        "deltaMin",
        "Lower bound of every clone's Delta_k (default 0.5, the value used for the "
        + "simulation study). Lower it (e.g. 0.001, as in the one-population lbdcoala "
        + "model) for slowly growing populations; use the same value in "
        + "ActiveClonePrior and XkTmodelDeltaOperator.", 0.5);
    /**
     * Shared effective population size theta — ONE scalar for ALL clones.
     *
     * In BEAST2's LBD density: Λ(t) = (1/(theta×K)) × log(...)
     * In Stan's density:       Λ(t) = (2/K) × log(...)  (evaluated in model time, no theta)
     *
     * These are consistent when the BirthDeathCoalescentTreePrior is used for each
     * clone's T_k prior, because that prior contains −2·log(1−e^{−ΔT}) which exactly
     * cancels the normalization difference between BEAST2's h (normalized at t=0) and
     * Stan's h (unnormalized).
     *
     * Relationship to Stan/Snyder theta:
     *   theta_BEAST2 = theta_Stan / 2
     * because Stan uses H_Stan = (1−e^{−ΔT})² × h_BEAST2 (unnormalized).
     *
     * In practice: if Snyder K=2 estimates theta_Snyder ≈ 1.0, set theta_BEAST2 = 0.5.
     * If running without the BirthDeathCoalescentTreePrior, use theta_BEAST2 = theta_Stan/2.
     */
    public final Input<RealParameter> sharedThetaInput = new Input<>(
        "theta",
        "Shared effective population size theta (= popSize in LimitBirthDeathApproximation). "
        + "ONE scalar for all K clones — matches Stan's single theta parameter. "
        + "Use theta_BEAST2 = theta_Snyder/2 when initialising from Snyder MAP estimates.",
        Validate.REQUIRED);
    public final Input<IntegerParameter> activeKInput = new Input<>(
        "activeK",
        "Number of active clones (≤ dimension of scaledGrowthRates). "
        + "Used for RJMCMC variable-K: slots {0,...,activeK-1} are live; "
        + "inactive slots have Δ=0, T=0, x=0 sentinels. "
        + "Shared with SplitCloneOperator and MergeCloneOperator.",
        (IntegerParameter) null);
    // ── Internal state ────────────────────────────────────────────────────────
    private Tree tree;
    private IntegerParameter cloneAssignment;
    private RealParameter    scaledGrowthRates;
    private double           deltaMin = 0.5;
    private RealParameter    timeOrigins;
    private RealParameter    popSizeProportions;
    private RealParameter    sharedTheta;     // ONE theta shared across all K clones
    private double           K_approx;
    // Cached per-node leaf-descendant sets for O(n) traversal
    // Key = node index (getNr()), Value = sorted int[] of leaf indices below
    private int[][] leafDescendants;   // re-built when tree topology changes
    // ── Initialisation ────────────────────────────────────────────────────────
    @Override
    public void initAndValidate() {
        tree               = treeInput.get();
        cloneAssignment    = cloneAssignmentInput.get();
        scaledGrowthRates  = scaledGrowthRatesInput.get();
        timeOrigins        = timeOriginsInput.get();
        popSizeProportions = popSizeProportionsInput.get();
        sharedTheta        = sharedThetaInput.get();
        K_approx           = K_approxInput.get();
        deltaMin           = deltaMinInput.get();
        if (!(deltaMin > 0))
            throw new IllegalArgumentException("deltaMin must be > 0 (got " + deltaMin + ")");
        int K = activeK();
        if (timeOrigins.getDimension() < K)
            throw new IllegalArgumentException("timeOrigins dimension must be ≥ activeK");
        if (popSizeProportions.getDimension() < K)
            throw new IllegalArgumentException("popSizeProportions dimension must be ≥ activeK");
        // Soft check: TreeParser may not be fully initialised when this runs.
        // Dimension mismatch will be caught at runtime in calculateLogP().
        int leafCount = tree.getLeafNodeCount();
        if (leafCount > 0 && cloneAssignment.getDimension() != leafCount) {
        }
    }
    /** Returns the number of currently active clones. */
    private int activeK() {
        if (activeKInput.get() != null) return activeKInput.get().getValue();
        return scaledGrowthRates.getDimension();
    }
    // ── Log density computation ───────────────────────────────────────────────
    @Override
    public double calculateLogP() {
        // MUST set logP field before returning — BEAST2's getLogP() reads the field,
        // not the return value. Early returns in calculateLogPInternal() that skip
        // the "logP = ..." assignment leave logP as NaN (uninitialized).
        try {
            logP = calculateLogPInternal();
        } catch (Exception e) {
            e.printStackTrace(System.err);
            logP = Double.NEGATIVE_INFINITY;
        }
        return logP;
    }
    private double calculateLogPInternal() {
        int K = activeK();
        int N = tree.getLeafNodeCount();
        // Rebuild leaf-descendant cache if topology may have changed
        buildLeafDescendantCache();
        // 1. Collect per-clone leaf sets from cloneAssignment
        @SuppressWarnings("unchecked")
        List<Integer>[] cloneMembers = new List[K];
        for (int k = 0; k < K; k++)
            cloneMembers[k] = new ArrayList<>();
        for (int i = 0; i < N; i++) {
            int k = cloneAssignment.getValue(i);
            if (k < 0 || k >= K) { logP = Double.NEGATIVE_INFINITY; return logP; }
            cloneMembers[k].add(i);
        }
        // 2. Sum LBD log-likelihood across clones
        // Topology rule (Crespo et al. 2026, S8.1):
        //   - YOUNGEST clone (smallest T_phys): strictly MONOPHYLETIC — all its cells
        //     form a clade and no other cells are nested within.
        //   - ALL OTHER clones: potentially PARAPHYLETIC — they may be ancestors of
        //     the youngest clone, so their cells can have the youngest clone's clade
        //     nested inside them.
        // This is the fundamental biological constraint: in clonal evolution,
        // the most recently derived subclone is always a monophyletic clade,
        // while founder populations are paraphyletic once they give rise to subclones.
        double treeRootHeight = tree.getRoot().getHeight();
        double MAX_TREE_MULT = 10.0;
        // Identify youngest clone (smallest T_phys = T_model × x_k)
        int youngestClone = 0;
        double minTPhys = Double.MAX_VALUE;
        double maxTPhys = 0.0;
        for (int k = 0; k < K; k++) {
            double x_k_tmp = popSizeProportions.getValue(k);
            double T_k_tmp = timeOrigins.getValue(k);
            if (x_k_tmp > 0 && T_k_tmp > 0) {
                double Tphys = T_k_tmp * x_k_tmp;
                if (Tphys < minTPhys) { minTPhys = Tphys; youngestClone = k; }
                if (Tphys > maxTPhys) maxTPhys = Tphys;
            }
        }
        // ── Tree root height guard ────────────────────────────────────────────
        // In the sibling topology (C1 and C2 at root, not nested), the tree root
        // node is excluded from paraphyletic coal-time collection (desc.length >= N),
        // so an unbounded root height is not caught by the coal-time validity check.
        // WilsonBalding / SubtreeSlide can drive the root height to 10^18-10^19,
        // which causes GT16+BEAGLE to overflow to a POSITIVE log-likelihood → crash.
        //
        // Guard: if tree root >> max(T_phys_k), the topology is unphysical.
        // The root must be a coalescent event somewhere in the sample's history;
        // physically it cannot predate all clone origins by more than MAX_TREE_MULT×.
        if (maxTPhys > 0 && treeRootHeight > maxTPhys * MAX_TREE_MULT) {
            logP = Double.NEGATIVE_INFINITY; return logP;
        }
        // ── Theta bounds guard ────────────────────────────────────────────────
        // When theta is very large (e.g. >50): logInstantRate = -log(theta) - logH
        // With logH small negative (≈-6 for t near T), -log(theta) dominates and
        // each of n-1 coal events contributes +|log(theta)| to logP, making
        // logP ≫ 0 → "positive infinite posterior" crash.
        // When theta is very small (<0.01): -log(theta) ≫ 0 → same overflow path.
        // The prior on theta (Exp(mean=0.5)) does not prevent these extremes quickly.
        double theta_check = sharedTheta.getValue();
        if (theta_check < 0.01 || theta_check > 50.0) {
            logP = Double.NEGATIVE_INFINITY; return logP;
        }
        // ── v2: genealogy-consistent event assignment ─────────────────────────
        // Clones are ordered by physical origin T_phys,k = T_k x_k (older = larger).
        // Every internal node is a coalescent event of the OLDEST clone among its
        // descendant cells. A younger clone j enters the coalescent of its parent
        // clone as ONE extra lineage at T_phys,j, on the branch above its MRCA
        // (this is how the simulator builds the tree). Hence clone k has
        //   n_k + (number of clones entering k) - 1  events,
        // including the root for the oldest clone. The previous rule (>= 2 own
        // cells below a node, root excluded) dropped the root and the node at
        // which a younger clade joins a single founder lineage, so the root
        // height was unconstrained by the prior and drifted upwards.
        double[] Tphys = new double[K];
        for (int k = 0; k < K; k++) {
            double d = scaledGrowthRates.getValue(k), T = timeOrigins.getValue(k),
                   x = popSizeProportions.getValue(k);
            if (!(d > 0) || !(T > 0) || !(x > 0)) { logP = Double.NEGATIVE_INFINITY; return logP; }
            if (d < deltaMin || d * T > 650.0) { logP = Double.NEGATIVE_INFINITY; return logP; }
            if (cloneMembers[k].isEmpty()) { logP = Double.NEGATIVE_INFINITY; return logP; }
            Tphys[k] = T * x;
        }
        // v3.3: node-to-clone rule that covers every genealogy of the model.
        // A lineage at height t belongs to the oldest clone among its descendant
        // cells IF that clone still exists at t (T_phys > t). Otherwise all its
        // descendant clones have already emigrated: the lineage belongs to the
        // clone it migrated into, which is the clone of the next node above
        // (the lineage cannot change clone before its next coalescence, because
        // every clone contains sampled cells). v3 used the first rule only, so
        // for K >= 3 a genealogy in which two immigrant lineages coalesce before
        // meeting a parent-clone cell had density 0 (the prior did not integrate
        // to 1 for K >= 3 and P(K = 3, 4) was too small in the prior-only check).
        int[] par0 = CloneGenealogy.parents(tree, cloneAssignment, timeOrigins, popSizeProportions, K);
        if (par0 == null) { logP = Double.NEGATIVE_INFINITY; return logP; }
        int[] nodeClone = CloneGenealogy.lastNodeClone();
        int nNodes = tree.getNodeCount();
        int oldest = 0;
        for (int k = 1; k < K; k++) if (Tphys[k] > Tphys[oldest]) oldest = k;
        if (tree.getRoot().getHeight() >= Tphys[oldest]) { logP = Double.NEGATIVE_INFINITY; return logP; }

        int[] parentOf = par0;
        @SuppressWarnings("unchecked")
        List<Double>[] events = new List[K];
        @SuppressWarnings("unchecked")
        List<Double>[] immig = new List[K];
        for (int k = 0; k < K; k++) { events[k] = new ArrayList<>(); immig[k] = new ArrayList<>(); }
        for (int idx = 0; idx < nNodes; idx++) {
            Node nd = tree.getNode(idx);
            if (!nd.isLeaf()) events[nodeClone[nd.getNr()]].add(nd.getHeight());
        }
        for (int j = 0; j < K; j++) {
            if (j == oldest) continue;
            int parent = parentOf[j];
            if (parent < 0 || parent == j || Tphys[parent] <= Tphys[j]) { logP = Double.NEGATIVE_INFINITY; return logP; }
            immig[parent].add(Tphys[j]);
        }
        // v2: sampling model for the cell labels. Each sampled cell belongs to
        // clone k with probability x_k (clone share of the population), so
        //   p(z | x) = prod_k x_k^{n_k}.
        // Without a prior on z, every way of splitting the cells counted equally
        // and the number of possible splits made larger K more probable. With
        // x ~ Dirichlet(1) this gives a Dirichlet-multinomial prior on clone
        // sizes, matching the simulator (x ~ Dirichlet(n_1, ..., n_K)).
        double logPtotal = 0.0;
        for (int k = 0; k < K; k++)
            logPtotal += cloneMembers[k].size() * Math.log(popSizeProportions.getValue(k));
        // v3.2: K counts the clones REPRESENTED in the sample, so every active
        // clone must have >= 1 cell (states with an empty clone have density 0).
        // Condition the multinomial on that event, so that p(z | x, K) sums to 1:
        //   P(all K clones sampled | x) = sum_{S subset of clones} (-1)^|S| (1 - x_S)^N
        // (inclusion-exclusion). Without it, the empty-clone exclusion acted as an
        // extra, K-dependent penalty (about 0.91, 0.75 and 0.55 for K = 2, 3, 4
        // with N = 22 cells under x ~ Dirichlet(1)).
        {
            double pAll = 0.0;
            for (int mask = 0; mask < (1 << K); mask++) {
                double xs = 0.0;
                for (int k = 0; k < K; k++) if ((mask & (1 << k)) != 0) xs += popSizeProportions.getValue(k);
                double term = Math.pow(Math.max(0.0, 1.0 - xs), N);
                pAll += (Integer.bitCount(mask) % 2 == 0) ? term : -term;
            }
            if (!(pAll > 0)) { logP = Double.NEGATIVE_INFINITY; return logP; }
            logPtotal -= Math.log(pAll);
        }

        // v3 (InferenceModel, Section 5, eqs. 36-37): probability that clone j
        // originated in its parent p, proportional to the parent's size at the
        // origin time, among all clones older than j:
        //   P_jp = x_p h(T_phys,j / x_p; T_p, Delta_p)
        //          / sum_{l older than j} x_l h(T_phys,j / x_l; T_l, Delta_l).
        // It equals 1 for K = 2 (one possible parent).
        for (int j = 0; j < K; j++) {
            int p = parentOf[j];
            if (p < 0) continue;
            double num = Double.NEGATIVE_INFINITY, den = Double.NEGATIVE_INFINITY;
            for (int l = 0; l < K; l++) {
                if (l == j || Tphys[l] <= Tphys[j]) continue;
                double xl = popSizeProportions.getValue(l);
                double lw = Math.log(xl) + logH(Tphys[j] / xl, timeOrigins.getValue(l),
                                                scaledGrowthRates.getValue(l));
                if (!Double.isFinite(lw)) continue;
                den = (den == Double.NEGATIVE_INFINITY) ? lw
                      : Math.max(den, lw) + Math.log1p(Math.exp(-Math.abs(den - lw)));
                if (l == p) num = lw;
            }
            if (!Double.isFinite(num) || !Double.isFinite(den)) { logP = Double.NEGATIVE_INFINITY; return logP; }
            logPtotal += num - den;
        }
        for (int k = 0; k < K; k++) {
            int nk = cloneMembers[k].size(), m = immig[k].size();
            if (events[k].size() != nk + m - 1) { logP = Double.NEGATIVE_INFINITY; return logP; }
            double x = popSizeProportions.getValue(k);
            double lk = lbdDensitySchedule(events[k], immig[k], nk, x,
                                           scaledGrowthRates.getValue(k), timeOrigins.getValue(k));
            if (!Double.isFinite(lk)) { logP = Double.NEGATIVE_INFINITY; return logP; }
            logPtotal += lk;
        }
        logP = logPtotal;
        return logP;
    }

    /** MRCA of a set of leaves (null if empty). */
    private Node mrcaOf(List<Integer> leaves) {
        if (leaves.isEmpty()) return null;
        int N = tree.getLeafNodeCount();
        boolean[] in = new boolean[N];
        for (int l : leaves) in[l] = true;
        Node best = null;
        for (int idx = 0; idx < tree.getNodeCount(); idx++) {
            Node nd = tree.getNode(idx);
            int c = 0;
            for (int leaf : leafDescendants[nd.getNr()]) if (leaf < N && in[leaf]) c++;
            if (c == leaves.size() && (best == null || nd.getHeight() < best.getHeight())) best = nd;
        }
        return best;
    }

    /**
     * LBD density of one clone's events (physical times) with lineages entering
     * at the given physical times, in the clone's model time u = t / x:
     *   prod_events lambda(u_e) * exp(-sum_intervals C(alive,2) * [Lambda(b) - Lambda(a)])
     * times the Jacobian x^-(#events). The rate of a specific pair is lambda,
     * so no C(alive,2) factor appears for the event itself (density of a
     * labelled, ranked tree; the previous version added log C(k,2) per event,
     * which depends on how cells are split into clones and so biased K).
     */
    private double lbdDensitySchedule(List<Double> evPhys, List<Double> inPhys, int nOwn,
                                      double x, double delta, double T_model) {
        double theta = sharedTheta.getValue();
        int nE = evPhys.size(), nI = inPhys.size();
        double[] tt = new double[nE + nI];
        boolean[] isEv = new boolean[nE + nI];
        for (int i = 0; i < nE; i++) { tt[i] = evPhys.get(i) / x; isEv[i] = true; }
        for (int i = 0; i < nI; i++) { tt[nE + i] = inPhys.get(i) / x; isEv[nE + i] = false; }
        Integer[] ord = new Integer[tt.length];
        for (int i = 0; i < ord.length; i++) ord[i] = i;
        java.util.Arrays.sort(ord, (p, q) -> Double.compare(tt[p], tt[q]));
        double logPk = 0.0, uPrev = 0.0;
        int alive = nOwn;
        for (int idx : ord) {
            double u = tt[idx];
            if (u >= T_model) return Double.NEGATIVE_INFINITY;
            if (alive >= 2) {
                double dL = lbdIntensityIntegral(uPrev, u, delta, T_model, theta);
                if (!Double.isFinite(dL) || dL < 0) return Double.NEGATIVE_INFINITY;
                logPk -= alive * (alive - 1) / 2.0 * dL;
            }
            if (isEv[idx]) {
                if (alive < 2) return Double.NEGATIVE_INFINITY;
                double logRate = -Math.log(theta) - logH(u, T_model, delta);
                if (!Double.isFinite(logRate)) return Double.NEGATIVE_INFINITY;
                logPk += logRate;
                alive--;
            } else {
                alive++;
            }
            uPrev = u;
        }
        if (alive != 1) return Double.NEGATIVE_INFINITY;
        return logPk - nE * Math.log(x);
    }
    // ── Subtree extraction ────────────────────────────────────────────────────
    /**
     * Build the leaf-descendant cache: for each node (by getNr()),
     * store the sorted array of leaf-node indices below it.
     * Uses post-order traversal → O(n²) space worst case, O(n) amortised.
     */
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
        // Collect from all children
        List<int[]> childLeaves = new ArrayList<>();
        int total = 0;
        for (Node child : node.getChildren()) {
            int[] cl = postOrderFillLeaves(child);
            childLeaves.add(cl);
            total += cl.length;
        }
        // Merge and sort
        int[] merged = new int[total];
        int pos = 0;
        for (int[] cl : childLeaves) {
            System.arraycopy(cl, 0, merged, pos, cl.length);
            pos += cl.length;
        }
        Arrays.sort(merged);
        leafDescendants[node.getNr()] = merged;
        return merged;
    }
    /**
     * Check whether the leaf-descendant array of 'node' is a subset of
     * the boolean memberMask (indexed by leaf number 0..n-1).
     */
    private boolean isSubset(int[] sortedLeaves, boolean[] memberMask) {
        for (int leaf : sortedLeaves) {
            if (leaf < memberMask.length && !memberMask[leaf]) return false;
        }
        return true;
    }
    // ── LBD log-density computation ───────────────────────────────────────────
    /**
     * Compute the LBD coalescent log-density for a single clone.
     *
     * Algorithm:
     *   1. Build boolean mask of clone-k leaf indices.
     *   2. Post-order traversal: collect heights of internal nodes whose entire
     *      leaf-descendant set is within clone k AND which is NOT entirely within
     *      a deeper all-clone-k subtree (avoids double-counting).
     *      Equivalently: a node is a clone-k coalescent event if ALL its
     *      descendants are in clone k AND at least ONE child has ≥ 2 leaves
     *      in clone k (i.e., it is a "new" merge within the clone).
     *   3. Should yield exactly n_k − 1 events for a monophyletic clone.
     *      For a polyphyletic clone, returns −∞ (invalid configuration).
     *   4. Convert physical heights to model time: t_model = t_phys / x_k.
     *   5. Evaluate LBD density via lbdDensity().
     *
     * @param members    leaf indices assigned to this clone (0-based)
     * @param delta      Δ_k in LBD model time
     * @param T_model    T_model_k = clone origin in model time
     * @param x_k        Ne-scaling factor (physical = model × x_k)
     */
    private double computeCloneLogLikelihood(List<Integer> members,
                                              double delta,
                                              double T_model,
                                              double x_k) {
        return computeCloneLogLikelihood(members, delta, T_model, x_k, false);
    }
    /**
     * Compute LBD coalescent log-density for a single clone.
     *
     * @param isYoungest  true = youngest clone (strictly monophyletic required);
     *                    false = older clone (paraphyletic allowed, used for K≥2).
     *
     * Topology rule (Supplement S8.1):
     *   Youngest clone: ALL descendants must be clone members (strict monophyletic).
     *   Older clones: ≥2 member descendants per node is sufficient (paraphyletic).
     *   This reflects the biological fact that the youngest subclone is a pure
     *   derived clade, while founder populations are paraphyletic once they
     *   give rise to descendant subclones.
     */
    private double computeCloneLogLikelihood(List<Integer> members,
                                              double delta,
                                              double T_model,
                                              double x_k,
                                              boolean isYoungest) {
        int n = members.size();
        if (n < 2) return 0.0;
        int N = tree.getLeafNodeCount();
        boolean[] memberMask = new boolean[N];
        for (int leaf : members) memberMask[leaf] = true;
        List<Double> coalTimesPhys = new ArrayList<>();
        if (isYoungest) {
            // Youngest clone: strictly monophyletic (fastest-growing, derived clade).
            collectCloneCoalTimes(tree.getRoot(), memberMask, coalTimesPhys);
            if (coalTimesPhys.size() != n - 1) {
                return Double.NEGATIVE_INFINITY;
            }
        } else {
            // Older clone: potentially paraphyletic (may have younger subclones nested within).
            // Use paraphyletic collection directly; fall back to strict only if it fails.
            collectCloneCoalTimesParaphyletic(tree.getRoot(), memberMask, coalTimesPhys);
            if (coalTimesPhys.size() != n - 1) {
                // Fallback: try strict (covers the case where this clone is actually monophyletic
                // — e.g., two sibling-derived clones both nested within a grandparent clone).
                coalTimesPhys.clear();
                collectCloneCoalTimes(tree.getRoot(), memberMask, coalTimesPhys);
                if (coalTimesPhys.size() != n - 1) {
                    return Double.NEGATIVE_INFINITY;
                }
            }
        }
        // Sort ascending (present=0 → root=max)
        Collections.sort(coalTimesPhys);
        // Convert to LBD model time and validate
        double[] tModel = new double[n - 1];
        for (int i = 0; i < n - 1; i++) {
            tModel[i] = coalTimesPhys.get(i) / x_k;
            if (tModel[i] <= 0.0 || tModel[i] >= T_model) {
                logP = Double.NEGATIVE_INFINITY; return logP;
            }
        }
        // FIX (v2): Jacobian of t_model = t_phys / x_k. The tree heights are in
        // physical time, so their density is p_model(t_phys / x_k) * x_k^-(n-1).
        // Without this factor the prior favours large x_k (x_k drifted to
        // 0.85-0.95 in the benchmark regardless of the true value).
        double res = lbdDensity(tModel, n, delta, T_model);
        return res - (n - 1) * Math.log(x_k);
    }
    /**
     * Post-order traversal: add node.getHeight() to coalTimes if ALL leaf
     * descendants of 'node' are in the clone (memberMask) AND node has ≥ 2
     * leaf descendants (i.e., it's a genuine coalescent event, not a lone leaf).
     */
    private void collectCloneCoalTimes(Node node, boolean[] memberMask,
                                        List<Double> coalTimes) {
        if (node.isLeaf()) return;
        for (Node child : node.getChildren())
            collectCloneCoalTimes(child, memberMask, coalTimes);
        int[] desc = leafDescendants[node.getNr()];
        if (desc.length >= 2 && isSubset(desc, memberMask))
            coalTimes.add(node.getHeight());
    }
    /**
     * Paraphyletic coalescent time collection for PARENT clones (e.g. C2 when
     * C1 is a derived child nested within C2).
     *
     * A node is a valid parent-clone event if:
     *   1. ≥2 parent-clone members are among its leaf descendants, AND
     *   2. The node is NOT strictly inside a child-only subtree (i.e., at least
     *      one leaf descendant is in the parent clone).
     *
     * This captures both "pure parent" events (below child MRCA) and "mixed"
     * events (above child MRCA, where child ancestor has rejoined parent pool).
     * The total collected = n_parent - 1 for a valid structured-coalescent tree.
     *
     * Theoretical basis: in the structured LBD coalescent, C2's genealogy
     * includes events that involve the C1 ancestor lineage (for times > T0 in
     * backward time = above C1 MRCA in the tree). These events have mixed
     * C1+C2 descendants in the observed tree but are pure C2 process events.
     */
    private void collectCloneCoalTimesParaphyletic(Node node, boolean[] memberMask,
                                                    List<Double> coalTimes) {
        if (node.isLeaf()) return;
        for (Node child : node.getChildren())
            collectCloneCoalTimesParaphyletic(child, memberMask, coalTimes);
        int[] desc = leafDescendants[node.getNr()];
        int N = memberMask.length;
        // Exclude the full-tree root (desc.length == N): that node spans ALL cells
        // and would be counted once too many. The root is not a "new" coalescence
        // within the parent clone — it's the common ancestor of C1 and C2 that
        // belongs to neither clone's internal process.
        if (desc.length >= N) return;
        // Count members in this node's subtree
        int membersInDesc = 0;
        for (int leaf : desc)
            if (leaf < N && memberMask[leaf]) membersInDesc++;
        // Valid event: ≥2 member descendants (may include non-members for the
        // parent/paraphyletic clone above the child MRCA)
        if (membersInDesc >= 2)
            coalTimes.add(node.getHeight());
    }
    // ── LBD density kernel ────────────────────────────────────────────────────
    /**
     * LBD coalescent log-density given sorted model-time coalescent events.
     *
     * Matches the Stan N-population model exactly.
     * Stan uses ONE shared theta for all clones in the GT16 sequence model;
     * the LBD coalescent density is evaluated in MODEL TIME with NO theta:
     *
     *   log p = Σ_j [ log C(n_j,2) + log 2 − log h(t_j) − C(n_j,2) × ΔΛ_j ]
     *
     * where:
     *   ΔΛ_j  = Λ(t_j) − Λ(t_{j−1})
     *   Λ(t)  = (2/K) × log( (a e^{Δt}+b) / (1−e^{−Δ(T−t)}) )  [Stan formula]
     *         = lbdIntensityIntegral(t_prev, t, Δ, T, theta=½)  [BEAST2 convention]
     *
     * The factor 2/K in Stan ≡ 1/(½×K) in BEAST2 → theta_BEAST2 = ½.
     * x_k (Ne-scaling / pop_sizes_proportion) appears ONLY in the time conversion
     * (t_model = t_phys / x_k) and NOT in this density formula.
     *
     * @param coalTimesModel sorted coalescent times in LBD model time (NOT phys)
     * @param nLeaves        n_k
     * @param delta          Δ_k
     * @param T_model        T_model_k (clone origin in model time)
     */
    /**
     * LBD coalescent log-density given sorted model-time coalescent events.
     *
     * Uses BEAST2's standard LBD convention (Crespo 2021, LimitBirthDeathApproximation):
     *   N(t) = theta × h_BEAST2(t)   where h_BEAST2(0) = 1 (normalized)
     *   Λ(t) = (1/(theta×K)) × log(...)
     *   log λ(t) = −log theta − log h_BEAST2(t)
     *
     * theta = sharedTheta.getValue() — same for ALL clones.
     *
     * Note: when combined with BirthDeathCoalescentTreePrior for each clone's T-prior,
     * the net posterior matches Stan exactly. The −2·log(1−e^{−ΔT}) normalization
     * difference between h_BEAST2 and Stan's h_Stan cancels with a matching term in
     * BirthDeathCoalescentTreePrior.calculateLogP().
     */
    private double lbdDensity(double[] coalTimesModel, int nLeaves,
                               double delta, double T_model) {
        double theta = sharedTheta.getValue();
        if (theta <= 0) return Double.NEGATIVE_INFINITY;
        // Safety guard (should be caught earlier, but belt-and-suspenders):
        if (delta < deltaMin || delta * T_model > 650.0) return Double.NEGATIVE_INFINITY;
        double logP  = 0.0;
        double tPrev = 0.0;
        int    alive = nLeaves;
        for (double t : coalTimesModel) {
            double rate = alive * (alive - 1) / 2.0;
            // ΔΛ = (1/(theta×K)) × log(ratio)  [BEAST2 convention, all clones use shared theta]
            double deltaLambda = lbdIntensityIntegral(tPrev, t, delta, T_model, theta);
            double logInstantRate = -Math.log(theta) - logH(t, T_model, delta);
            if (!Double.isFinite(deltaLambda) || deltaLambda < 0 || !Double.isFinite(logInstantRate)) {
                return Double.NEGATIVE_INFINITY;
            }
            logP += Math.log(rate) + logInstantRate - rate * deltaLambda;
            // Firewall: a physically valid log-density contribution per event is
            // bounded. Values > 50 per event (> 600 total) indicate numerical runaway.
            if (logP > 500.0) return Double.NEGATIVE_INFINITY;
            tPrev = t;
            alive--;
        }
        return logP;
    }
    /**
     * LBD cumulative hazard Λ(from, to) = Λ(to) − Λ(from).
     *
     * Analytical formula (Crespo et al. 2021):
     *   Λ(t) = (1/(theta×K)) × log( (a×e^{Δt}+b) / (1−e^{−Δ(T−t)}) )
     * with:
     *   c = e^{−ΔT},   d = 1−c
     *   a = (K/Δ)×d − c,   b = 1 − (K/Δ)×d
     *
     * Implemented as the ratio form to avoid cancellation:
     *   Λ(from,to) = (1/(theta×K)) × log [ (numTo × denomFrom) / (numFrom × denomTo) ]
     */
    private double lbdIntensityIntegral(double from, double to,
                                         double delta, double T, double theta) {
        if (to <= from) return 0.0;
        // Written with expm1 so that it stays accurate for small Delta (Delta*T << 1):
        //   num(t)   = a e^{Δt} + b = (K/Δ) d (e^{Δt} − 1) + (1 − e^{−Δ(T−t)})
        //   denom(t) = 1 − e^{−Δ(T−t)}
        // with d = 1 − e^{−ΔT}; the ratio is unchanged.
        double d         = -Math.expm1(-delta * T);
        double kd        = (K_approx / delta) * d;
        double denomFrom = -Math.expm1(-delta * (T - from));
        double denomTo   = -Math.expm1(-delta * (T - to));
        if (denomFrom <= 0 || denomTo <= 0) return Double.POSITIVE_INFINITY;
        double numFrom = kd * Math.expm1(Math.min(delta * from, 700.0)) + denomFrom;
        double numTo   = kd * Math.expm1(Math.min(delta * to,   700.0)) + denomTo;
        if (numTo <= 0 || numFrom <= 0) return Double.POSITIVE_INFINITY;
        return (1.0 / (theta * K_approx))
             * (Math.log(numTo) - Math.log(numFrom) + Math.log(denomFrom) - Math.log(denomTo));
    }
    /**
     * log h(t, T, Δ): log relative population size (Crespo et al. 2021).
     *
     * h(t) = e^{−Δt}(1−e^{−Δ(T−t)})²/(1−e^{−ΔT})²
     *       + (K/Δ)(1−e^{−Δ(T−t)})(1−e^{−Δt})/(1−e^{−ΔT})
     */
    private double logH(double t, double T, double delta) {
        double expNegDeltat  = safeExp(-delta * t);
        double dT  = -Math.expm1(-delta * T);          // 1 − e^{−ΔT}, accurate for small Δ
        double dTt = -Math.expm1(-delta * (T - t));    // 1 − e^{−Δ(T−t)}
        double dt  = -Math.expm1(-delta * t);          // 1 − e^{−Δt}
        if (dT <= 0) return Double.NEGATIVE_INFINITY;
        double term1 = expNegDeltat * dTt * dTt / (dT * dT);
        double term2 = (K_approx / delta) * dTt * dt / dT;
        double h = term1 + term2;
        if (h <= 0) return Double.NEGATIVE_INFINITY;
        return Math.log(h);
    }
    /** exp clamped to avoid overflow for very large arguments. */
    private static double safeExp(double x) {
        return Math.exp(Math.min(x, 700.0));
    }
    // ── BEAST2 boilerplate ────────────────────────────────────────────────────
    @Override
    protected boolean requiresRecalculation() { return true; }
    @Override
    public List<String> getArguments() { return null; }
    @Override
    public List<String> getConditions() { return null; }
    @Override
    public void sample(State state, Random random) {
        throw new UnsupportedOperationException(
            "Direct sampling from StructuredLBDCoalescentTreePrior not implemented");
    }
}
