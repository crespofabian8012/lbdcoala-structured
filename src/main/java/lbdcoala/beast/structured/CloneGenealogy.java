package lbdcoala.beast.structured;

import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.inference.parameter.RealParameter;

/**
 * Clone genealogy shared by StructuredLBDCoalescentTreePrior and the
 * split/merge operators (v3.3).
 *
 * Node clone: the oldest clone c among the node's descendant cells if
 * T_phys,c > node height; otherwise (every descendant clone has already
 * emigrated) the clone of the parent node. The root must satisfy the first
 * case.
 *
 * Parent of a younger clone j: let m = MRCA of j's cells (m below T_phys,j)
 * and a = the ancestor of m whose branch contains T_phys,j. a must belong to
 * j (j's lineage stays in j until T_phys,j); the parent clone is the clone of
 * a's parent node. The oldest clone has parent -1.
 *
 * Returns null when the state has no valid genealogy. Split/Merge use these
 * parents instead of the parentClone state node, which has no effect on the
 * posterior and is not kept up to date by the fixed-K operators.
 */
public final class CloneGenealogy {
    private CloneGenealogy() {}

    private static final ThreadLocal<int[]> LAST = new ThreadLocal<>();
    /** node clones from the last successful call of parents() in this thread */
    public static int[] lastNodeClone() { return LAST.get(); }

    public static int[] parents(Tree tree, IntegerParameter z, RealParameter T,
                                RealParameter x, int K) {
        int N = tree.getLeafNodeCount();
        double[] Tp = new double[K];
        for (int k = 0; k < K; k++) Tp[k] = T.getValue(k) * x.getValue(k);
        int nNodes = tree.getNodeCount();
        int[] oldestBelow = new int[nNodes];
        int[][] below = new int[nNodes][K];
        int[] total = new int[K];
        for (int i = 0; i < N; i++) {
            int c = z.getValue(i);
            if (c < 0 || c >= K) return null;
            total[c]++;
        }
        for (int k = 0; k < K; k++) if (total[k] == 0) return null;
        fill(tree.getRoot(), z, Tp, K, oldestBelow, below);
        int[] nodeClone = new int[nNodes];
        Node root = tree.getRoot();
        if (Tp[oldestBelow[root.getNr()]] <= root.getHeight()) return null;
        if (!assign(root, -1, Tp, oldestBelow, nodeClone)) return null;
        int oldest = 0;
        for (int k = 1; k < K; k++) if (Tp[k] > Tp[oldest]) oldest = k;
        int[] par = new int[K];
        java.util.Arrays.fill(par, -1);
        for (int j = 0; j < K; j++) {
            if (j == oldest) continue;
            Node m = null;
            for (int idx = 0; idx < nNodes; idx++) {
                Node nd = tree.getNode(idx);
                if (below[nd.getNr()][j] == total[j]
                        && (m == null || nd.getHeight() < m.getHeight())) m = nd;
            }
            if (m == null || m.getHeight() > Tp[j]) return null;
            Node a = m;
            while (a.getParent() != null && a.getParent().getHeight() < Tp[j]) a = a.getParent();
            if (a.getParent() == null) return null;
            if (nodeClone[a.getNr()] != j) return null;
            par[j] = nodeClone[a.getParent().getNr()];
            if (par[j] == j || Tp[par[j]] <= Tp[j]) return null;
        }
        LAST.set(nodeClone);
        return par;
    }

    private static boolean assign(Node nd, int parentClone, double[] Tp,
                                  int[] oldestBelow, int[] nodeClone) {
        int nr = nd.getNr();
        int c = oldestBelow[nr];
        if (nd.isLeaf()) nodeClone[nr] = c;
        else if (Tp[c] > nd.getHeight()) nodeClone[nr] = c;
        else {
            if (parentClone < 0) return false;
            nodeClone[nr] = parentClone;
        }
        for (Node ch : nd.getChildren())
            if (!assign(ch, nodeClone[nr], Tp, oldestBelow, nodeClone)) return false;
        return true;
    }

    private static void fill(Node nd, IntegerParameter z, double[] Tp, int K,
                             int[] oldestBelow, int[][] below) {
        int nr = nd.getNr();
        if (nd.isLeaf()) {
            int c = z.getValue(nr);
            below[nr][c] = 1; oldestBelow[nr] = c; return;
        }
        for (Node ch : nd.getChildren()) {
            fill(ch, z, Tp, K, oldestBelow, below);
            for (int k = 0; k < K; k++) below[nr][k] += below[ch.getNr()][k];
        }
        int best = -1;
        for (int k = 0; k < K; k++)
            if (below[nr][k] > 0 && (best < 0 || Tp[k] > Tp[best])) best = k;
        oldestBelow[nr] = best;
    }
}
