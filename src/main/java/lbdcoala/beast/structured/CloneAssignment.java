package lbdcoala.beast.structured;
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.inference.StateNode;
import beast.base.inference.parameter.IntegerParameter;
import java.io.PrintStream;
/**
 * CloneAssignment
 * ===============
 * State node wrapping the latent cell-to-clone assignment vector Z = (z_1,...,z_N).
 *
 * Each z_i ∈ {0,...,K-1} indicates which tumour clone cell i belongs to.
 * This is the key latent variable in the structured LBD model.
 *
 * BEAST XML usage:
 *   <stateNode id="cloneAssignment"
 *       spec="lbdcoala.beast.structured.CloneAssignment"
 *       nCells="20" nClones="2" initMode="random"/>
 *
 * Log format (for tracer): one integer per cell, space-separated
 */
@Description("Latent cell-to-clone assignment vector Z = (z_1,...,z_N)")
public class CloneAssignment extends IntegerParameter {
    public final Input<Integer> nClonesInput = new Input<>(
        "nClones", "Initial number of clones K", Input.Validate.REQUIRED);
    public final Input<Integer> nCellsInput = new Input<>(
        "nCells", "Number of cells N", Input.Validate.REQUIRED);
    public final Input<String> initModeInput = new Input<>(
        "initMode",
        "Initialisation mode: 'random' (uniform random) or 'sequential' (cells 0..n/2 → clone 0, rest → 1)",
        "random");
    @Override
    public void initAndValidate() {
        int K = nClonesInput.get();
        int N = nCellsInput.get();
        // The XML generator always provides value= with the correct n0/n1 split.
        // Use those XML values directly via super.initAndValidate().
        // DO NOT override with initMode values — that would erase the correct
        // monophyletic assignment from the XML (the generator sets 9 zeros + 6 ones
        // for n0=9, n1=6; initMode="sequential" would reset to 8+7, wrong!).
        setLower(0);
        setUpper(K - 1);
        // super allocates storedValues from the XML value/dimension inputs.
        // BEAST2 Input.setValue(List) APPENDS to a list input — never call it
        // before super or the dimension doubles.
        super.initAndValidate();
        // Resize if XML dimension attribute ≠ N (should not happen, but guard).
        if (getDimension() != N) {
            setDimension(N);
        }
        // No further setValue() calls — XML value= is already correct.
    }
    /**
     * Return the number of active clones (max assignment index + 1).
     */
    public int getKActive() {
        int maxK = 0;
        for (int i = 0; i < getDimension(); i++) {
            maxK = Math.max(maxK, getValue(i));
        }
        return maxK + 1;
    }
    /**
     * Return the number of cells assigned to clone k.
     */
    public int cloneSize(int k) {
        int count = 0;
        for (int i = 0; i < getDimension(); i++) {
            if (getValue(i) == k) count++;
        }
        return count;
    }
    @Override
    public void log(long sample, PrintStream out) {
        // Log all assignments as space-separated integers
        for (int i = 0; i < getDimension(); i++) {
            if (i > 0) out.print(' ');
            out.print(getValue(i));
        }
    }
    @Override
    public void close(PrintStream out) { /* no-op */ }
}
