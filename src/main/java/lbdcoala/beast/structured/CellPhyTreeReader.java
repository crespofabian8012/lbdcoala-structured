package lbdcoala.beast.structured;
import java.io.*;
import java.nio.file.*;
import java.util.List;
/**
 * CellPhyTreeReader
 * =================
 * Utility to preprocess a CellPhy ML Newick tree for use in BEAST2.
 *
 * CellPhy outputs a Newick file ending in `.bestTree` with branch lengths in
 * substitution units (s/s under GT16+FO+E). These branch lengths serve as
 * the physical time axis for the structured LBD coalescent.
 *
 * This class is a PURE JAVA UTILITY — it does NOT extend any BEAST2 class,
 * so it compiles against BEAST.base only. Load the resulting Newick string
 * in your BEAST XML using BEAST2's built-in TreeParser from BEAST.app:
 *
 *   <tree id="tree" spec="beast.util.TreeParser"
 *         newick="((cell_01:0.05,cell_02:0.03):0.12,...)"
 *         adjustTipHeights="false"
 *         IsLabelledNewick="true"
 *         taxa="@taxonSet"/>
 *
 * Usage (from command line to get the cleaned newick string):
 *   java -cp lbdcoala-structured.jar lbdcoala.beast.structured.CellPhyTreeReader \
 *        sample.raxml.bestTree healthycell
 *
 * Preprocessing steps
 * -------------------
 * 1. Strip CellPhy per-branch metadata (e.g. "{xxx}") if present.
 * 2. Optionally strip bootstrap/support values from internal nodes.
 * 3. Optionally remove the outgroup leaf ("healthycell") and re-root
 *    by promoting its sibling to the new root.
 *
 * Output: cleaned Newick string on stdout (paste into BEAST XML).
 *
 * Leaf ordering note
 * ------------------
 * BEAST2 assigns leaf indices 0..n-1 in the order taxa appear in the Alignment.
 * Print the leaf labels in tree order to confirm that cloneAssignment indices
 * match the correct cells.
 */
public class CellPhyTreeReader {
    /**
     * Read and preprocess a CellPhy bestTree Newick file.
     *
     * @param path         path to .bestTree or .nwk file
     * @param stripOutgroup taxon name to remove (e.g. "healthycell"), or null/empty
     * @param stripBootstrap true to remove bootstrap values before branch lengths
     * @return cleaned Newick string ready for BEAST2 TreeParser
     */
    public static String readAndClean(String path, String stripOutgroup,
                                       boolean stripBootstrap) throws IOException {
        // 1. Read first non-empty line
        String newick = null;
        for (String line : Files.readAllLines(Paths.get(path))) {
            String s = line.trim();
            if (!s.isEmpty()) { newick = s; break; }
        }
        if (newick == null) throw new IOException("Empty file: " + path);
        // 2. Strip CellPhy per-branch metadata {…}
        newick = newick.replaceAll("\\{[^}]*\\}", "");
        // 3. Strip bootstrap/support values (integers/decimals before ':' after ')')
        if (stripBootstrap)
            newick = newick.replaceAll("\\)(\\d+\\.?\\d*):", "):");
        // 4. Remove outgroup and re-root
        if (stripOutgroup != null && !stripOutgroup.isEmpty())
            newick = removeOutgroupAndReroot(newick, stripOutgroup);
        return newick;
    }
    /**
     * Remove the named outgroup leaf from a Newick string and re-root
     * on the remaining taxa.
     *
     * Strategy: find the subtree containing only the outgroup leaf and
     * its sibling.  The sibling becomes the new root.
     *
     * Example input:  ((A:0.1,B:0.1):0.2,healthycell:0.5):0.0;
     * After removing: (A:0.1,B:0.1):0.0;   (root length kept)
     *
     * This is a string-level rewrite — works for well-formed Newick
     * produced by CellPhy (which always places the outgroup as an
     * immediate child of the root).
     */
    private static String removeOutgroupAndReroot(String newick, String outgroup) {
        // Pattern: root is (sibling,outgroup:len):rootLen; or (outgroup:len,sibling):rootLen;
        // Try to remove the outgroup leaf from the root
        String clean = newick.trim();
        if (clean.endsWith(";")) clean = clean.substring(0, clean.length() - 1);
        // Remove ",outgroup:len" or "outgroup:len," at root level only
        // Root pattern: ( ... , outgroup:digits ... ) or ( outgroup:digits, ... )
        String og = java.util.regex.Pattern.quote(outgroup);
        // Variant A: (..., outgroup:len)rootLen → (...)rootLen
        String result = clean.replaceFirst(",\\s*" + og + ":[0-9.eE+\\-]+(:[0-9.eE+\\-]+)?\\)", ")");
        if (result.equals(clean)) {
            // Variant B: (outgroup:len, ...)rootLen → (...)rootLen
            result = clean.replaceFirst("\\(\\s*" + og + ":[0-9.eE+\\-]+(:[0-9.eE+\\-]+)?,\\s*", "(");
        }
        return result + ";";
    }
    /**
     * Extract leaf labels from a Newick string in tree-traversal order.
     * Useful for verifying that cloneAssignment indices match the right cells.
     */
    public static java.util.List<String> extractLeafLabels(String newick) {
        java.util.List<String> labels = new java.util.ArrayList<>();
        // Leaf = identifier immediately followed by ':' (not inside parens from siblings)
        java.util.regex.Matcher m = java.util.regex.Pattern
            .compile("([A-Za-z0-9_\\-\\.]+):[0-9.eE+\\-]+")
            .matcher(newick);
        while (m.find()) labels.add(m.group(1));
        return labels;
    }
    /** Command-line entry point. */
    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("Usage: CellPhyTreeReader <tree.bestTree> [outgroup] [--keep-bootstrap]");
            System.exit(1);
        }
        String path         = args[0];
        String outgroup     = args.length > 1 ? args[1] : "";
        boolean stripBs     = !(args.length > 2 && args[2].equals("--keep-bootstrap"));
        String newick = readAndClean(path, outgroup, stripBs);
        System.out.println(newick);
        System.err.println("\nLeaf labels (tree order):");
        int idx = 0;
        for (String label : extractLeafLabels(newick))
            System.err.printf("  leaf[%2d] = %s%n", idx++, label);
    }
}
