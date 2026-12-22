package lbdcoala.beast.structured;

import beast.base.core.BEASTInterface;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.tree.Tree;
import beast.base.inference.Distribution;
import beast.base.inference.parameter.RealParameter;
import beast.base.parser.XMLParser;
import lbdcoala.beast.evolution.datatype.NucleotideDiploid16;
import lbdcoala.beast.evolution.errormodel.GT16ErrorModel;
import lbdcoala.beast.evolution.likelihood.TreeLikelihoodWithError;
import org.junit.BeforeClass;
import org.junit.Test;

import java.io.File;
import java.util.Map;

import static org.junit.Assert.*;

/**
 * The structured LBD coalescent with the lbdcoala GT16 error model
 * (examples/structured_with_error_model.xml).
 */
public class StructuredErrorModelTest {

    static Map<String, BEASTInterface> ids;

    @BeforeClass
    public static void parseExample() throws Exception {
        String files = System.getProperty("lbdcoala.version.files", "version.xml");
        for (String f : files.split(File.pathSeparator))
            if (!f.isEmpty()) beast.pkgmgmt.BEASTClassLoader.addServices(f);
        XMLParser parser = new XMLParser();
        parser.parseFile(new File("examples/structured_with_error_model.xml"));
        ids = parser.getIDMap();
    }

    static double errorLogL(double d, double e) {
        TreeLikelihoodWithError tl0 = (TreeLikelihoodWithError) ids.get("treeLikelihood");
        GT16ErrorModel em = new GT16ErrorModel();
        em.initByName("delta", new RealParameter(Double.toString(d)),
                      "epsilon", new RealParameter(Double.toString(e)),
                      "datatype", new NucleotideDiploid16());
        TreeLikelihoodWithError tl = new TreeLikelihoodWithError();
        tl.initByName("data", tl0.dataInput.get(), "tree", tl0.treeInput.get(),
                      "siteModel", tl0.siteModelInput.get(),
                      "branchRateModel", tl0.branchRateModelInput.get(),
                      "errorModel", em);
        return tl.calculateLogP();
    }

    /** The example XML wires TreeLikelihoodWithError + GT16ErrorModel into the structured model. */
    @Test
    public void exampleUsesErrorModel() {
        assertTrue(ids.get("treeLikelihood") instanceof TreeLikelihoodWithError);
        assertTrue(ids.get("errorModel") instanceof GT16ErrorModel);
        assertTrue(ids.get("treePrior") instanceof StructuredLBDCoalescentTreePrior);
        assertNotNull(ids.get("errorDeltaPrior"));
        assertNotNull(ids.get("errorEpsilonScaler"));
    }

    /** delta = epsilon = 0: identical to the standard TreeLikelihood used for clean data. */
    @Test
    public void noErrorEqualsPlainTreeLikelihood() {
        TreeLikelihoodWithError tl0 = (TreeLikelihoodWithError) ids.get("treeLikelihood");
        Alignment data = tl0.dataInput.get();
        Tree tree = (Tree) tl0.treeInput.get();
        TreeLikelihood plain = new TreeLikelihood();
        plain.initByName("data", data, "tree", tree,
                         "siteModel", (SiteModel) tl0.siteModelInput.get(),
                         "branchRateModel", tl0.branchRateModelInput.get(),
                         "useAmbiguities", true);
        assertEquals(plain.calculateLogP(), errorLogL(0.0, 0.0), 1e-8);
    }

    /** On data simulated with errors, the generating error rates fit better than none. */
    @Test
    public void errorsImproveFitOnErrorData() {
        double none = errorLogL(0.0, 0.0);
        double truth = errorLogL(0.05, 0.02);
        assertTrue("logL(true errors) = " + truth + " <= logL(no errors) = " + none,
                   truth > none + 50.0);
    }

    /** The error parameters do not enter the structured tree prior. */
    @Test
    public void treePriorIndependentOfErrorParameters() {
        Distribution prior = (Distribution) ids.get("treePrior");
        double before = prior.calculateLogP();
        assertTrue(Double.isFinite(before));
        RealParameter eps = (RealParameter) ids.get("error.epsilon");
        double old = eps.getValue();
        eps.setValue(0.2);
        assertEquals(before, prior.calculateLogP(), 1e-10);
        eps.setValue(old);
    }

    /** ASC weight = observed invariant sites (nInvobs = 363), all in state AA. */
    @Test
    public void ascertainmentUsesObservedInvariantSites() {
        Alignment data = ((TreeLikelihoodWithError) ids.get("treeLikelihood")).dataInput.get();
        int total = 0;
        for (int p = 0; p < data.getPatternCount(); p++) total += data.getPatternWeight(p);
        assertEquals(637 + 363, total);
    }
}
