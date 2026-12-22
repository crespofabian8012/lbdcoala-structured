package lbdcoala.beast.structured;

import beast.base.core.BEASTInterface;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.inference.parameter.RealParameter;
import beast.base.parser.XMLParser;
import org.junit.BeforeClass;
import org.junit.Test;

import java.io.File;
import java.lang.reflect.Method;
import java.util.Map;

import static org.junit.Assert.*;

/**
 * The configurable lower bound on Delta (deltaMin) and the small-Delta numerics
 * of the LBD intensity.
 */
public class DeltaMinTest {

    static Map<String, BEASTInterface> ids;
    static StructuredLBDCoalescentTreePrior prior;

    @BeforeClass
    public static void parseExample() throws Exception {
        String files = System.getProperty("lbdcoala.version.files", "version.xml");
        for (String f : files.split(File.pathSeparator))
            if (!f.isEmpty()) beast.pkgmgmt.BEASTClassLoader.addServices(f);
        XMLParser parser = new XMLParser();
        parser.parseFile(new File("examples/structured_with_error_model.xml"));
        ids = parser.getIDMap();
        prior = (StructuredLBDCoalescentTreePrior) ids.get("treePrior");
    }

    static StructuredLBDCoalescentTreePrior priorWithDeltaMin(double deltaMin) {
        StructuredLBDCoalescentTreePrior p = new StructuredLBDCoalescentTreePrior();
        p.initByName("tree", prior.treeInput.get(),
                     "cloneAssignment", prior.cloneAssignmentInput.get(),
                     "scaledGrowthRates", prior.scaledGrowthRatesInput.get(),
                     "timeOrigins", prior.timeOriginsInput.get(),
                     "popSizeProportions", prior.popSizeProportionsInput.get(),
                     "theta", prior.sharedThetaInput.get(),
                     "activeK", prior.activeKInput.get(),
                     "K_approx", prior.K_approxInput.get(),
                     "deltaMin", deltaMin);
        return p;
    }

    /** Default deltaMin is 0.5: the example's log-density does not change. */
    @Test
    public void defaultIsHalf() {
        assertEquals(0.5, prior.deltaMinInput.get(), 0.0);
        double a = prior.calculateLogP();
        double b = priorWithDeltaMin(0.5).calculateLogP();
        assertTrue(Double.isFinite(a));
        assertEquals(a, b, 1e-10);
    }

    /** Delta below the bound is rejected with deltaMin 0.5 and accepted with 0.001. */
    @Test
    public void lowerBoundIsConfigurable() {
        RealParameter D = prior.scaledGrowthRatesInput.get();
        int K = ((IntegerParameter) prior.activeKInput.get()).getValue();
        double[] old = new double[K];
        for (int k = 0; k < K; k++) old[k] = D.getValue(k);
        try {
            for (int k = 0; k < K; k++) D.setValue(k, 0.05);
            assertEquals(Double.NEGATIVE_INFINITY, priorWithDeltaMin(0.5).calculateLogP(), 0.0);
            double lp = priorWithDeltaMin(0.001).calculateLogP();
            assertTrue("log-density with Delta = 0.05 and deltaMin = 0.001: " + lp, Double.isFinite(lp));
        } finally {
            for (int k = 0; k < K; k++) D.setValue(k, old[k]);
        }
    }

    /**
     * d Lambda(0, t) / dt must equal the instantaneous rate 1 / (theta h(t)),
     * also for small Delta (checks the expm1 form of both formulas).
     */
    @Test
    public void intensityDerivativeMatchesRateForSmallDelta() throws Exception {
        Method lam = StructuredLBDCoalescentTreePrior.class.getDeclaredMethod(
            "lbdIntensityIntegral", double.class, double.class, double.class, double.class, double.class);
        Method logH = StructuredLBDCoalescentTreePrior.class.getDeclaredMethod(
            "logH", double.class, double.class, double.class);
        lam.setAccessible(true); logH.setAccessible(true);
        StructuredLBDCoalescentTreePrior p = priorWithDeltaMin(0.001);
        double theta = 0.5;
        double[][] cases = {{0.001, 44.0}, {0.03, 44.0}, {0.03, 2.0}, {0.5, 3.0}, {20.0, 0.2}};
        for (double[] c : cases) {
            double delta = c[0], T = c[1];
            for (double frac : new double[]{0.05, 0.3, 0.7, 0.95}) {
                double t = frac * T, h = 1e-6 * T;
                double dl = ((double) lam.invoke(p, t - h, t + h, delta, T, theta)) / (2 * h);
                double rate = Math.exp(-Math.log(theta) - (double) logH.invoke(p, t, T, delta));
                assertEquals("Delta=" + delta + " T=" + T + " t=" + t, rate, dl, 1e-5 * rate);
            }
        }
    }

    /** As Delta -> 0 the intensity is continuous (no blow-up from K/Delta). */
    @Test
    public void intensityContinuousAsDeltaShrinks() throws Exception {
        Method lam = StructuredLBDCoalescentTreePrior.class.getDeclaredMethod(
            "lbdIntensityIntegral", double.class, double.class, double.class, double.class, double.class);
        lam.setAccessible(true);
        StructuredLBDCoalescentTreePrior p = priorWithDeltaMin(1e-6);
        double a = (double) lam.invoke(p, 0.0, 1.0, 1e-3, 10.0, 0.5);
        double b = (double) lam.invoke(p, 0.0, 1.0, 1e-5, 10.0, 0.5);
        assertTrue(Double.isFinite(a) && Double.isFinite(b) && a > 0);
        assertEquals(a, b, 0.01 * a);
    }
}
