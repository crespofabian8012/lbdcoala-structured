# lbdcoala-structured

A BEAST 2.7 package for the **structured (multi-clone) Limit Birth-Death (LBD)
coalescent**. The number of clones K, the cell-to-clone assignment, and each
clone's growth rate Δ_k, time of origin T_k and size proportion x_k are sampled
by reversible-jump MCMC, jointly with the genealogy.

The package builds on [lbdcoala](https://github.com/crespofabian8012/lbdcoala)
and uses its GT16 substitution model, the NucleotideDiploid16 data type and,
for data with genotyping errors, its **GT16 error model**
(`TreeLikelihoodWithError` + `GT16ErrorModel`): the same error model as in the
one-population analyses.

## Genotype error model

The structured tree prior is unchanged; the error model enters only through the
tip partial likelihoods (CellPhy GT16 error model, Kozlov et al. 2022):

| | true aa | true ab |
|---|---|---|
| observed aa | (1 − ε) + δε/2 | δ/2 + ε/6 − δε/3 |
| observed ab | (1 − δ)ε/6 | (1 − δ)(1 − ε) |
| observed bb | δε/6 | — |
| observed cc (c ∉ {a,b}) | — | δε/6 |
| observed ac | — | (1 − δ)ε/6 |

δ (`error.delta`) is the allelic-dropout probability and ε (`error.epsilon`) the
genotype error probability. For a per-allele error rate G, ε ≈ 2G. Both get
Beta(1, 2) priors by default.

**Ascertainment.** With errors, the true number of invariant sites is not
observable. The ascertainment weight (`constantSiteWeights`, state AA) is the
**observed** number of invariant sites (`nInvobs` in the simulated file names;
for real data, count the invariant columns of your alignment).

## Installation

lbdcoala must be installed first.

```bash
# 1. lbdcoala (in its folder)
ant -Dbeast.lib="/Applications/BEAST 2.7.7/lib" install
# 2. this package
ant -Dbeast.lib="/Applications/BEAST 2.7.7/lib" install
```

If lbdcoala is installed somewhere else, add `-Dlbdcoala.jar=/path/to/lbdcoala.v1.0.0.jar`.

## Making XML files

The scripts need only Python 3.10+ and numpy (`pip install numpy`); keep the
four `.py` files of `scripts/` in one folder. The lbdcoal library is not needed.

```bash
# data with genotype errors (simulated: error model switched on by the file name)
python3 scripts/generate_structured_beast2_xml.py \
    --phy examples/data/true_hap_2pop_..._nInvobs=363_0001.phy \
    --tree examples/data/structured_sim_errors_start.nwk \
    --rjmcmc --cold-start --error-model on --output my_run.xml

# real data: switch the error model on and give the observed invariant count
python3 scripts/generate_structured_beast2_xml.py --phy cells.phy --run-cellphy \
    --rjmcmc --cold-start --error-model on --n-inv 12345

# add the error model to XMLs you already have
python3 scripts/fix_structured_xml.py runs/*_v2.xml --add-error            # nInvobs from the name
python3 scripts/fix_structured_xml.py run_v2.xml --add-error --n-inv-obs 363
```

Options of `generate_structured_beast2_xml.py`:

| option | default | meaning |
|---|---|---|
| `--error-model auto/on/off` | auto | auto = on when the file name has nInvobs=, nSobs=, fADO= or mSeqE= |
| `--ado-init` | 0.1 | initial δ |
| `--eps-init` | 0.01 | initial ε |
| `--ado-prior` | "1 2" | Beta(a, b) prior on δ |
| `--eps-prior` | "1 2" | Beta(a, b) prior on ε |

**Real data**: add `--estimate-clock` (estimated strict clock rate; the
starting tree is rescaled). See `real_data/wang2014_pipeline/README.md`.

With `--run-cellphy` and the error model on, CellPhy is run with its error
model too (`GT16JC+FE+E+ASC_LEWIS`).

**Slowly growing populations**: the clone growth rates Delta_k have a lower
bound, `deltaMin`, 0.5 by default (the simulation study). If the data may have
small Delta (the one-population lbdcoala model gives Delta < 0.5, or the
structured posterior piles up at 0.5), add `--delta-min 0.001`. It sets the same
bound in `StructuredLBDCoalescentTreePrior`, `ActiveClonePrior` and
`XkTmodelDeltaOperator`; by hand, add `deltaMin="0.001"` to those three
elements. Needs version 1.1.0 or later.

## Running

```bash
"/Applications/BEAST 2.7.7/bin/beast" -threads 2 examples/structured_with_error_model.xml
```

The trace log has `error.delta` and `error.epsilon` next to K (`activeKParam`),
`deltaParams`, `TParams` and `xParams`.

## Tests

```bash
ant -Dbeast.lib=... -Djunit.jar=/path/junit-4.13.2.jar -Dhamcrest.jar=/path/hamcrest-core-1.3.jar test
```

`StructuredErrorModelTest` (on `examples/structured_with_error_model.xml`):

- the XML wires `TreeLikelihoodWithError` and `GT16ErrorModel` into the structured model;
- with δ = ε = 0 the likelihood equals the standard `TreeLikelihood` (to 1e-8);
- on the example data (simulated with δ = 0.05, ε = 0.02) the generating error
  rates fit better than no errors;
- the structured tree prior does not depend on the error parameters;
- the pattern weights add up to nSobs + nInvobs = 1000.

## Layout

```
version.xml, build.xml
src/main/java/lbdcoala/beast/structured/   tree prior, priors, RJMCMC and tree operators
src/test/java/lbdcoala/beast/structured/   StructuredErrorModelTest
scripts/generate_structured_beast2_xml.py  XML generator (--error-model)
scripts/error_model_xml.py                 adds the GT16 error model to an XML
scripts/fix_structured_xml.py              repairs / updates existing XMLs (--add-error)
scripts/structured_helpers.py              UPGMA and CellPhy helpers (from lbdcoal; numpy only)
scripts/summarize_structured_relabel.py    posterior summaries, incl. delta / epsilon
examples/structured_with_error_model.xml   two-clone example with genotype errors
examples/data/                             its alignment and starting tree
real_data/wang2014_pipeline/               FASTQ -> GT16 PHYLIP for Wang et al. 2014 (TNBC)
```

## References

- Crespo F., Posada D., Wiuf C. (2021). Coalescent models derived from
  birth-death processes. *Theoretical Population Biology* 142, 1–11.
- Kozlov A., Alves J.M., Stamatakis A., Posada D. (2022). CellPhy: accurate and
  fast probabilistic inference of single-cell phylogenies from scDNA-seq data.
  *Genome Biology* 23, 37.
- Chen K., Moravec J.C., Gavryushkin A., Welch D., Drummond A.J. (2022).
  Accounting for errors in data improves divergence time estimates in
  single-cell cancer evolution. *Mol Biol Evol* 39, msac143.

## Licence

LGPL 2.1 (as lbdcoala).
