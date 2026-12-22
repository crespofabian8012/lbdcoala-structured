# Changes

## 1.1.0
- Configurable lower bound on the clone growth rates: `deltaMin` input of
  `StructuredLBDCoalescentTreePrior` and `XkTmodelDeltaOperator` (and the
  existing one of `ActiveClonePrior`). Default 0.5, as before, so earlier XMLs
  and the simulation study give identical results. For slowly growing
  populations use e.g. `deltaMin="0.001"` (the one-population lbdcoala bound);
  `generate_structured_beast2_xml.py --delta-min 0.001` sets all three.
  With the fixed 0.5 bound, K = 1 data simulated with Delta = 0.03 gave Delta
  at the bound and T far too small (0/10 HPD coverage).
- LBD intensity Lambda(t) and log h(t) rewritten with expm1, accurate for
  small Delta*T (identical results for Delta >= 0.5 to 12 digits).
- `DeltaMinTest`: default unchanged, bound configurable, dLambda/dt equals the
  coalescent rate 1/(theta h(t)) for Delta from 0.001 to 20, continuity as
  Delta -> 0.
- Scripts: `--root-ref` (root genotype fixed to AA for real data),
  `add_clone_log.py`, `summarize_clones.py`, `trunk_check.py`, `add_missing.py`.

## 1.0.0
- `--estimate-clock` for real data (estimated strict clock rate, 1/x prior,
  scale and UpDown moves; starting tree and origins rescaled); generic tip names.
- `real_data/wang2014_pipeline/`: FASTQ -> BAM -> candidate SNVs -> GT16 PHYLIP.
- GT16 genotype error model for the structured LBD coalescent: the lbdcoala
  `TreeLikelihoodWithError` + `GT16ErrorModel` (allelic dropout `error.delta`,
  genotype error `error.epsilon`, Beta(1, 2) priors), as in the one-population
  analyses. The structured tree prior and the RJMCMC moves are unchanged.
- Ascertainment weights from the observed invariant-site count (nInvobs) for
  data with errors.
- `scripts/error_model_xml.py`; `--error-model` / `--ado-*` / `--eps-*` options in
  `generate_structured_beast2_xml.py`; `--add-error` in `fix_structured_xml.py`;
  error-parameter summaries and coverage in `summarize_structured_relabel.py`.
- CellPhy starting trees with CellPhy's error model (`+E`) for data with errors.
- `scripts/structured_helpers.py`: UPGMA and CellPhy helpers copied from lbdcoal,
  so the scripts need only numpy (no lbdcoal install).
- Package layout as lbdcoala: `version.xml` (depends on lbdcoala >= 1.0.0),
  Ant `build.xml` (compile, test, dist, install), example XML and JUnit test.
- Includes the v3.3 model fixes: parent probability P_jp, single-lineage entry
  of younger clones, ActiveClonePrior, SwapCloneLabelsOperator, corrected
  split/merge and clade-relocation moves.
