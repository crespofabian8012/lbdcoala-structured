# Wang et al. (2014) TNBC: from FASTQ to the structured LBD coalescent

16 single-nucleus exomes (TNBC_n1 … TNBC_n16, MDA-amplified, single-end
100 bp) plus the bulk normal (TNBC_Pop_Normal, SRR1163508) and the bulk tumour
(TNBC_Pop_Tumor, SRR1298936) of SRA053195.

| step | script | time (8 cores) | output in `$WORK` |
|---|---|---|---|
| 0 | `00_setup.sh` | ~1.5 h, once | tools (micromamba env `scdna`), hg19 + BWA index |
| 1 | `01_map.sh` | ~1–2 h per sample, ~1–2 days in total | `bam/<name>.bam` |
| 2 | `02_call.sh` | a few hours | `callable.bed`, `callable_count.txt`, `candidates.vcf.gz`, `candidates_AD.tsv` |
| 3 | `03_make_phylip.py` | minutes | `wang2014_TNBC_16cells_nSobs=…_nInvobs=….phy`, `wang2014_TNBC_sites.tsv` |
| 4 | XML generator + BEAST | ~hours per run | `.log`, `.trees` |

Edit `config.sh` first (paths, threads, thresholds). Then:

```bash
micromamba activate scdna        # after step 0
bash 00_setup.sh
bash 01_map.sh                   # restartable: finished BAMs are skipped
bash 02_call.sh
python3 03_make_phylip.py
```

Disk: about 60 GB of BAMs, 3 GB of reference and index.

## What steps 2 and 3 do

* **Callable sites**: bulk normal depth ≥ 10 and at least half the cells with
  depth ≥ 5 (autosomes and X).
* **Candidate SNVs**: joint `bcftools mpileup | call` over normal, tumour and
  the 16 cells, restricted to the callable sites.
* **Germline filter**: a site is dropped if the bulk normal has more than one
  alternative read (or VAF ≥ 2%).
* **Genotypes per cell**: depth < 5 → `?`; ≤ 1 alt read → homozygous reference;
  ≥ 3 alt reads with VAF ≥ 0.9 → homozygous alternative; ≥ 3 alt reads with
  VAF 0.2–0.9 → heterozygous (IUPAC); anything else → `?`. Allelic dropout and
  amplification errors are left to the GT16 error model.
* **Counts**: nSobs = kept SNVs (the alignment columns); nInvobs = callable
  sites − all candidate SNVs (dropped candidates are removed from both).
  The invariant sites are placed in state AA, which is exact because GT16 and
  the error model are symmetric in the four bases.
* **Root**: a `healthycell` row (homozygous reference everywhere = the bulk
  normal), removed from the BEAST alignment by the generator.
* `MIN_CELLS_ALT` = 1 keeps mutations seen in a single cell (the terminal
  branches, as in the simulations). Run a second time with 2 to check that the
  conclusions do not depend on single-cell calls.

## Step 4: inference

```bash
python3 generate_structured_beast2_xml.py \
    --phy $WORK/wang2014_TNBC_16cells_nSobs=XXX_nInvobs=YYY.phy \
    --rjmcmc --K-max 4 --cold-start --error-model on --estimate-clock \
    --chain-length 50000000 --log-every 5000 --output wang2014_TNBC_structured.xml
beast -threads 2 -seed 1 wang2014_TNBC_structured.xml       # run 2-3 seeds
python3 summarize_structured_relabel_1pop.py --log-dir . --burnin 0.2
```

`--estimate-clock` is needed for real data: an exome has tens of millions of
invariant sites and a few hundred mutations, so branch lengths are ~1e-5
substitutions/site. The generator rescales the starting tree, makes the
strict clock rate a parameter (1/x prior) and adds a scale move and an
UpDown move (clock up; tree and T down; Δ up). θ stays at 0.5, so Δ and T are
on the same scale as in the simulations. Do not use it for the simulations.

What to expect on real data, different from the simulations:

* **ε (`error.epsilon`) close to 0** (e.g. 1e-7). The genotype rule needs ≥ 3
  alternative reads, so false mutations at the millions of invariant sites are
  very rare. **δ (`error.delta`)** carries the allelic dropout of MDA (0.2–0.5
  is common for single-nucleus exomes).
* **K**: P(K = 2) and the Bayes factor BF21 from the summary. With 16 cells
  expect weak evidence. Compare with the flow-sorted subpopulations of the
  paper (Fig. 3: diploid, hypodiploid, aneuploid) before calling clones.
* **Convergence**: two or three runs with different seeds; ESS > 200 for
  posterior, Δ, T, clockRate, δ.

## Reference

Wang Y., Waters J., Leung M.L., et al. (2014). Clonal evolution in breast cancer
revealed by single nucleus genome sequencing. *Nature* 512, 155–160.
