# config.sh: edit the paths, then every step sources this file.
# Wang et al. 2014 TNBC: 16 single-nucleus exomes + bulk normal + bulk tumour.

DATA=$HOME/Downloads/wang2014          # folder with the bulk FASTQs and runs_all.tsv
CELLS=$DATA/cells2                      # folder with the 16 SRR*.fastq.gz of the nuclei
NORMAL_FQ=$DATA/SRR1163508.fastq.gz     # TNBC_Pop_Normal
TUMOUR_FQ=$DATA/SRR1298936.fastq.gz     # TNBC_Pop_Tumor
REFDIR=$HOME/ref/hg19                   # reference genome (step 00 downloads it here)
REF=$REFDIR/hg19.fa
WORK=$DATA/work                         # BAMs, VCF, PHYLIP go here
THREADS=8                               # cores for bwa / samtools

# genotyping thresholds (step 03)
MIN_DP_NORMAL=10      # bulk normal depth for a callable site
MIN_DP_CELL=5         # cell depth for a genotype (else missing '?')
MIN_FRAC_CELLS=0.5    # callable site: at least this fraction of cells with depth >= MIN_DP_CELL
MIN_ALT_CELL=3        # alt reads for a non-reference genotype in a cell
MIN_CELLS_ALT=1       # non-reference in >= this many cells (1 = keep singletons, as in the simulations;
                      # 2 = drop them; run both and compare)
