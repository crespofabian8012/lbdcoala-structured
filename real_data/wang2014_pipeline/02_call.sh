#!/usr/bin/env bash
# 02_call.sh: callable sites and candidate variants.
#  a) normal_callable.bed : bulk normal depth >= MIN_DP_NORMAL
#  b) callable.bed        : ... and >= MIN_FRAC_CELLS of the cells with depth >= MIN_DP_CELL
#                           (callable_count.txt = number of callable sites)
#  c) candidates.vcf.gz   : multi-sample calls (normal, tumour, 16 cells) on callable.bed
#  d) candidates_AD.tsv   : read counts (REF,ALT) per sample, for 03_make_phylip.py
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$WORK"
CELL_BAMS=$(cut -f2 srr_to_cell.tsv | sed "s#^#bam/#; s#\$#.bam#" | tr '\n' ' ')
NCELLS=$(wc -l < srr_to_cell.tsv)

# a) bulk normal coverage
mosdepth -t 4 -n --quantize 0:$MIN_DP_NORMAL: -Q 20 depth_normal bam/normal.bam
gzip -dc depth_normal.quantized.bed.gz \
  | awk -v m=$MIN_DP_NORMAL '$4 ~ ("^" m ":") && $1 ~ /^chr([0-9]+|X)$/ {print $1"\t"$2"\t"$3}' \
  > normal_callable.bed                                  # autosomes + X; no Y, M, random
echo "normal callable bp: $(awk '{s+=$3-$2} END{print s}' normal_callable.bed)"

# b) cell coverage at every normal-callable position -> callable.bed
samtools depth -a -Q 20 -q 20 -b normal_callable.bed $CELL_BAMS \
  | awk -v dp=$MIN_DP_CELL -v nc=$NCELLS -v f=$MIN_FRAC_CELLS '
      BEGIN{OFS="\t"; need=int(f*nc+0.999)}
      { k=0; for(i=3;i<=NF;i++) if($i>=dp) k++
        if (k>=need) {
          if ($1==c && $2==e+1) e=$2
          else { if (c!="") print c, s-1, e; c=$1; s=$2; e=$2 }
          n++ } }
      END{ if (c!="") print c, s-1, e; print n > "callable_count.txt" }' > callable.bed
echo "callable sites (normal >= $MIN_DP_NORMAL, >= $MIN_FRAC_CELLS of cells >= $MIN_DP_CELL): $(cat callable_count.txt)"

# c) candidate variants, all samples jointly (sensitive prior -P 0.01)
bcftools mpileup -f "$REF" -R callable.bed -a FORMAT/AD,FORMAT/DP -q 20 -Q 20 -d 2000 \
    --threads 4 -Ou bam/normal.bam bam/tumour.bam $CELL_BAMS \
  | bcftools call -mv -P 0.01 --threads 4 -Ou \
  | bcftools view -v snps -m2 -M2 -Oz -o candidates.vcf.gz
bcftools index candidates.vcf.gz
echo "candidate SNVs: $(bcftools view -H candidates.vcf.gz | wc -l)"

# d) read counts per sample
bcftools query -l candidates.vcf.gz | tr '\n' '\t' | sed 's/\t$/\n/' > candidates_samples.txt
bcftools query -f '%CHROM\t%POS\t%REF\t%ALT[\t%AD]\n' candidates.vcf.gz > candidates_AD.tsv
echo "next: python3 03_make_phylip.py"
