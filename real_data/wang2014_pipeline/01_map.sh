#!/usr/bin/env bash
# 01_map.sh: map every FASTQ (single-end 100 bp) to hg19, sort, mark duplicates.
# Output: $WORK/bam/<name>.bam (+ .bai). Names: TNBC_n1..n16, normal, tumour.
# Runs one sample at a time; finished BAMs are skipped, so it can be restarted.
set -euo pipefail
source "$(dirname "$0")/config.sh"
mkdir -p "$WORK/bam" && cd "$WORK"

# SRR -> cell name, from the ENA table (runs_all.tsv: run, library name, ...)
grep -i "TNBC_n" "$DATA/runs_all.tsv" | cut -f1,2 > srr_to_cell.tsv

map_one () {   # map_one FASTQ NAME
  local fq=$1 name=$2 out=$WORK/bam/$2.bam
  [ -s "$out.bai" ] && { echo "skip $name"; return; }
  echo "$(date)  mapping $name  ($fq)"
  bwa mem -t "$THREADS" -R "@RG\tID:$name\tSM:$name\tPL:ILLUMINA" "$REF" "$fq" 2> "bam/$name.bwa.log" \
    | samtools fixmate -m -u - - \
    | samtools sort -@ 4 -m 1G -u -T "bam/$name.tmp" - \
    | samtools markdup -@ 4 -s - "$out" 2> "bam/$name.markdup.log"
  samtools index "$out"
  samtools flagstat "$out" > "bam/$name.flagstat"
}

map_one "$NORMAL_FQ" normal
map_one "$TUMOUR_FQ" tumour
while IFS=$'\t' read -r srr cell; do
  fq=$CELLS/$srr.fastq.gz
  [ -s "$fq" ] || { echo "WARNING: missing $fq"; continue; }
  map_one "$fq" "$cell"
done < srr_to_cell.tsv
echo "$(date)  all BAMs in $WORK/bam"
grep -H "mapped (" bam/*.flagstat | head -20
