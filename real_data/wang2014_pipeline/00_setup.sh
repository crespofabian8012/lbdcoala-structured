#!/usr/bin/env bash
# 00_setup.sh: tools (no admin rights) and the hg19 reference with its BWA index.
set -euo pipefail
source "$(dirname "$0")/config.sh"

# 1. micromamba + tools (skip if you already have them)
if ! command -v micromamba >/dev/null 2>&1; then
  "${SHELL}" <(curl -L micro.mamba.pm/install.sh)
  echo "Open a new Terminal window and run 00_setup.sh again."; exit 0
fi
micromamba create -y -n scdna -c conda-forge -c bioconda \
    bwa samtools bcftools mosdepth htslib python=3.11 numpy
echo "Tools installed. Before each step run:  micromamba activate scdna"

# 2. hg19 reference (UCSC, chr-prefixed; Wang et al. 2014 used hg19)
mkdir -p "$REFDIR" && cd "$REFDIR"
if [ ! -s hg19.fa ]; then
  curl -fL -C - --retry 20 -o hg19.fa.gz https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz
  gunzip hg19.fa.gz
fi
micromamba run -n scdna samtools faidx hg19.fa
# BWA index: about 1 hour and 5 GB of RAM, once
[ -s hg19.fa.bwt ] || micromamba run -n scdna bwa index hg19.fa
echo "Reference ready: $REF"
