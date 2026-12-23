#!/usr/bin/env bash
# Reproduce the results tables, except four single-seed exploratory validation rows. Assumes the features are cached:
#   for b in clip-b32 siglip2-b16 dinov3-b16 siglip2-so400m; do python -m mlic.extract $b; done
set -euo pipefail
head() { python -m mlic.train_head "$@"; }
seeds="--seeds 0 1 2"
best=siglip2-so400m

# Main comparison. --test stores test metrics; selection uses validation only.
python -m mlic.zero_shot clip-b32 siglip2-b16 $best --test
head clip-b32 --head legacy --loss bce --lr 1e-4 --weight-decay 0 --batch-size 64 --epochs 50 $seeds --test
for b in clip-b32 siglip2-b16 dinov3-b16 $best; do
  head $b --head linear --loss bce --lr 1e-3 --modality image $seeds --test
done
head $best --head linear --loss bce --lr 1e-3 $seeds --test
head siglip2-b16 --head query --loss bce --epochs 4 $seeds --test
head $best --head query --loss bce --epochs 4 $seeds --test

# Ablations around the best frozen configuration (validation only).
head $best --head query --loss asl --epochs 4 $seeds
head $best --head query --loss focal --epochs 4 $seeds
head $best --head query --loss bce --epochs 4 --modality image $seeds
head $best --head query --loss bce --epochs 4 --modality text $seeds
head $best --head query --loss bce --epochs 4 --random-queries --tag randomq $seeds --test

# Fine-tuning, from the text-initialised and the randomly initialised query head.
finetune() { python -u -m mlic.finetune $best --loss bce --blocks 4 --batch-size 16 --epochs 3 --test "$@"; }
finetune --init ${best}_query_bce_both
finetune --init ${best}_query_bce_both_randomq --tag randomq

# Ensembles, compared on validation.
q=${best}_query_bce_both; f=${best}_finetune_both_b4
python -m mlic.ensemble heads3 $q/seed0 $q/seed1 $q/seed2
python -m mlic.ensemble ft_head1 $f/seed0 $q/seed0
python -m mlic.ensemble ft_heads3 $f/seed0 $q/seed0 $q/seed1 $q/seed2
python -m mlic.ensemble ft_heads3_b16 $f/seed0 $q/seed0 $q/seed1 $q/seed2 siglip2-b16_query_bce_both/seed0
python -m mlic.ensemble ft2 $f/seed0 ${f}_randomq/seed0
