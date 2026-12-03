#!/usr/bin/env bash
# Fast 2-GPU iterative Dyna loop for AlohaHandOver (imagination RL ONLY — no real-env RL).
#
# Usage:
#   scripts/aloha/dyna_loop_fast.sh <gpus, e.g. 0,1> <tag> <start_ckpt> <wm_run> [iters, 0=unlimited]
#
# Key speedups over dyna_loop.sh (~121 min/iter -> ~18-24 min/iter on 2x RTX 4090):
#   1. 2-GPU torchrun DDP for both train_pmpo (FastRolloutRunner, K=2, --eval_n 0) and train_heads
#      (torch.compile + FastEpisodeStore + fused bc_anchor + --sched_K 2).
#   2. 2-GPU parallel eval_margin.py and collect_policy.py (bf16 + SDPA tokenizer).
#   3. collect_policy.py writes the tokenizer latent cache directly (zero re-encoding in train_heads).
#   4. Resumable via START_ITER, live overrides via $R/control.env, clean stop via $R/STOP or
#      TARGET_SR reached TARGET_N consecutive iterations; tracks best_heldout.pt & timing.tsv.
set -u

A=${A:-/mnt/ssd1/aloha/k3}
PY=${PY:-/mnt/ssd1/dobs/.venv/bin/python}
TORCHRUN=${TORCHRUN:-/mnt/ssd1/dobs/.venv/bin/torchrun}
export ALOHA_PYTHON=${ALOHA_PYTHON:-/mnt/ssd1/aloha/mujoco_playground/.venv/bin/python}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export HANDOVER_TARGET=${HANDOVER_TARGET:-0.2,0.0,0.25}
export LC_ALL=C

GPUS=$1 TAG=$2 CK=$3 BASE=$4 ITERS=${5:-20}
NGPUS=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
MASTER_PORT=${MASTER_PORT:-$((29520 + ($$ % 400)))}

# PMPO (imagination) hyperparameters
U=${U:-1000}                        # PMPO updates per iteration (global B=PBATCH)
PBATCH=${PBATCH:-256}               # global dreams per update (split across NGPUS)
HORIZON=${HORIZON:-32}              # imagination horizon
KD=${KD:-2}                         # denoising steps K in imagination (K=2 matches/beats K=4)
PLR=${PLR:-3e-4}                    # PMPO policy & value LR
PLR_FINAL=${PLR_FINAL:-3e-5}
BETA=${BETA:-0.3}                   # reverse KL to behavioral prior
PRIOR=${PRIOR:-}                    # optional fixed KL prior checkpoint
START_FRAC=${START_FRAC:-1.0}       # fraction of dream starts from online data
START_RECENT_PARTS=${START_RECENT_PARTS:-2}
START_RECENT_FRAC=${START_RECENT_FRAC:-0.7}
START_MAX_T=${START_MAX_T:-0}       # >0 caps dream start frame index to [0, START_MAX_T]
START_FAIL_W=${START_FAIL_W:-1.0}   # >1 oversamples failed episodes as dream starts
DREAM_EPOCHS=${DREAM_EPOCHS:-1}
CRITIC_WARMUP=${CRITIC_WARMUP:-0}
REAL_DATA_LAST=${REAL_DATA_LAST:-0}
REAL_EVERY=${REAL_EVERY:-5}
REAL_DATA_MODE=${REAL_DATA_MODE:-both}
AUTO_BETA=${AUTO_BETA:-0}           # 1: SR-gated adaptive BETA (0.20 <70% -> 0.35 <82% -> 0.45 >=82%)
AUTO_HORIZON=${AUTO_HORIZON:-0}     # 1: SR-gated horizon (64 <82% -> 96 >=82%)
AUTO_ONLINE_FRAC=${AUTO_ONLINE_FRAC:-0} # 1: ramp ONLINE_FRAC 0.50 (<256 eps) -> 0.75 (<512) -> 0.90 (>=512)
FP8_ROLLOUT=${FP8_ROLLOUT:-0}
PMPO_ONLINE=${PMPO_ONLINE:-1}       # 1: dream starts only from online dirs once any exist

# Collection & held-out eval
M=${M:-128}                         # real episodes collected per iteration
COLLECT_T=${COLLECT_T:-1.3}         # sampling temperature during collection
COLLECT_SIGMA=${COLLECT_SIGMA:--1.0} # >=0: continuous E[a]+N(0,sigma) exploration during collection
SEED=${SEED:-4000000}               # collection seed base
EVAL_N=${EVAL_N:-128}               # greedy held-out episodes per iteration
EVAL_RL=${EVAL_RL:-1}               # 1: evaluate post-PMPO rl_i on held-out seeds
EVAL_WM=${EVAL_WM:-1}               # 1: also evaluate post-refresh wm_i on held-out seeds
EVAL_EVERY=${EVAL_EVERY:-1}         # evaluate held-out every N iters (and always on final iter)
EVAL_DECODE=${EVAL_DECODE:-argmax}  # argmax | expect (continuous E[a]=sum p*v)
EVAL_SEED=${EVAL_SEED:-900000}      # held-out evaluation seed
TARGET_SR=${TARGET_SR:-0.90}        # stop when >= TARGET_SR for TARGET_N consecutive iters
TARGET_N=${TARGET_N:-2}

# World model + heads refresh (train_heads)
K=${K:-10000}                       # refresh gradient steps
RBATCH=${RBATCH:-96}                # global agent clips per step
DYN_BATCH=${DYN_BATCH:-64}          # global dynamics windows per step
RLR=${RLR:-1e-4}                    # heads LR
RDLR=${RDLR:-1e-4}                  # dynamics transformer LR
WARM=${WARM:-200}                   # warmup steps
DYN_W=${DYN_W:-10}                  # video-prediction loss weight
FWD_W=${FWD_W:-0}                   # auxiliary forward-model loss weight
DISTILL=${DISTILL:-1}               # 1: distill pre-refresh policy distribution
BC_ANCHOR=${BC_ANCHOR:-0.5}         # >0: expert anchor cloning weight on base demos
BC_ANCHOR_ONLINE=${BC_ANCHOR_ONLINE:-0} # 1: mix base demos + own online successes
BC_ANCHOR_TEMP=${BC_ANCHOR_TEMP:-0.0}   # >0: exp(ret/T) weighting on online successes
BC_ANCHOR_ONLINE_FRAC=${BC_ANCHOR_ONLINE_FRAC:-0.5} # <0 = adaptive up to 0.75
BC_ANCHOR_BATCH=${BC_ANCHOR_BATCH:-0}   # 0 = RBATCH/4; e.g. 48 for low-variance self-imitation
BC_ANCHOR_EARLY_FRAC=${BC_ANCHOR_EARLY_FRAC:-0.0} # >0: fraction of anchor clips from [0, BC_ANCHOR_EARLY_T]
BC_ANCHOR_EARLY_T=${BC_ANCHOR_EARLY_T:-45}
BC_ANCHOR_RECENT_PARTS=${BC_ANCHOR_RECENT_PARTS:-0} # >0: online successes from newest N online dirs
BC_LAST_PARTS=${BC_LAST_PARTS:-1}   # last N online dirs for distillation/demos (>=4 when M=64)
SWA_ALPHA=${SWA_ALPHA:-0.0}             # >0 (e.g. 0.25): Online SWA blend (1-a)*wm_i + a*prev_wm (0 extra eps)
DYN_MOTION_BIAS=${DYN_MOTION_BIAS:-0.0} # >0: active-motion window sampling in FastEpisodeStore
BC_LOSS_W=${BC_LOSS_W:-1.0}
ONLINE_FRAC=${ONLINE_FRAC:-1.0}     # video windows from online dirs
DYN_RECENT_PARTS=${DYN_RECENT_PARTS:-2}
DYN_RECENT_FRAC=${DYN_RECENT_FRAC:-0.7}
FAIL_W=${FAIL_W:-5}                 # oversample failed episodes in video windows
SCHED_K=${SCHED_K:-2}               # scheduled sampling denoising steps
REWARD_OFFSET=${REWARD_OFFSET:-0}

# Data & resume
BASE_DATA=${BASE_DATA:-}
EXTRA_BASE=${EXTRA_BASE:-}
EXTRA_ONLINE=${EXTRA_ONLINE:-}
START_ITER=${START_ITER:-1}
LAST_REFRESH=${LAST_REFRESH:-1}
KEEP_LAST_CKPTS=${KEEP_LAST_CKPTS:-2}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "$HERE/../.." && pwd)}
export PYTHONPATH="$REPO"
cd "$REPO"

stamp() { echo "[$(date -u +%H:%M:%S) UTC] $*"; }
fail() { stamp "FAILED: $*"; exit 1; }

WM=$A/runs/$BASE/checkpoints/latest.pt
R=$A/runs/dyna_$TAG
mkdir -p "$R"

if [ -n "$BASE_DATA" ]; then
  PARTS=$BASE_DATA
else
  PARTS=$($PY -c "import torch, sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['config']['data']['path'])" "$WM") \
    || fail "reading $BASE"
fi
FIRST=${PARTS%%,*}
if [ -n "$EXTRA_BASE" ]; then PARTS=$PARTS,$EXTRA_BASE; fi
NBASE=$(echo "$PARTS" | tr ',' '\n' | wc -l)
if [ -n "$EXTRA_ONLINE" ]; then PARTS=$PARTS,$EXTRA_ONLINE; fi

[ -f "$R/progress.tsv" ] || printf "iter\tepisodes\tsuccess\treturn\tutc\n" > "$R/progress.tsv"
[ -f "$R/heldout.tsv" ] || printf "iter\tsuccess\tsteps_success\treturn\tutc\n" > "$R/heldout.tsv"
[ -f "$R/timing.tsv" ] || printf "iter\tpmpo_s\teval_s\tcollect_s\trefresh_s\ttotal_min\tutc\n" > "$R/timing.tsv"

# Reconstruct PARTS and CK cleanly when resuming at START_ITER > 1
for j in $(seq 1 $((START_ITER - 1))); do
  PARTS=$PARTS,$A/data/dyna_${TAG}_$j
  if [ -f "$R/wm_$j/checkpoints/latest.pt" ]; then
    CK=$R/wm_$j/checkpoints/latest.pt
  elif [ -f "$R/rl_$j/checkpoints/latest.pt" ]; then
    CK=$R/rl_$j/checkpoints/latest.pt
  fi
done

stamp "=== START dyna_$TAG | GPUS=$GPUS ($NGPUS) | START_ITER=$START_ITER | CK=$CK ==="
i=$START_ITER
while :; do
  [ -f "$R/STOP" ] && { stamp "STOP file detected; exiting cleanly."; break; }
  [ -f "$R/control.env" ] && . "$R/control.env"
  if [ "$ITERS" -gt 0 ] && [ "$i" -gt "$ITERS" ]; then break; fi

  t_iter=$(date +%s)
  pmpo_s=0; eval_s=0; collect_s=0; refresh_s=0

  # Optional SR-gated / episode-gated automatic schedules (100% general, real-robot valid)
  LAST_SR=$(awk -F'\t' 'NR>1{s=$2} END{print (s=="" ? 0 : s)}' "$R/heldout.tsv")
  ONLINE_EPS=$(awk -F'\t' 'NR>1{e=$2} END{print e+0}' "$R/progress.tsv")
  if [ "$AUTO_BETA" -gt 0 ]; then
    BETA=$(awk -v s="$LAST_SR" 'BEGIN{if (s >= 0.82) print "0.45"; else if (s >= 0.70) print "0.35"; else print "0.20"}')
  fi
  if [ "$AUTO_HORIZON" -gt 0 ]; then
    HORIZON=$(awk -v s="$LAST_SR" 'BEGIN{if (s >= 0.82) print "96"; else print "64"}')
  fi
  if [ "$AUTO_ONLINE_FRAC" -gt 0 ]; then
    ONLINE_FRAC=$(awk -v e="$ONLINE_EPS" 'BEGIN{if (e >= 512) print "0.90"; else if (e >= 256) print "0.75"; else print "0.50"}')
  fi

  # ---- Stage 1: PMPO in imagination (2 GPUs) ----
  t0=$(date +%s)
  if [ ! -f "$R/rl_$i/checkpoints/latest.pt" ]; then
    PDATA=$PARTS PBASE=$NBASE
    if [ "$PMPO_ONLINE" = 1 ] && [ "$(echo "$PARTS" | tr ',' '\n' | wc -l)" -gt "$NBASE" ]; then
      PDATA=$(echo "$PARTS" | cut -d, -f$((NBASE + 1))-) PBASE=0
    fi
    LAST_PART=""
    NPARTS=$(echo "$PARTS" | awk -F, '{print NF}')
    if [ "$REAL_DATA_LAST" -gt 0 ] && [ "$NPARTS" -gt "$NBASE" ]; then
      LAST_PART=$(echo "$PARTS" | awk -F, '{print $NF}')
    fi
    stamp "iter $i: PMPO ($NGPUS GPUs) U=$U B=$PBATCH H=$HORIZON K=$KD beta=$BETA from $CK${LAST_PART:+ real_data=$LAST_PART($REAL_DATA_MODE)}"
    if [ "$NGPUS" -gt 1 ]; then
      CUDA_VISIBLE_DEVICES=$GPUS $TORCHRUN --nproc_per_node="$NGPUS" --master_port="$MASTER_PORT" \
        -m dreamer4.train.train_pmpo \
        --dyn "$WM" --data "$PDATA" --init_from "$CK" --out "$R/rl_$i" --seed "$i" \
        --steps "$U" --batch "$PBATCH" --horizon "$HORIZON" --K "$KD" \
        --lr "$PLR" --value_lr "$PLR" --lr_final "$PLR_FINAL" \
        --beta "$BETA" --adv_drop_final 0.5 --clip_split 1 \
        --eval_every 1000000 --eval_n 0 \
        --start_online_frac "$START_FRAC" --base_parts "$PBASE" \
        --start_recent_parts "$START_RECENT_PARTS" --start_recent_frac "$START_RECENT_FRAC" \
        --start_max_t "$START_MAX_T" --start_fail_weight "$START_FAIL_W" \
        --dream_epochs "$DREAM_EPOCHS" --fp8_rollout "$FP8_ROLLOUT" --critic_warmup "$CRITIC_WARMUP" \
        --real_every "$REAL_EVERY" --real_data_mode "$REAL_DATA_MODE" --reward_offset "$REWARD_OFFSET" \
        ${LAST_PART:+--real_data "$LAST_PART"} \
        ${PRIOR:+--prior_from "$PRIOR"} \
        > "$R/rl_$i.log" 2>&1 || fail "PMPO $i (see $R/rl_$i.log)"
    else
      CUDA_VISIBLE_DEVICES=$GPUS $PY -m dreamer4.train.train_pmpo \
        --dyn "$WM" --data "$PDATA" --init_from "$CK" --out "$R/rl_$i" --seed "$i" \
        --steps "$U" --batch "$PBATCH" --horizon "$HORIZON" --K "$KD" \
        --lr "$PLR" --value_lr "$PLR" --lr_final "$PLR_FINAL" \
        --beta "$BETA" --adv_drop_final 0.5 --clip_split 1 \
        --eval_every 1000000 --eval_n 0 \
        --start_online_frac "$START_FRAC" --base_parts "$PBASE" \
        --start_recent_parts "$START_RECENT_PARTS" --start_recent_frac "$START_RECENT_FRAC" \
        --start_max_t "$START_MAX_T" --start_fail_weight "$START_FAIL_W" \
        --dream_epochs "$DREAM_EPOCHS" --fp8_rollout "$FP8_ROLLOUT" --critic_warmup "$CRITIC_WARMUP" \
        --real_every "$REAL_EVERY" --real_data_mode "$REAL_DATA_MODE" --reward_offset "$REWARD_OFFSET" \
        ${LAST_PART:+--real_data "$LAST_PART"} \
        ${PRIOR:+--prior_from "$PRIOR"} \
        > "$R/rl_$i.log" 2>&1 || fail "PMPO $i (see $R/rl_$i.log)"
    fi
  fi
  pmpo_s=$(( $(date +%s) - t0 ))
  CK=$R/rl_$i/checkpoints/latest.pt

  # ---- Stage 2: Greedy held-out evaluation (2 GPUs) ----
  t0=$(date +%s)
  if [ "$EVAL_N" -gt 0 ] && [ "$EVAL_RL" = 1 ] && ! cut -f1 "$R/heldout.tsv" | grep -qx "$i"; then
    stamp "iter $i: held-out greedy eval ($EVAL_N eps on GPUs $GPUS)"
    $PY "$HERE/eval_margin.py" --dyn "$WM" --data "$FIRST" \
      --out "$R/rl_$i/heldout.json" --n "$EVAL_N" --envs 64 --seed "$EVAL_SEED" --gpus "$GPUS" --decode "$EVAL_DECODE" \
      "rl_$i=$CK" > "$R/rl_$i/heldout.log" 2>&1 || fail "heldout $i"
    $PY -c "
import json, shutil, sys
from pathlib import Path
r = json.load(open(sys.argv[1]))['results']['rl_' + sys.argv[2]]
print('%s\t%.4f\t%.1f\t%.3f' % (sys.argv[2], r['success'], r['steps_success'], r['return']), end='')
best_f = Path(sys.argv[3]) / 'best_heldout.json'
cur_key = (r['success'], r['return'])
best_key = (-1.0, -1e9)
if best_f.exists():
    b = json.load(open(best_f))
    best_key = (b['success'], b['return'])
if cur_key > best_key:
    shutil.copy2(sys.argv[4], Path(sys.argv[3]) / 'best_heldout.pt')
    json.dump({'iter': int(sys.argv[2]), **r}, open(best_f, 'w'), indent=1)
" "$R/rl_$i/heldout.json" "$i" "$R" "$CK" >> "$R/heldout.tsv" \
      && printf "\t%s\n" "$(date -u +%H:%M)" >> "$R/heldout.tsv"
    stamp "iter $i: held-out $(tail -n 1 "$R/heldout.tsv" | cut -f2-4) (${pmpo_s}s PMPO)"
  fi
  eval_s=$(( $(date +%s) - t0 ))

  if [ -n "$TARGET_SR" ] && [ "$EVAL_N" -gt 0 ]; then
    hits=$(tail -n "$TARGET_N" "$R/heldout.tsv" | awk -F'\t' -v t="$TARGET_SR" '$1 != "iter" && $2 >= t {k++} END {print k + 0}')
    if [ "$hits" -ge "$TARGET_N" ]; then
      tot_min=$(awk -v s=$(( $(date +%s) - t_iter )) 'BEGIN{printf "%.1f", s/60}')
      printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$i" "$pmpo_s" "$eval_s" "0" "0" "$tot_min" "$(date -u +%H:%M)" >> "$R/timing.tsv"
      stamp "TARGET REACHED: held-out SR >= $TARGET_SR in $TARGET_N consecutive iterations!"
      break
    fi
  fi

  # ---- Stage 3: Real-env collection + direct latent cache (2 GPUs) ----
  t0=$(date +%s)
  OUT=$A/data/dyna_${TAG}_$i
  if [ ! -f "$OUT/manifest.json" ]; then
    stamp "iter $i: collect $M real eps (T=$COLLECT_T, GPUs $GPUS, direct latent cache)"
    $PY "$HERE/collect_policy.py" --ckpt "$CK" --dyn "$WM" --base "$FIRST" \
      --out "$OUT" --n "$M" --envs 64 --seed $((SEED + 1000 * i)) \
      --temperature "$COLLECT_T" --collect_sigma "$COLLECT_SIGMA" --gpus "$GPUS" --write_cache 1 \
      > "$R/collect_$i.log" 2>&1 || fail "collect $i (see $R/collect_$i.log)"
    [ -f "$OUT/manifest.json" ] || fail "collect $i missing manifest"
  fi
  collect_s=$(( $(date +%s) - t0 ))
  if ! cut -f1 "$R/progress.tsv" | grep -qx "$i"; then
    $PY -c "
import json, sys
e = json.load(open(sys.argv[1] + '/manifest.json'))['episodes']
i, prev = int(sys.argv[2]), int(sys.argv[3])
print('%d\t%d\t%.4f\t%.3f' % (i, prev + len(e), sum(x['success'] for x in e)/len(e), sum(x['return'] for x in e)/len(e)), end='')
" "$OUT" "$i" "$(awk -F'\t' 'NR>1{e=$2} END{print e+0}' "$R/progress.tsv")" >> "$R/progress.tsv" \
      && printf "\t%s\n" "$(date -u +%H:%M)" >> "$R/progress.tsv"
    stamp "iter $i: collected $(tail -n 1 "$R/progress.tsv" | cut -f2-4) (${collect_s}s)"
  fi
  PARTS=$PARTS,$OUT

  # ---- Stage 4: World model + heads refresh (2 GPUs) ----
  if [ "$LAST_REFRESH" = 0 ] && [ "$ITERS" -gt 0 ] && [ "$i" -eq "$ITERS" ]; then
    tot_min=$(awk -v s=$(( $(date +%s) - t_iter )) 'BEGIN{printf "%.1f", s/60}')
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$i" "$pmpo_s" "$eval_s" "$collect_s" "0" "$tot_min" "$(date -u +%H:%M)" >> "$R/timing.tsv"
    break
  fi
  t0=$(date +%s)
  if [ ! -f "$R/wm_$i/checkpoints/latest.pt" ]; then
    stamp "iter $i: WM+heads refresh ($NGPUS GPUs) K=$K sched_K=$SCHED_K anchor=$BC_ANCHOR fail_w=$FAIL_W"
    if [ "$NGPUS" -gt 1 ]; then
      CUDA_VISIBLE_DEVICES=$GPUS $TORCHRUN --nproc_per_node="$NGPUS" --master_port="$MASTER_PORT" \
        -m dreamer4.train.train_heads \
        --dyn "$WM" --data "$PARTS" --base_parts "$NBASE" --init_from "$CK" --out "$R/wm_$i" \
        --steps "$K" --batch "$RBATCH" --dyn_batch "$DYN_BATCH" \
        --lr "$RLR" --dyn_lr "$RDLR" --dyn_warmup "$WARM" --dyn_weight "$DYN_W" \
        --fwd_weight "$FWD_W" --bc_loss_weight "$BC_LOSS_W" \
        --distill "$DISTILL" --bc_last_part 1 --bc_last_parts "$BC_LAST_PARTS" --bc_anchor "$BC_ANCHOR" --bc_anchor_online "$BC_ANCHOR_ONLINE" \
        --bc_anchor_temp "$BC_ANCHOR_TEMP" --bc_anchor_online_frac "$BC_ANCHOR_ONLINE_FRAC" \
        --bc_anchor_batch "$BC_ANCHOR_BATCH" --bc_anchor_early_frac "$BC_ANCHOR_EARLY_FRAC" --bc_anchor_early_t "$BC_ANCHOR_EARLY_T" --bc_anchor_recent_parts "$BC_ANCHOR_RECENT_PARTS" \
        --dyn_motion_bias "$DYN_MOTION_BIAS" \
        --dyn_online_frac "$ONLINE_FRAC" --dyn_recent_parts "$DYN_RECENT_PARTS" \
        --dyn_recent_frac "$DYN_RECENT_FRAC" --dyn_fail_weight "$FAIL_W" \
        --sched_K "$SCHED_K" --reward_offset "$REWARD_OFFSET" \
        --eval_every 1000000 --eval_n 0 --final_eval_n 0 --val_frac 0 --seed "$i" \
        > "$R/wm_$i.log" 2>&1 || fail "WM refresh $i (see $R/wm_$i.log)"
    else
      CUDA_VISIBLE_DEVICES=$GPUS $PY -m dreamer4.train.train_heads \
        --dyn "$WM" --data "$PARTS" --base_parts "$NBASE" --init_from "$CK" --out "$R/wm_$i" \
        --steps "$K" --batch "$RBATCH" --dyn_batch "$DYN_BATCH" \
        --lr "$RLR" --dyn_lr "$RDLR" --dyn_warmup "$WARM" --dyn_weight "$DYN_W" \
        --fwd_weight "$FWD_W" --bc_loss_weight "$BC_LOSS_W" \
        --distill "$DISTILL" --bc_last_part 1 --bc_last_parts "$BC_LAST_PARTS" --bc_anchor "$BC_ANCHOR" --bc_anchor_online "$BC_ANCHOR_ONLINE" \
        --bc_anchor_temp "$BC_ANCHOR_TEMP" --bc_anchor_online_frac "$BC_ANCHOR_ONLINE_FRAC" \
        --bc_anchor_batch "$BC_ANCHOR_BATCH" --bc_anchor_early_frac "$BC_ANCHOR_EARLY_FRAC" --bc_anchor_early_t "$BC_ANCHOR_EARLY_T" --bc_anchor_recent_parts "$BC_ANCHOR_RECENT_PARTS" \
        --dyn_motion_bias "$DYN_MOTION_BIAS" \
        --dyn_online_frac "$ONLINE_FRAC" --dyn_recent_parts "$DYN_RECENT_PARTS" \
        --dyn_recent_frac "$DYN_RECENT_FRAC" --dyn_fail_weight "$FAIL_W" \
        --sched_K "$SCHED_K" --reward_offset "$REWARD_OFFSET" \
        --eval_every 1000000 --eval_n 0 --final_eval_n 0 --val_frac 0 --seed "$i" \
        > "$R/wm_$i.log" 2>&1 || fail "WM refresh $i (see $R/wm_$i.log)"
    fi
  fi
  refresh_s=$(( $(date +%s) - t0 ))
  PREV_WM="$R/wm_$((i - 1))/checkpoints/latest.pt"
  if awk -v a="$SWA_ALPHA" 'BEGIN{exit !(a > 0 && a < 1)}' && [ -f "$PREV_WM" ] && [ ! -f "$R/wm_$i/checkpoints/latest_raw.pt" ]; then
    stamp "iter $i: Online SWA blend (alpha=$SWA_ALPHA with wm_$((i - 1)))"
    cp -f "$R/wm_$i/checkpoints/latest.pt" "$R/wm_$i/checkpoints/latest_raw.pt"
    $PY -c "
import torch, sys
cur_p, prev_p, a = sys.argv[1], sys.argv[2], float(sys.argv[3])
c1 = torch.load(cur_p, map_location='cpu', weights_only=False)
c2 = torch.load(prev_p, map_location='cpu', weights_only=False)
for sec in ('dyn', 'agent'):
    for k, v in c1[sec].items():
        if torch.is_floating_point(v) and k in c2[sec] and c2[sec][k].shape == v.shape:
            c1[sec][k] = ((1.0 - a) * v.float() + a * c2[sec][k].float()).to(v.dtype)
torch.save(c1, cur_p)
" "$R/wm_$i/checkpoints/latest.pt" "$PREV_WM" "$SWA_ALPHA" || fail "SWA blend $i"
  fi
  CK=$R/wm_$i/checkpoints/latest.pt

  # ---- Stage 4b: Post-refresh greedy held-out eval (wm_i) ----
  if [ "$EVAL_N" -gt 0 ] && [ "$EVAL_WM" = 1 ] && { [ "$EVAL_EVERY" -le 1 ] || [ $((i % EVAL_EVERY)) -eq 0 ] || [ "$i" -eq "$ITERS" ]; } && ! cut -f1 "$R/heldout.tsv" | grep -qx "wm_$i"; then
    t_ew=$(date +%s)
    stamp "iter $i: post-refresh held-out greedy eval wm_$i ($EVAL_N eps on GPUs $GPUS)"
    $PY "$HERE/eval_margin.py" --dyn "$WM" --data "$FIRST" \
      --out "$R/wm_$i/heldout.json" --n "$EVAL_N" --envs 64 --seed "$EVAL_SEED" --gpus "$GPUS" --decode "$EVAL_DECODE" \
      "wm_$i=$CK" > "$R/wm_$i/heldout.log" 2>&1 || fail "heldout wm_$i"
    $PY -c "
import json, shutil, sys
from pathlib import Path
r = json.load(open(sys.argv[1]))['results']['wm_' + sys.argv[2]]
print('wm_%s\t%.4f\t%.1f\t%.3f' % (sys.argv[2], r['success'], r['steps_success'], r['return']), end='')
best_f = Path(sys.argv[3]) / 'best_heldout.json'
cur_key = (r['success'], r['return'])
best_key = (-1.0, -1e9)
if best_f.exists():
    b = json.load(open(best_f))
    best_key = (b['success'], b['return'])
if cur_key > best_key:
    shutil.copy2(sys.argv[4], Path(sys.argv[3]) / 'best_heldout.pt')
    json.dump({'iter': 'wm_' + sys.argv[2], **r}, open(best_f, 'w'), indent=1)
" "$R/wm_$i/heldout.json" "$i" "$R" "$CK" >> "$R/heldout.tsv" \
      && printf "\t%s\n" "$(date -u +%H:%M)" >> "$R/heldout.tsv"
    eval_s=$(( eval_s + $(date +%s) - t_ew ))
    stamp "iter $i: held-out wm_$i $(tail -n 1 "$R/heldout.tsv" | cut -f2-4)"
    if [ -n "$TARGET_SR" ]; then
      wm_hits=$(grep '^wm_' "$R/heldout.tsv" | tail -n "$TARGET_N" | awk -F'\t' -v t="$TARGET_SR" '$2 >= t {k++} END {print k + 0}')
      if [ "$wm_hits" -ge "$TARGET_N" ]; then
        tot_min=$(awk -v s=$(( $(date +%s) - t_iter )) 'BEGIN{printf "%.1f", s/60}')
        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$i" "$pmpo_s" "$eval_s" "$collect_s" "$refresh_s" "$tot_min" "$(date -u +%H:%M)" >> "$R/timing.tsv"
        stamp "TARGET REACHED (wm): held-out SR >= $TARGET_SR in $TARGET_N consecutive refreshes!"
        break
      fi
    fi
  fi

  # Prune checkpoints older than KEEP_LAST_CKPTS (best_heldout.pt is always preserved)
  prune_idx=$((i - KEEP_LAST_CKPTS))
  if [ "$prune_idx" -ge 1 ]; then
    rm -f "$R/rl_$prune_idx/checkpoints/latest.pt" "$R/rl_$prune_idx/checkpoints/best.pt" \
          "$R/wm_$prune_idx/checkpoints/latest.pt" "$R/wm_$prune_idx/checkpoints/best.pt" 2>/dev/null || true
  fi

  tot_min=$(awk -v s=$(( $(date +%s) - t_iter )) 'BEGIN{printf "%.1f", s/60}')
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$i" "$pmpo_s" "$eval_s" "$collect_s" "$refresh_s" "$tot_min" "$(date -u +%H:%M)" >> "$R/timing.tsv"
  stamp "iter $i DONE in ${tot_min} min (PMPO ${pmpo_s}s | eval ${eval_s}s | collect ${collect_s}s | refresh ${refresh_s}s)"
  i=$((i + 1))
done
stamp "=== FINISHED dyna_$TAG ==="
