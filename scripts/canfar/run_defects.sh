#!/usr/bin/env bash
# Compare torchsky's defect finder with the public ones (docs/defect-benchmarks.md) in one
# CANFAR headless session without a GPU.
#
#   canfar create headless images.canfar.net/astroai/base:latest --cores 16 --memory 96 \
#     -e CORES=16 -e RUN=defects-001 \
#     -- bash /arc/projects/astroai/torchsky/runs/inputs/run_defects.sh
#
# This file is all it needs. The public tools and the frames are fetched. The answers go to
# $OUT as they come, so a run that was cut off goes on where it stopped if it is started
# again with the same RUN.
#
# Optional env:
#   RUN          name of the run (default defects_<UTC timestamp>)
#   TORCHSKY_ARC_ROOT  durable root (default /arc/projects/astroai/torchsky)
#   OUT          output folder (default $TORCHSKY_ARC_ROOT/runs/campaigns/$RUN)
#   SCRATCH      fast local disk, 40 GB (default /scratch)
#   TSKY_SRC, HARNESS_SRC      source tarballs; if not given, GitHub is asked for
#   TSKY_URL, TSKY_REF         (default https://github.com/sfabbro/torchsky main)
#   HARNESS_URL, HARNESS_REF   (default https://github.com/sfabbro/torchsky-harness main)
#   CORES        processes, one thread each: the cores of the session (default: what nproc
#                says, which may be those of the whole machine)
#   MAXIMASK     how many of them run MaxiMask, with 5 GB each (default: a third)
#   TOOLS_RAYS, TOOLS_TRAILS   comma lists (default: all tools; empty for none)
#   TIMED_TOOLS_RAYS, TIMED_TOOLS_TRAILS   those that are timed (default: the same)
#   LIKE         only frames whose name holds this
#   EARLIER      folder of an earlier run: the answers of the tools are taken from there, and
#                only what it does not have is asked, such as new frames
#   AGAIN        comma list of the tools that are asked everything again all the same
#                (default torchsky)
#   TIMING       0 to leave out the last part, where one process runs alone (default 1)
#   TORCH_SPEC, TORCHFITS_SPEC   (default torch>=2.14, torchfits>=1.4.1)
#   RUN_PYTHON   an environment that holds everything already; nothing is installed then
set -uo pipefail

RUN=${RUN:-defects_$(date -u +%Y%m%dT%H%M%SZ)}
ARC_ROOT=${TORCHSKY_ARC_ROOT:-/arc/projects/astroai/torchsky}
OUT=${OUT:-$ARC_ROOT/runs/campaigns/$RUN}
SCRATCH=${SCRATCH:-/scratch}
CORES=${CORES:-$(nproc)}
MAXIMASK=${MAXIMASK:-$(((CORES + 2) / 3))}
TOOLS_RAYS=${TOOLS_RAYS-torchsky,astroscrappy,lacosmic,deepcr-acs,deepcr-uvis,deepcr-decam,cosmic-conn,cosmic-conn-acs,weightmask,maximask}
TOOLS_TRAILS=${TOOLS_TRAILS-odle,pyradon,astride,findsat-mrt,torchsky,satdet,rubin-kht,asta,asta-network,weightmask,maximask}
TIMED_TOOLS_RAYS=${TIMED_TOOLS_RAYS-$TOOLS_RAYS}
TIMED_TOOLS_TRAILS=${TIMED_TOOLS_TRAILS-$TOOLS_TRAILS}
LIKE=${LIKE:-}
# One frame of every camera, for the times of the tools with nothing else running.
TIMED_RAYS=${TIMED_RAYS-megacam/844489p_04,omegacam/0_16,coj0m403-kb24-20190515-0123,coj1m003-fa11-20190509-0073,coj2m002-fs01-20190429-0066}
TIMED_TRAILS=${TIMED_TRAILS-trails-random/1853337p_05,trails-omegacam/2016-11-10T01:22:53_26}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/session.log") 2>&1
echo "$RUN on $(hostname), $CORES of $(nproc) cores, start $(date -u +%FT%TZ)"
export TMPDIR="$SCRATCH/tmp" PIP_CACHE_DIR="$SCRATCH/pip-cache" MPLCONFIGDIR="$SCRATCH/matplotlib"
export TORCHSKY_DEFECT_PEERS="${TORCHSKY_DEFECT_PEERS:-$SCRATCH/defect-peers}"
export TORCHSKY_DEFECT_FRAMES="${TORCHSKY_DEFECT_FRAMES:-$SCRATCH/defect-frames}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
unset PYTHONPATH
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"

source_tree() { # source_tree <folder> <tarball> <url> <ref>
  [ -e "$1/pyproject.toml" ] && return
  mkdir -p "$1"
  if [ -n "$2" ]; then
    tar -xzf "$2" --strip-components 1 -C "$1"
  else
    git init -q "$1" && git -C "$1" fetch -q --depth 1 "$3" "$4" && git -C "$1" checkout -q FETCH_HEAD
  fi
}

if [ -z "${RUN_PYTHON:-}" ]; then
  HARNESS="$SCRATCH/torchsky-harness"
  source_tree "$SCRATCH/torchsky-src" "${TSKY_SRC:-}" "${TSKY_URL:-https://github.com/sfabbro/torchsky}" "${TSKY_REF:-main}" || exit 5
  source_tree "$HARNESS" "${HARNESS_SRC:-}" "${HARNESS_URL:-https://github.com/sfabbro/torchsky-harness}" "${HARNESS_REF:-main}" || exit 5
  for candidate in ${PYTHON:-} python3.13 python3.12 python3; do
    "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null && break
  done
  RUN_PYTHON="$SCRATCH/venv-defects/bin/python"
  if [ ! -x "$RUN_PYTHON" ]; then
    "$candidate" -m venv "$SCRATCH/venv-defects" || exit 4
  fi
  "$RUN_PYTHON" -m pip install -q "${TORCH_SPEC:-torch>=2.14}" --index-url https://download.pytorch.org/whl/cpu || exit 6
  "$RUN_PYTHON" -m pip install -q numpy scipy astropy "${TORCHFITS_SPEC:-torchfits>=1.4.1}" \
    scikit-build-core nanobind cmake ninja setuptools wheel || exit 6
  "$RUN_PYTHON" -m pip install -q --no-deps --no-build-isolation -e "$HARNESS" || exit 7
  subject="$SCRATCH/torchsky-src"
  [ -n "${TSKY_SRC:-}" ] && subject=$TSKY_SRC
  "$RUN_PYTHON" "$HARNESS/scripts/install_subject.py" "$subject" || exit 7
  cd "$HARNESS" || exit 9
  "$RUN_PYTHON" -m scripts.bootstrap_defect_bench || exit 8
  "$TORCHSKY_DEFECT_PEERS/venv/bin/python" -m pip freeze > "$OUT/pip-freeze.txt"
fi
for task in rays trails; do
  tools=TOOLS_${task^^}
  [ -z "${!tools}" ] || "$RUN_PYTHON" -m benchmarks.bench_defects "$task" --tools "${!tools}" --check || exit 8
done

echo "fetch the frames, $(date -u +%FT%TZ)"
stage() { "$RUN_PYTHON" -m benchmarks.bench_defects "$1" --sets "$2" --like "$LIKE" --stage-only; }
running=()  # a bare "wait" would also wait for the "tee" above
for set in rays:megacam rays:omegacam rays:lco rays:darks-fors2-thin,darks-fors2-thick \
  rays:darks-vimos,darks-wfi rays:acs,uvis trails:trails-known trails:trails-random \
  trails:trails-orbits trails:trails-meerlicht trails:trails-acs,trails-uvis; do
  stage "${set%%:*}" "${set#*:}" &
  running+=($!)
done
missing="some frames are missing, the processes will ask for them again"
for job in "${running[@]}"; do wait "$job" || echo "$missing"; done
stage trails trails-omegacam,trails-omegacam-2 || echo "$missing"

if [ -n "${EARLIER:-}" ]; then
  echo "answers from $EARLIER, but not those of ${AGAIN=torchsky}"
  for answers in "$EARLIER"/answers/*/*/; do
    tool=$(basename "$answers") task=$(basename "$(dirname "$answers")")
    [[ ",$AGAIN," == *",$tool,"* ]] && continue
    mkdir -p "$OUT/answers/$task/$tool"
    for answer in "$answers"*.json; do
      [ -e "$OUT/answers/$task/$tool/${answer##*/}" ] || cp "$answer" "$OUT/answers/$task/$tool/"
    done
  done
fi

work() { # work <processes>: reads lines of "task tools part"
  xargs -r -P "$1" -L 1 bash -c \
    '"$0" -m benchmarks.bench_defects "$1" --tools "$2" --part "$3" --like "$4" --out "$5/answers/$1" > "$5/logs/$1-${2%%,*}-${3%/*}.log" 2>&1 || true' "$RUN_PYTHON"
}
parts() { # parts <task> <tools> <number of parts>
  [ -n "$2" ] || return 0
  for ((k = 0; k < $3; k++)); do echo "$1 $2 $k/$3 '$LIKE' '$OUT'"; done
}
without() { tr , '\n' <<< "$1" | grep -vx "$2" | paste -sd,; }
only() { tr , '\n' <<< "$1" | grep -x "$2"; }

echo "all tools on all frames, $(date -u +%FT%TZ)"
mkdir -p "$OUT/logs" "$OUT/answers"
{ parts rays "$(only "$TOOLS_RAYS" maximask)" "$MAXIMASK"
  parts trails "$(only "$TOOLS_TRAILS" maximask)" "$MAXIMASK"; } | work "$MAXIMASK" &
running=($!)
rest=$((CORES > MAXIMASK ? CORES - MAXIMASK : 1))
{ parts trails "$(without "$TOOLS_TRAILS" maximask)" $((3 * rest))
  parts rays "$(without "$TOOLS_RAYS" maximask)" $((2 * rest)); } | work "$rest" &
running+=($!)
wait "${running[@]}"

if [ "${TIMING:-1}" = 1 ]; then
  echo "one process alone, for the times, $(date -u +%FT%TZ)"
  for task in rays trails; do
    tools=TIMED_TOOLS_${task^^} timed=TIMED_${task^^}
    [ -n "${!timed}" ] && [ -n "${!tools}" ] || continue
    "$RUN_PYTHON" -m benchmarks.bench_defects "$task" --like "${!timed}" --tools "${!tools}" \
      --out "$OUT/timing/$task" --json-out "$OUT/timing_$task.json" | tee "$OUT/timing_$task.md"
  done
fi

code=0
for task in rays trails; do
  tools=TOOLS_${task^^}
  [ -n "${!tools}" ] || continue
  "$RUN_PYTHON" -m benchmarks.bench_defects "$task" --tools "${!tools}" --like "$LIKE" --score-only \
    --out "$OUT/answers/$task" --json-out "$OUT/defects_$task.json" | tee "$OUT/defects_$task.md" || code=1
done
echo "$RUN done, exit code $code, $(date -u +%FT%TZ)"
exit "$code"
