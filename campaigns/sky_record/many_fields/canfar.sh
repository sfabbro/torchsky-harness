#!/usr/bin/env bash
# Prepare the fields, train the rule or test it, in a headless session on CANFAR.
#
#   canfar.sh prepare SET ARGS...          take fields that nobody has taken yet, several at a time, until none is left
#   canfar.sh add SET BASE OUT             the same with Hubble's filters in SET, added to the fields prepared for BASE;
#                                          writes OUT/prepared, with links to the fields of BASE that Hubble did not see
#   canfar.sh ground SET BASE OUT          the same with MegaCam's filters
#   canfar.sh train SET NAME ARGS...       train.py; writes trained/NAME.pt
#   canfar.sh sure SET NAME PART ARGS...   sure.py collect; writes trained/NAME.rows/PART.pt
#   canfar.sh learn SET NAME               sure.py learn, from all these rows; writes trained/NAME.sure.pt
#   canfar.sh answers SET NAME PART ARGS...  answers.py collect, with NAME.sure.pt; writes trained/NAME.answers/PART.pt
#   canfar.sh squares SET NAME             sums.py learn, from all these answers; writes trained/NAME.squares.pt
#   canfar.sh reads SET NAME PART ARGS...  reads.py make, with the stated errors of these networks; writes
#                                          trained/NAME.reads/PART.pt
#   canfar.sh score SET NAME PART ARGS...  score.py, with the stated errors of the last step if they are there; writes
#                                          trained/NAME.scores/PART.json
#   canfar.sh picture SET NAME PART ARGS...  picture.py, in the same way; writes trained/NAME.scores/PART.png
#   canfar.sh survey SET NAME ARGS...      survey.py tiles, for the blocks that survey.py plan has written to SET.json; needs
#                                          no fields and no rule; several sessions share the work; writes survey/NAME/
#   canfar.sh compare OTHER NAME ARGS...   survey.py compare, for two maps of the same tiles; writes
#                                          survey/NAME-OTHER.json
#   canfar.sh atlas SET NAME RA DEC SIDE ARGS...  when all tiles are there: survey.py report, which writes
#                                          survey/NAME.json and all sources to survey/NAME.fits; motions.py, if there are
#                                          two dates, which writes survey/NAME.dates.json; and survey.py plane, which
#                                          writes one map per filter to survey/NAME.map/
#   canfar.sh pictures KIND NAME RA DEC SIDE BANDS ARGS...  survey.py plane, in cells half as wide, and zoom.py; writes a
#                                          picture of three filters to survey/NAME.map/KIND.tar
#   canfar.sh noise SET NAME ARGS...       noise.py, for the training fields; writes a file .noise beside each
#   canfar.sh blur SET NAME ARGS...        blur_error.py sample; writes trained/NAME.blur/
#   canfar.sh pattern SET NAME PART ARGS...  pattern.py survey, which needs no rule; writes trained/NAME.scores/PART.json
#   canfar.sh clean SET OUT ARGS...        pattern.py clean; writes the fields without the pattern of the detectors to
#                                          OUT/prepared
#   canfar.sh jobs FOLDER [MINUTES]        runs what submit.py later has put there, each with the code that it was sent
#                                          with, one after the other, until there has been nothing for so many minutes;
#                                          several sessions can share a folder
#
# The jobs that take a rule can take several sets at once, separated by commas.
#
# Everything lasting is in $MANY_FIELDS: this script and its code in code/ (see submit.py), SET.json with the fields, and
# what the sessions add: SET/taken (one folder per field), SET/prepared, SET/logs, trained/ and logs/.
set -euo pipefail

JOB=${1:?a job}
SET=${2:?a set of fields}
shift 2
ROOT=${MANY_FIELDS:?the folder of the campaign on /arc}
CODE=${BASH_SOURCE[0]%.sh}
WORK=${SCRATCH:-/scratch}/many_fields/${CODE##*/}
export PYTHONNOUSERSITE=1 TMPDIR=$WORK/tmp PIP_CACHE_DIR=$WORK/pip
unset PYTHONPATH
export OMP_NUM_THREADS=${MANY_CORES:-$(nproc)} # nproc follows it
# keep freed memory: else every step gives gigabytes back and gets them anew, page by page
export MALLOC_ARENA_MAX=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=68719476736 MALLOC_TOP_PAD_=268435456
mkdir -p "$TMPDIR" "$WORK/code" "$ROOT"/{trained,logs}
exec > >(tee -a "$ROOT/logs/$JOB-${skaha_sessionid:-$HOSTNAME}.log") 2>&1
echo "$0 $JOB $SET $* on $(nproc) of $(grep -m 1 'model name' /proc/cpuinfo), $(date -u +%FT%TZ)"

if [ "$JOB" = jobs ]; then
  last=$SECONDS
  while ((SECONDS - last < 60 * ${1:-30})); do
    for path in "$ROOT/$SET"/*.job; do
      mine=${path%.job}.${skaha_sessionid:-$HOSTNAME}
      mv "$path" "$mine" 2>/dev/null || continue # there is none, or another session has it
      read -r code words <"$mine" || true # no new line at its end
      read -ra words <<<"$words"
      [[ $code =~ ^[0-9a-f]{12}$ ]] && bash "$ROOT/code/$code.sh" "${words[@]}" || echo "failed: $code ${words[*]}"
      last=$SECONDS
      break # look for the first one again
    done
    sleep 10
  done
  exit
fi

python=$WORK/venv/bin/python
install() { "$python" -m pip install -q "$@"; }

whole() { # a file that was just sent can still have gaps here; the name is made from what is in both
  [ "$(cat "$CODE.tar" "$CODE.sh" | sha256sum | cut -c 1-12)" = "${CODE##*/}" ]
}

ready() { # unpack the code and install what it needs
  for _ in {1..60}; do whole && break || sleep 5; done
  whole
  tar -xf "$CODE.tar" -C "$WORK/code"
  for candidate in python3.13 python3.12 python3; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
      base=$candidate
      break
    fi
  done
  "${base:?needs Python 3.12 or later}" -m venv "$WORK/venv"
  where=cpu
  if command -v nvidia-smi >/dev/null; then
    where=cu130
    nvidia-smi
  fi
  install "torch==2.14.0" --index-url "https://download.pytorch.org/whl/$where"
  install numpy
  cd "$WORK/code"
  install "torchfits>=1.3.3" scikit-build-core nanobind cmake ninja setuptools wheel
  rm -rf "$WORK/torchsky" && mv torchsky "$WORK/torchsky" # out of the way of the installed one
  PATH=$WORK/venv/bin:$PATH install --no-build-isolation --no-deps "$WORK/torchsky"
  (cd / && "$python" -c "import torchsky.experimental.record as r; print('torchsky from', r.__file__)")
  echo "ready $(date -u +%FT%TZ)"
  touch "$WORK/ready"
}
[ -e "$WORK/ready" ] || ready # the first job of a list has done it for the others
cd "$WORK/code"

link() { # to the fields of all sets that are there by now
  local one path
  for one in ${SET//,/ }; do
    for path in "$ROOT/$one"/prepared/*; do
      [ -e "$FIELDS/${path##*/}" ] || ln -s "$path" "$FIELDS/"
    done
  done
}

case $JOB in
  prepare) step=prepare.py ;;
  add) step=add_hubble.py ;;
  ground) step=add_ground.py ;;
  train | learn | sure | squares | answers | reads | score | picture | survey | compare | atlas | pictures | noise | pattern | clean | blur) step= ;;
  *) echo "no job $JOB" && exit 1 ;;
esac
if [ -n "$step" ]; then
  mkdir -p "$ROOT/$SET"/{taken,prepared,logs}
  places=("$ROOT/$SET/prepared")
  if [ "$JOB" != prepare ]; then
    BASE=$ROOT/${1:?the set to add to}/prepared
    OUT=$ROOT/${2:?a name for both}/prepared
    shift 2
    mkdir -p "$OUT"
    places=("$BASE" "$OUT")
  fi
  more=("$@")
else
  FIELDS=$WORK/fields/$SET
  NAME=${1:?a name for the rule, or for the new set}
  RULE=$ROOT/trained/$NAME
  shift
  mkdir -p "$FIELDS"
  case $JOB in clean | survey | compare | atlas | pictures) ;; *) mkdir -p "$RULE.rows" "$RULE.answers" "$RULE.scores" ;; esac
  case $JOB in learn | squares | survey | compare | atlas | pictures) ;; *) link ;; esac
fi
case $JOB in
  train)
    while sleep 60; do link; done & # fields may still be coming in
    exec "$python" train.py "$FIELDS" "$RULE.pt" "$@"
    ;;
  learn) exec "$python" sure.py learn "$RULE.sure.pt" "$RULE.rows"/*.pt ;;
  sure)
    part=${1:?a name for the rows}
    shift
    exec "$python" sure.py collect "$FIELDS" "$RULE.pt" "$RULE.rows/$part.pt" "$WORK/blur" "$@"
    ;;
  squares) exec "$python" sums.py learn "$RULE.squares.pt" "$RULE.answers"/*.pt ;;
  answers)
    part=${1:?a name for the answers}
    shift
    exec "$python" answers.py collect "$FIELDS" "$RULE.pt" "$RULE.sure.pt" "$RULE.answers/$part.pt" "$WORK/blur" "$@"
    ;;
  reads)
    part=${1:?a name for the sums}
    shift
    mkdir -p "$RULE.reads"
    for net in sure squares; do
      [ -e "$RULE.$net.pt" ] && set -- "--$net" "$RULE.$net.pt" "$@"
    done
    exec "$python" reads.py make "$FIELDS" "$RULE.pt" "$RULE.reads/$part.pt" "$WORK/blur" "$@"
    ;;
  score)
    part=${1:?a name for the scores}
    shift
    [ -e "$RULE.sure.pt" ] && set -- --sure "$RULE.sure.pt" "$@"
    exec "$python" score.py "$FIELDS" "$RULE.pt" "$RULE.scores/$part.json" "$WORK/blur" "$@"
    ;;
  picture)
    part=${1:?a name for the picture}
    shift
    install matplotlib
    [ -e "$RULE.sure.pt" ] && set -- --sure "$RULE.sure.pt" "$@"
    exec "$python" picture.py --targets "$ROOT/nircam.json" "$FIELDS" "$RULE.pt" "$RULE.scores/$part.png" "$WORK/blur" "$@"
    ;;
  survey)
    mkdir -p "$ROOT/survey/$NAME"
    df -h "$WORK" # a block of tiles needs up to 16 GB of files, for each process
    many=$(nproc) device=(--device cpu) makers=() failed=0
    if command -v nvidia-smi >/dev/null; then # one process would leave most of the GPU idle
      many=$((many < 4 ? many : 4))
      device=(--device cuda --share "$many")
      export OMP_NUM_THREADS=1
    else
      many=$((many / 4))
      export OMP_NUM_THREADS=4
    fi
    for ((k = 0; k < many; k++)); do
      "$python" survey.py tiles "$ROOT/$SET.json" "$ROOT/survey/$NAME" "$WORK/survey/$k" "${device[@]}" "$@" &
      makers+=($!)
    done
    for one in "${makers[@]}"; do wait "$one" || failed=1; done
    exit "$failed"
    ;;
  compare)
    exec "$python" survey.py compare "$ROOT/survey/$NAME" "$ROOT/survey/$SET" "$ROOT/survey/$NAME-$SET.json" "$@"
    ;;
  atlas)
    made=$ROOT/survey/$NAME where=("${1:?right ascension}" "${2:?declination}" "${3:?degrees}")
    shift 3
    "$python" survey.py report "$made" "$made.json" "$@"
    if [ -d "$made/dates" ]; then "$python" motions.py "$made/dates" "$made.dates.json" --colours "$made.fits" "$@"; fi
    exec "$python" survey.py plane "$made" "$made.map" "${where[@]}"
    ;;
  pictures)
    made=$ROOT/survey/$NAME where=("${1:?right ascension}" "${2:?declination}" "${3:?degrees}")
    bands=${4:?three filters, from blue to red}
    shift 4
    install pillow
    mkdir -p "$made.map"
    "$python" survey.py plane "$made" "$WORK/$NAME" "${where[@]}" --cell 0.1 --bands "$bands"
    "$python" zoom.py "$WORK/$NAME" "$WORK/$NAME.$SET" "$bands" "$@"
    tar -cf "$made.map/$SET.tar" -C "$WORK/$NAME.$SET" .
    rm -rf "${WORK:?}/$NAME" "${WORK:?}/$NAME.$SET"
    exit
    ;;
  noise) exec "$python" noise.py "$FIELDS" "$RULE.pt" "$RULE.sure.pt" "$WORK/blur" "$@" ;;
  blur) exec "$python" blur_error.py sample "$FIELDS" "$RULE.pt" "$RULE.sure.pt" "$RULE.blur" "$WORK/blur" "$@" ;;
  pattern)
    part=${1:?a name for the result}
    shift
    exec "$python" pattern.py survey "$FIELDS" "$RULE.scores/$part.json" "$WORK/blur" "$@"
    ;;
  clean) exec "$python" pattern.py clean "$FIELDS" "$ROOT/$NAME/prepared" "$WORK/blur" "$@" ;;
esac

take() { # print the next field and mark it as taken; fail when none is left
  local name
  for name in $("$python" -c "import json, sys; print(*(f['name'] for f in json.load(open(sys.argv[1]))))" "$ROOT/$SET.json"); do
    if mkdir "$ROOT/$SET/taken/$name" 2>/dev/null; then
      echo "$name"
      return 0
    fi
  done
  return 1
}

work() {
  local name log steps
  while name=$(take); do
    log=$ROOT/$SET/logs/$name.log
    if "$python" "$step" "$ROOT/$SET.json" "$name" "${places[@]}" "$WORK/$name" --threads 4 ${more[@]+"${more[@]}"} >"$log" 2>&1; then
      tail -n 1 "$log"
    else
      echo "$name failed: $(tail -n 1 "$log")"
    fi
    rm -rf "${WORK:?}/$name"
  done
}

workers=()
for ((k = 0; k < $(nproc) / 4; k++)); do
  work &
  workers+=($!)
done
wait "${workers[@]}" # a bare wait would wait for tee too, which ends after this script
if [ "$JOB" != prepare ]; then
  for path in "$BASE"/*; do
    [ -e "$OUT/${path##*/}" ] || ln -s "$path" "$OUT/"
  done
fi
echo "no field left $(date -u +%FT%TZ)"
