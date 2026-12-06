#!/usr/bin/env bash
# Submit from a Nexus login node. No model loading or simulation takes place on the login node.
set -euo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export NEXUS_WORK=${NEXUS_WORK:-/fs/nexus-scratch/$USER/CMSC848N}
export CONTACT_ROOT=${CONTACT_ROOT:-$NEXUS_WORK/contact_at_lift}
export CONTACT_REPO=${CONTACT_REPO:-$CONTACT_ROOT/group_repo}
receipt="$CONTACT_ROOT/jobs.tsv"

if [[ ${1:-submit} == status ]]; then
  if [[ -s "$receipt" ]]; then
    cat "$receipt"
    ids=$(awk '!seen[$2]++ {print $2}' "$receipt" | paste -sd, -)
    sacct -X -j "$ids" --format=JobID,JobName,State,ExitCode,Elapsed
  else
    echo "No submitted contact jobs at $CONTACT_ROOT"
  fi
  for key in baseline_run.txt dataset.path results.path; do
    if [[ -s "$CONTACT_ROOT/$key" ]]; then echo "$key: $(cat "$CONTACT_ROOT/$key")"; fi
  done
  exit 0
fi
mode=${1:-submit}
[[ ( $mode == submit || $mode == h100 ) && $# -le 1 ]] || { echo "Usage: $0 [submit|h100|status]" >&2; exit 2; }
umask 077
mkdir -p "$CONTACT_ROOT/sources" "$CONTACT_ROOT/logs"
exec 9>"$CONTACT_ROOT/.submit.lock"
flock -n 9 || { echo "A submission for $CONTACT_ROOT is already in progress." >&2; exit 1; }
cd "$src"
mapfile -t files < nexus/contact_files.txt
checks=$(sha256sum "${files[@]}")
fingerprint=$(printf '%s\n' "$checks" | sha256sum | cut -d' ' -f1)
release="$CONTACT_ROOT/sources/$fingerprint"
if [[ ! -d $release ]]; then
  stage=$(mktemp -d "$CONTACT_ROOT/sources/stage.XXXXXXXX")
  trap 'rm -rf -- "$stage"' EXIT
  tar -cf - "${files[@]}" | tar -xf - -C "$stage"
  printf '%s\n' "$checks" > "$stage/SHA256SUMS"
  (cd "$stage" && sha256sum --check --quiet SHA256SUMS)
  mv -T "$stage" "$release"
  trap - EXIT
fi
cd "$release"
sha256sum --check --quiet SHA256SUMS
if [[ -s $receipt ]]; then
  # Do not race already queued work for this dataset, even if the launcher changed.
  active=$(squeue -h -u "$USER" -o '%A')
  if [[ -n $active ]] && awk 'NR==FNR{ids[$2]=1;next} ($1 in ids){found=1} END{exit !found}' "$receipt" <(printf '%s\n' "$active"); then
    if ! awk '$1=="env" {full=0} $1=="score" {full=1} END{exit !full}' "$receipt"; then
      echo "Some stages were accepted before submission stopped. Check status, then resubmit when those jobs finish." >&2
      exit 1
    fi
    echo "Contact pipeline already queued. Use the status command to see job IDs."
    exit 0
  fi
fi
printf '%s\n' "$release" > "$CONTACT_ROOT/source.path"
account=${CONTACT_ACCOUNT:-nexus}
partition=${CONTACT_PARTITION:-tron}
gpu=${CONTACT_GRES:-gpu:rtxa6000:1}
# Save each accepted ID immediately so partial submissions remain discoverable.
submit() {
  local name=$1 cpus=$2 mem=$3 qos=$4 limit=$5 dependency=$6 gres=$7
  shift 7
  local job_account=$account job_partition=$partition
  if [[ $mode == h100 && -n $gres ]]; then
    gres=gpu:h100-sxm:1
    job_account=scavenger
    job_partition=scavenger
    qos=scavenger
  fi
  local opts=(--parsable --nodes=1 --ntasks=1 --account="$job_account" --partition="$job_partition"
              --qos="$qos" --cpus-per-task="$cpus" --mem="$mem" --time="$limit" --chdir="$release"
              --export=ALL --job-name="contact_$name" --output="$CONTACT_ROOT/logs/%x-%j.log")
  if [[ -n $dependency ]]; then opts+=(--dependency="$dependency" --kill-on-invalid-dep=yes); fi
  if [[ -n $gres ]]; then opts+=(--gres="$gres"); fi
  local id
  id=$(sbatch "${opts[@]}" "$@") || return $?
  id=${id%%;*}
  [[ $id =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch receipt: $id" >&2; return 1; }
  printf '%s\t%s\t%s\n' "$name" "$id" "$fingerprint" >> "$receipt"
  echo "$name: $id" >&2
  printf '%s' "$id"
}

env_job=$(submit env 4 16G default 03:00:00 '' '' nexus/contact_evaluate.sh env "$CONTACT_ROOT")
collect_job=$(submit collect 8 48G medium "${CONTACT_COLLECT_TIME:-04:00:00}" '' "$gpu" nexus/contact_collect.sh)
export_job=$(submit export 4 16G default 03:00:00 "afterok:$collect_job" '' nexus/contact_evaluate.sh export "$CONTACT_ROOT")
model_jobs=()
for model in qwen7b guardian-vanilla guardian-thinking ifailsense; do
  model_limit=02:00:00
  if [[ $model == guardian-thinking ]]; then model_limit=03:00:00; fi
  id=$(submit "$model" 4 48G medium "${CONTACT_MODEL_TIME:-$model_limit}" "afterok:$env_job:$export_job" "$gpu" nexus/contact_evaluate.sh model "$CONTACT_ROOT" "$model")
  model_jobs+=("$id")
done
all_models=$(IFS=:; echo "${model_jobs[*]}")
score_job=$(submit score 4 16G default 02:00:00 "afterany:$all_models,afterok:$export_job" '' nexus/contact_evaluate.sh score "$CONTACT_ROOT")
echo "Pipeline accepted. Final score job: $score_job"
echo "Logs: $CONTACT_ROOT/logs"
echo "Run location once collected: $CONTACT_ROOT/baseline_run.txt"
