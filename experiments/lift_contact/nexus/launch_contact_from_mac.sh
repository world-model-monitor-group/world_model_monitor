#!/usr/bin/env bash
# Copy only the experiment sources. The Nexus login node freezes them before submitting.
set -euo pipefail
base=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
host=${NEXUS_HOST:-sshetty@nexusgroup.umiacs.umd.edu}
usage() { echo "Usage: bash nexus/launch_contact_from_mac.sh {submit|h100|status|download [data.tar.gz]|results [results.tar.gz]}" >&2; exit 2; }
case "${1:-submit}" in
  status)
    [[ $# -eq 1 ]] || usage
    exec ssh "$host" 'root="/fs/nexus-scratch/$USER/CMSC848N/contact_at_lift"; if test -s "$root/source.path"; then bash "$(cat "$root/source.path")/nexus/submit_contact.sh" status; else echo "No contact pipeline recorded at $root"; fi'
    ;;
  download|results)
    [[ $# -le 2 ]] || usage
    mode=$1
    if [[ $mode == results ]]; then
      out=${2:-LIBERO-contact-results.tar.gz}
    else
      out=${2:-LIBERO-contact-data.tar.gz}
    fi
    if [[ -e "$out" || -L "$out" ]]; then echo "File already exists: $out" >&2; exit 1; fi
    archive=$(mktemp "$(dirname "$out")/.contact-download.XXXXXXXX")
    trap 'rm -f -- "$archive"' EXIT
    remote='set -eu; root="/fs/nexus-scratch/$USER/CMSC848N/contact_at_lift"; bash "$(cat "$root/source.path")/nexus/download_contact.sh" "$root"'
    if [[ $mode == results ]]; then remote+=" results"; fi
    ssh -T "$host" "$remote" > "$archive"
    tar -tzf "$archive" >/dev/null
    ln "$archive" "$out"
    echo "Saved $out"
    exit 0 ;;
  submit|h100) [[ $# -le 1 ]] || usage ;;
  *) usage ;;
esac

# Use one SSH login for transfer and submission. Password/Duo prompts use the local terminal.
remote='set -eu
umask 077
root="/fs/nexus-scratch/$USER/CMSC848N/contact_at_lift"
mkdir -p "$root"
stage=$(mktemp -d "$root/incoming.XXXXXXXX")
trap '\''rm -rf -- "$stage"'\'' EXIT
tar -xzf - -C "$stage"
bash "$stage/nexus/submit_contact.sh"'
remote+=" ${1:-submit}"
cd "$base"
COPYFILE_DISABLE=1 tar -czf - -T nexus/contact_files.txt | ssh -T "$host" "$remote"
