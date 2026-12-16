#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=$(mktemp -d "$PWD/recovery-XXXXXX")
printf '%s\n' "$dest"
remote=(ssh -T -S "$(cat socket)" -o BatchMode=yes -o ProxyCommand=false eco-a100)
"${remote[@]}" 'cd /root/onptq && test "$(cat exit_status)" = 0 && test -r run01/done.json && sha256sum --quiet -c frozen.sha256 && sha256sum run01/* warm.log launch.log exit_status frozen.sha256' > "$dest/remote.sha256"
"${remote[@]}" 'cd /root/onptq && tar cf - run01 warm.log launch.log exit_status frozen.sha256' | tar xf - -C "$dest"
cmp "$dest/frozen.sha256" frozen.sha256
for f in selected/*; do cmp "$f" "$dest/run01/${f##*/}"; done
(cd "$dest" && shasum -a 256 -c remote.sha256)
printf '%s\n' "$dest" > verified_transfer
