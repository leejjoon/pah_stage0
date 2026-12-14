#!/bin/bash
# H100 batch (2026-12-14, user go-ahead): the 4 species slowed by a shared gh200 GPU, copied to neutral_arom_mlmd_v1/h100/ so the gh200 runs of the same species are not overwritten; pods from runpod_pods_arom_h100.tsv only.
# Controller for the aromatic-neutral MLMD pods (neutral_arom_mlmd_v1, 2026-12-14; user go-ahead for the hybrid split and
# for deleting a pod once its copy-back is verified). Every 5 min, for each pod in runpod_pods_arom.tsv still open:
#   pod has DONE_<list> and every "run rc=" line of w_<list>.log is rc=0 -> sha256 of run/ ref/ logs/ on the pod ->
#   rsync to neutral_arom_mlmd_v1/{run,ref,logs} -> sha256sum -c on gh200 -> runpodctl pod delete -> state DONE.
#   Any failure (rc!=0, ssh/rsync error, checksum mismatch) -> state ERROR, pod left running for inspection.
# Usage: setsid nohup bash runpod_ctl_arom.sh > runpod_ctl_arom/ctl.log 2>&1 &
S=/var/tmp/jjlee-pah/spherex_s1; O=$S/neutral_arom_mlmd_v1/h100; C=$S/runpod_ctl_arom_h100; K=~/.runpod/ssh/runpodctl-ssh-key
RP=/home/jjlee/.pixi/bin/runpodctl; mkdir -p $C $O/run $O/ref $O/logs $O/pod_sums
log() { echo "$(date -Is) $*"; }
while true; do
  open=0
  while IFS=$'\t' read -r l id h p; do
    [ "$l" = list ] && continue
    [ -e $C/state_$l ] && continue
    open=$((open + 1))
    S_="ssh -n -i $K -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -p $p root@$h"
    $S_ "test -e /workspace/b/DONE_$l" || continue
    w=$($S_ "cat /workspace/b/w_$l.log") || { log "$l: cannot read worker log"; continue; }
    nrc=$(grep -c "run rc=" <<< "$w"); nok=$(grep -c "run rc=0 " <<< "$w"); nsp=$($S_ "grep -c . /workspace/b/lists/$l.txt")
    if [ "$nok" -ne "$nsp" ] || [ "$nrc" -ne "$nsp" ]; then
      log "$l: ERROR rc lines $nok ok / $nrc of $nsp species; pod $id left running"; echo ERROR > $C/state_$l; continue
    fi
    if ! $S_ "cd /workspace/b && find run ref logs -type f | sort | xargs sha256sum > sums_$l.txt"; then
      log "$l: ERROR sha256 on pod"; echo ERROR > $C/state_$l; continue; fi
    R="rsync -rlt -e \"ssh -i $K -p $p\""
    if ! eval $R root@$h:/workspace/b/sums_$l.txt $O/pod_sums/ || ! eval $R root@$h:/workspace/b/run/ $O/run/ \
       || ! eval $R root@$h:/workspace/b/ref/ $O/ref/ || ! eval $R root@$h:/workspace/b/logs/ $O/logs/ \
       || ! eval $R root@$h:/workspace/b/w_$l.log $O/pod_sums/; then
      log "$l: ERROR rsync"; echo ERROR > $C/state_$l; continue; fi
    if (cd $O && sha256sum -c --quiet pod_sums/sums_$l.txt); then
      log "$l: copied and verified ($(grep -c . $O/pod_sums/sums_$l.txt) files); deleting pod $id"
      $RP pod delete $id > $C/delete_$l.log 2>&1 && echo DONE > $C/state_$l || { log "$l: delete failed (see delete_$l.log)"; echo DELETE_FAILED > $C/state_$l; }
    else
      log "$l: ERROR checksum mismatch; pod $id left running"; echo ERROR > $C/state_$l
    fi
  done < $S/runpod_pods_arom_h100.tsv
  [ $open -eq 0 ] && { log "all pods closed"; break; }
  sleep 300
done
