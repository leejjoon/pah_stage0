#!/bin/bash
# runpod_ctl.sh: overnight controller for the 6 RunPod L40S pods of neutral_mlmd_v1 (user decision 2026-12-10 20:40 KST:
# when a pod finishes its list, it takes the smallest species left in the gh200 queue instead of being deleted).
# Every 5 min, for each pod (runpod_pods.tsv) whose current list has its DONE_<list> marker:
#   1. sha256 of run/* ref/* on the pod -> rsync run/ ref/ logs/ into neutral_mlmd_v1/ -> sha256sum -c on gh200
#      (sums kept in neutral_mlmd_v1/pod_sums/). Any species with rc!=0 or a failed check: pod is left alone (ERROR).
#   2. Pop the LAST line of queue.txt (smallest; gh200 workers pop the head) under the same flock, upload the xyz,
#      start pod_worker.sh on a one-species list. If the queue is empty: delete the pod (runpodctl pod delete <id>).
# As run on 2026-12-10/11 the extra lists were all named p#x (bug, fixed below): a stale DONE_p#x made the controller
# pop more species and delete pods while they still ran; 13 species were lost and rerun on gh200. It also has no alert
# for the ERROR state (p4's GPU ECC failure went unnoticed for ~11 h): watch ctl.log and runpod_ctl/*.state.
# State: runpod_ctl/<p#>.cur (current list name), <p#>.state (run|deleted|ERROR ...). Log: runpod_ctl/ctl.log.
S1=/var/tmp/jjlee-pah/spherex_s1; O=$S1/neutral_mlmd_v1; C=$S1/runpod_ctl; K=~/.runpod/ssh/runpodctl-ssh-key
RP=/home/jjlee/.pixi/bin/runpodctl
mkdir -p $C $O/pod_sums
log() { echo "$(date -Is) $*" >> $C/ctl.log; }
handle() {  # l id host port
  local l=$1 id=$2 h=$3 p=$4 S="ssh -n -i $K -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -p $4 root@$3"
  [ -f $C/$l.cur ] || echo $l > $C/$l.cur
  [ -f $C/$l.state ] || echo run > $C/$l.state
  [ "$(cat $C/$l.state)" = run ] || return 0
  local cur=$(cat $C/$l.cur)
  timeout 60 $S "test -f /workspace/b/DONE_$cur" || return 0
  log "$l ($id): list $cur done"
  local bad=$(timeout 60 $S "cd /workspace/b; grep -h 'run rc=' w_*.log | grep -vc 'rc=0'")
  [ -z "$bad" ] && { log "$l: ssh failed, retry later"; return; }
  if [ "$bad" != 0 ]; then echo "ERROR rc!=0 in $cur" > $C/$l.state; log "$l ERROR: $bad runs with rc!=0"; return; fi
  timeout 3600 $S "cd /workspace/b; sha256sum run/* ref/* > SUMS_$cur" || { log "$l sha256 on pod failed, retry later"; return; }
  timeout 7200 rsync -rlt -e "ssh -i $K -p $p" root@$h:/workspace/b/run root@$h:/workspace/b/ref root@$h:/workspace/b/logs $O/ \
    || { log "$l rsync failed, retry later"; return; }
  rsync -t -e "ssh -i $K -p $p" root@$h:/workspace/b/SUMS_$cur $O/pod_sums/${l}_$cur.sha256 || { log "$l sums copy failed"; return; }
  rsync -t -e "ssh -i $K -p $p" "root@$h:/workspace/b/w_*.log" $O/pod_sums/ 2>/dev/null
  if ! (cd $O && sha256sum --quiet -c pod_sums/${l}_$cur.sha256 >> $C/ctl.log 2>&1); then
    echo "ERROR sha256 mismatch after $cur" > $C/$l.state; log "$l ERROR: sha256 mismatch"; return; fi
  log "$l: $(wc -l < $O/pod_sums/${l}_$cur.sha256) files copied and verified"
  local x=$(flock $O/queue.lock bash -c "tail -1 $O/queue.txt; sed -i '\$d' $O/queue.txt")
  if [ -z "$x" ]; then
    grep -q "^$l	$id	" $S1/runpod_pods.tsv || { log "$l: id $id not in tsv, not deleting"; return; }
    $RP pod delete $id >> $C/ctl.log 2>&1 && { echo deleted > $C/$l.state; log "$l: queue empty, pod $id deleted"; } \
      || log "$l: delete of $id failed, retry later"
    return
  fi
  local j n nl  # separate assignments: in one `local` line, ${l}x$n expanded before n was set (bug of the 2026-12-10 run)
  j=$(basename $x .xyz); n=$(( $(ls $C/$l.x* 2>/dev/null | wc -l) + 1 )); nl=${l}x$n
  echo $j > $C/$nl.species
  if rsync -t -e "ssh -i $K -p $p" $x root@$h:/workspace/b/xyz/ && timeout 60 $S "cd /workspace/b; echo $j.xyz > lists/$nl.txt; setsid nohup bash pod_worker.sh $nl > w_$nl.log 2>&1 < /dev/null & disown"; then
    echo $nl > $C/$l.cur; touch $C/$l.x$n; log "$l: started $nl = $j"
  else
    flock $O/queue.lock bash -c "echo $x >> $O/queue.txt"; log "$l: start of $j failed, put back in queue"
  fi
}
log "controller start"
while true; do
  while read -u 3 l id h p; do handle $l $id $h $p < /dev/null; done 3< <(tail -n +2 $S1/runpod_pods.tsv)
  [ -z "$(grep -l '^run$' $C/p?.state 2>/dev/null)" ] && [ "$(ls $C/p?.state | wc -l)" = 6 ] && { log "no pod left running; exit"; break; }
  sleep 300
done
