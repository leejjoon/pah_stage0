#!/bin/bash
# Queue worker for neutral_mlmd_v1: pops the next xyz (largest first) from queue.txt under flock and runs
# d1/neutral_aliph_mlmd.sh on it. Usage: worker.sh <GPU>. Remove lines from queue.txt to drain.
O=/var/tmp/jjlee-pah/spherex_s1/neutral_mlmd_v1; G=$1; mkdir -p $O/lists
while true; do
  x=$(flock $O/queue.lock bash -c "head -1 $O/queue.txt; sed -i 1d $O/queue.txt")
  [ -z "$x" ] && break
  echo "$x" > $O/lists/$(basename $x .xyz).txt
  bash ~/projects/pah_check01/d1/neutral_aliph_mlmd.sh $O/lists/$(basename $x .xyz).txt $O $G
done
echo "== worker GPU $G: queue empty $(date -Is)"
