#!/bin/bash
# Stop VESSL jobs when the credit spent reaches a limit (SPHEREx S1 gap-fill DFT, user limit $450 of $500, 2026-11-29).
# Every 5 min: read the balance (vesslctl billing show); spent = START - balance. When spent >= LIMIT - MARGIN, terminate
# every running/pending job whose name starts with PREFIX. MARGIN covers billing lag and the 5-min poll (6 H100 burn
# ~$21/h, ~$2 per poll). Exits when no PREFIX job is left running. Run detached:
#   setsid nohup bash d1/vessl_budget_guard.sh > /var/tmp/jjlee-pah/spherex_s1/budget_guard.log 2>&1 &
START=${START:-500}; LIMIT=${LIMIT:-450}; MARGIN=${MARGIN:-5}; PREFIX=${PREFIX:-pah-aliph-}
V=${VESSLCTL:-$HOME/.local/bin/vesslctl}
echo "guard start $(date -Is): start \$$START, limit \$$LIMIT, margin \$$MARGIN, prefix $PREFIX"
fails=0
while true; do
  bal=$(timeout 60 $V billing show 2>/dev/null | awk '/Balance:/{gsub(/[$,]/,"",$2); print $2}')
  jobs=$(timeout 60 $V job list --per-page 100 2>/dev/null | awk -v p="$PREFIX" 'index($2,p)==1 && $3 ~ /running|created|scheduling|pending|initializing/ {print $1}')
  if [ -z "$bal" ]; then
    fails=$((fails+1)); echo "$(date -Is) billing read failed ($fails)"
    [ $fails -ge 6 ] && echo "$(date -Is) WARNING: 30 min without a balance reading (token expired?)"
    sleep 300; continue
  fi
  fails=0
  spent=$(awk -v s=$START -v b=$bal 'BEGIN{printf "%.2f", s-b}')
  echo "$(date -Is) balance \$$bal spent \$$spent active: $(echo $jobs | wc -w)"
  if awk -v sp=$spent -v l=$LIMIT -v m=$MARGIN 'BEGIN{exit !(sp >= l-m)}'; then
    echo "$(date -Is) LIMIT reached: terminating $jobs"
    for j in $jobs; do timeout 60 $V job terminate $j -y; done
    exit 0
  fi
  [ -z "$jobs" ] && { echo "$(date -Is) no active $PREFIX jobs; guard exits"; exit 0; }
  sleep 300
done
