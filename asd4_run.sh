#!/bin/bash
cd /home/claude/m3
env $(cat /tmp/replay_env) SIWON_SEGCHUNK=1 SIWON_TPFB=1 REF_T=$3 NAMEMISS_PTS=pts:15:.56,18:.61,21:.34,25:.27 JA_PTS=$4 NOUNKEEP=0.655 NOUNKEEP_SET=all CDI_MARGIN=1 AOA_TAG=$1 python3 /tmp/hippo_replay.py $2 ${2}_m24 $1 > $1.log 2> $1.err &
P=$!
while kill -0 $P 2>/dev/null; do
  if grep -q '"개월": 15' $1.log 2>/dev/null; then sleep 20; kill $P; break; fi
  sleep 15
done
