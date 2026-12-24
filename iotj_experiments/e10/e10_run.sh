#!/usr/bin/env bash
# E10 run driver (operator script). Usage: e10_run.sh <sequential|concurrent>
set -uo pipefail
MODE=$1; REPO=/home/sannan/VFL-SCVD-TIFS; cd $REPO
OUT=iotj_experiments/results/e10/$MODE
[ -e $OUT/summary.json ] && { echo "$OUT exists"; exit 1; }
mkdir -p $OUT
COORD=192.168.63.144
SSHO="-o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15"
declare -A H=( [validator_00]="sannan@192.168.64.149 id_ed25519_e9 pi5" [validator_01]="sannan@192.168.64.141 id_ed25519_e9 jetson" [validator_02]="digiserver@192.168.68.131 id_ed25519_uavtb server" )
PY="env -u PURECHAIN_PRIVATE_KEY .venv/bin/python -B -W ignore iotj_experiments/e10/run_with_crypto.py"
WD=/tmp/claude-1000/s/754440038569/scratchpad/e10_local_$MODE; rm -rf $WD; mkdir -p $WD
{ echo "coordinator $(date -u +%FT%TZ) $(uptime)"; } > $OUT/load_before.txt
for v in validator_00 validator_01 validator_02; do set -- ${H[$v]}
  echo "$3 $(timeout 20 ssh $SSHO -i ~/.ssh/$2 $1 uptime)" >> $OUT/load_before.txt
  timeout 30 ssh $SSHO -i ~/.ssh/$2 $1 "cd e10_bundle && rm -rf work_$MODE && (setsid nohup env -u PURECHAIN_PRIVATE_KEY .venv-e10/bin/python -B -W ignore scripts/iotj_validators_net.py --serve $v --port 47110 --allow $COORD --workdir work_$MODE > serve_${MODE}_$v.out 2>&1 < /dev/null &)"
done
(setsid nohup $PY scripts/iotj_validators_net.py --serve validator_03 --port 47113 --allow 127.0.0.1 --workdir $WD > $OUT/serve_validator_03.out 2>&1 < /dev/null &)
sleep 25
python3 - "$OUT" "$WD" <<'PY'
import json, subprocess, sys
out, wd = sys.argv[1], sys.argv[2]
H = {"validator_00": ("sannan@192.168.64.149", "id_ed25519_e9", "pi5", "192.168.64.149"),
     "validator_01": ("sannan@192.168.64.141", "id_ed25519_e9", "jetson", "192.168.64.141"),
     "validator_02": ("digiserver@192.168.68.131", "id_ed25519_uavtb", "server", "192.168.68.131")}
mode = out.rstrip("/").split("/")[-1]
hosts = {}
for v, (login, key, label, ip) in H.items():
    txt = subprocess.run(["ssh", "-o", "BatchMode=yes", "-i", f"/home/sannan/.ssh/{key}", login,
                          f"cat e10_bundle/work_{mode}/hello_{v}.json"], capture_output=True, text=True, timeout=30).stdout
    d = json.loads(txt)
    hosts[v] = {"host": ip, "port": d["port"], "public_key": d["public_key"], "label": label}
d = json.load(open(f"{wd}/hello_validator_03.json"))
hosts["validator_03"] = {"host": "127.0.0.1", "port": d["port"], "public_key": d["public_key"], "label": "desktop"}
json.dump(hosts, open(f"{wd}/hosts.json", "w"), indent=1)
print("registered", {k: v["label"] for k, v in hosts.items()})
PY
EXTRA=""; [ "$MODE" = concurrent ] && EXTRA="--concurrent"
$PY scripts/iotj_validators_net.py --hosts $WD/hosts.json --run-dir iotj_experiments/runs/cv/iotj_cv_f0_s20261124_fedavg --out $OUT --rounds 1-5 $EXTRA > $OUT/coordinator.out 2>&1
echo "coordinator rc=$?"; tail -1 $OUT/coordinator.out
sleep 3
for v in validator_00 validator_01 validator_02; do set -- ${H[$v]}
  timeout 30 ssh $SSHO -i ~/.ssh/$2 $1 "cd e10_bundle; cat serve_${MODE}_$v.out | tail -2 | cut -c1-200; ps -eo pid,args | grep '[v]alidators_net.py --serve' || echo '$3 validator exited'" > $OUT/serve_$v.tail 2>&1
  cat $OUT/serve_$v.tail | tail -1
done
ps -eo pid,args | grep "[v]alidators_net.py --serve validator_03" || echo "desktop validator exited"
