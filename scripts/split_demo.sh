#!/usr/bin/env bash
# End-to-end split-inference demo against a running service.
#
#   docker compose up -d --build       # then: ./scripts/split_demo.sh
#   # or locally (no docker daemon):
#   #   MAX_ACTIVATION_ROWS=64 CREDENTIAL_TTL_SECONDS=30 \
#   #   TEMP_DIR=/tmp/bn_calib_tmp STATE_DIR=/tmp/bn_split_state \
#   #   uvicorn app.main:app &
#   #   RESTART_HOOK=./scripts/restart_local.sh ./scripts/split_demo.sh
#
# Scenario 1: split inference matches whole-network /infer of the same version.
# Scenario 2: version switch (calibration commits v2); an unexpired v1
#             credential keeps computing with v1 stats; new claims get v2.
# Scenario 3: center restart with reused version numbers; unexpired credentials
#             still compute with the originally pinned (old) statistics.
# Scenario 4: credential expiry -- new shards are refused, already accepted
#             shards still produce a result.
set -euo pipefail

BASE="${BASE:-http://127.0.0.1:8000}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PY="${PY:-python3}"
# How the center is restarted in scenario 3. Compose by default; set
# RESTART_HOOK for local (non-docker) runs, e.g. scripts/restart_local.sh.
RESTART_HOOK="${RESTART_HOOK:-docker compose restart api}"

req() { # req METHOD PATH [BODY_FILE]
  local method="$1" path="$2" body="${3:-}"
  if [[ -n "$body" ]]; then
    curl -sS -w '\nHTTP %{http_code}\n' -X "$method" "$BASE$path" \
      -H 'Content-Type: application/json' --data @"$body"
  else
    curl -sS -w '\nHTTP %{http_code}\n' -X "$method" "$BASE$path"
  fi
}

# Extract the JSON body (strip the trailing HTTP status line) into $1.
body_of() { grep -v '^HTTP ' "$2" > "$1"; }

station() { "$PY" "$HERE/station.py" --base "$BASE" --state-dir "$WORK/station_$1" "${@:2}"; }

echo '=== 0. health + current model ==='
req GET /health
req GET /model | tee "$WORK/model0.txt"
V0=$(grep -v '^HTTP ' "$WORK/model0.txt" | "$PY" -c "import json,sys; print(json.load(sys.stdin)['version'])")
echo "current version: $V0"

# A fixed feature set reused across scenarios; split it into two shards.
"$PY" "$HERE/gen_batch.py" 20 1.75 11 > "$WORK/features.json"

# ------------------------------------------------------------ scenario 1
echo
echo '=== 1. split inference == whole-network inference (same version) ==='
station 1 run "$WORK/features.json" --shard-rows 12 | tee "$WORK/s1.txt"
SV=$(grep -o 'version=[0-9]*' "$WORK/s1.txt" | head -1 | cut -d= -f2)
req POST /infer "$WORK/features.json" > "$WORK/full.json"
body_of "$WORK/full_body.json" "$WORK/full.json"
"$PY" - "$WORK/s1.txt" "$WORK/full_body.json" <<'EOF'
import json, re, sys
split_text = open(sys.argv[1]).read()
m = re.search(r"logits:\n((?:\s+[-\d.eE+ ]+\n)+)", split_text)
split_logits = [[float(v) for v in line.split()] for line in m.group(1).strip().splitlines()]
full = json.load(open(sys.argv[2]))
ok = all(
    all(abs(a - b) <= 1e-12 * max(1.0, abs(b)) for a, b in zip(r1, r2))
    for r1, r2 in zip(split_logits, full["logits"])
)
print(f"split logits == /infer logits (version {full['version']}): {ok}")
assert ok
print("predictions match:",
      [int(p) for p in re.search(r"predictions=\[([\d, ]*)\]", split_text).group(1).split(",") if p.strip()]
      == full["predictions"])
EOF

# ------------------------------------------------------------ scenario 2
echo
echo '=== 2. version switch: old credential pinned to v1, new claims get v2 ==='
station 2 claim --ttl 120
CRED2=$("$PY" -c "import json;print(json.load(open('$WORK/station_2/station_state.json'))['claim']['credential'])")
"$PY" "$HERE/gen_batch.py" 8 1.75 21 > "$WORK/feat_a.json"
# Baseline whole-network v1 result for this exact feature set, before switch.
req POST /infer "$WORK/feat_a.json" > "$WORK/full_a.json"
body_of "$WORK/full_a_body.json" "$WORK/full_a.json"
station 2 front "$WORK/feat_a.json" "$WORK/act_a.json"
station 2 shard "$WORK/act_a.json"
req GET "/split/jobs/$CRED2"

echo '--- run a calibration round: v1 -> v2 ---'
req POST /calibration/start > "$WORK/cstart.json"
body_of "$WORK/cstart_body.json" "$WORK/cstart.json"
SID=$("$PY" -c "import json; print(json.load(open('$WORK/cstart_body.json'))['session_id'])")
"$PY" "$HERE/gen_batch.py" 90 3.25 31 > "$WORK/calib1.json"
req POST "/calibration/$SID/batches" "$WORK/calib1.json" > /dev/null
"$PY" "$HERE/gen_batch.py" 70 3.25 32 > "$WORK/calib2.json"
req POST "/calibration/$SID/batches" "$WORK/calib2.json" > /dev/null
echo '{"fail_after_layer1": false}' > "$WORK/fin.json"
req POST "/calibration/$SID/finalize" "$WORK/fin.json" | "$PY" -c \
  "import json,sys; d=json.loads(sys.stdin.read().split('\nHTTP')[0]); print('committed version', d['version'])"

echo '--- the v1 credential still computes with v1 stats (unchanged logits) ---'
station 2 result | tee "$WORK/s2v1.txt"
grep -q "version=$V0" "$WORK/s2v1.txt" && echo "OK: old credential still reports version $V0"
"$PY" - "$WORK/s2v1.txt" "$WORK/full_a_body.json" <<'EOF'
import json, re, sys
split_text = open(sys.argv[1]).read()
m = re.search(r"logits:\n((?:\s+[-\d.eE+ ]+\n)+)", split_text)
got = [[float(v) for v in line.split()] for line in m.group(1).strip().splitlines()]
full_v1 = json.load(open(sys.argv[2]))["logits"]
assert len(got) == len(full_v1)
ok = all(all(abs(a-b) <= 1e-12*max(1.0, abs(b)) for a, b in zip(r1, r2)) for r1, r2 in zip(got, full_v1))
print("old-credential logits still equal v1 whole-network output:", ok)
assert ok
EOF

echo '--- a brand-new claim now receives v2 parameters ---'
station 3 claim --ttl 120
station 3 run "$WORK/features.json" --shard-rows 10 | tee "$WORK/s3.txt"
grep -q 'version=2' "$WORK/s3.txt" && echo "OK: new credential computes version 2"
req POST /infer "$WORK/features.json" | "$PY" -c \
  "import json,sys; d=json.loads(sys.stdin.read().split('\nHTTP')[0]); print('/infer now serves version', d['version'])"

# ------------------------------------------------------------ scenario 3
echo
echo '=== 3. center restart: reused version number, unexpired credential keeps old stats ==='
echo "restarting center via: $RESTART_HOOK"
( cd "$ROOT" && eval "$RESTART_HOOK" )
# Wait for health.
for i in $(seq 1 30); do
  curl -sS "$BASE/health" >/dev/null 2>&1 && break
  sleep 1
done
req GET /model | "$PY" -c \
  "import json,sys; d=json.loads(sys.stdin.read().split('\nHTTP')[0]); print('after restart: version counter =', d['version'], '(counter restarts; stats history lives in the credentials)')"
echo '--- v1 credential (state on disk) still returns v1-pinned results after restart ---'
station 2 result | tee "$WORK/s2_after_restart.txt"
grep -q "version=$V0" "$WORK/s2_after_restart.txt" && echo "OK: credential still pinned to its claimed version $V0"
"$PY" - "$WORK/s2v1.txt" "$WORK/s2_after_restart.txt" <<'EOF'
import re, sys
def logits(path):
    txt = open(path).read()
    m = re.search(r"logits:\n((?:\s+[-\d.eE+ ]+\n)+)", txt)
    return [[float(v) for v in line.split()] for line in m.group(1).strip().splitlines()]
a, b = logits(sys.argv[1]), logits(sys.argv[2])
ok = a == b
print("logits bit-identical before and after restart:", ok)
assert ok
EOF
echo '--- unknown credential is rejected ---'
echo '{"activations": [[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8]]}' > "$WORK/one.json"
req POST /split/jobs/deadbeefdeadbeefdeadbeefdeadbeef/shards "$WORK/one.json" || true

# ------------------------------------------------------------ scenario 4
echo
echo '=== 4. credential expiry: new shards refused, accepted shards finish ==='
station 4 claim --ttl 2
CRED4=$("$PY" -c "import json;print(json.load(open('$WORK/station_4/station_state.json'))['claim']['credential'])")
"$PY" "$HERE/gen_batch.py" 6 0.9 41 > "$WORK/feat_b.json"
station 4 front "$WORK/feat_b.json" "$WORK/act_b.json"
station 4 shard "$WORK/act_b.json"
echo '--- sleeping past expiry (ttl=2s) ---'
sleep 3
req GET "/split/jobs/$CRED4" | "$PY" -c \
  "import json,sys; d=json.loads(sys.stdin.read().split('\nHTTP')[0]); print('job status: expired =', d['expired'], '| accepted rows =', d['rows'])"
echo '--- expired credential: new shard must be refused ---'
req POST "/split/jobs/$CRED4/shards" "$WORK/act_b.json" || true
echo '--- but the already accepted shard still computes to a result ---'
station 4 result | tee "$WORK/s4.txt"
grep -q 'expired=True' "$WORK/s4.txt" && echo "OK: result served for an expired credential over accepted shards"

echo
echo '=== all split-inference scenarios completed ==='
