#!/usr/bin/env python3
"""Self-test for split (front-stage/back-stage) inference.

Runs the FastAPI app in-process via TestClient with a small activation
quota. Persistence across a "center restart" is exercised by creating a
fresh StatsStore + SplitManager pair against the same STATE_DIR while the
old manager's jobs stay on disk.

Run from the repo root:  python3 tests/selftest_split.py
"""

import os
import sys
import tempfile
import time

# Configure the app BEFORE importing it (env is read at import time).
os.environ["MAX_ACTIVATION_ROWS"] = "50"
_TMP = tempfile.mkdtemp(prefix="bn_split_selftest_")
os.environ["TEMP_DIR"] = os.path.join(_TMP, "calib")
os.environ["STATE_DIR"] = os.path.join(_TMP, "state")
os.environ["CREDENTIAL_TTL_SECONDS"] = "30"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app, split as split_mgr, store  # noqa: E402
from app.model import (  # noqa: E402
    BETA1,
    BETA2,
    EPS,
    GAMMA1,
    GAMMA2,
    HEAD_B,
    HEAD_W,
    BNStats,
    StatsStore,
)
from app.split import SplitManager  # noqa: E402

client = TestClient(app)
rng = np.random.default_rng(123)
SCALE = np.linspace(0.5, 1.5, 8)

checks = 0


def check(name, cond):
    global checks
    checks += 1
    assert cond, f"FAILED: {name}"
    print(f"ok {checks:02d} - {name}")


def make_features(rows, shift=1.5, seed=0):
    r = np.random.default_rng(seed)
    return (r.normal(shift, 1.0, size=(rows, 8)) * SCALE).tolist()


def front(features, claim_body):
    fs = claim_body["front_stage"]
    x = np.asarray(features, dtype=np.float64)
    mean1 = np.asarray(fs["mean1"])
    var1 = np.asarray(fs["var1"])
    gamma1 = np.asarray(fs["gamma1"])
    beta1 = np.asarray(fs["beta1"])
    h = (x - mean1) / np.sqrt(var1 + EPS) * gamma1 + beta1
    return np.maximum(h, 0.0)


def full_forward(features, stats: BNStats):
    """Reference whole-network forward with explicit BNStats."""
    x = np.asarray(features, dtype=np.float64)
    h = (x - stats.mean1) / np.sqrt(stats.var1 + EPS) * GAMMA1 + BETA1
    h = np.maximum(h, 0.0)
    z = (h - stats.mean2) / np.sqrt(stats.var2 + EPS) * GAMMA2 + BETA2
    return z @ HEAD_W + HEAD_B


# ------------------------------------------------------------- claim contract
r = client.post("/split/claim")
check("claim -> 201", r.status_code == 201)
claim = r.json()
cred = claim["credential"]
check("credential is 32 hex chars", len(cred) == 32 and all(c in "0123456789abcdef" for c in cred))
check("claim starts at version 1", claim["version"] == 1)
check("claim returns expiry", claim["expires_at"] > claim["issued_at"])
check("claim returns ttl", claim["expires_in"] == 30)
check("claim carries front-stage BN1 params",
      set(claim["front_stage"]) == {"mean1", "var1", "gamma1", "beta1"})
check("front params match version-1 store",
      np.allclose(claim["front_stage"]["mean1"], 0.0)
      and np.allclose(claim["front_stage"]["var1"], 1.0))
check("claim exposes activation caps",
      claim["max_activation_rows"] == 50
      and claim["max_shard_rows"] == 50
      and claim["chunk_rows"] == 14)

r = client.post("/split/claim", json={"ttl_seconds": 1})
check("short ttl claim accepted", r.status_code == 201 and r.json()["expires_in"] == 1)
short_cred = r.json()["credential"]
r = client.post("/split/claim", json={"ttl_seconds": 0})
check("ttl < minimum -> 400", r.status_code == 400)

# --------------------------------------------------- split == whole-network v1
features = make_features(37, seed=7)
h = front(features, claim)
# Upload in three shards, each within the shard cap.
shard_sizes = [12, 13, 12]
offset = 0
for i, size in enumerate(shard_sizes):
    part = h[offset:offset + size].tolist()
    r = client.post(f"/split/jobs/{cred}/shards", json={"activations": part})
    offset += size
    check(f"shard {i+1} accepted", r.status_code == 200)
    st = r.json()
    check(f"shard {i+1} counters", st["shards"] == i + 1 and st["rows"] == offset)

r = client.post(f"/split/jobs/{cred}/result")
check("result -> 200", r.status_code == 200)
res = r.json()
check("result carries version, logits, predictions",
      res["version"] == 1 and len(res["logits"]) == 37 and len(res["predictions"]) == 37)
expected = full_forward(features, store.snapshot()[1])
check("split logits == whole-network v1 forward",
      np.allclose(res["logits"], expected, rtol=1e-12, atol=1e-12))
check("split predictions == argmax(logits)",
      res["predictions"] == np.asarray(res["logits"]).argmax(axis=1).tolist())
check("result respects activation ledger cap",
      0 < res["peak_activation_rows"] <= 50)

r = client.post("/infer", json={"features": features})
check("split result == /infer of same version",
      np.allclose(res["logits"], r.json()["logits"], rtol=1e-12, atol=1e-12))

# Result is repeatable (idempotent, same shards, same output).
r2 = client.post(f"/split/jobs/{cred}/result").json()
check("repeated result identical", r2["logits"] == res["logits"])

# ---------------------------------------------------------------- shard limits
r = client.post(f"/split/jobs/{cred}/shards",
                json={"activations": np.zeros((51, 8)).tolist()})
check("oversized shard -> 413", r.status_code == 413)
r = client.post(f"/split/jobs/{cred}/shards",
                json={"activations": [[0.0] * 7]})
check("wrong activation dim -> 400", r.status_code == 400)
r = client.post("/split/jobs/0/shards", json={"activations": [[0.0] * 8]})
check("malformed credential -> 401", r.status_code == 401)
r = client.post("/split/jobs/zzzz/shards", json={"activations": [[0.0] * 8]})
check("unknown credential -> 401", r.status_code == 401)
r = client.post("/split/jobs/zzzz/result")
check("unknown credential result -> 401", r.status_code == 401)
r = client.get("/split/jobs/zzzz")
check("unknown credential status -> 401", r.status_code == 401)

empty_cred = client.post("/split/claim").json()["credential"]
r = client.post(f"/split/jobs/{empty_cred}/result")
check("result with no shards -> 409", r.status_code == 409)
client.delete(f"/split/jobs/{empty_cred}")
r = client.post(f"/split/jobs/{empty_cred}/result")
check("deleted credential -> 401", r.status_code == 401)

# ----------------------------------------------- version switch pins old stats
r = client.post("/calibration/start")
sid = r.json()["session_id"]
calib = make_features(120, shift=3.25, seed=9)
client.post(f"/calibration/{sid}/batches", json={"features": calib})
r = client.post(f"/calibration/{sid}/finalize", json={})
check("calibration commits version 2", r.status_code == 200 and r.json()["version"] == 2)
v2_stats = store.snapshot()[1]

# The old credential still computes with v1 stats.
r = client.post(f"/split/jobs/{cred}/result")
check("old credential still reports version 1 after switch",
      r.json()["version"] == 1)
check("old credential logits unchanged after switch",
      np.allclose(r.json()["logits"], expected, rtol=1e-12, atol=1e-12))

# New claim pins v2 and its split output matches a v2 whole-network forward.
r = client.post("/split/claim")
check("new claim after switch -> version 2", r.json()["version"] == 2)
claim2 = r.json()
cred2 = claim2["credential"]
h2 = front(features, claim2)
r = client.post(f"/split/jobs/{cred2}/shards", json={"activations": h2.tolist()})
check("v2 shard accepted", r.status_code == 200)
r = client.post(f"/split/jobs/{cred2}/result")
res2 = r.json()
check("v2 split == whole-network v2 forward",
      np.allclose(res2["logits"], full_forward(features, v2_stats), rtol=1e-12, atol=1e-12))
check("v1 and v2 outputs actually differ",
      not np.allclose(res2["logits"], expected, rtol=1e-6))

# ------------------------------------------ restart: reused version, pinned math
# Simulate a center restart: fresh in-memory store (version counter back to 1),
# fresh manager, same STATE_DIR on disk.
state_dir = split_mgr.root.parent
store2 = StatsStore()
split2 = SplitManager(store2, state_dir, max_rows=50)
check("restarted store counter reuses version 1", store2.snapshot()[0] == 1)

# Manager-level check using the on-disk job directly.
out = split2.result(cred)
check("restart: unexpired credential still claims version 1", out["version"] == 1)
check("restart: logits identical with pinned stats",
      np.allclose(out["logits"], expected, rtol=1e-12, atol=1e-12))
check("restart: shards survived on disk", out["shards"] == 3 and out["rows"] == 37)
st = split2.status(cred)
check("restart: job status readable", st["rows"] == 37 and st["expired"] is False)

# New claim on the restarted center reuses version number 1, but is a
# different snapshot; the old credential's pinned stats remain authoritative.
new_claim = split2.claim()
check("restart: new claim reuses version number 1", new_claim["version"] == 1)
check("restart: old credential file untouched by new claim",
      np.allclose(split2.result(cred)["logits"], expected, rtol=1e-12, atol=1e-12))

# -------------------------------------------------------------- expiry semantics
exp_claim = client.post("/split/claim", json={"ttl_seconds": 1}).json()
exp_cred = exp_claim["credential"]
# The center pins the full stats snapshot; reconstruct the same snapshot from
# the store version named in the claim.
assert exp_claim["version"] == store.snapshot()[0]
exp_stats = store.snapshot()[1]
he = front(make_features(10, seed=5), exp_claim)
r = client.post(f"/split/jobs/{exp_cred}/shards", json={"activations": he.tolist()})
check("pre-expiry shard accepted", r.status_code == 200)
time.sleep(1.2)
r = client.get(f"/split/jobs/{exp_cred}")
check("status shows expired", r.status_code == 200 and r.json()["expired"] is True)
r = client.post(f"/split/jobs/{exp_cred}/shards", json={"activations": he[:2].tolist()})
check("expired credential refuses new shard -> 401", r.status_code == 401)
# The refused shard did not land on disk.
st = client.get(f"/split/jobs/{exp_cred}").json()
check("refused shard not counted", st["shards"] == 1 and st["rows"] == 10)
r = client.post(f"/split/jobs/{exp_cred}/result")
check("expired credential still computes accepted shards", r.status_code == 200)
check("expired-job result matches pinned forward",
      np.allclose(r.json()["logits"],
                  full_forward(make_features(10, seed=5), exp_stats),
                  rtol=1e-12, atol=1e-12))
check("expired result flags itself", r.json()["expired"] is True)

# Restart does not resurrect expiry: still refused, still computable.
out = split2.result(exp_cred)
check("restart: expired accepted shards still computable",
      np.allclose(out["logits"], r.json()["logits"]))

# --------------------------------------------- back stage honors the row ledger
big_cred = client.post("/split/claim").json()["credential"]
big_h = front(make_features(40, seed=6), claim2)
r = client.post(f"/split/jobs/{big_cred}/shards", json={"activations": big_h.tolist()})
check("max-sized shard (40 rows <= cap 50) accepted", r.status_code == 200)
out = client.post(f"/split/jobs/{big_cred}/result").json()
check("back-stage peak within quota (3 blocks x chunk 14)",
      out["peak_activation_rows"] == 3 * 14 and out["peak_activation_rows"] <= 50)

print(f"\nAll {checks} checks passed.")
