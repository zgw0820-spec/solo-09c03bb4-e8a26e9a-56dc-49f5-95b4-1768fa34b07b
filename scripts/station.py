#!/usr/bin/env python3
"""Quality-control station: local front stage + credentialed shard upload.

The raw features never leave the station. Subcommands:

  claim   POST /split/claim                -> save credential + front params
  front   read features JSON, run BN1+ReLU locally with the claimed params
  shard   upload one activation shard under the saved credential
  result  POST /split/jobs/{cred}/result   -> back-stage logits/predictions
  status  GET  /split/jobs/{cred}
  run     full pipeline for one features file:
          claim -> front -> shard(s) -> result, in a single process

All state (credential, front-stage params, job id) is kept in a station
state directory so the expiry/restart demos can use separate processes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest

import numpy as np

EPS = 1e-5


# --------------------------------------------------------------------- HTTP
def http(method: str, url: str, body: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urlrequest.Request(url, data=data, headers=headers, method=method)
    try:
        with urlrequest.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as exc:
        try:
            payload = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 - response may not be JSON
            payload = {"detail": exc.reason}
        return exc.code, payload


# --------------------------------------------------------------------- state
def load_state(state_dir: Path) -> dict:
    path = state_dir / "station_state.json"
    if not path.is_file():
        raise SystemExit(f"no station state in {state_dir}; run 'claim' first")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_state(state_dir: Path, doc: dict) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    tmp = state_dir / "station_state.json.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    os.replace(tmp, state_dir / "station_state.json")


# ----------------------------------------------------------------- front stage
def front_stage(features: np.ndarray, claim: dict) -> np.ndarray:
    """BN1 + ReLU with exactly the parameters returned by /split/claim."""
    fs = claim["front_stage"]
    mean1 = np.asarray(fs["mean1"], dtype=np.float64)
    var1 = np.asarray(fs["var1"], dtype=np.float64)
    gamma1 = np.asarray(fs["gamma1"], dtype=np.float64)
    beta1 = np.asarray(fs["beta1"], dtype=np.float64)
    out = (features - mean1) / np.sqrt(var1 + EPS) * gamma1 + beta1
    return np.maximum(out, 0.0)


# ---------------------------------------------------------------- commands
def cmd_claim(base: str, state_dir: Path, ttl: int | None) -> dict:
    body = {} if ttl is None else {"ttl_seconds": ttl}
    status, payload = http("POST", f"{base}/split/claim", body)
    if status != 201:
        raise SystemExit(f"claim failed: HTTP {status} {payload}")
    save_state(state_dir, {"claim": payload, "shards_uploaded": 0})
    print(
        f"claimed version {payload['version']} credential={payload['credential']} "
        f"expires_in={payload['expires_in']}s "
        f"max_shard_rows={payload['max_shard_rows']}"
    )
    return payload


def cmd_front(features_path: Path, state_dir: Path, out_path: Path) -> None:
    state = load_state(state_dir)
    with open(features_path, encoding="utf-8") as fh:
        features = np.asarray(json.load(fh)["features"], dtype=np.float64)
    activations = front_stage(features, state["claim"])
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"activations": activations.tolist()}, fh)
    print(
        f"front stage done locally on {features.shape[0]} rows "
        f"(version {state['claim']['version']}); activations -> {out_path}"
    )


def cmd_shard(base: str, state_dir: Path, act_path: Path) -> None:
    state = load_state(state_dir)
    cred = state["claim"]["credential"]
    with open(act_path, encoding="utf-8") as fh:
        activations = json.load(fh)["activations"]
    status, payload = http(
        "POST", f"{base}/split/jobs/{cred}/shards", {"activations": activations}
    )
    if status != 200:
        print(f"shard REFUSED: HTTP {status} {json.dumps(payload, ensure_ascii=False)}")
        raise SystemExit(2)
    state["shards_uploaded"] += 1
    save_state(state_dir, state)
    print(
        f"shard accepted: shards={payload['shards']} rows={payload['rows']} "
        f"expired={payload['expired']}"
    )


def cmd_result(base: str, state_dir: Path) -> dict:
    state = load_state(state_dir)
    cred = state["claim"]["credential"]
    status, payload = http("POST", f"{base}/split/jobs/{cred}/result")
    if status != 200:
        print(f"result failed: HTTP {status} {json.dumps(payload, ensure_ascii=False)}")
        raise SystemExit(2)
    print(
        f"back-stage result: version={payload['version']} "
        f"shards={payload['shards']} rows={payload['rows']} "
        f"expired={payload['expired']} predictions={payload['predictions']}"
    )
    print("logits:")
    for row in payload["logits"]:
        print("  " + " ".join(f"{v:.17g}" for v in row))
    return payload


def cmd_status(base: str, state_dir: Path) -> None:
    state = load_state(state_dir)
    cred = state["claim"]["credential"]
    status, payload = http("GET", f"{base}/split/jobs/{cred}")
    print(f"HTTP {status} {json.dumps(payload, indent=2, ensure_ascii=False)}")


def cmd_run(
    base: str,
    state_dir: Path,
    features_path: Path,
    ttl: int | None,
    shard_rows: int | None,
) -> dict:
    claim = cmd_claim(base, state_dir, ttl)
    with open(features_path, encoding="utf-8") as fh:
        features = np.asarray(json.load(fh)["features"], dtype=np.float64)
    activations = front_stage(features, claim)
    cap = shard_rows or claim["max_shard_rows"]
    n = activations.shape[0]
    for s in range(0, n, cap):
        part = activations[s : min(s + cap, n)]
        state = load_state(state_dir)
        cred = claim["credential"]
        status, payload = http(
            "POST",
            f"{base}/split/jobs/{cred}/shards",
            {"activations": part.tolist()},
        )
        if status != 200:
            raise SystemExit(
                f"shard REFUSED: HTTP {status} {json.dumps(payload, ensure_ascii=False)}"
            )
        state["shards_uploaded"] = s // cap + 1
        save_state(state_dir, state)
        print(f"shard {s // cap + 1} accepted: rows={part.shape[0]}")
    return cmd_result(base, state_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=os.environ.get("BASE", "http://127.0.0.1:8000"))
    parser.add_argument(
        "--state-dir",
        default=os.environ.get("STATION_STATE", "/tmp/station_state"),
        type=Path,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("claim")
    p.add_argument("--ttl", type=int, default=None)

    p = sub.add_parser("front")
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)

    p = sub.add_parser("shard")
    p.add_argument("activations", type=Path)

    sub.add_parser("result")
    sub.add_parser("status")

    p = sub.add_parser("run")
    p.add_argument("features", type=Path)
    p.add_argument("--ttl", type=int, default=None)
    p.add_argument("--shard-rows", type=int, default=None)

    args = parser.parse_args()
    if args.cmd == "claim":
        cmd_claim(args.base, args.state_dir, args.ttl)
    elif args.cmd == "front":
        cmd_front(args.features, args.state_dir, args.out)
    elif args.cmd == "shard":
        cmd_shard(args.base, args.state_dir, args.activations)
    elif args.cmd == "result":
        cmd_result(args.base, args.state_dir)
    elif args.cmd == "status":
        cmd_status(args.base, args.state_dir)
    elif args.cmd == "run":
        cmd_run(args.base, args.state_dir, args.features, args.ttl, args.shard_rows)


if __name__ == "__main__":
    main()
