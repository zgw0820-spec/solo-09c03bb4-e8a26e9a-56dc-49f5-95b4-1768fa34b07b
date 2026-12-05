"""Split inference: credentialed front-stage/back-stage hand-off.

The quality-control station keeps the raw features. It first *claims* the
front-stage parameters (BN1 statistics/weights) together with a credential
and an expiry time, runs BN1 + ReLU locally, and streams the resulting
activations back as shards. The center then runs the back stage (BN2 + the
fixed linear head) on the accepted shards.

Guarantees implemented here:

* A credential *pins* the full ``BNStats`` snapshot observed at claim time.
  Calibration committing a new version never changes what an outstanding
  credential computes with, and split results are therefore identical to a
  whole-network inference of that version.
* Credentials, job metadata and accepted shards are persisted under
  ``STATE_DIR``. After a center restart -- even if the in-memory version
  counter reuses a version number -- an unexpired credential still computes
  with the original (pinned) statistics.
* Unknown or expired credentials are refused for new shards. Shards already
  accepted stay on disk and can always be computed to a result, including
  after expiry or a restart.
* Every back-stage computation goes through the same activation-row ledger
  (``MAX_ACTIVATION_ROWS``) and the same chunk sizing as ordinary inference.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .ledger import ActivationLedger, chunk_rows_for
from .model import (
    BETA1,
    EPS,
    FEATURE_DIM,
    GAMMA1,
    BNStats,
    StatsStore,
    bn2_block,
    HEAD_B,
    HEAD_W,
)

DEFAULT_TTL_SECONDS = 30
MIN_TTL_SECONDS = 1


class SplitError(RuntimeError):
    """Client-visible split-inference problem carrying an HTTP status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON via a temp file + rename so a crash never leaves a half file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class SplitManager:
    """Owns credentialed split-inference jobs, persisted on disk."""

    def __init__(
        self,
        store: StatsStore,
        state_root: Path,
        max_rows: int,
        default_ttl: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.store = store
        self.root = state_root / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_rows = max_rows
        self.chunk_rows = chunk_rows_for(max_rows)
        # A shard may carry at most the activation-row cap in one request;
        # accepted shards are still processed in chunk_rows blocks.
        self.max_shard_rows = max_rows
        self.default_ttl = default_ttl
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def _job_dir(self, credential: str) -> Path:
        # Credentials are server-generated hex ids; guard against path tricks.
        if not credential or not all(c in "0123456789abcdef" for c in credential):
            raise SplitError(401, "invalid credential")
        return self.root / credential

    def _lock_for(self, credential: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._locks.get(credential)
            if lock is None:
                lock = threading.Lock()
                self._locks[credential] = lock
            return lock

    def _load_credential(self, credential: str) -> dict[str, Any]:
        path = self._job_dir(credential) / "credential.json"
        if not path.is_file():
            raise SplitError(401, "unknown or revoked credential")
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def _load_meta(self, job_dir: Path) -> dict[str, Any]:
        with open(job_dir / "meta.json", encoding="utf-8") as fh:
            return json.load(fh)

    def _require_alive(self, cred_doc: dict[str, Any]) -> None:
        """Gate for *new* work: unknown/expired credentials are refused."""
        if time.time() >= float(cred_doc["expires_at"]):
            raise SplitError(
                401,
                "credential expired at "
                f"{cred_doc['expires_at']:.3f}; new shards are refused",
            )

    # ------------------------------------------------------------------ claim
    def claim(self, ttl_seconds: int | None = None) -> dict[str, Any]:
        """Issue a credential pinning the current version's statistics."""
        ttl = self.default_ttl if ttl_seconds is None else int(ttl_seconds)
        if ttl < MIN_TTL_SECONDS:
            raise SplitError(400, f"ttl_seconds must be >= {MIN_TTL_SECONDS}")
        ttl = min(ttl, self.default_ttl * 100)  # bound even demo overrides

        version, stats = self.store.snapshot()
        credential = uuid.uuid4().hex
        now = time.time()
        job_dir = self._job_dir(credential)
        job_dir.mkdir(parents=True, exist_ok=False)
        (job_dir / "shards").mkdir()

        cred_doc = {
            "credential": credential,
            "version": version,
            "issued_at": now,
            "expires_at": now + ttl,
            "stats": stats.to_dict(),  # the whole version is pinned here
        }
        _atomic_json(job_dir / "credential.json", cred_doc)
        _atomic_json(
            job_dir / "meta.json",
            {
                "state": "open",
                "shards": 0,
                "rows": 0,
                "peak_activation_rows": 0,
            },
        )
        return {
            "credential": credential,
            "version": version,
            "issued_at": now,
            "expires_at": cred_doc["expires_at"],
            "expires_in": ttl,
            "feature_dim": FEATURE_DIM,
            "eps": EPS,
            # Everything the station needs for the local front stage; the raw
            # features never leave the station.
            "front_stage": {
                "mean1": stats.mean1.tolist(),
                "var1": stats.var1.tolist(),
                "gamma1": GAMMA1.tolist(),
                "beta1": BETA1.tolist(),
            },
            "max_activation_rows": self.max_rows,
            "chunk_rows": self.chunk_rows,
            "max_shard_rows": self.max_shard_rows,
        }

    # ------------------------------------------------------------------ shards
    def add_shard(self, credential: str, activations: list[list[float]]) -> dict:
        """Accept one front-stage activation shard under a live credential."""
        cred_doc = self._load_credential(credential)  # 401 if unknown
        self._require_alive(cred_doc)  # 401 if expired: new shards refused
        job_dir = self._job_dir(credential)

        n = len(activations)
        if n == 0:
            raise SplitError(400, "empty shard")
        if any(len(row) != FEATURE_DIM for row in activations):
            raise SplitError(
                400, f"every activation row must have exactly {FEATURE_DIM} channels"
            )
        if n > self.max_shard_rows:
            raise SplitError(
                413,
                f"shard has {n} rows but the activation cap is "
                f"{self.max_shard_rows}; split it into smaller shards",
            )

        with self._lock_for(credential):
            meta = self._load_meta(job_dir)
            if meta["state"] != "open":
                raise SplitError(409, f"job is {meta['state']}")

            shard_idx = int(meta["shards"])
            path = job_dir / "shards" / f"shard_{shard_idx:05d}.npy"
            ledger = ActivationLedger(self.max_rows)
            try:
                # The whole shard fits under the cap; converting it still goes
                # through the ledger so the quota is genuinely enforced.
                with ledger.held(n):
                    block = np.asarray(activations, dtype=np.float64)
                    if not np.isfinite(block).all():
                        raise SplitError(400, "non-finite activation value")
                    np.save(path, block)
            except Exception:
                path.unlink(missing_ok=True)  # never keep a partial shard
                raise

            meta["shards"] = shard_idx + 1
            meta["rows"] = int(meta["rows"]) + n
            meta["peak_activation_rows"] = max(
                int(meta["peak_activation_rows"]), ledger.peak
            )
            _atomic_json(job_dir / "meta.json", meta)
            return self.status(credential)

    # ------------------------------------------------------------------ result
    def result(self, credential: str) -> dict[str, Any]:
        """Run the back stage over every accepted shard.

        Allowed even when the credential has expired: shards accepted before
        expiry are always computed to completion. The pinned statistics -- not
        the current store -- decide the arithmetic.
        """
        cred_doc = self._load_credential(credential)  # 401 if unknown
        job_dir = self._job_dir(credential)
        with self._lock_for(credential):
            meta = self._load_meta(job_dir)
            if int(meta["rows"]) == 0:
                raise SplitError(409, "no accepted shards for this credential")

            stats = BNStats.from_dict(cred_doc["stats"])
            ledger = ActivationLedger(self.max_rows)
            logits_blocks: list[np.ndarray] = []
            shard_paths = sorted((job_dir / "shards").glob("shard_*.npy"))
            if len(shard_paths) != int(meta["shards"]):
                raise SplitError(
                    500,
                    f"persisted shards inconsistent: "
                    f"{len(shard_paths)} files vs {meta['shards']} recorded",
                )
            computed_rows = 0
            for path in shard_paths:
                src = np.load(path, mmap_mode="r")
                try:
                    for s in range(0, src.shape[0], self.chunk_rows):
                        e = min(s + self.chunk_rows, src.shape[0])
                        r = e - s
                        # input block + bn2-out + logits: 3 activation blocks.
                        with ledger.held(3 * r):
                            h = np.asarray(src[s:e])
                            z = bn2_block(h, stats)
                            logits_blocks.append(z @ HEAD_W + HEAD_B)
                            computed_rows += r
                            del h, z
                finally:
                    del src

            logits = np.concatenate(logits_blocks, axis=0)
            meta["peak_activation_rows"] = max(
                int(meta["peak_activation_rows"]), ledger.peak
            )
            _atomic_json(job_dir / "meta.json", meta)

        now = time.time()
        return {
            "credential": credential,
            "version": int(cred_doc["version"]),
            "expired": now >= float(cred_doc["expires_at"]),
            "expires_at": float(cred_doc["expires_at"]),
            "shards": len(shard_paths),
            "rows": computed_rows,
            "logits": logits.tolist(),
            "predictions": logits.argmax(axis=1).tolist(),
            "peak_activation_rows": int(meta["peak_activation_rows"]),
            "chunk_rows": self.chunk_rows,
            "max_activation_rows": self.max_rows,
        }

    # ------------------------------------------------------------------ status
    def status(self, credential: str) -> dict[str, Any]:
        cred_doc = self._load_credential(credential)
        meta = self._load_meta(self._job_dir(credential))
        return {
            "credential": credential,
            "version": int(cred_doc["version"]),
            "state": meta["state"],
            "shards": int(meta["shards"]),
            "rows": int(meta["rows"]),
            "issued_at": float(cred_doc["issued_at"]),
            "expires_at": float(cred_doc["expires_at"]),
            "expired": time.time() >= float(cred_doc["expires_at"]),
            "peak_activation_rows": int(meta["peak_activation_rows"]),
            "max_shard_rows": self.max_shard_rows,
            "chunk_rows": self.chunk_rows,
            "max_activation_rows": self.max_rows,
        }

    def delete(self, credential: str) -> dict:
        """Remove a job and its persisted shards (housekeeping)."""
        job_dir = self._job_dir(credential)
        if not job_dir.is_dir():
            raise SplitError(404, "unknown credential")
        with self._lock_for(credential):
            shutil.rmtree(job_dir, ignore_errors=True)
        return {"credential": credential, "deleted": True}
