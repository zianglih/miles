"""Overlapped streaming post-write hook and multi-node bulk-sync coordinator for GPU-delta publications.

Designed for non-shared-storage or cross-cluster setups where trainer nodes replicate
GPU-delta publications to rollout-visible storage via a node-local sidecar agent over a
Unix domain socket.

Default transfer mode is ``multinode-stream``:
  1. ``on_write_start`` opens a streaming session on each node's local sidecar agent as soon
     as ``PublicationWriter`` begins writing ``owner-XXXXX.bin`` shards.
  2. ``on_shard_sealed`` notifies the local agent immediately after each rank closes and
     fsyncs its shard so tail chunks flush and commit while slower ranks finish writing.
  3. ``__call__`` (the ``--custom-update-weight-post-write-path`` entrypoint) drains all
     nodes' streams, gathers completion status across trainer nodes on Gloo, lets global
     rank 0 atomically commit ``manifest.json`` / ``READY.json`` / ``STREAM`` last only when
     every node succeeded, and broadcasts the cluster summary before any rollout engine reads.

Publications that did not open a streaming session (such as replacement recovery via
``_recovery_descriptor()``, non-streaming callers, or ``GPU_DELTA_BULK_MODE=multinode-warm``)
automatically fall back to 2-phase ``multinode-warm`` over the same sidecar agent.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch.distributed as dist

from miles.utils.distributed_utils import get_gloo_group

DEFAULT_BULK_MODE = "multinode-stream"
FALLBACK_BULK_MODE = "multinode-warm"
DEFAULT_UNIX_SOCKET = "/var/run/miles-gpu-delta/bulk-agent.sock"
DEFAULT_STREAMS_PER_NODE = 16
DEFAULT_CHUNK_MB = 32
DEFAULT_SAFETY_MARGIN_MB = 4
MIN_AUTO_PACE_MBPS = 100
MAX_AUTO_PACE_MBPS = 5000
DEFAULT_REQUEST_TIMEOUT_S = 300.0

ATOMIC_MARKERS = frozenset({"manifest.json", "READY.json", "STREAM"})
_OWNER_RE = re.compile(r"^(?:owner|rank)[-_](\d+)(?:\..*|-.*)?$")
_VALID_MODES = frozenset({"multinode-stream", "multinode-warm", "none"})

_TOPOLOGY_CACHE: dict[tuple[object, int, int], NodeTopology] = {}


@dataclass(frozen=True)
class NodeTopology:
    """Host-grouped distributed rank topology used to coordinate one sidecar per node/pod."""

    rank: int
    world_size: int
    local_rank: int
    local_ranks: tuple[int, ...]
    node_rank: int
    num_nodes: int


def topology_from_hosts(rank: int, hosts: Sequence[str]) -> NodeTopology:
    """Build node topology from per-rank hostnames, preserving first-seen node order.

    ``node_rank == 0`` always contains global rank 0, ``local_ranks`` holds every global rank
    sharing the caller's host/pod (regardless of whether ranks are contiguous or whether
    ``LOCAL_WORLD_SIZE`` is exported), and ``local_rank == 0`` uniquely designates the lowest
    global rank on each host as its sidecar coordinator.
    """
    world_size = len(hosts)
    if not 0 <= rank < world_size:
        raise ValueError(f"Rank {rank} out of bounds for world_size={world_size}")
    my_host = hosts[rank]
    unique_hosts = list(dict.fromkeys(hosts))
    node_rank = unique_hosts.index(my_host)
    local_ranks = tuple(r for r, host in enumerate(hosts) if host == my_host)
    return NodeTopology(
        rank=rank,
        world_size=world_size,
        local_rank=local_ranks.index(rank),
        local_ranks=local_ranks,
        node_rank=node_rank,
        num_nodes=len(unique_hosts),
    )


def topology_from_env() -> NodeTopology:
    """Fallback node topology from ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK`` / ``LOCAL_WORLD_SIZE``."""
    rank = int(os.environ.get("RANK", "0"))
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    local_world_size = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size))))
    node_rank = rank // local_world_size
    start = node_rank * local_world_size
    stop = min(world_size, start + local_world_size)
    local_ranks = tuple(range(start, stop))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank - start)))
    num_nodes = max(1, (world_size + local_world_size - 1) // local_world_size)
    return NodeTopology(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        local_ranks=local_ranks,
        node_rank=node_rank,
        num_nodes=num_nodes,
    )


def resolve_node_topology() -> NodeTopology:
    """Return cached host-grouped node topology (all-gathering hostnames once per process group)."""
    if not dist.is_initialized():
        return topology_from_env()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    cache_key = (dist.group.WORLD, rank, world_size)
    cached = _TOPOLOGY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    hosts: list[str | None] = [None] * world_size
    dist.all_gather_object(hosts, socket.gethostname(), group=get_gloo_group())
    topology = topology_from_hosts(rank, [str(host) for host in hosts])
    _TOPOLOGY_CACHE[cache_key] = topology
    return topology


def compute_per_stream_pace_mbps(
    mode: str,
    num_nodes: int,
    streams_per_node: int,
    cluster_budget_gbps: float | None = None,
    warm_cluster_budget_gbps: float | None = None,
    explicit_pace_mbps: int | None = None,
) -> int | None:
    """Compute per-TCP-stream ``SO_MAX_PACING_RATE`` (Mbit/s) from an opt-in cluster WAN budget.

    ``explicit_pace_mbps`` semantics:
      - ``None`` or ``< 0`` (e.g. ``-1``): auto-compute from ``cluster_budget_gbps`` (or
        ``warm_cluster_budget_gbps`` when ``mode != "multinode-stream"`` and set), clamped to
        ``[MIN_AUTO_PACE_MBPS, MAX_AUTO_PACE_MBPS]`` (``[100, 5000]`` Mbit/s). Returns
        ``None`` when no cluster budget is configured so the sidecar keeps its own default.
      - ``0``: explicitly unpaced.
      - ``> 0``: fixed per-stream cap in Mbit/s.
    """
    if explicit_pace_mbps is not None and int(explicit_pace_mbps) >= 0:
        return int(explicit_pace_mbps)
    budget = (
        warm_cluster_budget_gbps
        if mode != "multinode-stream" and warm_cluster_budget_gbps is not None
        else cluster_budget_gbps
    )
    if budget is None:
        return None
    if budget <= 0:
        return 0
    total_streams = max(1, int(num_nodes)) * max(1, int(streams_per_node))
    raw = round((float(budget) * 1000.0) / total_streams)
    return max(MIN_AUTO_PACE_MBPS, min(MAX_AUTO_PACE_MBPS, raw))


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class BulkSyncConfig:
    """Runtime configuration for ``BulkSyncPostWriteHook``."""

    mode: str = DEFAULT_BULK_MODE
    unix_socket: str = DEFAULT_UNIX_SOCKET
    streams_per_node: int = DEFAULT_STREAMS_PER_NODE
    chunk_mb: int = DEFAULT_CHUNK_MB
    safety_margin_mb: int = DEFAULT_SAFETY_MARGIN_MB
    cluster_budget_gbps: float | None = None
    warm_cluster_budget_gbps: float | None = None
    explicit_pace_mbps: int | None = None
    fsync: bool = False
    sync_non_rollout: bool = False
    timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S

    @classmethod
    def from_env(cls) -> BulkSyncConfig:
        mode = os.environ.get("GPU_DELTA_BULK_MODE", DEFAULT_BULK_MODE).strip() or DEFAULT_BULK_MODE
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported GPU_DELTA_BULK_MODE={mode!r}; expected one of {sorted(_VALID_MODES)}")
        unix_socket = os.environ.get("GPU_DELTA_BULK_SOCKET", "").strip() or DEFAULT_UNIX_SOCKET
        streams_per_node = int(os.environ.get("GPU_DELTA_BULK_STREAMS", str(DEFAULT_STREAMS_PER_NODE)))
        if streams_per_node < 1:
            raise ValueError(f"GPU_DELTA_BULK_STREAMS must be >= 1, got {streams_per_node}")
        chunk_mb = int(os.environ.get("GPU_DELTA_BULK_CHUNK_MB", str(DEFAULT_CHUNK_MB)))
        if chunk_mb < 0:
            raise ValueError(f"GPU_DELTA_BULK_CHUNK_MB must be >= 0, got {chunk_mb}")
        safety_margin_mb = int(os.environ.get("GPU_DELTA_BULK_SAFETY_MARGIN_MB", str(DEFAULT_SAFETY_MARGIN_MB)))
        if safety_margin_mb < 0:
            raise ValueError(f"GPU_DELTA_BULK_SAFETY_MARGIN_MB must be >= 0, got {safety_margin_mb}")
        budget_raw = os.environ.get("GPU_DELTA_BULK_CLUSTER_BUDGET_GBPS", "").strip()
        cluster_budget_gbps = float(budget_raw) if budget_raw else None
        if cluster_budget_gbps is not None and cluster_budget_gbps < 0:
            raise ValueError(f"GPU_DELTA_BULK_CLUSTER_BUDGET_GBPS must be >= 0, got {cluster_budget_gbps}")
        warm_budget_raw = os.environ.get("GPU_DELTA_BULK_WARM_CLUSTER_BUDGET_GBPS", "").strip()
        warm_cluster_budget_gbps = float(warm_budget_raw) if warm_budget_raw else None
        if warm_cluster_budget_gbps is not None and warm_cluster_budget_gbps < 0:
            raise ValueError(f"GPU_DELTA_BULK_WARM_CLUSTER_BUDGET_GBPS must be >= 0, got {warm_cluster_budget_gbps}")
        pace_raw = os.environ.get("GPU_DELTA_BULK_PACE_MBPS", "").strip()
        explicit_pace_mbps = int(pace_raw) if pace_raw else None
        timeout_s = float(os.environ.get("GPU_DELTA_BULK_TIMEOUT_S", str(DEFAULT_REQUEST_TIMEOUT_S)))
        if timeout_s <= 0:
            raise ValueError(f"GPU_DELTA_BULK_TIMEOUT_S must be > 0, got {timeout_s}")
        return cls(
            mode=mode,
            unix_socket=unix_socket,
            streams_per_node=streams_per_node,
            chunk_mb=chunk_mb,
            safety_margin_mb=safety_margin_mb,
            cluster_budget_gbps=cluster_budget_gbps,
            warm_cluster_budget_gbps=warm_cluster_budget_gbps,
            explicit_pace_mbps=explicit_pace_mbps,
            fsync=_parse_bool_env("GPU_DELTA_BULK_FSYNC", default=False),
            sync_non_rollout=_parse_bool_env("GPU_DELTA_BULK_SYNC_NON_ROLLOUT", default=False),
            timeout_s=timeout_s,
        )


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, unix_path: str, timeout: float = DEFAULT_REQUEST_TIMEOUT_S):
        super().__init__("localhost", timeout=timeout)
        self._unix_path = unix_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._unix_path)
        self.sock = sock


class BulkSyncAgentClient:
    """HTTP-over-Unix-socket client for a node-local bulk-transfer sidecar agent."""

    def __init__(self, unix_socket: str = DEFAULT_UNIX_SOCKET, timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S):
        self.unix_socket = unix_socket
        self.timeout_s = timeout_s

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        conn = _UnixHTTPConnection(self.unix_socket, timeout=self.timeout_s)
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"bulk-sync agent {method} {path} failed (HTTP {resp.status}): {raw}")
            return json.loads(raw)
        finally:
            conn.close()

    def healthz(self) -> dict[str, Any]:
        return self._request("GET", "/healthz")

    def stream_start(
        self,
        session_id: str,
        directory: str,
        files: list[str],
        streams: int = DEFAULT_STREAMS_PER_NODE,
        chunk_mb: int = DEFAULT_CHUNK_MB,
        safety_margin_mb: int = DEFAULT_SAFETY_MARGIN_MB,
        fsync: bool = False,
        pace_mbps: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": session_id,
            "dir": directory,
            "files": files,
            "streams": streams,
            "chunk_mb": chunk_mb,
            "safety_margin_mb": safety_margin_mb,
            "fsync": fsync,
        }
        if pace_mbps is not None:
            payload["pace_mbps"] = int(pace_mbps)
        return self._request("POST", "/stream/start", payload)

    def stream_seal_file(self, session_id: str, filename: str) -> dict[str, Any]:
        return self._request("POST", "/stream/seal-file", {"id": session_id, "file": filename})

    def stream_finish(self, session_id: str, extra_files: list[str] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": session_id}
        if extra_files:
            payload["extra_files"] = extra_files
        return self._request("POST", "/stream/finish", payload)

    def stream_abort(self, session_id: str) -> dict[str, Any]:
        return self._request("POST", "/stream/abort", {"id": session_id})

    def send(
        self,
        directory: str,
        files: list[str] | None = None,
        exclude: list[str] | None = None,
        manifest_last: bool = True,
        streams: int = DEFAULT_STREAMS_PER_NODE,
        chunk_mb: int = DEFAULT_CHUNK_MB,
        fsync: bool = False,
        pace_mbps: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dir": directory,
            "streams": streams,
            "chunk_mb": chunk_mb,
            "manifest_last": manifest_last,
            "fsync": fsync,
        }
        if files:
            payload["files"] = files
        if exclude:
            payload["exclude"] = exclude
        if pace_mbps is not None:
            payload["pace_mbps"] = int(pace_mbps)
        return self._request("POST", "/send", payload)


def node_phase1_files(directory: Path, local_ranks: Sequence[int], include_sidecars: bool = False) -> list[str]:
    """Select Phase 1 files owned by ``local_ranks`` (plus non-marker sidecars on node 0)."""
    owned = frozenset(local_ranks)
    selected: list[str] = []
    for entry in sorted(directory.iterdir()):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        match = _OWNER_RE.match(entry.name)
        if match is not None:
            if int(match.group(1)) in owned:
                selected.append(entry.name)
        elif include_sidecars and entry.name not in ATOMIC_MARKERS:
            selected.append(entry.name)
    return selected


def node_extra_sidecars(directory: Path) -> list[str]:
    """Return non-owner, non-marker sidecar files (e.g. ``catalog.json``, ``metadata.safetensors``)."""
    return [
        entry.name
        for entry in sorted(directory.iterdir())
        if entry.is_file()
        and not entry.name.startswith(".")
        and _OWNER_RE.match(entry.name) is None
        and entry.name not in ATOMIC_MARKERS
    ]


class StreamingPostWriteHook:
    """Base class for post-write hooks that support overlapped streaming during shard writes.

    ``UpdateWeightFromGpuDelta`` checks ``isinstance(hook, StreamingPostWriteHook)`` before
    invoking optional streaming lifecycle callbacks, leaving plain-function and mock hooks
    completely unaffected.
    """

    def on_write_start(self, args: Any, directory: str, owner_files: list[str]) -> None:
        """Called once a publication directory is created and shard writing begins."""

    def on_shard_sealed(self, args: Any, directory: str, filename: str) -> None:
        """Called on each rank immediately after its local shard file is closed and fsynced."""

    def on_write_abort(self, args: Any, directory: str) -> None:
        """Called if publication setup, encoding, or shard sealing fails before ``__call__`` runs."""

    def __call__(self, args: Any, directory: str, readers: list[Any]) -> dict[str, Any] | None:
        raise NotImplementedError


class BulkSyncPostWriteHook(StreamingPostWriteHook):
    """Multi-node overlapped streaming & 2-phase warm bulk-sync hook over a Unix-socket sidecar.

    Use via ``--custom-update-weight-post-write-path miles_gpu_delta.trainer.bulk_sync.post_write_hook``.
    """

    def __init__(self, config: BulkSyncConfig | None = None):
        self._explicit_config = config
        self._active_sessions: dict[str, str] = {}

    def _config(self) -> BulkSyncConfig:
        return self._explicit_config if self._explicit_config is not None else BulkSyncConfig.from_env()

    @staticmethod
    def _dir_key(directory: str) -> str:
        return os.path.realpath(directory)

    def _client(self, cfg: BulkSyncConfig) -> BulkSyncAgentClient:
        return BulkSyncAgentClient(unix_socket=cfg.unix_socket, timeout_s=cfg.timeout_s)

    @staticmethod
    def _pace_mbps(cfg: BulkSyncConfig, mode: str, num_nodes: int) -> int | None:
        return compute_per_stream_pace_mbps(
            mode,
            num_nodes=num_nodes,
            streams_per_node=cfg.streams_per_node,
            cluster_budget_gbps=cfg.cluster_budget_gbps,
            warm_cluster_budget_gbps=cfg.warm_cluster_budget_gbps,
            explicit_pace_mbps=cfg.explicit_pace_mbps,
        )

    def on_write_start(self, args: Any, directory: str, owner_files: list[str]) -> None:
        cfg = self._config()
        if cfg.mode != "multinode-stream" or not owner_files:
            return
        topology = resolve_node_topology()
        key = self._dir_key(directory)
        # Derive a deterministic node-local session ID from directory realpath + node_rank so every
        # local rank can call stream_seal_file without an extra intra-node collective.
        session_id = f"gpu-delta-n{topology.node_rank}-{uuid.uuid5(uuid.NAMESPACE_URL, key).hex[:12]}"
        self._active_sessions[key] = session_id
        if topology.local_rank == 0:
            pace_mbps = self._pace_mbps(cfg, "multinode-stream", topology.num_nodes)
            self._client(cfg).stream_start(
                session_id,
                directory,
                owner_files,
                streams=cfg.streams_per_node,
                chunk_mb=cfg.chunk_mb,
                safety_margin_mb=cfg.safety_margin_mb,
                fsync=cfg.fsync,
                pace_mbps=pace_mbps,
            )

    def on_shard_sealed(self, args: Any, directory: str, filename: str) -> None:
        key = self._dir_key(directory)
        session_id = self._active_sessions.get(key)
        if not session_id:
            return
        cfg = self._config()
        self._client(cfg).stream_seal_file(session_id, filename)

    def _abort_session(self, cfg: BulkSyncConfig, session_id: str | None) -> None:
        if not session_id:
            return
        topology = resolve_node_topology()
        if topology.local_rank != 0:
            return
        try:
            self._client(cfg).stream_abort(session_id)
        except Exception:
            # Best-effort cleanup: never mask an original write failure or break against older agents.
            pass

    def on_write_abort(self, args: Any, directory: str) -> None:
        session_id = self._active_sessions.pop(self._dir_key(directory), None)
        if session_id is not None:
            self._abort_session(self._config(), session_id)

    def __call__(self, args: Any, directory: str, readers: list[Any]) -> dict[str, Any]:
        cfg = self._config()
        key = self._dir_key(directory)
        session_id = self._active_sessions.pop(key, None)

        if cfg.mode == "none" or (not readers and not cfg.sync_non_rollout):
            self._abort_session(cfg, session_id)
            return {"mode": cfg.mode, "skipped": True, "hook_wall_s": 0.0, "bytes": 0, "gbps": 0.0}

        topology = resolve_node_topology()
        dir_path = Path(directory)
        client = self._client(cfg)
        distributed = dist.is_initialized()
        group = get_gloo_group() if distributed else None
        t0 = time.monotonic()

        if cfg.mode == "multinode-stream" and session_id is not None:
            return self._finish_streaming(topology, dir_path, client, cfg, session_id, distributed, group, t0)
        return self._send_warm(topology, dir_path, client, cfg, distributed, group, t0)

    def _finish_streaming(
        self,
        topology: NodeTopology,
        dir_path: Path,
        client: BulkSyncAgentClient,
        cfg: BulkSyncConfig,
        session_id: str,
        distributed: bool,
        group: Any,
        t0: float,
    ) -> dict[str, Any]:
        stream_pace_mbps = self._pace_mbps(cfg, "multinode-stream", topology.num_nodes)
        local_err: Exception | None = None
        local_payload: dict[str, Any] = {"result": None}
        if topology.local_rank == 0:
            extra_files = node_extra_sidecars(dir_path) if topology.node_rank == 0 else []
            try:
                local_payload = {"result": client.stream_finish(session_id, extra_files=extra_files)}
            except Exception as err:
                local_err = err
                self._abort_session(cfg, session_id)
                local_payload = {"error": f"{type(err).__name__}: {err}"}

        gathered = _gather_to_rank0(local_payload, topology, distributed, group)
        t_phase1 = time.monotonic() - t0

        broadcast_box: list[dict[str, Any] | None] = [None]
        node_results: list[dict[str, Any]] = []
        tail_res: dict[str, Any] | None = None
        if topology.rank == 0:
            error_msg = _first_gathered_error(gathered, "streaming drain")
            if error_msg is not None:
                broadcast_box[0] = {"error": error_msg}
            else:
                try:
                    tail_res = self._commit_markers(dir_path, client, cfg, pace_mbps=stream_pace_mbps)
                except Exception as err:
                    local_err = local_err or err
                    broadcast_box[0] = {
                        "error": f"bulk-sync marker commit failed on rank 0: {type(err).__name__}: {err}"
                    }
                else:
                    wall_s = time.monotonic() - t0
                    node_results = [item["result"] for item in gathered if item["result"] is not None]
                    total_bytes = sum(int(r.get("bytes", 0)) for r in node_results) + (
                        int(tail_res.get("bytes", 0)) if tail_res else 0
                    )
                    pre_seal_bytes = sum(int(r.get("pre_seal_bytes", 0)) for r in node_results)
                    pre_seal_pct = (100.0 * pre_seal_bytes / total_bytes) if total_bytes > 0 else 0.0
                    stream_wall_s = max((float(r.get("stream_wall_s", wall_s)) for r in node_results), default=wall_s)
                    broadcast_box[0] = {
                        "summary": {
                            "mode": "multinode-stream",
                            "pace_mbps": stream_pace_mbps,
                            "bytes": total_bytes,
                            "pre_seal_bytes": pre_seal_bytes,
                            "pre_seal_pct": round(pre_seal_pct, 2),
                            "hook_wall_s": wall_s,
                            "phase1_shards_wall_s": t_phase1,
                            "phase2_manifest_wall_s": wall_s - t_phase1,
                            "stream_wall_s": stream_wall_s,
                            "stream_gbps": (total_bytes * 8.0) / stream_wall_s / 1e9 if stream_wall_s > 0 else 0.0,
                            "gbps": (total_bytes * 8.0) / wall_s / 1e9 if wall_s > 0 else 0.0,
                        }
                    }

        return _finalize_broadcast(
            broadcast_box=broadcast_box,
            local_payload=local_payload,
            local_err=local_err,
            topology=topology,
            distributed=distributed,
            group=group,
            mode="multinode-stream",
            pace_mbps=stream_pace_mbps,
            t0=t0,
            phase="streaming drain",
            node_results=node_results,
            tail_res=tail_res,
        )

    def _send_warm(
        self,
        topology: NodeTopology,
        dir_path: Path,
        client: BulkSyncAgentClient,
        cfg: BulkSyncConfig,
        distributed: bool,
        group: Any,
        t0: float,
    ) -> dict[str, Any]:
        # Automatic 2-phase fallback (used for recovery publications, non-streaming callers,
        # or explicit GPU_DELTA_BULK_MODE=multinode-warm).
        warm_pace_mbps = self._pace_mbps(cfg, FALLBACK_BULK_MODE, topology.num_nodes)
        local_err: Exception | None = None
        local_payload: dict[str, Any] = {"files": [], "result": None}
        if topology.local_rank == 0:
            phase1_files = node_phase1_files(
                dir_path,
                topology.local_ranks,
                include_sidecars=(topology.node_rank == 0),
            )
            local_payload["files"] = phase1_files
            if phase1_files:
                try:
                    local_payload["result"] = client.send(
                        str(dir_path),
                        files=phase1_files,
                        manifest_last=False,
                        streams=cfg.streams_per_node,
                        chunk_mb=cfg.chunk_mb,
                        fsync=cfg.fsync,
                        pace_mbps=warm_pace_mbps,
                    )
                except Exception as err:
                    local_err = err
                    local_payload = {"error": f"{type(err).__name__}: {err}"}

        gathered = _gather_to_rank0(local_payload, topology, distributed, group)
        t_phase1 = time.monotonic() - t0

        broadcast_box: list[dict[str, Any] | None] = [None]
        node_results: list[dict[str, Any]] = []
        tail_res: dict[str, Any] | None = None
        if topology.rank == 0:
            error_msg = _first_gathered_error(gathered, "warm phase 1")
            if error_msg is not None:
                broadcast_box[0] = {"error": error_msg}
            else:
                try:
                    already = {fname for item in gathered for fname in item["files"]}
                    remaining = [
                        entry.name
                        for entry in sorted(dir_path.iterdir())
                        if entry.is_file() and not entry.name.startswith(".") and entry.name not in already
                    ]
                    if remaining:
                        tail_res = client.send(
                            str(dir_path),
                            files=remaining,
                            manifest_last=True,
                            streams=min(cfg.streams_per_node, max(1, len(remaining))),
                            chunk_mb=0,
                            fsync=cfg.fsync,
                            pace_mbps=warm_pace_mbps,
                        )
                except Exception as err:
                    local_err = local_err or err
                    broadcast_box[0] = {
                        "error": f"bulk-sync warm phase 2 failed on rank 0: {type(err).__name__}: {err}"
                    }
                else:
                    wall_s = time.monotonic() - t0
                    node_results = [item["result"] for item in gathered if item["result"] is not None]
                    total_bytes = sum(int(r.get("bytes", 0)) for r in node_results) + (
                        int(tail_res.get("bytes", 0)) if tail_res else 0
                    )
                    broadcast_box[0] = {
                        "summary": {
                            "mode": FALLBACK_BULK_MODE,
                            "pace_mbps": warm_pace_mbps,
                            "bytes": total_bytes,
                            "hook_wall_s": wall_s,
                            "phase1_shards_wall_s": t_phase1,
                            "phase2_manifest_wall_s": wall_s - t_phase1,
                            "gbps": (total_bytes * 8.0) / wall_s / 1e9 if wall_s > 0 else 0.0,
                        }
                    }

        return _finalize_broadcast(
            broadcast_box=broadcast_box,
            local_payload=local_payload,
            local_err=local_err,
            topology=topology,
            distributed=distributed,
            group=group,
            mode=FALLBACK_BULK_MODE,
            pace_mbps=warm_pace_mbps,
            t0=t0,
            phase="warm phase 1",
            node_results=node_results,
            tail_res=tail_res,
        )

    @staticmethod
    def _commit_markers(
        dir_path: Path,
        client: BulkSyncAgentClient,
        cfg: BulkSyncConfig,
        pace_mbps: int | None = None,
    ) -> dict[str, Any] | None:
        markers = [
            entry.name for entry in sorted(dir_path.iterdir()) if entry.is_file() and entry.name in ATOMIC_MARKERS
        ]
        if not markers:
            return None
        return client.send(
            str(dir_path),
            files=markers,
            manifest_last=True,
            streams=min(cfg.streams_per_node, max(1, len(markers))),
            chunk_mb=0,
            fsync=cfg.fsync,
            pace_mbps=pace_mbps,
        )


def _gather_to_rank0(
    local_payload: dict[str, Any],
    topology: NodeTopology,
    distributed: bool,
    group: Any,
) -> list[dict[str, Any]]:
    if not distributed:
        return [local_payload]
    gathered: list[dict[str, Any] | None] | None = [None] * topology.world_size if topology.rank == 0 else None
    dist.gather_object(local_payload, gathered, dst=0, group=group)
    return [item for item in gathered if item is not None] if gathered is not None else []


def _first_gathered_error(gathered: Sequence[dict[str, Any]], phase: str) -> str | None:
    for rank, item in enumerate(gathered):
        if "error" in item:
            return f"bulk-sync {phase} failed on rank {rank}: {item['error']}"
    return None


def _finalize_broadcast(
    broadcast_box: list[dict[str, Any] | None],
    local_payload: dict[str, Any],
    local_err: Exception | None,
    topology: NodeTopology,
    distributed: bool,
    group: Any,
    mode: str,
    pace_mbps: int | None,
    t0: float,
    phase: str,
    node_results: list[dict[str, Any]],
    tail_res: dict[str, Any] | None,
) -> dict[str, Any]:
    if not distributed and topology.rank != 0:
        if "error" in local_payload:
            raise RuntimeError(
                f"bulk-sync {phase} failed on rank {topology.rank}: {local_payload['error']}"
            ) from local_err
        return {"mode": mode, "pace_mbps": pace_mbps, "hook_wall_s": time.monotonic() - t0}
    if distributed:
        dist.broadcast_object_list(broadcast_box, src=0, group=group)
    outcome = broadcast_box[0]
    assert outcome is not None
    if "error" in outcome:
        raise RuntimeError(outcome["error"]) from local_err
    summary = dict(outcome["summary"])
    if topology.rank == 0:
        summary["node_results"] = node_results
        summary["tail_result"] = tail_res
    return summary


post_write_hook = BulkSyncPostWriteHook()
