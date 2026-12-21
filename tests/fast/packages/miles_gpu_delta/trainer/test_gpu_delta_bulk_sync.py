"""Unit tests for overlapped GPU-delta bulk-sync hook, topology resolution, and Unix-socket agent client."""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import tempfile
import threading
from pathlib import Path

import pytest
from miles_gpu_delta.trainer import bulk_sync
from miles_gpu_delta.trainer.bulk_sync import (
    DEFAULT_BULK_MODE,
    DEFAULT_CHUNK_MB,
    DEFAULT_STREAMS_PER_NODE,
    DEFAULT_UNIX_SOCKET,
    BulkSyncConfig,
    BulkSyncPostWriteHook,
    compute_per_stream_pace_mbps,
    node_extra_sidecars,
    node_phase1_files,
    topology_from_env,
    topology_from_hosts,
)


class _UnixHTTPServer(socketserver.UnixStreamServer):
    allow_reuse_address = True


class _FakeAgent:
    """In-process Unix-socket HTTP server emulating a node-local bulk-sync sidecar agent."""

    def __init__(self, sock_path: Path):
        self.sock_path = sock_path
        self.events: list[tuple[str, dict]] = []
        self.fail_paths: dict[str, tuple[int, str]] = {}
        events = self.events
        fail_paths = self.fail_paths

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _reply(self, payload: dict, status: int = 200):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/healthz":
                    self._reply({"ok": True})
                    return
                self._reply({"error": "not found"}, status=404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                events.append((self.path, body))
                if self.path in fail_paths:
                    status, message = fail_paths[self.path]
                    self._reply({"error": message}, status=status)
                    return
                if self.path == "/stream/start":
                    self._reply({"ok": True, "id": body["id"]})
                elif self.path == "/stream/seal-file":
                    self._reply({"ok": True, "id": body["id"], "file": body["file"]})
                elif self.path == "/stream/finish":
                    self._reply(
                        {
                            "id": body["id"],
                            "bytes": 4096,
                            "pre_seal_bytes": 3072,
                            "pre_seal_pct": 75.0,
                            "stream_wall_s": 0.5,
                            "finish_wait_s": 0.1,
                        }
                    )
                elif self.path == "/stream/abort":
                    self._reply({"ok": True, "id": body["id"], "aborted": True})
                elif self.path == "/send":
                    total = sum(
                        (Path(body["dir"]) / fname).stat().st_size
                        for fname in body.get("files", [])
                        if (Path(body["dir"]) / fname).is_file()
                    )
                    self._reply({"bytes": total, "files": len(body.get("files", [])), "wall_s": 0.01})
                else:
                    self._reply({"error": f"unknown path {self.path}"}, status=404)

        self._server = _UnixHTTPServer(str(sock_path), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


@pytest.fixture
def fake_agent():
    with tempfile.TemporaryDirectory(prefix="db-", dir="/tmp") as tmp_dir:
        agent = _FakeAgent(Path(tmp_dir) / "a.sock")
        try:
            yield agent
        finally:
            agent.close()


def test_topology_from_hosts_handles_non_contiguous_and_partial_nodes():
    # Non-contiguous rank placement across 3 hosts (node 0 has ranks 0, 3; node 1 has 1, 4; node 2 has 2).
    hosts = ["host-a", "host-b", "host-c", "host-a", "host-b"]
    t0 = topology_from_hosts(0, hosts)
    t3 = topology_from_hosts(3, hosts)
    t1 = topology_from_hosts(1, hosts)
    t4 = topology_from_hosts(4, hosts)
    t2 = topology_from_hosts(2, hosts)

    assert (t0.node_rank, t0.local_rank, t0.local_ranks, t0.num_nodes) == (0, 0, (0, 3), 3)
    assert (t3.node_rank, t3.local_rank, t3.local_ranks, t3.num_nodes) == (0, 1, (0, 3), 3)
    assert (t1.node_rank, t1.local_rank, t1.local_ranks, t1.num_nodes) == (1, 0, (1, 4), 3)
    assert (t4.node_rank, t4.local_rank, t4.local_ranks, t4.num_nodes) == (1, 1, (1, 4), 3)
    assert (t2.node_rank, t2.local_rank, t2.local_ranks, t2.num_nodes) == (2, 0, (2,), 3)

    with pytest.raises(ValueError, match="out of bounds"):
        topology_from_hosts(5, hosts)


def test_topology_from_env_fallback(monkeypatch):
    monkeypatch.setenv("RANK", "9")
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    topo = topology_from_env()
    assert (topo.rank, topo.world_size, topo.local_rank, topo.node_rank, topo.num_nodes) == (9, 16, 1, 1, 2)
    assert topo.local_ranks == tuple(range(8, 16))


def test_compute_per_stream_pace_mbps_opt_in_budget_and_overrides():
    # Unconfigured budgets return None so the sidecar keeps its own default pacing.
    assert compute_per_stream_pace_mbps("multinode-stream", num_nodes=4, streams_per_node=16) is None
    assert compute_per_stream_pace_mbps("multinode-warm", num_nodes=4, streams_per_node=16) is None

    # Opt-in cluster WAN budget divides evenly across num_nodes * streams_per_node.
    assert (
        compute_per_stream_pace_mbps("multinode-stream", num_nodes=4, streams_per_node=16, cluster_budget_gbps=64.0)
        == 1000
    )
    assert (
        compute_per_stream_pace_mbps("multinode-stream", num_nodes=8, streams_per_node=16, cluster_budget_gbps=64.0)
        == 500
    )
    # Warm mode falls back to cluster_budget_gbps unless warm_cluster_budget_gbps is set.
    assert (
        compute_per_stream_pace_mbps("multinode-warm", num_nodes=4, streams_per_node=16, cluster_budget_gbps=64.0)
        == 1000
    )
    assert (
        compute_per_stream_pace_mbps(
            "multinode-warm",
            num_nodes=4,
            streams_per_node=16,
            cluster_budget_gbps=64.0,
            warm_cluster_budget_gbps=32.0,
        )
        == 500
    )
    # Auto clamping stays within [100, 5000] Mbit/s.
    assert (
        compute_per_stream_pace_mbps("multinode-stream", num_nodes=64, streams_per_node=16, cluster_budget_gbps=64.0)
        == 100
    )
    assert (
        compute_per_stream_pace_mbps("multinode-stream", num_nodes=1, streams_per_node=4, cluster_budget_gbps=64.0)
        == 5000
    )
    # Explicit overrides (-1 = auto, 0 = unpaced, >0 = fixed) and zero cluster budget.
    assert (
        compute_per_stream_pace_mbps(
            "multinode-stream",
            num_nodes=4,
            streams_per_node=16,
            cluster_budget_gbps=64.0,
            explicit_pace_mbps=-1,
        )
        == 1000
    )
    assert (
        compute_per_stream_pace_mbps(
            "multinode-stream",
            num_nodes=4,
            streams_per_node=16,
            cluster_budget_gbps=64.0,
            explicit_pace_mbps=0,
        )
        == 0
    )
    assert (
        compute_per_stream_pace_mbps(
            "multinode-stream",
            num_nodes=4,
            streams_per_node=16,
            cluster_budget_gbps=64.0,
            explicit_pace_mbps=900,
        )
        == 900
    )
    assert (
        compute_per_stream_pace_mbps("multinode-stream", num_nodes=4, streams_per_node=16, cluster_budget_gbps=0.0)
        == 0
    )


def test_bulk_sync_config_defaults_and_validation(monkeypatch):
    for key in list(os.environ):
        if key.startswith("GPU_DELTA_BULK_"):
            monkeypatch.delenv(key, raising=False)
    cfg = BulkSyncConfig.from_env()
    assert cfg.mode == DEFAULT_BULK_MODE == "multinode-stream"
    assert cfg.unix_socket == DEFAULT_UNIX_SOCKET
    assert cfg.streams_per_node == DEFAULT_STREAMS_PER_NODE == 16
    assert cfg.chunk_mb == DEFAULT_CHUNK_MB == 32
    assert cfg.cluster_budget_gbps is None
    assert cfg.warm_cluster_budget_gbps is None
    assert cfg.explicit_pace_mbps is None
    assert not cfg.fsync
    assert not cfg.sync_non_rollout

    monkeypatch.setenv("GPU_DELTA_BULK_MODE", "bogus-mode")
    with pytest.raises(ValueError, match="Unsupported GPU_DELTA_BULK_MODE"):
        BulkSyncConfig.from_env()
    monkeypatch.delenv("GPU_DELTA_BULK_MODE")

    monkeypatch.setenv("GPU_DELTA_BULK_STREAMS", "0")
    with pytest.raises(ValueError, match="GPU_DELTA_BULK_STREAMS"):
        BulkSyncConfig.from_env()
    monkeypatch.delenv("GPU_DELTA_BULK_STREAMS")

    monkeypatch.setenv("GPU_DELTA_BULK_TIMEOUT_S", "0")
    with pytest.raises(ValueError, match="GPU_DELTA_BULK_TIMEOUT_S"):
        BulkSyncConfig.from_env()


def test_node_phase1_files_partitions_non_contiguous_ranks_and_sidecars(tmp_path):
    for name in (
        "owner-00000.bin",
        "owner-00001.bin",
        "owner-00002.bin",
        "owner-00003.bin",
        "catalog.json",
        "metadata.safetensors",
        "manifest.json",
        "READY.json",
        "STREAM",
        ".hidden.tmp",
    ):
        (tmp_path / name).write_bytes(b"x")

    assert node_phase1_files(tmp_path, local_ranks=(0, 3), include_sidecars=True) == [
        "catalog.json",
        "metadata.safetensors",
        "owner-00000.bin",
        "owner-00003.bin",
    ]
    assert node_phase1_files(tmp_path, local_ranks=(1, 2), include_sidecars=False) == [
        "owner-00001.bin",
        "owner-00002.bin",
    ]
    assert node_extra_sidecars(tmp_path) == ["catalog.json", "metadata.safetensors"]


def test_multinode_stream_lifecycle_and_atomic_manifest_last(tmp_path, fake_agent, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")

    pub_dir = tmp_path / "weight_v000001"
    pub_dir.mkdir()
    (pub_dir / "owner-00000.bin").write_bytes(b"a" * 1024)
    (pub_dir / "catalog.json").write_bytes(b'{"tensors":[]}')
    (pub_dir / "manifest.json").write_bytes(b'{"version":1}')

    hook = BulkSyncPostWriteHook(
        BulkSyncConfig(
            mode="multinode-stream",
            unix_socket=str(fake_agent.sock_path),
            streams_per_node=16,
            chunk_mb=32,
        )
    )
    hook.on_write_start(None, str(pub_dir), ["owner-00000.bin"])
    hook.on_shard_sealed(None, str(pub_dir), "owner-00000.bin")
    result = hook(None, str(pub_dir), ["engine-0"])

    assert result["mode"] == "multinode-stream"
    assert result["pace_mbps"] is None
    assert result["bytes"] == 4096 + len(b'{"version":1}')
    assert result["pre_seal_bytes"] == 3072
    assert [path for path, _ in fake_agent.events] == [
        "/stream/start",
        "/stream/seal-file",
        "/stream/finish",
        "/send",
    ]
    assert fake_agent.events[0][1]["files"] == ["owner-00000.bin"]
    assert "pace_mbps" not in fake_agent.events[0][1]
    assert fake_agent.events[1][1]["file"] == "owner-00000.bin"
    assert fake_agent.events[2][1]["extra_files"] == ["catalog.json"]
    assert fake_agent.events[3][1]["files"] == ["manifest.json"]
    assert fake_agent.events[3][1]["manifest_last"] is True
    assert "pace_mbps" not in fake_agent.events[3][1]


def test_automatic_warm_fallback_for_recovery_and_abort_cleanup(tmp_path, fake_agent, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")

    recovery_dir = tmp_path / "recovery_v000002"
    recovery_dir.mkdir()
    (recovery_dir / "owner-00000.bin").write_bytes(b"b" * 512)
    (recovery_dir / "manifest.json").write_bytes(b'{"version":2}')

    hook = BulkSyncPostWriteHook(BulkSyncConfig(mode="multinode-stream", unix_socket=str(fake_agent.sock_path)))
    # No on_write_start was called (matches _recovery_descriptor()): falls back cleanly to multinode-warm.
    result = hook(None, str(recovery_dir), ["engine-1"])
    assert result["mode"] == "multinode-warm"
    assert [path for path, _ in fake_agent.events] == ["/send", "/send"]
    assert fake_agent.events[0][1]["files"] == ["owner-00000.bin"]
    assert fake_agent.events[0][1]["manifest_last"] is False
    assert fake_agent.events[1][1]["files"] == ["manifest.json"]
    assert fake_agent.events[1][1]["manifest_last"] is True

    # Non-rollout publications (readers=[]) are skipped unless sync_non_rollout=True,
    # and abort any pre-started streaming session instead of leaking it on the agent.
    fake_agent.events.clear()
    skipped = hook(None, str(recovery_dir), [])
    assert skipped["skipped"] is True
    assert fake_agent.events == []

    hook.on_write_start(None, str(recovery_dir), ["owner-00000.bin"])
    skipped_with_session = hook(None, str(recovery_dir), [])
    assert skipped_with_session["skipped"] is True
    assert [path for path, _ in fake_agent.events] == ["/stream/start", "/stream/abort"]
    assert fake_agent.events[1][1]["id"] == fake_agent.events[0][1]["id"]

    # on_write_abort clears active session state and notifies /stream/abort on local_rank 0.
    fake_agent.events.clear()
    hook.on_write_start(None, str(recovery_dir), ["owner-00000.bin"])
    hook.on_write_abort(None, str(recovery_dir))
    assert [path for path, _ in fake_agent.events] == ["/stream/start", "/stream/abort"]
    assert fake_agent.events[1][1]["id"] == fake_agent.events[0][1]["id"]
    fake_agent.events.clear()
    hook.on_shard_sealed(None, str(recovery_dir), "owner-00000.bin")
    assert fake_agent.events == []


def test_dynamic_per_request_pace_mbps_scaling_and_mode_switch(tmp_path, fake_agent, monkeypatch):
    # Simulate a 4-node x 8-GPU (32-GPU) training job on rank 0 with opt-in cluster budgets.
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "32")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")

    pub_dir = tmp_path / "pub_4node"
    pub_dir.mkdir()
    (pub_dir / "owner-00000.bin").write_bytes(b"a" * 1024)
    (pub_dir / "manifest.json").write_bytes(b'{"version":1}')

    hook = BulkSyncPostWriteHook(
        BulkSyncConfig(
            mode="multinode-stream",
            unix_socket=str(fake_agent.sock_path),
            streams_per_node=16,
            cluster_budget_gbps=64.0,
            warm_cluster_budget_gbps=32.0,
        )
    )

    # 1. Normal streaming step -> 64.0 Gbit/s / (4 * 16) = 1000 Mbit/s.
    hook.on_write_start(None, str(pub_dir), ["owner-00000.bin"])
    res_stream = hook(None, str(pub_dir), ["engine-0"])
    assert res_stream["mode"] == "multinode-stream"
    assert res_stream["pace_mbps"] == 1000
    assert fake_agent.events[0] == (
        "/stream/start",
        {
            "id": fake_agent.events[0][1]["id"],
            "dir": str(pub_dir),
            "files": ["owner-00000.bin"],
            "streams": 16,
            "chunk_mb": 32,
            "safety_margin_mb": 4,
            "fsync": False,
            "pace_mbps": 1000,
        },
    )
    assert fake_agent.events[-1][0] == "/send"
    assert fake_agent.events[-1][1]["pace_mbps"] == 1000

    # 2. Automatic warm fallback -> 32.0 Gbit/s / (4 * 16) = 500 Mbit/s.
    fake_agent.events.clear()
    res_warm = hook(None, str(pub_dir), ["engine-0"])
    assert res_warm["mode"] == "multinode-warm"
    assert res_warm["pace_mbps"] == 500
    assert [body["pace_mbps"] for _, body in fake_agent.events] == [500, 500]

    # 3. Scaling to 8 nodes x 8 GPUs automatically halves per-stream pace (500 stream / 250 warm).
    monkeypatch.setenv("WORLD_SIZE", "64")
    fake_agent.events.clear()
    hook.on_write_start(None, str(pub_dir), ["owner-00000.bin"])
    res_8node_stream = hook(None, str(pub_dir), ["engine-0"])
    assert res_8node_stream["pace_mbps"] == 500
    assert fake_agent.events[0][1]["pace_mbps"] == 500

    fake_agent.events.clear()
    res_8node_warm = hook(None, str(pub_dir), ["engine-0"])
    assert res_8node_warm["pace_mbps"] == 250
    assert [body["pace_mbps"] for _, body in fake_agent.events] == [250, 250]

    # 4. Explicit unpaced override (GPU_DELTA_BULK_PACE_MBPS=0) sends pace_mbps=0.
    unpaced_hook = BulkSyncPostWriteHook(
        BulkSyncConfig(
            mode="multinode-stream",
            unix_socket=str(fake_agent.sock_path),
            streams_per_node=16,
            cluster_budget_gbps=64.0,
            explicit_pace_mbps=0,
        )
    )
    fake_agent.events.clear()
    unpaced_hook.on_write_start(None, str(pub_dir), ["owner-00000.bin"])
    res_unpaced = unpaced_hook(None, str(pub_dir), ["engine-0"])
    assert res_unpaced["pace_mbps"] == 0
    assert fake_agent.events[0][1]["pace_mbps"] == 0
    assert fake_agent.events[-1][1]["pace_mbps"] == 0


def test_distributed_broadcasts_metrics_to_all_ranks_and_propagates_node_failure(tmp_path, monkeypatch):
    # Simulate a 2-node x 2-rank = 4-rank cluster (rank 0, 1 on node-0; rank 2, 3 on node-1)
    # with independent per-node Unix-socket sidecars and thread-synchronized Gloo collectives.
    with tempfile.TemporaryDirectory(prefix="db-n0-", dir="/tmp") as d0, tempfile.TemporaryDirectory(
        prefix="db-n1-", dir="/tmp"
    ) as d1:
        agents = [_FakeAgent(Path(d0) / "a.sock"), _FakeAgent(Path(d1) / "a.sock")]
        try:
            pub_dir = tmp_path / "weight_v000003"
            pub_dir.mkdir()
            for r in range(4):
                (pub_dir / f"owner-{r:05d}.bin").write_bytes(b"z" * 1024)
            (pub_dir / "catalog.json").write_bytes(b'{"tensors":[]}')
            (pub_dir / "manifest.json").write_bytes(b'{"version":3}')

            hosts = ["node-0", "node-0", "node-1", "node-1"]
            tls = threading.local()
            lock = threading.Lock()
            gather_buf: list[object] = [None] * 4
            gather_barrier = threading.Barrier(4)
            bcast_val: list[object] = [None]
            bcast_barrier = threading.Barrier(4)

            monkeypatch.setattr(bulk_sync.dist, "is_initialized", lambda: True)
            monkeypatch.setattr(bulk_sync.dist, "get_rank", lambda: tls.rank)
            monkeypatch.setattr(bulk_sync.dist, "get_world_size", lambda: 4)
            monkeypatch.setattr(bulk_sync, "get_gloo_group", lambda: "fake-gloo")
            monkeypatch.setattr(bulk_sync, "resolve_node_topology", lambda: topology_from_hosts(tls.rank, hosts))

            def fake_gather(obj, object_gather_list, dst=0, group=None):
                with lock:
                    gather_buf[tls.rank] = obj
                gather_barrier.wait()
                if tls.rank == dst:
                    object_gather_list[:] = list(gather_buf)
                gather_barrier.wait()

            def fake_bcast(object_list, src=0, group=None):
                if tls.rank == src:
                    bcast_val[0] = object_list[0]
                bcast_barrier.wait()
                object_list[0] = bcast_val[0]
                bcast_barrier.wait()

            monkeypatch.setattr(bulk_sync.dist, "gather_object", fake_gather)
            monkeypatch.setattr(bulk_sync.dist, "broadcast_object_list", fake_bcast)

            def run_cluster_step():
                outcomes: dict[int, object] = {}

                def worker(rank):
                    tls.rank = rank
                    node_idx = 0 if rank < 2 else 1
                    hook = BulkSyncPostWriteHook(
                        BulkSyncConfig(mode="multinode-stream", unix_socket=str(agents[node_idx].sock_path))
                    )
                    owner_files = [f"owner-{r:05d}.bin" for r in (range(0, 2) if node_idx == 0 else range(2, 4))]
                    hook.on_write_start(None, str(pub_dir), owner_files)
                    gather_barrier.wait()
                    hook.on_shard_sealed(None, str(pub_dir), f"owner-{rank:05d}.bin")
                    try:
                        outcomes[rank] = hook(None, str(pub_dir), ["engine-0"])
                    except Exception as exc:
                        outcomes[rank] = exc

                threads = [threading.Thread(target=worker, args=(r,)) for r in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)
                    assert not t.is_alive()
                return outcomes

            # 1. Happy path: ALL ranks (including non-rank-0 metrics rank 3) receive cluster-wide pre_seal_pct.
            outcomes = run_cluster_step()
            for r in range(4):
                res = outcomes[r]
                assert isinstance(res, dict)
                assert res["mode"] == "multinode-stream"
                assert res["pre_seal_bytes"] == 6144
                assert res["bytes"] == 8192 + len(b'{"version":3}')
                assert res["pre_seal_pct"] == pytest.approx(round(100.0 * 6144 / (8192 + len(b'{"version":3}')), 2))
            assert "node_results" in outcomes[0] and "tail_result" in outcomes[0]
            assert "node_results" not in outcomes[3]
            # Only node 0's rank 0 commits manifest.json via /send.
            assert [p for p, _ in agents[0].events].count("/send") == 1
            assert [p for p, _ in agents[1].events].count("/send") == 0

            # 2. Phase 1 failure on node 1: aborts node 1 session, skips marker commit, raises on ALL 4 ranks.
            agents[0].events.clear()
            agents[1].events.clear()
            agents[1].fail_paths["/stream/finish"] = (502, "remote receiver unreachable")
            failed = run_cluster_step()
            for r in range(4):
                assert isinstance(failed[r], RuntimeError)
                assert "streaming drain failed on rank 2" in str(failed[r])
            # Node 1 called /stream/abort after /stream/finish failed; node 0 NEVER committed manifest.json.
            assert "/stream/abort" in [p for p, _ in agents[1].events]
            assert "/send" not in [p for p, _ in agents[0].events]

            # 3. Phase 2 marker commit failure on rank 0: error broadcasts cleanly to ALL 4 ranks without hang.
            agents[1].fail_paths.clear()
            agents[0].fail_paths["/send"] = (502, "marker commit failed")
            agents[0].events.clear()
            agents[1].events.clear()
            phase2_failed = run_cluster_step()
            for r in range(4):
                assert isinstance(phase2_failed[r], RuntimeError)
                assert "marker commit failed on rank 0" in str(phase2_failed[r])
        finally:
            for agent in agents:
                agent.close()


def test_agent_client_healthz_and_http_error(fake_agent):
    client = bulk_sync.BulkSyncAgentClient(unix_socket=str(fake_agent.sock_path), timeout_s=5.0)
    assert client.healthz() == {"ok": True}
    fake_agent.fail_paths["/send"] = (403, "path outside allowlist")
    with pytest.raises(RuntimeError, match=r"HTTP 403.*path outside allowlist"):
        client.send("/tmp/forbidden")
