"""Pin immutable HF-relative publications on the dedicated eval engines."""

import asyncio
import hashlib
import json
import time
import uuid
from pathlib import Path

import orjson
from miles_gpu_delta.trainer.client import get_gpu_delta_info
from miles_gpu_delta.trainer.session import (
    activate_engine,
    committed_endpoint,
    engine_identities,
)

from miles.backends.training_utils.weight_update.protocol import EvalSnapshotPinner


def uses_gpu_delta_eval(args) -> bool:
    """Dedicated eval engines pin GPU-delta snapshots; trainer and controller configs lack --eval-num-gpus."""
    try:
        sglang = args.sglang
    except AttributeError:
        return False
    return sglang is not None and any(model.name == "eval" for model in sglang.models)


def _eval_stream_dir(update_weight_disk_dir, run_uuid):
    return Path(update_weight_disk_dir) / f"eval-stream-{run_uuid}"


def record_eval_stream(update_weight_disk_dir, run_uuid, stream_id):
    """Record this launch's stream as the only admitted eval snapshot source."""
    directory = _eval_stream_dir(update_weight_disk_dir, run_uuid)
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "STREAM"
    content = json.dumps({"stream_id": stream_id})
    if record.is_file() and record.read_text() == content:
        return None
    staged = directory / f".STREAM.{stream_id}"
    staged.write_text(content)
    staged.replace(record)
    return directory


def _read_snapshot(checkpoint_dir, hf_checkpoint, stream_record):
    directory = (Path(checkpoint_dir) / "gpu_delta").resolve()
    descriptor = orjson.loads((directory / "READY.json").read_bytes())
    manifest_path = Path(descriptor["manifest_path"]).resolve(strict=True)
    if manifest_path.name != "manifest.json":
        raise ValueError("Eval snapshot must reference a shared publication manifest")
    content = manifest_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != descriptor["manifest_sha256"]:
        raise ValueError("Eval snapshot manifest SHA256 differs")
    manifest = orjson.loads(content)
    for key in (
        "stream_id",
        "base_stream_id",
        "publication_id",
        "base_version",
        "target_version",
        "plan_digest",
    ):
        if manifest[key] != descriptor[key]:
            raise ValueError(f"Eval snapshot completion differs from manifest: {key}")
    if manifest["base_stream_id"] is not None or manifest["base_version"] != 0 or manifest["target_version"] < 1:
        raise ValueError("Eval snapshot must be immutable and relative to the HF base")
    # Both sides trust the same immutable HF prior; this checks configuration identity.
    if Path(manifest["base_checkpoint"]).resolve() != Path(hf_checkpoint).resolve():
        raise ValueError("Eval snapshot uses a different configured HF base")
    allowed = orjson.loads(stream_record.read_bytes())
    if manifest["stream_id"] != allowed["stream_id"]:
        raise ValueError("Eval snapshot belongs to an unrelated trainer stream")
    return descriptor


class EvalSnapshotUpdater(EvalSnapshotPinner):
    """Cancel each engine's last snapshot before applying its next one.

    The executor's existing eval lock excludes generation between these calls.
    Every cancel or apply starts from the version reported by all original ranks.
    READY descriptors may be reclaimed by the ordinary eval queue; their
    immutable publications remain in the sender's shared run storage.
    """

    retryable = False

    def __init__(self, args):
        self.hf_checkpoint = args.hf_checkpoint
        self.run_uuid = args.run_uuid
        self._stream_record = _eval_stream_dir(args.update_weight_disk_dir, args.run_uuid) / "STREAM"
        self._engines = {}

    async def pin(self, clients, checkpoint_dir, weight_version, timeout):
        deadline = time.monotonic() + timeout
        initial = Path(checkpoint_dir).resolve() == Path(self.hf_checkpoint).resolve()
        publication = (
            None
            if initial
            else await asyncio.to_thread(_read_snapshot, checkpoint_dir, self.hf_checkpoint, self._stream_record)
        )
        descriptions = await asyncio.wait_for(
            asyncio.gather(
                *[
                    get_gpu_delta_info(client, engine_id=f"{self.run_uuid}:eval:{client.server_url}")
                    for client in clients
                ]
            ),
            max(0.0, deadline - time.monotonic()),
        )
        identities = engine_identities(descriptions)
        results = await asyncio.gather(
            *[
                self._pin_engine(client, participants, description, publication, weight_version, deadline)
                for client, participants, description in zip(
                    clients, identities.participants, descriptions, strict=True
                )
            ],
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise RuntimeError("GPU-delta eval pin failed; uncertain receivers require restart") from result

    async def _pin_engine(self, client, participants, description, publication, weight_version, deadline):
        engine_id = participants[0]["engine_id"]
        previous = self._engines.get(engine_id)
        plan_digest = (publication or previous or description["participants"][0])["plan_digest"]
        current = committed_endpoint(description, participants, plan_digest)
        destination = (publication["stream_id"], publication["target_version"]) if publication else (None, 0)
        if current == destination:
            await asyncio.wait_for(client.update_weight_version(weight_version), max(0.0, deadline - time.monotonic()))
        else:
            if current != (None, 0):
                if previous is None or current != (previous["stream_id"], previous["target_version"]):
                    raise ValueError("Eval receiver's committed weights have no known cancellation publication")
                await activate_engine(
                    client,
                    previous,
                    participants,
                    uuid.uuid4().hex,
                    "0",
                    max(0.0, deadline - time.monotonic()),
                    reverse=True,
                )
            if publication is not None:
                # Keep the immutable mask even if the reply is lost. The next pin
                # reads the actual endpoint before using it in either direction.
                self._engines[engine_id] = publication
                await activate_engine(
                    client,
                    publication,
                    participants,
                    uuid.uuid4().hex,
                    weight_version,
                    max(0.0, deadline - time.monotonic()),
                )
        self._engines[engine_id] = publication
