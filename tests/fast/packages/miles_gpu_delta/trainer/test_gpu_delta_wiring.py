"""gpu-delta is reached through the custom mode and declares what core reads from it."""

from types import SimpleNamespace

from miles_gpu_delta.trainer.eval import EvalSnapshotUpdater
from miles_gpu_delta.trainer.protocol import UpdateWeightFromGpuDelta

from miles.backends.training_utils.weight_update.protocol import (
    get_eval_snapshot_pinner,
    get_weight_transfer_protocol_class,
    protocol_uses_eval_snapshots,
)
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.arguments import supports_partial_target_weight_update

_PATH = "miles_gpu_delta.trainer.protocol.UpdateWeightFromGpuDelta"


def _args(*, eval_models=()):
    return ImmutableNamespace(
        train_backend="megatron",
        colocate=False,
        update_weight_transfer_mode="custom",
        http_lora_ship="path",
        custom_weight_transfer_protocol_path=CustomFunctionConfig(path=_PATH),
        sglang=SimpleNamespace(models=list(eval_models)),
        hf_checkpoint="/base",
        run_uuid="run-1",
        update_weight_disk_dir="/publications",
    )


def test_the_custom_path_resolves_to_the_gpu_delta_protocol():
    assert get_weight_transfer_protocol_class(_args()) is UpdateWeightFromGpuDelta


def test_core_retries_no_failed_sync_and_dispatches_partial_targets():
    assert UpdateWeightFromGpuDelta.supports_sender_failover is False
    assert supports_partial_target_weight_update(_args())


def test_dedicated_eval_snapshot_hooks_resolve_only_with_an_eval_model():
    without_eval = _args()
    assert protocol_uses_eval_snapshots(without_eval) is False
    assert get_eval_snapshot_pinner(without_eval) is None

    with_eval = _args(eval_models=[SimpleNamespace(name="default"), SimpleNamespace(name="eval")])
    assert protocol_uses_eval_snapshots(with_eval) is True
    pinner = get_eval_snapshot_pinner(with_eval)
    assert isinstance(pinner, EvalSnapshotUpdater)
    assert pinner.retryable is False
