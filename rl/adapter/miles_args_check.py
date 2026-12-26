"""Dry run of a MILES command line, no GPUs (clmtrain.sbatch with DRYRUN=1 runs this in place of train.py, with the
SAME arguments): MILES parses and validates them exactly as train.py would, every custom function they name is
imported, and the settings that matter for the CLM recipe are printed. Exit 0 and 'ARGS OK' when all pass."""

import sys


def main() -> int:
    import os

    import torch
    if not torch.cuda.is_available():
        # Megatron's validate_args asks the GPU's architecture (cuda:0) for some layouts (4B: TP 2 + sequence
        # parallel): answer for the card the job will run on (L40S / A100: 8, H100: 9)
        import megatron.training.arguments as mta
        import megatron.training.utils.common_utils as mcu
        arch = int(os.environ.get("DRYRUN_GPU_ARCH", "8"))
        for mod in (mcu, mta):
            if hasattr(mod, "get_device_arch_version"):
                mod.get_device_arch_version = lambda: arch
        print(f"  (no GPU: device architecture answered as {arch})")
    from miles.utils.arguments import parse_args
    from miles.utils.function_registry import load_function

    args = parse_args()
    bad = []
    for name in ("custom_generate_function_path", "custom_agent_function_path", "custom_rm_path",
                 "rollout_sample_filter_path", "custom_reward_post_process_path", "session_message_matcher",
                 "session_sample_picker_path", "dynamic_sampling_filter_path"):
        value = getattr(args, name, None)
        if value is None:
            print(f"  {name}: (not set)")
            continue
        try:
            fn = load_function(value)
            print(f"  {name}: {getattr(value, 'path', value)} -> {getattr(fn, '__module__', '?')}.{getattr(fn, '__name__', '?')}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"{name}: {e!r}"[:300])
    keys = ("use_kl_loss", "kl_loss_coef", "kl_loss_type", "use_tis", "tis_clip", "tis_clip_low", "use_rollout_logprobs",
            "advantage_estimator", "calculate_per_token_loss", "normalize_advantages", "eps_clip", "eps_clip_high",
            "rollout_temperature", "rollout_top_p", "rollout_max_response_len", "n_samples_per_prompt",
            "rollout_batch_size", "over_sampling_batch_size", "num_rollout", "save_interval", "eval_interval",
            "n_samples_per_eval_prompt", "eval_temperature", "eval_top_p", "skip_eval_before_train", "lr",
            "weight_decay", "tensor_model_parallel_size", "global_batch_size", "max_tokens_per_gpu", "colocate",
            "seed", "sglang_server_concurrency")
    for k in keys:
        print(f"  {k} = {getattr(args, k, '(absent)')}")
    print(f"  eval datasets = {getattr(args, 'eval_datasets', getattr(args, 'eval_prompt_data', None))}")
    if bad:
        print("ARGS FAIL: " + "; ".join(bad))
        return 1
    print("ARGS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
