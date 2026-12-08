"""Build default GRPO and DAPO trainer configuration."""


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Return a fresh TRL GRPOConfig kwargs dictionary for one profile.

    name must be "grpo" or "dapo"; out_dir must be non-empty and seed a
    non-negative integer (bool is not accepted). Shared fields follow the
    CP3 fixture. GRPO uses symmetric clipping; DAPO uses Clip-Higher and
    masks truncated completions.
    """
    # Pseudo-code
    # 1. Validate name, out_dir, and seed.
    # 2. Copy the shared TRL configuration fields.
    # 3. Add output_dir, seed, and disable fp16/bf16 auto-selection.
    # 4. Add loss, clipping, and truncation behavior for the selected profile.
    if name not in ("grpo", "dapo"):
        raise ValueError("name must be 'grpo' or 'dapo'")
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError("out_dir must be a non-empty string")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    config = {
        "beta": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "importance_sampling_level": "token",
        "learning_rate": 2e-5,
        "logging_steps": 1,
        "max_completion_length": 128,
        "max_steps": 60,
        "num_generations": 8,
        "num_iterations": 2,
        "optim": "adamw_torch",
        "per_device_train_batch_size": 8,
        "remove_unused_columns": False,
        "report_to": "none",
        "scale_rewards": "group",
        "temperature": 0.8,
        "top_k": 0,
        "top_p": 1.0,
        "use_vllm": False,
        "output_dir": out_dir,
        "seed": seed,
        "fp16": False,
        "bf16": False,
    }
    if name == "grpo":
        config.update({
            "loss_type": "grpo",
            "epsilon": 0.2,
            "epsilon_high": 0.2,
            "mask_truncated_completions": False,
        })
    else:
        config.update({
            "loss_type": "dapo",
            "epsilon": 0.2,
            "epsilon_high": 0.28,
            "mask_truncated_completions": True,
        })
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Return fresh reward callback names and equal weights for a profile.

    GRPO uses correctness and format rewards. DAPO also uses the soft
    overlong completion penalty. Unknown profile names raise ValueError.
    """
    # Pseudo-code
    # 1. Validate the profile name.
    # 2. Select reward callbacks in rlvr.rewards.py declaration order.
    # 3. Return callback names with one equal weight per callback.
    if name == "grpo":
        names = ["correctness_reward", "format_reward"]
    elif name == "dapo":
        names = ["correctness_reward", "format_reward", "overlong_penalty"]
    else:
        raise ValueError("name must be 'grpo' or 'dapo'")
    return names, [1.0] * len(names)
