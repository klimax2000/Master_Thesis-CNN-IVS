import os
import sys
import time
import json
import copy
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:
    print("PyYAML not installed. Install with: pip install pyyaml")
    sys.exit(1)

# Make Src/Model importable
ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "Src", "Model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

try:
    from moving_window import run_moving_window_experiment
except Exception as e:
    print(
        "Could not import run_moving_window_experiment from Src/Model/moving_window.py"
    )
    print(f"Error: {e}")
    sys.exit(1)

CONFIG_PATH = os.path.join(ROOT, "config.yaml")
SEQ_RESULTS_DIR = os.path.join(ROOT, "Results", "sequential_runs")


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(path: str, cfg: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def input_default(prompt: str, default: Optional[str] = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    val = input(f"{prompt}{suffix}: ").strip()
    return val if val else (default or "")


def yes_no(prompt: str, default_yes: bool = True) -> bool:
    default = "Y/n" if default_yes else "y/N"
    ans = input(f"{prompt} ({default}): ").strip().lower()
    if not ans:
        return default_yes
    return ans.startswith("y")


def map_config_for_model(cfg: Dict[str, Any], model_key: str) -> None:
    """
    Mutates cfg in-place to set model.type and model.use_ols
    model_key in {"cnn", "cnn2", "har", "har_gd"}.
    """
    
    cfg.setdefault("model", {})
    if model_key == "cnn":
        cfg["model"]["type"] = "cnn"
        cfg["model"]["use_ols"] = False
    elif model_key == "cnn2":
        cfg["model"]["type"] = "cnn2"
        cfg["model"]["use_ols"] = False
    elif model_key == "har":
        cfg["model"]["type"] = "har"
        cfg["model"]["use_ols"] = True
    elif model_key in ("har_gd", "har"):
        cfg["model"]["type"] = "har"
        cfg["model"]["use_ols"] = False
    else:
        raise ValueError(f"Unknown model selection '{model_key}'")


def current_model_key(cfg: Dict[str, Any]) -> str:
    m = cfg.get("model", {})
    t = str(m.get("type", "cnn2")).lower()
    if t in ("cnn", "cnn2"):
        return t
    if t == "har":
        return "har" if bool(m.get("use_ols", False)) else "har_gd"
    return "cnn2"


def build_plan_interactive(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    print("Sequential Trainer - Plan Builder")
    print(
        "You can add as many steps as you like. Repeat models with different overrides."
    )
    print("Available models: cnn, cnn2, har, har_gd")

    plan: List[Dict[str, Any]] = []
    step_idx = 1
    prev_model = current_model_key(cfg)

    while True:
        print(f"\nDefine step {step_idx}")
        model = (
            input_default("Model (cnn, cnn2, har, har_gd)", prev_model).strip().lower()
        )
        overrides: Dict[str, Any] = {}

        # Per-step training overrides
        v = input_default("Override training.epochs", "")
        if v:
            overrides["training.epochs"] = int(v)
        v = input_default("Override training.learning_rate", "")
        if v:
            overrides["training.learning_rate"] = float(v)
        v = input_default("Override training.batch_size", "")
        if v:
            overrides["training.batch_size"] = int(v)
        v = input_default('Override training.loss_function ("mse","mae","mape")', "")
        if v:
            overrides["training.loss_function"] = v.lower()

        # Per-step moving-window overrides
        if yes_no("Override window settings for this step?", default_yes=False):
            v = input_default(
                "windows.train_window_days",
                str(cfg.get("windows", {}).get("train_window_days", "")),
            )
            if v:
                overrides["windows.train_window_days"] = int(v)
            v = input_default(
                "windows.horizon", str(cfg.get("windows", {}).get("horizon", ""))
            )
            if v:
                overrides["windows.horizon"] = int(v)
            v = input_default(
                "windows.step_size_days",
                str(cfg.get("windows", {}).get("step_size_days", "")),
            )
            if v:
                overrides["windows.step_size_days"] = int(v)

        plan.append({"model": model, "overrides": overrides})

        if not yes_no("Add another step?", default_yes=False):
            break
        prev_model = model
        step_idx += 1

    print("\nPlan preview:")
    for i, p in enumerate(plan):
        print(f"  Step {i+1}: model={p['model']} overrides={p['overrides']}")

    if not yes_no("Proceed with this plan?", default_yes=True):
        print("Aborted by user.")
        sys.exit(0)

    return plan


def apply_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> None:
    """
    Mutates cfg in-place following dotted keys like 'training.epochs'
    """
    for k, v in overrides.items():
        ptr = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            ptr = ptr.setdefault(p, {})
        ptr[parts[-1]] = v


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def run():
    if not os.path.exists(CONFIG_PATH):
        print(f"config.yaml not found at: {CONFIG_PATH}")
        sys.exit(1)

    # Baseline stays in memory; we do not write to config.yaml
    cfg_orig = load_config(CONFIG_PATH)

    # Prepare output directory
    stamp = time.strftime("%Y%m%d_%H%M%S")
    seq_dir = os.path.join(SEQ_RESULTS_DIR, stamp)
    ensure_dir(seq_dir)

    # Save baseline for traceability only (does not affect training)
    save_yaml(os.path.join(seq_dir, "config.baseline.yaml"), cfg_orig)

    # Build plan
    plan = build_plan_interactive(cfg_orig.copy())
    plan_path = os.path.join(seq_dir, "plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    summaries: List[Dict[str, Any]] = []
    for step_idx, step in enumerate(plan, start=1):
        print("\n" + "-" * 60)
        print(f"Executing step {step_idx}/{len(plan)}: model={step['model']}")

        # Compose per-step config without touching config.yaml
        cfg_step = copy.deepcopy(cfg_orig)
        map_config_for_model(cfg_step, step["model"])
        apply_overrides(cfg_step, step["overrides"])
        save_yaml(os.path.join(seq_dir, f"config_step_{step_idx:03d}.yaml"), cfg_step)

        # Run experiment with in-memory config
        summary = (
            run_moving_window_experiment(
                model_type=step["model"],
                data=None,
                config=dict(cfg_step),  # pass explicitly
            )
            or {}
        )

        summaries.append(
            {
                "step": step_idx,
                "model": step["model"],
                "overrides": step["overrides"],
                "summary": summary,
            }
        )
        with open(os.path.join(seq_dir, "summaries.json"), "w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2)

        print(f"Completed step {step_idx}. Run dir: {summary.get('run_dir', 'n/a')}")

    print("\nSequential training finished.")
    print(f"Plan: {plan_path}")
    print(f"Summaries: {os.path.join(seq_dir, 'summaries.json')}")


if __name__ == "__main__":
    run()
