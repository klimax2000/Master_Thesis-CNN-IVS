from _paths import OUTPUT_DIR, resolve_rel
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

LOCAL_ROOT = os.path.dirname(os.path.abspath(__file__))

try:
    from moving_window import run_moving_window_experiment
except Exception as e:
    print(
        "Could not import run_moving_window_experiment from Src/Model/moving_window.py"
    )
    print(f"Error: {e}")
    sys.exit(1)

CONFIG_PATH = os.path.join(LOCAL_ROOT, "config.yaml")
SEQ_RESULTS_DIR = os.path.join(OUTPUT_DIR, "Results", "sequential_runs")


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
    model_key in {"cnn", "cnn2", "har_ols", "har_gd"}.
    """
    cfg.setdefault("model", {})
    if model_key == "cnn":
        cfg["model"]["type"] = "cnn"
        cfg["model"]["use_ols"] = False
    elif model_key == "cnn2":
        cfg["model"]["type"] = "cnn2"
        cfg["model"]["use_ols"] = False
    elif model_key == "har_ols":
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
        return "har_ols" if bool(m.get("use_ols", False)) else "har_gd"
    return "cnn2"


def build_plan_interactive(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    print("Sequential Trainer - Plan Builder")
    print(
        "You can add as many steps as you like. Repeat models with different overrides."
    )
    print("Available models: cnn, cnn2, har_ols, har_gd")

    plan: List[Dict[str, Any]] = []
    step_idx = 1
    prev_model = current_model_key(cfg)

    while True:
        print(f"\nDefine step {step_idx}")
        model = (
            input_default("Model (cnn, cnn2, har_ols, har_gd)", prev_model)
            .strip()
            .lower()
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


def parse_overrides_list(pairs):
    """['a.b=1', 'c=true'] -> {'a.b': 1, 'c': True} with basic casting."""
    out = {}
    for kv in pairs or []:
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        v = v.strip()
        lv = v.lower()
        if lv in ("true", "false"):
            v_cast = lv == "true"
        else:
            if v.isdigit():
                v_cast = int(v)
            else:
                try:
                    v_cast = float(v)
                except ValueError:
                    v_cast = v
        out[k.strip()] = v_cast
    return out


def ensure_defaults_in_overrides(ov: dict):
    ov.setdefault("results_root", "./outputs/Results/models_moving_window")
    ov.setdefault("log_dir", "./outputs/logs")
    return ov


def load_plan_file(path: str):
    """YAML/JSON; either a bare list or {'steps': [...]}"""
    p = resolve_rel(path)
    with open(p, "r", encoding="utf-8") as f:
        if str(p).lower().endswith((".yml", ".yaml")):
            data = yaml.safe_load(f) or {}
        else:
            data = json.load(f)
    return data["steps"] if isinstance(data, dict) and "steps" in data else data


def run_interactive():
    if not os.path.exists(CONFIG_PATH):
        print(f"config.yaml not found at: {CONFIG_PATH}")
        sys.exit(1)
    cfg_orig = load_config(CONFIG_PATH)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    seq_dir = os.path.join(SEQ_RESULTS_DIR, stamp)
    ensure_dir(seq_dir)
    save_yaml(os.path.join(seq_dir, "config.baseline.yaml"), cfg_orig)

    plan = build_plan_interactive(cfg_orig.copy())
    with open(os.path.join(seq_dir, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    summaries: List[Dict[str, Any]] = []
    for step_idx, step in enumerate(plan, start=1):
        print("\n" + "-" * 60)
        print(f"Executing step {step_idx}/{len(plan)}: model={step['model']}")
        cfg_step = copy.deepcopy(cfg_orig)
        map_config_for_model(cfg_step, step["model"])
        apply_overrides(cfg_step, step["overrides"])
        save_yaml(os.path.join(seq_dir, f"config_step_{step_idx:03d}.yaml"), cfg_step)
        summary = (
            run_moving_window_experiment(
                model_type=step["model"], data=None, config=dict(cfg_step)
            )
            or {}
        )
        summaries.append({"step": step_idx, **step, "summary": summary})
        with open(os.path.join(seq_dir, "summaries.json"), "w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2)
        print(f"Completed step {step_idx}. Run dir: {summary.get('run_dir', 'n/a')}")
    print("\nSequential training finished.")


if __name__ == "__main__":
    # Always run non-interactive, always use seq_plan.yaml
    plan_file = os.path.join(LOCAL_ROOT, "seq_plan.yaml")
    if not os.path.exists(CONFIG_PATH):
        print(f"config.yaml not found at: {CONFIG_PATH}")
        sys.exit(1)
    if not os.path.exists(plan_file):
        print(f"seq_plan.yaml not found at: {plan_file}")
        sys.exit(1)
    cfg_orig = load_config(CONFIG_PATH)
    steps = load_plan_file(plan_file)
    if not isinstance(steps, list) or not steps:
        print("Plan file must be a non-empty list or contain key 'steps'.")
        sys.exit(1)
    # normalize + defaults
    plan = []
    for s in steps:
        model = (s.get("model") or "cnn2").lower()
        if model not in {"cnn", "cnn2", "har_ols", "har_gd"}:
            print(f"Invalid model '{model}' in plan.")
            sys.exit(1)
        ov = ensure_defaults_in_overrides(dict(s.get("overrides", {})))
        plan.append({"model": model, "overrides": ov})

    # traceability folder
    stamp = time.strftime("%Y%m%d_%H%M%S")
    seq_dir = os.path.join(SEQ_RESULTS_DIR, stamp)
    os.makedirs(seq_dir, exist_ok=True)
    save_yaml(os.path.join(seq_dir, "config.baseline.yaml"), cfg_orig)
    with open(os.path.join(seq_dir, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    summaries: List[Dict[str, Any]] = []
    for i, step in enumerate(plan, start=1):
        cfg_step = copy.deepcopy(cfg_orig)
        map_config_for_model(cfg_step, step["model"])
        apply_overrides(cfg_step, step["overrides"])
        save_yaml(os.path.join(seq_dir, f"config_step_{i:03d}.yaml"), cfg_step)
        summary = (
            run_moving_window_experiment(
                model_type=step["model"], data=None, config=dict(cfg_step)
            )
            or {}
        )
        summaries.append({"step": i, **step, "summary": summary})
        print(f"Completed step {i}. Run dir: {summary.get('run_dir', 'n/a')}")

    with open(os.path.join(seq_dir, "summaries.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
