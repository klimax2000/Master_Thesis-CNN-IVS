# plot_metrics.py
import os
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import numpy as np

# Neu: YAML optional lesen
try:
    import yaml  # type: ignore
except Exception:
    yaml = None


def _read_model_and_use_ols_from_yaml(yaml_path):
    """
    Liest 'model' (als String) und 'use_ols' (als Bool) aus config_snapshot.yaml.
    Unterstützt:
      - Top-Level: model: <str>, use_ols: <bool>
      - Verschachtelt: model: { type: <str>, use_ols: <bool> }
    Fällt bei fehlendem PyYAML auf einfaches Zeilen-Parsing zurück (inkl. verschachteltem Block).
    """
    model = None
    use_ols = None
    if not os.path.exists(yaml_path):
        return model, use_ols

    # 1) Versuche PyYAML
    if yaml is not None:
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if isinstance(data, dict):
                mblk = data.get("model")
                if isinstance(mblk, dict):
                    # verschachtelt
                    model = mblk.get("type") or mblk.get("name") or mblk.get("model") or model
                    if "use_ols" in mblk:
                        use_ols = mblk.get("use_ols", use_ols)
                elif isinstance(mblk, str):
                    model = mblk
                # Top-Level use_ols optional zulassen
                if "use_ols" in data and use_ols is None:
                    use_ols = data.get("use_ols", use_ols)
        except Exception:
            pass

    # 2) Fallback: einfache Zeilen-Parse (inkl. verschachteltem model:-Block)
    if model is None or use_ols is None:
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            def _parse_bool(val: str):
                v = val.strip().lower()
                if v in ("true", "yes", "on", "1"): return True
                if v in ("false", "no", "off", "0"): return False
                return None

            in_model = False
            base_indent = 0
            for raw in lines:
                # Detect Indent
                indent = len(raw) - len(raw.lstrip(" "))
                s = raw.strip()

                if not in_model:
                    # Top-Level direkte Schlüssel
                    if s.startswith("model:") and ":" in s and len(s.split(":", 1)[1].strip()) > 0:
                        # model: <value>
                        val = s.split(":", 1)[1].strip().strip('"').strip("'")
                        if val:
                            model = model or val
                        continue
                    if s.startswith("use_ols:"):
                        b = _parse_bool(s.split(":", 1)[1])
                        if b is not None:
                            use_ols = b if use_ols is None else use_ols
                        continue
                    # Beginn des verschachtelten Blocks "model:"
                    if s == "model:":
                        in_model = True
                        base_indent = indent
                        continue
                else:
                    # Ende des Blocks?
                    if indent <= base_indent:
                        in_model = False
                        # Der aktuelle s wird dann in der nächsten Iteration wie Top-Level behandelt
                        # also mit continue weitermachen
                        # aber damit diese Zeile noch verarbeitet werden kann:
                        # erneut einfache Top-Level checks
                        if s.startswith("use_ols:") and use_ols is None:
                            b = _parse_bool(s.split(":", 1)[1])
                            if b is not None:
                                use_ols = b
                        if s.startswith("model:") and ":" in s and len(s.split(":", 1)[1].strip()) > 0 and model is None:
                            val = s.split(":", 1)[1].strip().strip('"').strip("'")
                            if val:
                                model = val
                        continue

                    # Innerhalb des model:-Blocks
                    if s.startswith("type:") and model is None:
                        model = s.split(":", 1)[1].strip().strip('"').strip("'")
                        continue
                    if s.startswith("name:") and model is None:
                        model = s.split(":", 1)[1].strip().strip('"').strip("'")
                        continue
                    if s.startswith("model:") and model is None:
                        model = s.split(":", 1)[1].strip().strip('"').strip("'")
                        continue
                    if s.startswith("use_ols:") and use_ols is None:
                        b = _parse_bool(s.split(":", 1)[1])
                        if b is not None:
                            use_ols = b
                        continue
        except Exception:
            pass

    return model, use_ols


def _derive_model_name(run_folder):
    """
    - har + use_ols True  -> 'har'
    - har + use_ols False -> 'har_gd'
    - sonst: model-String
    """
    yaml_path = os.path.join(run_folder, "config_snapshot.yaml")
    model, use_ols = _read_model_and_use_ols_from_yaml(yaml_path)

    if isinstance(model, str) and model.lower() == "har":
        # default auf har_gd, wenn use_ols unbekannt
        model_name = "har" if (use_ols is True) else "har_gd"
    elif isinstance(model, str) and model:
        model_name = model
    else:
        model_name = "unknown_model"

    return model_name.replace(" ", "_")


def _build_save_path(run_folder, model_name, left_metric, right_metric=None):
    folder_name = os.path.basename(os.path.normpath(run_folder))
    metrics_part = left_metric if left_metric else ""
    if right_metric and right_metric != left_metric:
        metrics_part += f"_{right_metric}"
    filename = f"{model_name}_{metrics_part}_{folder_name}.png"
    return os.path.join(run_folder, filename)


def plot_metrics(
    csv_path, left_metric=None, right_metric=None, clip_qlike=None, log_qlike=False
):
    df = pd.read_csv(csv_path)
    x = df["window_idx"]

    if left_metric and right_metric:
        fig, ax1 = plt.subplots(figsize=(12, 6))
        ax2 = ax1.twinx()
        ax1.plot(x, df[left_metric], color="tab:blue", label=left_metric)
        ax2.plot(x, df[right_metric], color="tab:orange", label=right_metric)
        ax1.set_xlabel("Window Index")
        ax1.set_ylabel(left_metric)
        ax2.set_ylabel(right_metric)
        if right_metric == "QLIKE":
            y = df[right_metric]
            if clip_qlike:
                y = y.clip(upper=clip_qlike)
            if log_qlike:
                y = y.apply(lambda v: np.log10(v) if v > 0 else float("nan"))
            ax2.plot(
                x,
                y,
                color="tab:orange",
                label=right_metric + (" (log)" if log_qlike else ""),
            )
        fig.suptitle(f"{left_metric} (left) and {right_metric} (right) over windows")
        fig.tight_layout()
        plt.show()
    else:
        plt.figure(figsize=(12, 6))
        for col in ["R2", "QLIKE", "MSE", "MAE"]:
            y = df[col]
            if col == "QLIKE":
                if clip_qlike:
                    y = y.clip(upper=clip_qlike)
                if log_qlike:
                    y = y.apply(lambda v: np.log10(v) if v > 0 else float("nan"))
            plt.plot(
                x, y, label=col + (" (log)" if log_qlike and col == "QLIKE" else "")
            )
        plt.xlabel("Window Index")
        plt.ylabel("Metric value")
        plt.title("Metrics over windows")
        plt.legend()
        plt.tight_layout()
        plt.show()


def get_available_run_folders(base_dir):
    if not os.path.exists(base_dir):
        return []
    folders = [
        f
        for f in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, f)) and f.replace("_", "").isdigit()
    ]
    return sorted(folders)


def select_run_folder(base_dir):
    folders = get_available_run_folders(base_dir)
    if not folders:
        print(f"No run folders found in {base_dir}")
        return None
    print("\nAvailable moving window run folders:")
    for i, folder in enumerate(folders, 1):
        print(f"{i:2d}. {folder}")
    while True:
        choice = input(
            f"\nSelect folder (1-{len(folders)}) or enter folder name: "
        ).strip()
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(folders):
                return os.path.join(base_dir, folders[idx])
        elif choice in folders:
            return os.path.join(base_dir, choice)
        elif os.path.exists(os.path.join(base_dir, choice)):
            return os.path.join(base_dir, choice)
        print("Invalid selection. Try again.")


def ask_metric(prompt, allowed, allow_none=False):
    allowed_lower = [m.lower() for m in allowed]
    while True:
        val = input(prompt).strip()
        if allow_none and val == "":
            return None
        if val.lower() in allowed_lower:
            return allowed[allowed_lower.index(val.lower())]
        print(f"Please choose from: {', '.join(allowed)}")


def plot_selected_metrics(csv_path, left_metric, right_metric, save_path=None):
    df = pd.read_csv(csv_path)
    x = df["window_idx"]
    fig = plt.figure(figsize=(12, 6))
    ax1 = plt.gca()
    color1 = "tab:blue"
    color2 = "tab:orange"
    ax1.set_xlabel("Window Index")
    ax1.set_ylabel(left_metric, color=color1)
    (l1,) = ax1.plot(x, df[left_metric], color=color1, label=left_metric)
    ax1.tick_params(axis="y", labelcolor=color1)
    lines = [l1]
    labels = [left_metric]
    if right_metric and right_metric != left_metric:
        ax2 = ax1.twinx()
        (l2,) = ax2.plot(x, df[right_metric], color=color2, label=right_metric)
        ax2.set_ylabel(right_metric, color=color2)
        ax2.tick_params(axis="y", labelcolor=color2)
        lines.append(l2)
        labels.append(right_metric)
    plt.title(
        f"{left_metric}"
        + (
            f" (left) and {right_metric} (right)"
            if right_metric and right_metric != left_metric
            else ""
        )
        + " over windows"
    )
    plt.legend(lines, labels)
    plt.tight_layout()

    # Neu: automatisch speichern
    if save_path:
        try:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Saved figure to: {save_path}")
        except Exception as e:
            print(f"Could not save figure to {save_path}: {e}")

    plt.show()


def main():
    # Default base dir for moving window results (project root/Results/models_moving_window)
    base_dir = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "..",
            "Results",
            "models_moving_window",
        )
    )
    print(f"Searching for runs in: {base_dir}")
    run_folder = select_run_folder(base_dir)
    if not run_folder:
        print("No folder selected. Exiting.")
        return
    csv_path = os.path.join(run_folder, "metrics_per_window.csv")
    if not os.path.exists(csv_path):
        print(f"No metrics_per_window.csv found in {run_folder}")
        return

    # Modellname aus config_snapshot.yaml (unterstützt har/har_gd sowie cnn/cnn2 usw.)
    model_name = _derive_model_name(run_folder)

    allowed_metrics = ["QLIKE", "MSE", "MAE", "R2"]
    print("\nAvailable metrics: " + ", ".join(allowed_metrics))
    left_metric = ask_metric("Metric for left y-axis: ", allowed_metrics)
    right_metric = ask_metric(
        "Metric for right y-axis (Enter to skip): ", allowed_metrics, allow_none=True
    )
    if right_metric == left_metric:
        right_metric = None

    # Speicherpfad: <model>_<metric(s)>_<folder>.png im gewählten Run-Ordner
    save_path = _build_save_path(run_folder, model_name, left_metric, right_metric)

    # Plotten und automatisch speichern
    plot_selected_metrics(csv_path, left_metric, right_metric, save_path=save_path)


if __name__ == "__main__":
    main()
