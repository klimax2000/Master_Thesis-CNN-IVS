import os
import torch
import csv

MODELS_DIR = "Results/models"
OUTPUT_CSV = "all_training_results.csv"

all_results = []

for folder in sorted(os.listdir(MODELS_DIR)):
    folder_path = os.path.join(MODELS_DIR, folder)
    results_path = os.path.join(folder_path, "training_results.pth")
    if os.path.isdir(folder_path):
        if os.path.isfile(results_path):
            try:
                results = torch.load(results_path, map_location="cpu")
                if not isinstance(results, dict):
                    results = {"result": str(results)}
                results["folder"] = folder
                all_results.append(results)
                print(f"OK: {folder}")
            except Exception as e:
                print(f"Fehler beim Laden von {results_path}: {e}")
        else:
            print(f"FEHLT: {folder} (keine training_results.pth)")

# Alle Keys für die CSV-Header sammeln
all_keys = set()
for res in all_results:
    all_keys.update(res.keys())
all_keys = sorted(all_keys)

# In CSV schreiben
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=all_keys)
    writer.writeheader()
    for res in all_results:
        writer.writerow(res)

print(f"Alle Ergebnisse wurden in {OUTPUT_CSV} gespeichert.")
