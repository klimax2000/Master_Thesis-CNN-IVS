from pathlib import Path
import os, csv, logging, time

ROOT = Path(__file__).resolve().parent
OUT = Path(os.getenv("OUTPUT_DIR", ROOT / "outputs"))
LOGS = OUT / "logs"; RESULTS = OUT / "results"; CKPTS = OUT / "checkpoints"
for p in (LOGS, RESULTS, CKPTS): p.mkdir(parents=True, exist_ok=True)

log_path = LOGS / "train.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(log_path), logging.StreamHandler()]
)
logging.info("Test job started")
logging.info(f"OUTPUT_DIR = {OUT}")

csv_path = RESULTS / "metrics.csv"
write_header = not csv_path.exists()
with open(csv_path, "a", newline="") as f:
    w = csv.writer(f)
    if write_header: w.writerow(["epoch", "loss", "val_loss"])
    for epoch in range(1, 6):
        loss = 1.0 / epoch; val_loss = 1.2 / epoch
        w.writerow([epoch, loss, val_loss])
        logging.info(f"epoch {epoch}: loss={loss:.4f} val_loss={val_loss:.4f}")
        time.sleep(5)  # simulate work

(CKPTS / "epoch_0001.pt").write_bytes(b"DUMMY_CHECKPOINT")
logging.info("Test job finished OK")
