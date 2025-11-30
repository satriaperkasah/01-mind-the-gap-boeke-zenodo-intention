#   python3 tools/zenodo_vru_explore.py --subset cyclists --root data/cyclists --mode stats
#   python tools/zenodo_vru_explore.py --subset pedestrians --root data/pedestrians --mode show --split train
import argparse, os, random, sys
import numpy as np
import zarr
import matplotlib.pyplot as plt

LABEL_KEYS = ["move", "start", "stop", "wait", "tl", "tr"]  # booleans per-sample
FOLD_MAP = {0: "test", 1: "val", 2: "train"}               # as described on Zenodo page

def open_zarr(root):
    # Accept either unzipped directory or the split dirs inside
    # Try common names; adjust if your filenames differ.
    candidates = [
        "training_validation.zarr", "train_val.zarr",
        "training.zarr", "training_validation",  # directory zarrs may not have .zarr suffix
        "train.zarr", "train",
    ]
    test_candidates = ["test.zarr", "test"]

    train_path = None
    for c in candidates:
        p = os.path.join(root, c)
        if os.path.exists(p):
            train_path = p
            break
    test_path = None
    for c in test_candidates:
        p = os.path.join(root, c)
        if os.path.exists(p):
            test_path = p
            break

    if train_path is None and test_path is None:
        print(f"No zarr found under {root}. like training_validation.zarr or test.zarr.")
        sys.exit(1)
    return (zarr.open(train_path, mode='r') if train_path else None,
            zarr.open(test_path, mode='r') if test_path else None)

def print_keys(ds, name):
    if ds is None: return
    print(f"\n--- {name} keys & shapes ---")
    for k in ds.keys():
        try:
            print(f"{k:30s} {tuple(ds[k].shape)}")
        except Exception:
            print(f"{k:30s} <shape unavailable>")

def fold_mask(ds, split=None):
    if "fold" not in ds:  # if the split is pre-separated per file
        if split is None: return slice(None)
        # if file is train/val-only and user asked "test", return empty
        return slice(None)
    f = ds["fold"][:]
    if split is None: return np.ones_like(f, dtype=bool)
    wanted = {"train":2, "val":1, "test":0}[split]
    return (f == wanted)

def class_counts(ds, mask):
    counts = {}
    total = int(mask.sum()) if isinstance(mask, np.ndarray) else (ds[LABEL_KEYS[0]].shape[0])
    for k in LABEL_KEYS:
        v = ds[k][:]
        v = v[mask] if isinstance(mask, np.ndarray) else v
        counts[k] = int(np.sum(v))
    return total, counts

def one_hot_to_label(sample_dict):
    # Priority example: left/right over move/wait/start/stop
    # Adjust to your task definition.
    if sample_dict["tl"]: return "left"
    if sample_dict["tr"]: return "right"
    if sample_dict["stop"]: return "stop"
    if sample_dict["start"]: return "start"
    if sample_dict["wait"]: return "wait"
    if sample_dict["move"]: return "move"
    return "none"

def plot_sample(ds, idx):
    # --- DEBUG: show shapes so we know what we have ---
    future_flat = ds["pos_trajectories"][idx]          # shape should be (126,)
    print("future_flat shape:", future_flat.shape)

    past_flat = ds["pre_trajectories_and_poses"][idx]  # shape should be (25, 39)
    print("past_flat shape:", past_flat.shape)

    # --- RESHAPE ---
    # pos_trajectories: 126 = 63 time steps * 2 coords (x, y)
    future = np.array(future_flat).reshape(-1, 2)      # [T_fut, 2]
    # pre_trajectories_and_poses: 39 = 13 joints * 3 coords
    past_flat = np.array(past_flat)
    past_pose = past_flat.reshape(past_flat.shape[0], 13, 3)  # [T_past, 13, 3]

    # Labels
    labels = {k: bool(ds[k][idx]) for k in LABEL_KEYS}
    title = f"Label: {one_hot_to_label(labels)}  (idx {idx})"

    # --- PLOT ---
    plt.figure(figsize=(6, 6))

    # future trajectory (x, y)
    plt.plot(future[:, 0], future[:, 1], marker='o', label="future (x,y)")

    # past joint 0 (x, y)
    joint0 = past_pose[:, 0, :2]
    plt.plot(joint0[:, 0], joint0[:, 1], marker='x', alpha=0.7, label="past joint0")

    plt.axis('equal')
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["cyclists","pedestrians"], required=True,
                    help="which VRU subset you’re inspecting")
    ap.add_argument("--root", required=True, help="path to subset dir (contains zarr dirs)")
    ap.add_argument("--mode", choices=["stats","show"], default="stats")
    ap.add_argument("--split", choices=["train","val","test"], default=None,
                    help="optional split filter (uses 'fold' key if present)")
    ap.add_argument("--index", type=int, default=None, help="sample index for --mode show")
    args = ap.parse_args()

    train_ds, test_ds = open_zarr(args.root)
    print_keys(train_ds, "TRAIN/VAL")
    print_keys(test_ds,  "TEST")

    if args.mode == "stats":
        if train_ds is not None:
            m = fold_mask(train_ds, args.split)
            total, counts = class_counts(train_ds, m)
            print(f"\n[{args.subset} | TRAIN/VAL | split={args.split or 'ALL'}] samples={total}  class_counts={counts}")
        if test_ds is not None:
            m = fold_mask(test_ds, "test")
            total, counts = class_counts(test_ds, m)
            print(f"[{args.subset} | TEST] samples={total}  class_counts={counts}")

    elif args.mode == "show":
        # show from appropriate file
        ds = train_ds if (args.split != "test" and train_ds is not None) else test_ds
        if ds is None:
            print("[!] Requested split/file not available.")
            sys.exit(1)
        m = fold_mask(ds, args.split if "fold" in ds else None)
        idxs = np.where(m)[0] if isinstance(m, np.ndarray) else np.arange(ds["pos_trajectories"].shape[0])
        if len(idxs) == 0:
            print("[!] No samples in that split.")
            sys.exit(1)
        idx = args.index if args.index is not None else int(random.choice(idxs))
        plot_sample(ds, idx)

if __name__ == "__main__":
    main()
