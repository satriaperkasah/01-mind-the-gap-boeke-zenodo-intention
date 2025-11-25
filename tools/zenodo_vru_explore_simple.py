import argparse, os, numpy as np, zarr

def decode_xy(flat):
    T = flat.shape[0] // 2
    return np.stack([flat[:T], flat[T:]], axis=1)

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="e.g., data/cyclists/training_validation.zarr or data/cyclists")
ap.add_argument("--split", choices=["train","val","test"], default=None)
args = ap.parse_args()

# Accept either a zarr dir or a parent folder
path = args.root
if os.path.isdir(path) and not path.endswith(".zarr"):
    # pick training_validation.zarr by default
    cand = os.path.join(path, "training_validation.zarr")
    path = cand if os.path.isdir(cand) else os.path.join(path, "test.zarr")

print("[INFO] opening:", path)
d = zarr.open(path, "r")
print("[INFO] keys:", list(d.keys()))

fold = d["fold"][:] if "fold" in d else None
if args.split and fold is not None:
    inv = {"train":2, "val":1, "test":0}
    m = (fold == inv[args.split])
else:
    m = slice(None)

N = d["pos_trajectories"].shape[0] if "pos_trajectories" in d else 0
selN = int(m.sum()) if isinstance(m, np.ndarray) else N
print(f"[INFO] samples total={N}, selected={selN}")

counts = {}
for k in ["move","start","stop","wait","tl","tr"]:
    if k in d:
        arr = d[k][:]
        arr = arr[m] if isinstance(m, np.ndarray) else arr
        counts[k] = int(arr.sum())
print("[INFO] class counts:", counts)

flat = d["pos_trajectories"][0]
xy = decode_xy(flat)
print("[INFO] pos_trajectories[0]:", flat.shape, "→ decoded future shape:", xy.shape)
print("[DONE]")
