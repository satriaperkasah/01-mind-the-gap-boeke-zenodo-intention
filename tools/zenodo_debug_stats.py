import sys, os, numpy as np, zarr

root = sys.argv[1] if len(sys.argv) > 1 else "data/cyclists/training_validation.zarr"
print(f"[START] opening: {root}")
if not os.path.isdir(root):
    print(f"[ERROR] Not a directory: {root}")
    sys.exit(1)

d = zarr.open(root, mode="r")
print("[OK] keys:", list(d.keys()))

# sanity on required keys
for k in ["fold", "pos_trajectories", "move", "start", "stop", "wait", "tl", "tr"]:
    if k not in d:
        print(f"[WARN] missing key: {k}")

fold = d["fold"][:]
print("[OK] samples:", len(fold))
split_map = {"train":2, "val":1, "test":0}
print("[OK] split counts:", {name: int((fold == val).sum()) for name, val in split_map.items()})

y = d["pos_trajectories"][0]
print("[OK] pos_trajectories[0] shape:", y.shape, "→ expecting 126 (63 x + 63 y)")

counts = {k: int(d[k][:].sum()) for k in ["move","start","stop","wait","tl","tr"] if k in d}
print("[OK] class counts:", counts)

print("[DONE] if you see this, IO and prints are fine.")
