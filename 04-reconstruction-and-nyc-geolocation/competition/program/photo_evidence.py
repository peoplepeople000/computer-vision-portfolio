"""Recompute the cached direct/neighbor features from archived four-heading cosine matrices."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial import cKDTree

from selector import ASSETS, FINALISTS, reference_table

STREAMS = ("dino-0", "dino-1", "street-global", "street-middle", "siglip-global",
           "siglip-middle", "mega", "salad-global", "salad-middle")


def make_photo_features(sites, gallery, bank, query_rows, cosine_dir, split):
    scale = np.array([111.195, 84.3])
    origin = gallery.mean(axis=0)
    tree = cKDTree((gallery - origin) * scale)
    distances, neighbors = tree.query((sites - origin) * scale, k=24)
    if distances[:, :, 0].max() >= 1e-8:
        raise ValueError("A nomination is absent from the specified official gallery")
    features = []
    for stream in STREAMS:
        gram = np.load(cosine_dir / f"{split}-{stream}-cosines.npy", mmap_mode="r")
        local = gram[query_rows[:, None, None], bank[neighbors]]
        background = gram[query_rows[:, None], bank[::17]]
        z = (local - background.mean(1)[:, None, None]) / background.std(1)[:, None, None].clip(.005)
        values = [z[:, :, 0]]
        for radius in (.5, 1.5):
            inside = (distances > 1e-7) & (distances <= radius)
            top = np.sort(np.where(inside, z, -8.), axis=-1)[:, :, -3:]
            values.extend([top[:, :, -1], top.mean(-1),
                           np.where(inside, z, 0).sum(-1) / np.maximum(inside.sum(-1), 1)])
        weights = np.exp(-distances / .5)
        values.append((z * weights).sum(-1) / weights.sum(-1))
        features.extend(values)
    result = np.stack(features, axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite visual evidence")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout", "test"), required=True)
    parser.add_argument("--cosines", type=Path, required=True, help="directory containing the nine source matrices")
    parser.add_argument("--output", type=Path, help="optional .npy path for reconstructed photo features")
    args = parser.parse_args()
    table = reference_table()
    gps = table[["latitude", "longitude"]].to_numpy()
    with np.load(ASSETS / f"{args.split}.npz") as cache:
        queries = cache["query_ids"]
        nominees = np.column_stack([cache[name + "_ids"][:, 0] for name in FINALISTS])
        gallery_ids = (table.index if args.split == "test"
                       else joblib.load(ASSETS / "selector.joblib")["upstream_fit_ids"])
        bank = table.index.get_indexer(gallery_ids)
        query_rows = np.arange(len(queries)) if args.split == "test" else table.index.get_indexer(queries)
        sites = gps[table.index.get_indexer(nominees.ravel()).reshape(nominees.shape)]
        space = "test" if args.split == "test" else "train"
        photo = np.concatenate([
            make_photo_features(sites[i:i + 256], gps[bank], bank, query_rows[i:i + 256], args.cosines, space)
            for i in range(0, len(sites), 256)
        ])
        np.testing.assert_array_equal(photo, cache["photo"])
    if args.output:
        np.save(args.output, photo, allow_pickle=False)
    print(f"Confirmed {photo.shape} photo features for {args.split}")


if __name__ == "__main__":
    main()
