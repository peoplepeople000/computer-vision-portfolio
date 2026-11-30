"""Score the actual five spatial folds of the final model family using the revised 5-km metric."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from selector import ASSETS, BOROUGHS, FINALISTS, ROOT, distances, reference_table


def main():
    table = reference_table()
    nominees = []
    for split in ("dev", "holdout"):
        with np.load(ASSETS / f"{split}.npz", allow_pickle=False) as cache:
            frame = pd.DataFrame({n: cache[n + "_ids"][:, 0] for n in FINALISTS}, index=cache["query_ids"])
            nominees.append(frame)
    menus = pd.concat(nominees, verify_integrity=True)
    with np.load(ROOT / "output/validation_choices.npz", allow_pickle=False) as folds:
        query, choices, fold_ids, blocks = (folds[name] for name in ("query_ids", "choice", "fold", "block"))
    if len(query) != len(menus) or len(np.unique(query)) != 3560 or not np.array_equal(np.unique(fold_ids), range(5)):
        raise ValueError("Unexpected spatial validation queries or folds")
    mapping = np.unique(np.column_stack([blocks, fold_ids]), axis=0)
    if len(mapping) != len(np.unique(blocks, axis=0)):
        raise ValueError("A validation block is in multiple folds")
    selected = menus.loc[query].to_numpy()[np.arange(len(query)), choices]
    truth, prediction = table.loc[query], table.loc[selected]
    cols = ["latitude", "longitude"]
    km = distances(truth[cols].to_numpy(), prediction[cols].to_numpy())
    f1 = f1_score(truth.borough, prediction.borough, labels=BOROUGHS, average="macro", zero_division=0)
    score = .1 * f1 + .9 * max(0., 1 - km.mean() / 5.)
    print(json.dumps(dict(rows=len(query), spatial_blocks=len(mapping), score=float(score), macro_f1=float(f1),
                          mean_km=float(km.mean()), median_km=float(np.median(km)), over_10_km=int((km > 10).sum())), indent=2))


if __name__ == "__main__":
    main()
