"""Rebuild the final selector from the two archived sets of upstream out-of-sample predictions."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from selector import ASSETS, FINALISTS, MENU, ROOT, fit_selector, reference_table, selector_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/reproduced/refit.joblib")
    args = parser.parse_args()
    if args.output.resolve() == (ASSETS / "selector.joblib").resolve():
        parser.error("Keep the submitted selector as a reference and choose a separate output path")
    table = reference_table()
    parts = []
    for name in ("dev", "holdout"):
        with np.load(ASSETS / f"{name}.npz", allow_pickle=False) as z:
            query, _, sites, features = selector_inputs(z, table)
            parts.append((query, sites, features))
    query, sites, features = [np.concatenate(pair) for pair in zip(*parts)]
    if len(query) != 3560 or len(np.unique(query)) != len(query):
        raise ValueError("The selector fitting splits do not contain the expected disjoint query IDs")
    truth = table.loc[query, ["latitude", "longitude"]].to_numpy()
    gallery = table.index[~table.index.isin(query)].to_numpy()
    if len(gallery) != 8304:
        raise ValueError("Invalid size of the historical image gallery")
    with threadpool_limits(limits=3):
        model = fit_selector(features, truth, sites)
    bundle = dict(model=model, threshold=0, families=list(FINALISTS), fit_query_ids=query,
                  upstream_fit_ids=gallery, all_offer_sources=[*MENU, "fivefold_gbm"], menu_sources=list(MENU))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(bundle, args.output)
    print(f"Fitted the selector on {len(query)} official locations and saved it to {args.output}")


if __name__ == "__main__":
    main()
