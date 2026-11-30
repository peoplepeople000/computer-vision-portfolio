"""Feature construction and decision rule used by the submitted three-address model."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "program" / "assets"
MENU = ("original", "dino", "streetclip", "siglip2", "megaloc", "eigenplaces")
FINALISTS = ("original", "streetclip", "megaloc")
BOROUGHS = ("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island")


def reference_table():
    return pd.read_csv(ASSETS / "reference.csv").set_index("sample_id", verify_integrity=True)


def distances(a, b):
    a, b = np.deg2rad(a), np.deg2rad(b)
    diff = b - a
    hav = (np.sin(diff[..., 0] / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0])
           * np.sin(diff[..., 1] / 2) ** 2).clip(0, 1)
    return 2 * 6371.0 * np.arctan2(np.sqrt(hav), np.sqrt(1 - hav))


def selector_inputs(archive, table):
    """Rebuild the selector features from six ranked ID/cost lists and local photo evidence."""
    query_ids = archive["query_ids"]
    n = len(query_ids)
    if len(np.unique(query_ids)) != n:
        raise ValueError("Duplicate query IDs in the cache")
    gps = table[["latitude", "longitude"]].to_numpy()
    borough = pd.Index(BOROUGHS).get_indexer(table.borough)
    if (borough < 0).any():
        raise ValueError("Unknown borough in reference table")
    positions, costs = [], []
    for name in MENU:
        ids, cost = archive[name + "_ids"], archive[name + "_cost"]
        if ids.shape != (n, 50) or cost.shape != ids.shape:
            raise ValueError(f"Wrong nominee shape for {name}")
        indices = table.index.get_indexer(ids.ravel()).reshape(ids.shape)
        if (indices < 0).any() or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
            raise ValueError(f"Missing or duplicated reference in {name}")
        if not np.isfinite(cost).all() or (np.diff(cost, axis=1) < -1e-6).any():
            raise ValueError(f"Invalid ordered costs for {name}")
        positions.append(indices)
        costs.append(cost)
    point = archive["gbm_gps"]
    point_borough = archive["gbm_borough"]
    if point.shape != (n, 2) or not np.isfinite(point).all() or not np.isin(point_borough, range(5)).all():
        raise ValueError("Invalid five-fold support forecast")
    offers = np.stack([gps[ix[:, 0]] for ix in positions] + [point], axis=1)
    labels = np.stack([borough[ix[:, 0]] for ix in positions] + [point_borough], axis=1)
    indices = [MENU.index(name) for name in FINALISTS]
    sites = offers[:, indices]
    candidate_ids = np.column_stack([table.index.to_numpy()[positions[i][:, 0]] for i in indices])
    identity = np.broadcast_to(np.eye(7)[indices], (n, 3, 7))
    offer_distances = distances(sites[:, :, None], offers[:, None])
    agreement = (labels[:, indices, None] == labels[:, None]).astype("f")
    features = [identity, offer_distances, agreement]
    for ix, cost in zip(positions, costs):
        km = distances(sites[:, :, None], gps[ix][:, None])
        scaled = (cost - cost[:, :1]) / np.maximum(cost[:, 24:25] - cost[:, :1], .08)
        weights = np.exp(-np.minimum(scaled, 25))
        weights /= weights.sum(axis=1, keepdims=True)
        for radius in (.5, 2, 5):
            within = km <= radius
            mass = (within * weights[:, None]).sum(axis=2)
            best = np.where(within, scaled[:, None], 30.).min(axis=2).clip(max=10.)
            for channel in (within.mean(axis=2), mass, mass - mass[:, :1], best):
                features.append(channel[..., None])
    photo = archive["photo"]
    if photo.shape != (n, 3, 72) or not np.isfinite(photo).all():
        raise ValueError("Invalid direct and local photo evidence")
    features.extend([photo, photo - photo[:, :1]])
    x = np.concatenate(features, axis=-1)
    return query_ids, candidate_ids, sites, x


def fit_selector(x, truth, sites):
    """Learn distance saved relative to keeping the original nomination."""
    error = distances(truth[:, None], sites)
    gain = error[:, :1] - error[:, 1:]
    displacement = distances(sites[:, :1], sites[:, 1:])
    eligible = displacement > .1
    weight = np.minimum(displacement, 15) / np.maximum(eligible.sum(1)[:, None], 1)
    model = HistGradientBoostingRegressor(
        max_iter=70, max_leaf_nodes=7, min_samples_leaf=65, l2_regularization=12,
        learning_rate=.08, early_stopping=False, random_state=219730,
    )
    return model.fit(x[:, 1:][eligible], (gain / np.maximum(displacement, .1))[eligible],
                     sample_weight=weight[eligible])


def load_selector(path):
    bundle = joblib.load(path)
    if (bundle["families"] != list(FINALISTS) or bundle["menu_sources"] != list(MENU)
        or bundle["threshold"] != 0 or bundle["model"].n_features_in_ != 237):
        raise ValueError("The saved selector has a different input or decision contract")
    return bundle["model"]


def select(model, x, sites):
    displacement = distances(sites[:, :1], sites[:, 1:])
    values = model.predict(x[:, 1:].reshape(-1, x.shape[-1])).reshape(-1, 2) * displacement
    values[displacement <= .1] = -np.inf
    best = values.argmax(axis=1)
    return np.where(values[np.arange(len(x)), best] > 0, best + 1, 0)
