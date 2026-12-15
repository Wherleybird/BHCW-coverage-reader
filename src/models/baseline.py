"""LightGBM baseline: one multiclass coverage model per time slice.

p_man is the summed probability of the man coverages, so one model gives both
the 8-way coverage call and the man/zone call.
"""
import json
import warnings

import lightgbm as lgb
import numpy as np

PARAMS = dict(
    objective="multiclass",
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)


def train_baseline(X_train, y_train, X_val, y_val, seed=42):
    model = lgb.LGBMClassifier(**PARAMS, random_state=seed)
    # LightGBM 4.7 deprecates eval_set, but its replacement (eval_X/eval_y) doesn't
    # encode string labels yet, so keep eval_set and hide the warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*eval_set.*deprecated")
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
    return model


def man_classes(train_df):
    """Coverage labels that are man coverage (by majority of is_man in training)."""
    share = train_df.groupby("coverage", observed=True)["is_man"].mean()
    return sorted(share[share > 0.5].index)


def p_man(probs, classes, man_labels):
    idx = [i for i, c in enumerate(classes) if c in man_labels]
    return probs[:, idx].sum(axis=1)


def save_baseline(model, t, models_dir, man_labels):
    models_dir.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(models_dir / f"lgbm_t{t}.txt"))
    meta = {"classes": [str(c) for c in model.classes_], "man_labels": list(man_labels)}
    (models_dir / f"lgbm_t{t}.json").write_text(json.dumps(meta, indent=2))


def load_baseline(t, models_dir):
    """Returns (booster, classes, man_labels). booster.predict(X) gives class probabilities."""
    booster = lgb.Booster(model_file=str(models_dir / f"lgbm_t{t}.txt"))
    meta = json.loads((models_dir / f"lgbm_t{t}.json").read_text())
    return booster, np.array(meta["classes"]), meta["man_labels"]
