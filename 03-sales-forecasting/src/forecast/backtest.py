"""Backtesting à origine glissante (3 x 28 jours) de tous les modèles.

Usage : python -m forecast.backtest
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics as M
from .config import FIGURES_DIR, HORIZON, N_FOLDS, RAW_DIR, REPORTS_DIR
from .data import build_dataset, parse_holidays
from .features import build_features, feature_names
from .models import GlobalLGBM, ets, moving_average_dow, seasonal_naive

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
TRAIN_START = "2012-06-01"   # 4 ans d'historique suffisent ; lag_364 exige une année avant


def fold_origins(dates: pd.Series, n_folds: int = N_FOLDS, horizon: int = HORIZON) -> list[pd.Timestamp]:
    """Dernier jour connu de chaque fold : les fenêtres de test se suivent jusqu'à la fin des données."""
    end = dates.max()
    return [end - pd.Timedelta(days=horizon * k) for k in range(n_folds, 0, -1)]


def run() -> dict:
    t0 = time.time()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw = build_dataset()
    holidays = parse_holidays(RAW_DIR / "calendar-holidays.txt")
    feat = build_features(raw, holidays)
    feats = feature_names(feat)
    print(f"{raw['series_id'].nunique()} séries, {raw['date'].min().date()} -> {raw['date'].max().date()}, "
          f"{len(feats)} features")

    all_preds = []
    for k, origin in enumerate(fold_origins(raw["date"]), start=1):
        test_mask = (feat["date"] > origin) & (feat["date"] <= origin + pd.Timedelta(days=HORIZON))
        train_mask = (feat["date"] <= origin) & (feat["date"] >= TRAIN_START)
        test = feat.loc[test_mask, ["series_id", "date", "units"]].copy()

        # Modèle global
        tr = feat.loc[train_mask].dropna(subset=["lag_364"])
        model = GlobalLGBM().fit(tr[feats], tr["y"])
        p = model.predict(feat.loc[test_mask, feats])
        test["lgbm"], test["lgbm_lo"], test["lgbm_hi"] = p["pred"].values, p["lo"].values, p["hi"].values

        # Modèles locaux (un par série)
        for sid, hist in raw[raw["date"] <= origin].groupby("series_id"):
            h = hist.set_index("date")["units"]
            m = test["series_id"] == sid
            test.loc[m, "seasonal_naive"] = seasonal_naive(h)
            test.loc[m, "ma_dow_4w"] = moving_average_dow(h)
            test.loc[m, "ets"] = ets(h)
        test["fold"] = k
        all_preds.append(test)
        print(f"  fold {k} : {origin.date() + pd.Timedelta(days=1)} -> "
              f"{(origin + pd.Timedelta(days=HORIZON)).date()} | WAPE lgbm {M.wape(test.units, test.lgbm):.3f} "
              f"| ets {M.wape(test.units, test.ets):.3f} | snaive {M.wape(test.units, test.seasonal_naive):.3f}")
        if k == N_FOLDS:
            last_model = model

    preds = pd.concat(all_preds, ignore_index=True)
    preds.to_parquet(REPORTS_DIR / "backtest_predictions.parquet", index=False)

    # Métriques : agrégées sur tous les folds + RMSSE moyen par série
    models = ["seasonal_naive", "ma_dow_4w", "ets", "lgbm"]
    rows = []
    for name in models:
        r = {"model": name, "wape": M.wape(preds.units, preds[name]), "bias": M.bias(preds.units, preds[name])}
        r["wape_per_fold"] = [M.wape(g.units, g[name]) for _, g in preds.groupby("fold")]
        rs = []
        for (sid, fold), g in preds.groupby(["series_id", "fold"]):
            origin = g["date"].min() - pd.Timedelta(days=1)
            hist = raw[(raw.series_id == sid) & (raw.date <= origin)]["units"]
            rs.append(M.rmsse(g.units, g[name], hist))
        r["rmsse_mean"] = float(np.nanmean(rs))
        rows.append(r)
    lb = pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)
    cov = M.coverage(preds.units, preds.lgbm_lo, preds.lgbm_hi)
    print(lb[["model", "wape", "rmsse_mean", "bias"]].round(4).to_string(index=False))
    print(f"Couverture de l'intervalle 80 % LightGBM : {cov:.1%}")

    # WAPE par rayon (où le modèle est-il bon ou mauvais ?)
    preds["dept_id"] = preds["series_id"].str.split("__").str[1]
    by_dept = preds.groupby("dept_id").apply(
        lambda g: pd.Series({m: M.wape(g.units, g[m]) for m in models}), include_groups=False).round(3)

    plot_examples(raw, preds)
    plot_leaderboard(lb)
    imp = last_model.importance().tail(20)
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.plot.barh(ax=ax, color="#2563eb")
    ax.set_title("LightGBM : importance des features (gain)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    report = {
        "horizon_days": HORIZON, "n_folds": N_FOLDS, "n_series": int(raw["series_id"].nunique()),
        "leaderboard": lb.round(4).to_dict(orient="records"),
        "lgbm_interval_80_coverage": cov,
        "wape_by_department": by_dept.to_dict(orient="index"),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def plot_examples(raw: pd.DataFrame, preds: pd.DataFrame) -> None:
    series = ["CA_3__FOODS_3", "TX_2__HOUSEHOLD_1", "WI_1__HOBBIES_1", "CA_1__FOODS_2"]
    fig, axes = plt.subplots(len(series), 1, figsize=(14, 3.2 * len(series)))
    start = preds["date"].min() - pd.Timedelta(days=56)
    for ax, sid in zip(axes, series):
        h = raw[(raw.series_id == sid) & (raw.date >= start)]
        p = preds[preds.series_id == sid]
        ax.plot(h.date, h.units, color="black", lw=1.2, label="réel")
        ax.fill_between(p.date, p.lgbm_lo, p.lgbm_hi, color="#2563eb", alpha=0.18, label="intervalle 80 %")
        ax.plot(p.date, p.lgbm, color="#2563eb", lw=1.6, label="LightGBM")
        ax.plot(p.date, p.ets, color="#ea580c", lw=1, ls="--", label="ETS")
        for k in sorted(p.fold.unique()):
            ax.axvline(p[p.fold == k].date.min(), color="#9ca3af", ls=":", lw=1)
        ax.set_title(f"{sid}  (WAPE LightGBM {M.wape(p.units, p.lgbm):.1%})", loc="left")
        ax.set_ylabel("unités / jour")
    axes[0].legend(ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "forecast_examples.png", bbox_inches="tight")
    plt.close(fig)


def plot_leaderboard(lb: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    folds = np.array(lb["wape_per_fold"].tolist())
    x = np.arange(len(lb))
    for k in range(folds.shape[1]):
        ax.bar(x + (k - 1) * 0.25, folds[:, k], width=0.25, label=f"fold {k + 1}")
    ax.set_xticks(x, lb["model"])
    ax.set_ylabel("WAPE")
    ax.set_title("WAPE par modèle et par fenêtre de backtesting (plus bas = mieux)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "leaderboard.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
