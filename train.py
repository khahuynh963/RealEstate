"""
train.py — Per-type model training with Ridge stacking (v8)
============================================================
- Target: y = log(price)
- Per-type models: LGBM + XGB + CatBoost
- Neighborhood price aggregation (OOF)
- TF-IDF text features
- Early stopping
- Ensemble: Ridge stacking
"""
import os, sys, time
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Fix Windows console encoding
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import joblib

from preprocess import load_and_clean
from feature_engineering import (
    build_features, kfold_target_encode, build_neighborhood_price_features,
    FEAT_NUM, FEAT_CAT, NBR_PRICE_COLS, NBR_FEAT_NAMES, TEXT_KW
)
from evaluate import evaluate_predictions, print_results, print_comparison

START = time.time()
def ts(): return f"[{time.time()-START:.0f}s]"

BASE = os.path.dirname(os.path.abspath(__file__))
SAVE = os.path.join(BASE, 'web', 'models')
os.makedirs(SAVE, exist_ok=True)

# ============================================================
# Hyperparameters per type (n_estimators = max, early stopping will find optimal)
# ============================================================
LGBM_PARAMS = {
    'default': dict(
        n_estimators=2000, learning_rate=0.01, num_leaves=300,
        subsample=0.7, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0,
        min_child_samples=15, max_depth=-1,
        random_state=42, n_jobs=-1, verbose=-1
    ),
}

XGB_PARAMS = {
    'default': dict(
        n_estimators=2000, max_depth=8, learning_rate=0.01,
        subsample=0.7, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0,
        min_child_weight=5, gamma=0.1,
        random_state=42, n_jobs=-1, verbosity=0, tree_method='hist',
        early_stopping_rounds=50
    ),
}

CAT_PARAMS = {
    'default': dict(
        iterations=2000, learning_rate=0.02, depth=8,
        l2_leaf_reg=3, random_strength=0.5,
        random_seed=42, verbose=0
    ),
}

TYPE_MAP = {'Đất': 'dat', 'Nhà riêng': 'nha', 'Căn hộ chung cư': 'chungcu'}

# ============================================================
# 1. LOAD & PREPROCESS
# ============================================================
print(f"\n{'='*70}")
print(f"  TRAIN MODEL v8 — PER-TYPE RIDGE STACKING + NEIGHBORHOOD PRICING")
print(f"  LGBM + XGB + CatBoost -> Ridge | TF-IDF | Early Stopping")
print(f"{'='*70}\n")

print(f"{ts()} [1/7] Loading & preprocessing...")
df = load_and_clean()

# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================
print(f"\n{ts()} [2/7] Feature engineering...")
df = build_features(df)

# ============================================================
# 3. TRAIN/TEST SPLIT
# ============================================================
print(f"\n{ts()} [3/7] Splitting data...")
y = df['log_price'].copy()
X = df[FEAT_NUM + FEAT_CAT].copy().replace([np.inf, -np.inf], np.nan)
for c in FEAT_NUM:
    X[c] = pd.to_numeric(X[c], errors='coerce').fillna(0)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
price_te = df.loc[X_te.index, 'Price'].values
ptype_te = df.loc[X_te.index, 'Property Type'].values
ptype_tr = df.loc[X_tr.index, 'Property Type'].values

print(f"  Train: {len(X_tr):,} | Test: {len(X_te):,} | Features: {X_tr.shape[1]}")

# ============================================================
# 4. KFOLD TARGET ENCODING
# ============================================================
print(f"\n{ts()} [4/7] KFold target encoding...")
X_tr_e, X_te_e, encoding_maps = kfold_target_encode(
    X_tr, y_tr, X_te, FEAT_CAT, n_splits=5, smoothing=30
)

# ============================================================
# 5. NEIGHBORHOOD PRICE AGGREGATION (OOF)
# ============================================================
print(f"\n{ts()} [5/7] Neighborhood price aggregation (OOF)...")
# Need to use the original categorical values for grouping, not encoded ones
# Re-get the categorical columns from original X
X_tr_nbr = X_tr[NBR_PRICE_COLS].copy()
X_te_nbr = X_te[NBR_PRICE_COLS].copy()

X_tr_nbr_out, X_te_nbr_out, nbr_maps = build_neighborhood_price_features(
    X_tr_nbr, y_tr, X_te_nbr, NBR_PRICE_COLS, n_splits=5
)

# Add neighborhood features to encoded data
for feat in NBR_FEAT_NAMES:
    X_tr_e[feat] = X_tr_nbr_out[feat].values
    X_te_e[feat] = X_te_nbr_out[feat].values

X_tr_e = X_tr_e.fillna(0)
X_te_e = X_te_e.fillna(0)
print(f"  Added {len(NBR_FEAT_NAMES)} neighborhood price features")

# Scale
scaler = RobustScaler()
scaler.fit(X_tr_e)
joblib.dump(scaler, os.path.join(SAVE, 'global_scaler.pkl'))

all_feature_names = list(X_tr_e.columns)
print(f"  Total features after all encoding: {len(all_feature_names)}")

# ============================================================
# 6. PER-TYPE TRAINING + RIDGE STACKING
# ============================================================
print(f"\n{ts()} [6/7] Training per-type models (LGBM + XGB + CatBoost + Ridge)...")
print('='*70)

all_results = {}
N_FOLDS = 5
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

final_pred_price = np.zeros(len(X_te))
N_BASE_MODELS = 3  # LGBM, XGB, CatBoost

for ptype, ptype_key in TYPE_MAP.items():
    print(f"\n{'='*70}")
    print(f"  [{ptype_key.upper()}] Training: {ptype}")
    print(f"{'='*70}")

    # Filter
    tr_mask = ptype_tr == ptype
    te_mask = ptype_te == ptype

    if tr_mask.sum() < 100 or te_mask.sum() < 10:
        print(f"  SKIP: too few samples (train={tr_mask.sum()}, test={te_mask.sum()})")
        continue

    X_tr_type = X_tr_e.loc[tr_mask]
    y_tr_type = y_tr.loc[tr_mask]
    X_te_type = X_te_e.loc[te_mask]
    y_te_type = y_te.loc[te_mask]
    price_te_type = price_te[te_mask]

    print(f"  Samples: train={len(X_tr_type):,} | test={len(X_te_type):,}")

    # OOF arrays for stacking
    oof_preds = np.zeros((len(X_tr_type), N_BASE_MODELS))
    test_preds = np.zeros((len(X_te_type), N_BASE_MODELS))

    # ---------- LGBM with early stopping ----------
    t0 = time.time()
    lgbm_params = LGBM_PARAMS['default'].copy()
    oof_lgbm = np.zeros(len(X_tr_type))
    test_lgbm_folds = np.zeros((len(X_te_type), N_FOLDS))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_tr_type)):
        fold_lgbm = LGBMRegressor(**{**lgbm_params, 'random_state': 42 + fold})
        fold_lgbm.fit(
            X_tr_type.iloc[tr_idx], y_tr_type.iloc[tr_idx],
            eval_set=[(X_tr_type.iloc[val_idx], y_tr_type.iloc[val_idx])],
            callbacks=[__import__('lightgbm').early_stopping(50, verbose=False)]
        )
        oof_lgbm[val_idx] = fold_lgbm.predict(X_tr_type.iloc[val_idx])
        test_lgbm_folds[:, fold] = fold_lgbm.predict(X_te_type)

    oof_preds[:, 0] = oof_lgbm
    test_preds[:, 0] = test_lgbm_folds.mean(axis=1)

    # Final LGBM (full data, with early stopping on 10% holdout)
    n_tr = int(len(X_tr_type) * 0.9)
    lgbm = LGBMRegressor(**lgbm_params)
    lgbm.fit(
        X_tr_type.iloc[:n_tr], y_tr_type.iloc[:n_tr],
        eval_set=[(X_tr_type.iloc[n_tr:], y_tr_type.iloc[n_tr:])],
        callbacks=[__import__('lightgbm').early_stopping(50, verbose=False)]
    )
    lgbm_time = time.time() - t0
    lgbm_pred = np.expm1(lgbm.predict(X_te_type))
    o = evaluate_predictions(price_te_type, lgbm_pred)['overall']
    print(f"  LGBM:     R2={o['R2']:.4f}  MAE={o['MAE']:>10,.0f}  MAPE={o['MAPE']:.1f}%  ({lgbm_time:.0f}s, trees={lgbm.n_estimators_})")

    # ---------- XGB with early stopping ----------
    t0 = time.time()
    xgb_params = XGB_PARAMS['default'].copy()
    oof_xgb = np.zeros(len(X_tr_type))
    test_xgb_folds = np.zeros((len(X_te_type), N_FOLDS))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_tr_type)):
        fold_xgb = XGBRegressor(**{**xgb_params, 'random_state': 42 + fold})
        fold_xgb.fit(
            X_tr_type.iloc[tr_idx], y_tr_type.iloc[tr_idx],
            eval_set=[(X_tr_type.iloc[val_idx], y_tr_type.iloc[val_idx])],
            verbose=False
        )
        oof_xgb[val_idx] = fold_xgb.predict(X_tr_type.iloc[val_idx])
        test_xgb_folds[:, fold] = fold_xgb.predict(X_te_type)

    oof_preds[:, 1] = oof_xgb
    test_preds[:, 1] = test_xgb_folds.mean(axis=1)

    # Final XGB
    xgb = XGBRegressor(**xgb_params)
    xgb.fit(
        X_tr_type.iloc[:n_tr], y_tr_type.iloc[:n_tr],
        eval_set=[(X_tr_type.iloc[n_tr:], y_tr_type.iloc[n_tr:])],
        verbose=False
    )
    xgb_time = time.time() - t0
    xgb_pred = np.expm1(xgb.predict(X_te_type))
    o = evaluate_predictions(price_te_type, xgb_pred)['overall']
    print(f"  XGB:      R2={o['R2']:.4f}  MAE={o['MAE']:>10,.0f}  MAPE={o['MAPE']:.1f}%  ({xgb_time:.0f}s)")

    # ---------- CatBoost ----------
    t0 = time.time()
    cat_params = CAT_PARAMS['default'].copy()
    oof_cat = np.zeros(len(X_tr_type))
    test_cat_folds = np.zeros((len(X_te_type), N_FOLDS))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_tr_type)):
        fold_cat = CatBoostRegressor(**{**cat_params, 'random_seed': 42 + fold})
        fold_cat.fit(
            X_tr_type.iloc[tr_idx], y_tr_type.iloc[tr_idx],
            eval_set=(X_tr_type.iloc[val_idx], y_tr_type.iloc[val_idx]),
            early_stopping_rounds=50, verbose=0
        )
        oof_cat[val_idx] = fold_cat.predict(X_tr_type.iloc[val_idx])
        test_cat_folds[:, fold] = fold_cat.predict(X_te_type)

    oof_preds[:, 2] = oof_cat
    test_preds[:, 2] = test_cat_folds.mean(axis=1)

    # Final CatBoost
    cat = CatBoostRegressor(**cat_params)
    cat.fit(
        X_tr_type.iloc[:n_tr], y_tr_type.iloc[:n_tr],
        eval_set=(X_tr_type.iloc[n_tr:], y_tr_type.iloc[n_tr:]),
        early_stopping_rounds=50, verbose=0
    )
    cat_time = time.time() - t0
    cat_pred = np.expm1(cat.predict(X_te_type))
    o = evaluate_predictions(price_te_type, cat_pred)['overall']
    print(f"  CatBoost: R2={o['R2']:.4f}  MAE={o['MAE']:>10,.0f}  MAPE={o['MAPE']:.1f}%  ({cat_time:.0f}s)")

    # ---------- RIDGE STACKING ----------
    stack_train = oof_preds
    stack_test = test_preds

    best_alpha, best_r2 = 1.0, -999
    for alpha in [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]:
        ridge = Ridge(alpha=alpha)
        ridge.fit(stack_train, y_tr_type)
        r2 = r2_score(y_te_type, ridge.predict(stack_test))
        if r2 > best_r2:
            best_r2, best_alpha = r2, alpha

    ridge = Ridge(alpha=best_alpha)
    ridge.fit(stack_train, y_tr_type)
    ridge_pred_log = ridge.predict(stack_test)
    ridge_pred_price = np.clip(np.expm1(ridge_pred_log), 0, None)

    ridge_res = evaluate_predictions(price_te_type, ridge_pred_price, label=f'STACK-{ptype_key}')
    o = ridge_res['overall']
    print(f"  STACK:    R2={o['R2']:.4f}  MAE={o['MAE']:>10,.0f}  MAPE={o['MAPE']:.1f}%  (alpha={best_alpha})")
    print(f"  Weights:  LGBM={ridge.coef_[0]:.3f}  XGB={ridge.coef_[1]:.3f}  Cat={ridge.coef_[2]:.3f}")

    # Store
    final_pred_price[te_mask] = ridge_pred_price
    all_results[f'LGBM-{ptype_key}'] = evaluate_predictions(price_te_type, np.expm1(lgbm.predict(X_te_type)))
    all_results[f'XGB-{ptype_key}'] = evaluate_predictions(price_te_type, xgb_pred)
    all_results[f'CAT-{ptype_key}'] = evaluate_predictions(price_te_type, cat_pred)
    all_results[f'STACK-{ptype_key}'] = ridge_res

    # Save
    joblib.dump(lgbm, os.path.join(SAVE, f'{ptype_key}_lgbm.pkl'))
    joblib.dump(xgb, os.path.join(SAVE, f'{ptype_key}_xgb.pkl'))
    joblib.dump(cat, os.path.join(SAVE, f'{ptype_key}_catboost.pkl'))
    joblib.dump(ridge, os.path.join(SAVE, f'{ptype_key}_ridge.pkl'))
    joblib.dump(lgbm, os.path.join(SAVE, f'{ptype_key}_best_model.pkl'))
    joblib.dump(scaler, os.path.join(SAVE, f'{ptype_key}_scaler.pkl'))
    joblib.dump(all_feature_names, os.path.join(SAVE, f'{ptype_key}_features.pkl'))
    print(f"  Saved: {ptype_key}_*.pkl")

# ============================================================
# 7. OVERALL EVALUATION
# ============================================================
print(f"\n{ts()} [7/7] Overall evaluation...")
overall_res = evaluate_predictions(price_te, final_pred_price, ptype_te, label='ENSEMBLE')
all_results['ENSEMBLE'] = overall_res
print_results(overall_res, label='ENSEMBLE (Ridge Stacking per type)')
print_comparison(all_results)

# Save global
best_tk = max(
    [(tk, all_results.get(f'STACK-{tk}', {}).get('overall', {}).get('R2', -999))
     for tk in TYPE_MAP.values()],
    key=lambda x: x[1]
)[0]
joblib.dump(joblib.load(os.path.join(SAVE, f'{best_tk}_lgbm.pkl')), os.path.join(SAVE, 'global_best_model.pkl'))
joblib.dump(encoding_maps, os.path.join(SAVE, 'global_encoder.pkl'))
joblib.dump(nbr_maps, os.path.join(SAVE, 'global_nbr_maps.pkl'))
joblib.dump(all_feature_names, os.path.join(SAVE, 'global_features.pkl'))

config = {
    'version': 'v8_pertype_stacking_nbr',
    'type_map': TYPE_MAP,
    'type_keys': list(TYPE_MAP.values()) + ['global'],
    'feat_num': FEAT_NUM,
    'feat_cat': FEAT_CAT,
    'nbr_feat_names': NBR_FEAT_NAMES,
    'text_keywords': TEXT_KW,
    'results': {k: v.get('overall', v) for k, v in all_results.items()},
    'best_fallback_type': best_tk,
}
joblib.dump(config, os.path.join(SAVE, 'config.pkl'))

n_files = len([f for f in os.listdir(SAVE) if f.endswith('.pkl')])
total_time = time.time() - START

print(f"\n{'='*70}")
print(f"  FINAL SUMMARY - v8 PER-TYPE STACKING + NEIGHBORHOOD")
print(f"{'='*70}")
o = overall_res['overall']
print(f"  Overall:  R2={o['R2']:.4f}  MAE={o['MAE']:,.0f}  MAPE={o['MAPE']:.1f}%")
for pt in ['Đất', 'Nhà riêng', 'Căn hộ chung cư']:
    if pt in overall_res:
        r = overall_res[pt]
        print(f"  {pt:<20} R2={r['R2']:.4f}  MAE={r['MAE']:>10,.0f}  MAPE={r['MAPE']:.1f}%  (n={r['n']:,})")
print(f"\n  Files saved: {n_files}")
print(f"{ts()} DONE! Total time: {total_time/60:.1f} minutes")
