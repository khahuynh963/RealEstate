"""
evaluate.py — Evaluation metrics and reporting
===============================================
R², MAE, MAPE — overall and per property type
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score


def compute_metrics(y_true, y_pred):
    """Tính R², MAE, MAPE cho dự đoán giá (đơn vị triệu VND)."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_pred = np.clip(y_pred, 0, None)

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)

    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    return {'R2': r2, 'MAE': mae, 'MAPE': mape}


def evaluate_predictions(y_true_price, y_pred_price, property_types=None, label='Model'):
    """
    Đánh giá predictions: overall + per-type breakdown.

    Args:
        y_true_price: giá thực (triệu VND)
        y_pred_price: giá dự đoán (triệu VND)
        property_types: array loại BĐS (None = chỉ tính overall)
        label: tên model

    Returns:
        dict results
    """
    results = {}

    # Overall
    overall = compute_metrics(y_true_price, y_pred_price)
    results['overall'] = overall

    # Per-type
    if property_types is not None:
        property_types = np.array(property_types)
        for pt in ['Đất', 'Nhà riêng', 'Căn hộ chung cư']:
            mask = property_types == pt
            if mask.sum() > 0:
                pt_metrics = compute_metrics(y_true_price[mask], y_pred_price[mask])
                pt_metrics['n'] = int(mask.sum())
                results[pt] = pt_metrics

    return results


def print_results(results, label='Model'):
    """In kết quả đẹp."""
    print(f"\n{'─' * 70}")
    print(f"  {label}")
    print(f"{'─' * 70}")

    # Overall
    o = results['overall']
    print(f"  {'OVERALL':<20} R²={o['R2']:.4f}  MAE={o['MAE']:>10,.0f}  MAPE={o['MAPE']:.1f}%")

    # Per-type
    for pt in ['Đất', 'Nhà riêng', 'Căn hộ chung cư']:
        if pt in results:
            r = results[pt]
            print(f"  {pt:<20} R²={r['R2']:.4f}  MAE={r['MAE']:>10,.0f}  MAPE={r['MAPE']:.1f}%  (n={r['n']:,})")

    print(f"{'─' * 70}")


def print_comparison(all_results):
    """In so sánh nhiều models."""
    print(f"\n{'═' * 70}")
    print(f"  MODEL COMPARISON")
    print(f"{'═' * 70}")
    print(f"  {'Model':<25} {'R²':>8} {'MAE':>12} {'MAPE':>8}")
    print(f"  {'─' * 55}")

    for label, results in all_results.items():
        o = results['overall']
        print(f"  {label:<25} {o['R2']:>8.4f} {o['MAE']:>12,.0f} {o['MAPE']:>7.1f}%")

    print(f"{'═' * 70}")
