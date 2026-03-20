"""
generate_charts.py — Tạo biểu đồ cho báo cáo từ dữ liệu thực tế
"""
import os, sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings('ignore')

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))
CHART_DIR = os.path.join(BASE, 'charts')
os.makedirs(CHART_DIR, exist_ok=True)

# Load data
from preprocess import load_and_clean
from feature_engineering import build_features

print("[CHARTS] Loading data...")
df = load_and_clean()
df = build_features(df)
print(f"[CHARTS] Data loaded: {len(df):,} rows")

# ========== Chart 1: Phân phối giá ==========
print("[CHARTS] 1. Price distribution...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df['Price'], bins=100, color='#3498db', edgecolor='white', alpha=0.8)
axes[0].set_title('Price Distribution (Original)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Price (million VND)')
axes[0].set_ylabel('Count')
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}B' if x >= 1000 else f'{x:.0f}M'))

axes[1].hist(df['log_price'], bins=100, color='#e74c3c', edgecolor='white', alpha=0.8)
axes[1].set_title('Price Distribution (Log-transformed)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('log(Price)')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'price_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()

# ========== Chart 2: Giá theo loại BĐS ==========
print("[CHARTS] 2. Price by property type...")
fig, ax = plt.subplots(figsize=(10, 6))
types = ['Dat', 'Nha rieng', 'Can ho chung cu']
type_names = {'Đất': 'Dat', 'Nhà riêng': 'Nha rieng', 'Căn hộ chung cư': 'Can ho chung cu'}
colors = ['#2ecc71', '#3498db', '#e74c3c']
data_by_type = []
labels = []
for i, (vn, en) in enumerate(type_names.items()):
    sub = df[df['Property Type'] == vn]['Price']
    data_by_type.append(sub.values)
    labels.append(f"{en}\n(n={len(sub):,})")

bp = ax.boxplot(data_by_type, labels=labels, patch_artist=True, showfliers=False,
                medianprops=dict(color='black', linewidth=2))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_title('Price Distribution by Property Type', fontsize=14, fontweight='bold')
ax.set_ylabel('Price (million VND)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'price_by_type.png'), dpi=150, bbox_inches='tight')
plt.close()

# ========== Chart 3: Correlation Heatmap ==========
print("[CHARTS] 3. Correlation heatmap...")
corr_cols = ['Price', 'Area', 'Width', 'Length', 'Bedrooms', 'Bathrooms', 'Floors',
             'Latitude', 'Longitude', 'd_min', 'is_frontage']
corr_data = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(corr_data.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(len(corr_cols)))
ax.set_yticks(range(len(corr_cols)))
ax.set_xticklabels(corr_cols, rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(corr_cols, fontsize=9)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        val = corr_data.values[i, j]
        ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=8,
                color='white' if abs(val) > 0.5 else 'black')
plt.colorbar(im, ax=ax, shrink=0.8)
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()

# ========== Chart 4: Giá/m2 theo tỉnh thành ==========
print("[CHARTS] 4. Price per m2 by province...")
df['ppm2'] = df['Price'] / df['Area']
prov_price = df.groupby('Province')['ppm2'].agg(['mean', 'count']).reset_index()
prov_price = prov_price[prov_price['count'] >= 100].sort_values('mean', ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(prov_price['Province'], prov_price['mean'], color='#3498db', edgecolor='white')
ax.set_xlabel('Average Price per m² (million VND/m²)', fontsize=11)
ax.set_title('Average Price per m² by Province', fontsize=14, fontweight='bold')
for bar, count in zip(bars, prov_price['count']):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f'n={count:,}', va='center', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'price_per_m2_province.png'), dpi=150, bbox_inches='tight')
plt.close()

# ========== Chart 5: Missing values ==========
print("[CHARTS] 5. Missing values...")
miss_cols = ['Width', 'Length', 'Bedrooms', 'Bathrooms', 'Floors', 'Latitude', 'Longitude',
             'Direction', 'Position', 'Alley Width']
# Use original data before filling
from preprocess import load_and_merge, clean_data
raw_df = load_and_merge()
raw_df = clean_data(raw_df)
miss_pct = []
for c in miss_cols:
    if c in raw_df.columns:
        if raw_df[c].dtype == 'object':
            pct = (raw_df[c].isna() | raw_df[c].isin(['unknown', 'NA', ''])).mean() * 100
        else:
            pct = raw_df[c].isna().mean() * 100
        miss_pct.append(pct)
    else:
        miss_pct.append(0)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(miss_cols, miss_pct, color=['#e74c3c' if p > 30 else '#f39c12' if p > 10 else '#2ecc71' for p in miss_pct])
ax.set_ylabel('Missing (%)', fontsize=11)
ax.set_title('Missing Values by Feature', fontsize=14, fontweight='bold')
ax.set_xticklabels(miss_cols, rotation=45, ha='right')
for bar, pct in zip(bars, miss_pct):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{pct:.1f}%', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'missing_values.png'), dpi=150, bbox_inches='tight')
plt.close()

# ========== Chart 6: Feature importance ==========
print("[CHARTS] 6. Feature importance...")
import joblib
try:
    model_path = os.path.join(BASE, 'web', 'models', 'dat_lgbm.pkl')
    lgbm_model = joblib.load(model_path)
    feat_path = os.path.join(BASE, 'web', 'models', 'dat_features.pkl')
    feat_names = joblib.load(feat_path)
    importances = lgbm_model.feature_importances_
    n_feat = min(len(importances), len(feat_names))
    feat_imp = pd.DataFrame({'feature': feat_names[:n_feat], 'importance': importances[:n_feat]})
    feat_imp = feat_imp.sort_values('importance', ascending=True).tail(20)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(feat_imp['feature'], feat_imp['importance'], color='#3498db')
    ax.set_xlabel('Importance', fontsize=11)
    ax.set_title('Top 20 Feature Importance (LightGBM - Dat)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()
except Exception as e:
    print(f"  Warning: Could not load model for feature importance: {e}")

# ========== Chart 7: Area vs Price scatter ==========
print("[CHARTS] 7. Area vs Price scatter...")
fig, ax = plt.subplots(figsize=(10, 6))
for ptype, color, marker in [('Đất', '#2ecc71', 'o'), ('Nhà riêng', '#3498db', 's'), ('Căn hộ chung cư', '#e74c3c', '^')]:
    sub = df[df['Property Type'] == ptype].sample(min(2000, len(df[df['Property Type'] == ptype])), random_state=42)
    ax.scatter(sub['Area'], sub['Price'], c=color, alpha=0.3, s=10, label=ptype, marker=marker)
ax.set_xlabel('Area (m²)', fontsize=11)
ax.set_ylabel('Price (million VND)', fontsize=11)
ax.set_title('Area vs Price by Property Type', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.set_xlim(0, 500)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'area_vs_price.png'), dpi=150, bbox_inches='tight')
plt.close()

# ========== Chart 8: Data composition pie ==========
print("[CHARTS] 8. Data composition...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
type_counts = df['Property Type'].value_counts()
axes[0].pie(type_counts.values, labels=[f"{k}\n({v:,})" for k, v in type_counts.items()],
            colors=['#2ecc71', '#3498db', '#e74c3c'], autopct='%1.1f%%', startangle=90)
axes[0].set_title('By Property Type', fontsize=13, fontweight='bold')

src_counts = df['source'].value_counts()
src_labels = {'vn_real_estate': 'VN Real Estate\n(batdongsan.com.vn)', 'house_buying': 'House Buying'}
axes[1].pie(src_counts.values, labels=[src_labels.get(k, k) + f"\n({v:,})" for k, v in src_counts.items()],
            colors=['#9b59b6', '#f1c40f'], autopct='%1.1f%%', startangle=90)
axes[1].set_title('By Data Source', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, 'data_composition.png'), dpi=150, bbox_inches='tight')
plt.close()

# ========== Save stats for docx ==========
print("[CHARTS] Saving stats...")
stats = {
    'total_rows': len(df),
    'type_counts': df['Property Type'].value_counts().to_dict(),
    'price_stats': df['Price'].describe().to_dict(),
    'area_stats': df['Area'].describe().to_dict(),
    'province_counts': df['Province'].value_counts().to_dict(),
    'source_counts': df['source'].value_counts().to_dict(),
    'n_features_num': len([c for c in df.columns if df[c].dtype in ['float64', 'int64', 'int8']]),
    'columns': list(df.columns),
}
import json
with open(os.path.join(CHART_DIR, 'stats.json'), 'w', encoding='utf-8') as f:
    json.dump(stats, f, ensure_ascii=False, default=str, indent=2)

print(f"[CHARTS] Done! Charts saved to {CHART_DIR}")
print(f"  Total samples: {stats['total_rows']:,}")
print(f"  Price range: {stats['price_stats']['min']:,.0f} - {stats['price_stats']['max']:,.0f} million VND")
