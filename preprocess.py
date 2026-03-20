"""
preprocess.py — Data loading, cleaning, outlier removal (v8 optimized)
======================================================================
Load 2 datasets -> aggressive clean VN-real-estate -> merge -> outlier removal
- Chi giu 3 loai: Dat, Nha rieng, Chung cu
- Loai rows thieu qua nhieu cot
- Clean Area/Price truoc khi convert numeric
"""
import os, sys
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

BASE = os.path.dirname(os.path.abspath(__file__))

# 3 loai BDS chinh
VALID_TYPES = ['Đất', 'Nhà riêng', 'Căn hộ chung cư']


def _extract_province(loc):
    """Trich xuat tinh/thanh tu chuoi location."""
    if pd.isna(loc):
        return 'other'
    p = str(loc).split(',')[-1].strip().lower() if ',' in str(loc) else ''
    mapping = {
        'ha-noi': ['hà nội', 'ha noi'],
        'tp-ho-chi-minh': ['hồ chí minh', 'ho chi minh', 'hcm'],
        'da-nang': ['đà nẵng', 'da nang'],
        'binh-duong': ['bình dương', 'binh duong'],
        'dong-nai': ['đồng nai', 'dong nai'],
        'hai-phong': ['hải phòng', 'hai phong'],
        'khanh-hoa': ['nha trang', 'khánh hòa', 'khanh hoa'],
        'can-tho': ['cần thơ', 'can tho'],
        'ba-ria': ['bà rịa', 'ba ria', 'vũng tàu', 'vung tau'],
        'long-an': ['long an'],
        'binh-thuan': ['bình thuận', 'binh thuan'],
        'lam-dong': ['lâm đồng', 'lam dong', 'đà lạt', 'da lat'],
        'quang-ninh': ['quảng ninh', 'quang ninh'],
        'thanh-hoa': ['thanh hóa', 'thanh hoa'],
        'nghe-an': ['nghệ an', 'nghe an'],
    }
    for prov, keywords in mapping.items():
        if any(x in p for x in keywords):
            return prov
    return 'other'


def _clean_numeric_string(s):
    """Lam sach string truoc khi convert numeric (loai ky tu la)."""
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    # Loai cac gia tri ro rang la loi
    if s in ['', 'nan', 'None', 'null', 'N/A', '-']:
        return np.nan
    # Giu lai so va dau cham
    cleaned = ''.join(c for c in s if c.isdigit() or c in '.,-')
    cleaned = cleaned.replace(',', '.')
    # Neu co nhieu dau cham, chi giu dau cham cuoi
    parts = cleaned.split('.')
    if len(parts) > 2:
        cleaned = ''.join(parts[:-1]) + '.' + parts[-1]
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return np.nan


def load_ds1_clean():
    """Load VN-real-estate voi aggressive cleaning."""
    path = os.path.join(BASE, 'VN-real-estate-Apr-Sept-2025.csv')
    df = pd.read_csv(path, low_memory=False)
    n0 = len(df)

    # === BUOC 1: Chi giu 3 loai BDS chinh ===
    df = df[df['Property Type'].isin(VALID_TYPES)].copy()
    print(f"  DS1: Giu 3 loai BDS: {n0:,} -> {len(df):,} (bo {n0 - len(df):,} rows khac)")

    # === BUOC 2: Clean Price va Area TRUOC khi convert ===
    df['Price'] = df['Price'].apply(_clean_numeric_string)
    df['Area'] = df['Area'].apply(_clean_numeric_string)

    # Convert tat ca numeric columns
    num_cols = ['Price', 'Area', 'Width', 'Length', 'Bedrooms', 'Bathrooms',
                'Floors', 'Latitude', 'Longitude', 'Alley Width']
    for c in num_cols:
        if c in df.columns:
            if c not in ['Price', 'Area']:  # da clean o tren
                df[c] = pd.to_numeric(df[c], errors='coerce')

    # === BUOC 3: Loai rows thieu ca Price LAN Area (vo gia tri) ===
    n1 = len(df)
    df = df.dropna(subset=['Price', 'Area'], how='any')
    print(f"  DS1: Bo rows thieu Price/Area: {n1:,} -> {len(df):,}")

    # === BUOC 4: Loai rows thieu Location (khong the xac dinh vi tri) ===
    n2 = len(df)
    df = df[df['Location'].notna() & (df['Location'].str.strip() != '')]
    print(f"  DS1: Bo rows thieu Location: {n2:,} -> {len(df):,}")

    # === BUOC 5: Loai rows thieu qua nhieu cot (>= 6/10 cot so la NaN) ===
    important_cols = ['Width', 'Length', 'Bedrooms', 'Bathrooms', 'Floors',
                      'Latitude', 'Longitude', 'Direction', 'Position', 'Alley Width']
    existing = [c for c in important_cols if c in df.columns]
    nan_count = df[existing].isna().sum(axis=1)
    n3 = len(df)
    df = df[nan_count < 6]  # giu rows co it nhat 5/10 cot co data
    print(f"  DS1: Bo rows thieu >= 6 cot: {n3:,} -> {len(df):,}")

    # Province
    if 'Province' not in df.columns:
        df['Province'] = df['Location'].apply(_extract_province)

    df['source'] = 'vn_real_estate'
    return df


def load_ds2_clean():
    """Load house_buying dataset."""
    path = os.path.join(BASE, 'house_buying_dec29th_2025.csv')
    df_raw = pd.read_csv(path, low_memory=False)

    df = pd.DataFrame()
    df['Price'] = pd.to_numeric(df_raw['price_million_vnd'], errors='coerce')
    df['Area'] = pd.to_numeric(df_raw['area_m2'], errors='coerce')
    df['Bedrooms'] = pd.to_numeric(df_raw['bedrooms'], errors='coerce')
    df['Bathrooms'] = pd.to_numeric(df_raw['bathrooms'], errors='coerce')
    df['Floors'] = pd.to_numeric(df_raw['floors'], errors='coerce')
    df['Location'] = df_raw['location']
    df['Title'] = df_raw['title']
    df['Province'] = df_raw['location'].apply(_extract_province)
    df['Position'] = df_raw['frontage'].map({
        True: 'Đường chính', False: 'Trong hẻm',
        'True': 'Đường chính', 'False': 'Trong hẻm'
    })
    df['Property Type'] = 'Nhà riêng'
    for c in ['Width', 'Length', 'Latitude', 'Longitude', 'Alley Width',
              'Direction', 'Road Type', 'Agent Role']:
        df[c] = np.nan
    df['source'] = 'house_buying'

    # Bo rows thieu Price/Area
    df = df.dropna(subset=['Price', 'Area'], how='any')
    print(f"  DS2: house_buying = {len(df):,} rows (after drop NaN Price/Area)")
    return df


def load_and_merge():
    """Load ca 2 dataset, clean rieng tung cai, roi merge."""
    print("  Loading DS1 (VN-real-estate)...")
    df1 = load_ds1_clean()

    print("  Loading DS2 (house_buying)...")
    df2 = load_ds2_clean()

    # Merge
    common = [
        'Price', 'Area', 'Width', 'Length', 'Bedrooms', 'Bathrooms', 'Floors',
        'Latitude', 'Longitude', 'Alley Width', 'Location', 'Province',
        'Property Type', 'Position', 'Direction', 'Road Type', 'Agent Role',
        'Title', 'source'
    ]
    for c in common:
        if c not in df1.columns:
            df1[c] = np.nan
        if c not in df2.columns:
            df2[c] = np.nan

    df_all = pd.concat([df1[common], df2[common]], ignore_index=True)
    print(f"  Merged: DS1={len(df1):,} + DS2={len(df2):,} = {len(df_all):,}")

    # Property type breakdown
    for pt in VALID_TYPES:
        n = (df_all['Property Type'] == pt).sum()
        print(f"    {pt}: {n:,} ({n/len(df_all)*100:.1f}%)")

    return df_all


def clean_data(df):
    """Range filter va xu ly gia tri bat thuong."""
    df = df.copy()

    # Convert numeric (an toan)
    num_cols = ['Price', 'Area', 'Width', 'Length', 'Bedrooms', 'Bathrooms',
                'Floors', 'Latitude', 'Longitude', 'Alley Width']
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    n0 = len(df)

    # Range filters
    df = df[(df['Price'] > 100) & (df['Price'] <= 300000)]
    df = df[(df['Area'] >= 10) & (df['Area'] <= 10000)]

    # Clamp invalid values
    df.loc[(df['Width'] <= 0) | (df['Width'] > 100), 'Width'] = np.nan
    df.loc[(df['Length'] <= 0) | (df['Length'] > 500), 'Length'] = np.nan
    df.loc[(df['Bedrooms'] < 0) | (df['Bedrooms'] > 30), 'Bedrooms'] = np.nan
    df.loc[(df['Bathrooms'] < 0) | (df['Bathrooms'] > 20), 'Bathrooms'] = np.nan
    df.loc[(df['Floors'] <= 0) | (df['Floors'] > 50), 'Floors'] = np.nan
    df.loc[(df['Alley Width'] < 0) | (df['Alley Width'] > 30), 'Alley Width'] = np.nan

    # GPS Vietnam bounding box
    bad_gps = ~((df['Latitude'] >= 8) & (df['Latitude'] <= 24) &
                (df['Longitude'] >= 102) & (df['Longitude'] <= 110))
    df.loc[bad_gps, ['Latitude', 'Longitude']] = np.nan

    print(f"  Range filter: {n0:,} -> {len(df):,}")
    return df


def remove_outliers(df):
    """Outlier removal: quantile 1%-99%."""
    df = df.copy()
    n0 = len(df)

    # Outlier tren price/m2
    df['_ppm2'] = df['Price'] / df['Area']
    lo, hi = df['_ppm2'].quantile(0.01), df['_ppm2'].quantile(0.99)
    df = df[(df['_ppm2'] >= lo) & (df['_ppm2'] <= hi)]

    # Outlier tren Price va Area
    for c in ['Price', 'Area']:
        lo, hi = df[c].quantile(0.01), df[c].quantile(0.99)
        df = df[(df[c] >= lo) & (df[c] <= hi)]

    # Per-type outlier (loai gia bat thuong theo tung loai BDS)
    df_list = []
    for pt in VALID_TYPES:
        sub = df[df['Property Type'] == pt].copy()
        if len(sub) > 100:
            ppm2 = sub['Price'] / sub['Area']
            lo2, hi2 = ppm2.quantile(0.02), ppm2.quantile(0.98)
            sub = sub[(ppm2 >= lo2) & (ppm2 <= hi2)]
        df_list.append(sub)
    df = pd.concat(df_list, ignore_index=True)

    if '_ppm2' in df.columns:
        df.drop(columns=['_ppm2'], inplace=True)

    print(f"  Outlier removal: {n0:,} -> {len(df):,} (removed {n0 - len(df):,})")
    return df


def fill_missing(df):
    """Missing values: group median (Property Type -> Province -> global)."""
    df = df.copy()

    num_fill = ['Width', 'Length', 'Bedrooms', 'Bathrooms', 'Floors', 'Alley Width']
    for c in num_fill:
        med_type = df.groupby('Property Type')[c].transform('median')
        df[c] = df[c].fillna(med_type)
        med_prov = df.groupby('Province')[c].transform('median')
        df[c] = df[c].fillna(med_prov)
        df[c] = df[c].fillna(df[c].median())

    for c in ['Latitude', 'Longitude']:
        med_prov = df.groupby('Province')[c].transform('median')
        df[c] = df[c].fillna(med_prov)
        df[c] = df[c].fillna(df[c].median())

    df['Direction'] = df['Direction'].fillna('unknown')
    df['Position'] = df['Position'].fillna('unknown')
    df['Road Type'] = df['Road Type'].fillna('unknown')
    df['Agent Role'] = df['Agent Role'].fillna('unknown')

    return df


def load_and_clean():
    """Pipeline: load -> clean -> outlier -> fill missing."""
    print("[PREPROCESS] Loading & merging (both datasets)...")
    df = load_and_merge()

    print("[PREPROCESS] Cleaning...")
    df = clean_data(df)

    print("[PREPROCESS] Removing outliers (global + per-type)...")
    df = remove_outliers(df)

    print("[PREPROCESS] Filling missing values...")
    df = fill_missing(df)

    # Final stats
    print(f"[PREPROCESS] Final: {len(df):,} rows")
    for pt in VALID_TYPES:
        n = (df['Property Type'] == pt).sum()
        src_vn = ((df['Property Type'] == pt) & (df['source'] == 'vn_real_estate')).sum()
        src_hb = ((df['Property Type'] == pt) & (df['source'] == 'house_buying')).sum()
        print(f"  {pt}: {n:,} (VN={src_vn:,} + HB={src_hb:,})")

    return df


if __name__ == '__main__':
    df = load_and_clean()
    print(f"\nShape: {df.shape}")
    print(f"Missing:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
