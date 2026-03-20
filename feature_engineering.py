"""
feature_engineering.py — Feature creation & encoding (v8)
=========================================================
Numeric, text, spatial, VN-specific, TF-IDF, neighborhood pricing
+ KFold OOF target encoding
"""
import numpy as np
import pandas as pd
import os
import joblib
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

BASE = os.path.dirname(os.path.abspath(__file__))
SAVE = os.path.join(BASE, 'web', 'models')
os.makedirs(SAVE, exist_ok=True)

# ============================================================
# Constants
# ============================================================
HN = (21.0285, 105.8542)
HCM = (10.7769, 106.7009)
DN = (16.0544, 108.2022)

TEXT_KW = {
    'txt_mattien':    ['mặt tiền', 'mat tien', 'mặt phố', 'mat pho', 'mặt đường', 'mt '],
    'txt_kinhdoanh':  ['kinh doanh', 'kd ', 'buôn bán'],
    'txt_sodo':       ['sổ đỏ', 'so do', 'sổ hồng', 'so hong', 'chính chủ', 'chinh chu'],
    'txt_hem':        ['hẻm', 'hem', 'ngõ', 'ngo', 'kiệt', 'kiet'],
    'txt_oto':        ['ô tô', 'oto', 'xe hơi', 'xe hoi', 'đỗ xe'],
    'txt_moi':        ['mới xây', 'moi xay', 'xây mới', 'xay moi'],
    'txt_view':       ['view', 'sông', 'song', 'hồ', 'biển', 'bien', 'công viên'],
    'txt_gochau':     ['góc', 'goc ', '2 mặt', '2 mat', 'hai mặt'],
    'txt_nhatang':    ['tầng', 'tang', 'lầu', 'lau'],
    'txt_biet':       ['biệt thự', 'biet thu', 'villa'],
    'txt_cap4':       ['cấp 4', 'cap 4', 'nhà cấp'],
    'txt_thangmay':   ['thang máy', 'thang may', 'elevator'],
    'txt_phanloi':    ['phân lô', 'phan lo', 'chia lô'],
    'txt_caocap':     ['cao cấp', 'cao cap', 'sang trọng', 'luxury'],
    'txt_viewdep':    ['view đẹp', 'view dep', 'thoáng mát', 'thoáng'],
}
TEXT_COLS = list(TEXT_KW.keys())

# Number of TF-IDF SVD components
N_TFIDF_COMPONENTS = 20
TFIDF_COLS = [f'tfidf_{i}' for i in range(N_TFIDF_COMPONENTS)]


def haversine(lat1, lon1, lat2, lon2):
    """Khoảng cách Haversine (km)."""
    R = 6371
    d1 = np.radians(lat2 - lat1)
    d2 = np.radians(lon2 - lon1)
    a = np.sin(d1/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(d2/2)**2
    return R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def build_text_features(df):
    """Keyword binary features + TF-IDF embedding từ Title."""
    titles_low = df['Title'].fillna('').str.lower()

    # Binary keyword features
    for feat, kws in TEXT_KW.items():
        df[feat] = titles_low.str.contains('|'.join(kws), regex=True, na=False).astype(np.int8)

    # TF-IDF + SVD (dense embedding, 20 dims)
    print("  Building TF-IDF features...")
    titles_clean = titles_low.fillna('')
    tfidf = TfidfVectorizer(
        max_features=5000, ngram_range=(1, 2),
        min_df=5, max_df=0.95,
        sublinear_tf=True
    )
    X_tfidf = tfidf.fit_transform(titles_clean)
    svd = TruncatedSVD(n_components=N_TFIDF_COMPONENTS, random_state=42)
    X_svd = svd.fit_transform(X_tfidf)

    for i in range(N_TFIDF_COMPONENTS):
        df[f'tfidf_{i}'] = X_svd[:, i]

    # Save cho inference
    joblib.dump(tfidf, os.path.join(SAVE, 'tfidf.pkl'))
    joblib.dump(svd, os.path.join(SAVE, 'tfidf_svd.pkl'))
    print(f"  TF-IDF: {X_tfidf.shape[1]} features -> {N_TFIDF_COMPONENTS} SVD components")

    return df


def build_vn_specific_features(df):
    """Features dac thu thi truong VN."""
    titles_low = df['Title'].fillna('').str.lower()

    df['legal_status'] = (
        titles_low.str.contains('sổ đỏ|so do|sổ hồng|so hong|chính chủ|chinh chu', regex=True, na=False)
    ).astype(np.int8)

    df['is_frontage'] = (
        (df['Position'].isin(['Đường chính', 'Duong chinh'])) |
        titles_low.str.contains('mặt tiền|mat tien|mặt phố|mat pho|mặt đường', regex=True, na=False)
    ).astype(np.int8)

    df['is_alley'] = (
        (df['Position'].isin(['Trong hẻm', 'Trong hem'])) |
        titles_low.str.contains('hẻm|hem|ngõ|ngo|kiệt|kiet', regex=True, na=False)
    ).astype(np.int8)

    df['road_width'] = df['Alley Width'].fillna(0).clip(lower=0)
    df['log_road_width'] = np.log1p(df['road_width'])

    df['is_owner'] = (
        (df['Agent Role'].fillna('').isin(['Chính chủ', 'Chinh chu'])) |
        titles_low.str.contains('chính chủ|chinh chu', regex=True, na=False)
    ).astype(np.int8)

    return df


def build_spatial_features(df, n_clusters=40):
    """Spatial clustering + distance features. Handles missing GPS gracefully."""
    # Default coords per province (fallback when GPS is missing)
    PROV_COORDS = {
        'ha-noi': (21.0285, 105.8542), 'tp-ho-chi-minh': (10.7769, 106.7009),
        'da-nang': (16.0544, 108.2022), 'binh-duong': (11.1671, 106.6500),
        'dong-nai': (10.9453, 106.8243), 'hai-phong': (20.8449, 106.6881),
        'khanh-hoa': (12.2388, 109.1967), 'can-tho': (10.0452, 105.7469),
        'ba-ria': (10.4114, 107.1362), 'other': (16.0, 106.0),
    }

    # Fill GPS: Province coords -> global default
    lat_fill = df['Province'].map({k: v[0] for k, v in PROV_COORDS.items()}).fillna(16.0)
    lon_fill = df['Province'].map({k: v[1] for k, v in PROV_COORDS.items()}).fillna(106.0)
    df['Latitude'] = df['Latitude'].fillna(lat_fill)
    df['Longitude'] = df['Longitude'].fillna(lon_fill)

    coords = df[['Latitude', 'Longitude']].values

    # KMeans clustering
    n_clusters = min(n_clusters, len(df) // 50)  # avoid too many clusters for small data
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=5000)
    df['geo_cluster'] = kmeans.fit_predict(coords)
    joblib.dump(kmeans, os.path.join(SAVE, 'kmeans.pkl'))

    # Distances to 3 major cities
    df['d_hn'] = haversine(df['Latitude'], df['Longitude'], *HN)
    df['d_hcm'] = haversine(df['Latitude'], df['Longitude'], *HCM)
    df['d_dn'] = haversine(df['Latitude'], df['Longitude'], *DN)
    df['d_min'] = df[['d_hn', 'd_hcm', 'd_dn']].min(axis=1)
    df['log_d_min'] = np.log1p(df['d_min'])

    print(f"  Spatial: {n_clusters} clusters, 3 city distances")
    return df


def build_numeric_features(df):
    """Tao tat ca numeric / interaction features."""
    # Target-related
    df['price_per_m2'] = df['Price'] / df['Area']
    df['log_price'] = np.log1p(df['Price'])

    # Core numeric
    df['log_area'] = np.log1p(df['Area'])
    df['log_width'] = np.log1p(df['Width'].clip(lower=0))
    df['aspect_ratio'] = df['Width'] / df['Length'].clip(lower=0.1)
    df['total_rooms'] = df['Bedrooms'] + df['Bathrooms']
    df['price_per_room'] = df['Price'] / df['Bedrooms'].clip(lower=1)
    df['area_per_floor'] = df['Area'] / df['Floors'].clip(lower=1)
    df['log_usable'] = np.log1p(df['Area'] * df['Floors'].clip(lower=1))
    df['bed_density'] = df['Bedrooms'] / df['Area']
    df['rooms_per_floor'] = df['total_rooms'] / df['Floors'].clip(lower=1)
    df['bath_ratio'] = df['Bathrooms'] / df['Bedrooms'].clip(lower=1)
    df['width_x_floors'] = df['Width'] * df['Floors']
    df['log_wl'] = np.log1p((df['Width'] * df['Length']).clip(lower=0))

    # Squared
    df['log_area_sq'] = df['log_area'] ** 2
    df['log_d_min_sq'] = df['log_d_min'] ** 2

    # Interactions
    df['area_x_front'] = df['log_area'] * df['is_frontage']
    df['area_x_dist'] = df['log_area'] * df['log_d_min']
    df['rooms_x_area'] = df['total_rooms'] * df['log_area']
    df['front_x_dist'] = df['is_frontage'] * df['log_d_min']
    df['alley_x_area'] = df['road_width'] * df['log_area']
    df['legal_x_area'] = df['legal_status'] * df['log_area']
    df['front_x_area_x_dist'] = df['is_frontage'] * df['log_area'] * df['log_d_min']

    # Missing indicators
    for c in ['Width', 'Bedrooms', 'Bathrooms', 'Floors', 'Latitude', 'Longitude',
              'Direction', 'Position']:
        df[f'{c}_na'] = df[c].isna().astype(np.int8) if df[c].dtype != 'object' \
            else df[c].isin(['unknown', 'NA']).astype(np.int8)

    # Property type encoding
    TYPE_MAP = {'Đất': 0, 'Nhà riêng': 1, 'Căn hộ chung cư': 2}
    df['type_code'] = df['Property Type'].map(TYPE_MAP).fillna(3).astype(int)

    # Province / District grouping (frequency encoding)
    pc = df['Province'].value_counts()
    df['prov_grp'] = df['Province'].apply(lambda x: x if pc.get(x, 0) >= 300 else 'other')
    df['log_prov_count'] = np.log1p(df['Province'].map(pc))
    df['district'] = df['Location'].str.split(',').str[0].str.strip().fillna('unknown')
    dc = df['district'].value_counts()
    df['dist_grp'] = df['district'].apply(lambda x: x if dc.get(x, 0) >= 100 else 'other')
    df['log_dist_count'] = np.log1p(df['district'].map(dc))

    # Ward-level grouping (more granular than district)
    loc_parts = df['Location'].fillna('').str.split(',')
    df['ward'] = loc_parts.str[0].str.strip().fillna('unknown')  # same as district here
    df['ward_district'] = (loc_parts.str[0].str.strip() + '_' + loc_parts.str[1].str.strip()).fillna('unknown')
    wdc = df['ward_district'].value_counts()
    df['ward_dist_grp'] = df['ward_district'].apply(lambda x: x if wdc.get(x, 0) >= 50 else 'other')
    df['log_ward_count'] = np.log1p(df['ward_district'].map(wdc))

    df['geo_cluster'] = df['geo_cluster'].astype(str)

    return df


def kfold_target_encode(X_train, y_train, X_test, cat_cols, n_splits=5, smoothing=30):
    """KFold Out-of-Fold target encoding (no leakage)."""
    X_train = X_train.copy()
    X_test = X_test.copy()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    global_means = {}

    for col in cat_cols:
        global_mean = y_train.mean()
        target_means = y_train.groupby(X_train[col]).agg(['mean', 'count'])
        target_means.columns = ['mean', 'count']
        target_means['encoded'] = (
            (target_means['count'] * target_means['mean'] + smoothing * global_mean) /
            (target_means['count'] + smoothing)
        )
        encoding_map = target_means['encoded'].to_dict()
        global_means[col] = {'map': encoding_map, 'default': global_mean}

        # OOF encoding for train
        oof_encoded = pd.Series(np.nan, index=X_train.index)
        for train_idx, val_idx in kf.split(X_train):
            fold_y = y_train.iloc[train_idx]
            fold_x_col = X_train[col].iloc[train_idx]
            fold_mean = fold_y.mean()
            fold_target_means = fold_y.groupby(fold_x_col).agg(['mean', 'count'])
            fold_target_means.columns = ['mean', 'count']
            fold_target_means['encoded'] = (
                (fold_target_means['count'] * fold_target_means['mean'] + smoothing * fold_mean) /
                (fold_target_means['count'] + smoothing)
            )
            fold_map = fold_target_means['encoded'].to_dict()
            oof_encoded.iloc[val_idx] = X_train[col].iloc[val_idx].map(fold_map).fillna(fold_mean)

        X_train[col] = oof_encoded.astype(float)
        X_test[col] = X_test[col].map(encoding_map).fillna(global_mean)

    return X_train, X_test, global_means


def build_neighborhood_price_features(X_train, y_train, X_test, group_cols, n_splits=5):
    """
    Neighborhood price aggregation (OOF) - FEATURE MANH NHAT cho real estate.
    Tinh gia trung binh theo khu vuc, su dung OOF de tranh leakage.
    """
    X_train = X_train.copy()
    X_test = X_test.copy()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    agg_maps = {}

    for col in group_cols:
        feat_name = f'nbr_price_{col}'

        # Global aggregation (for test)
        global_mean = y_train.mean()
        group_stats = y_train.groupby(X_train[col]).agg(['mean', 'median', 'std', 'count'])
        group_stats.columns = ['mean', 'median', 'std', 'count']
        # Smoothed mean
        group_stats['smoothed'] = (
            (group_stats['count'] * group_stats['mean'] + 30 * global_mean) /
            (group_stats['count'] + 30)
        )
        agg_maps[col] = {
            'mean_map': group_stats['smoothed'].to_dict(),
            'median_map': group_stats['median'].to_dict(),
            'std_map': group_stats['std'].fillna(0).to_dict(),
            'default_mean': global_mean,
            'default_median': y_train.median(),
            'default_std': y_train.std(),
        }

        # OOF for train (mean)
        oof_mean = pd.Series(np.nan, index=X_train.index)
        oof_median = pd.Series(np.nan, index=X_train.index)
        oof_std = pd.Series(np.nan, index=X_train.index)

        for train_idx, val_idx in kf.split(X_train):
            fold_y = y_train.iloc[train_idx]
            fold_col = X_train[col].iloc[train_idx]
            fold_mean = fold_y.mean()
            fold_stats = fold_y.groupby(fold_col).agg(['mean', 'median', 'std', 'count'])
            fold_stats.columns = ['mean', 'median', 'std', 'count']
            fold_stats['smoothed'] = (
                (fold_stats['count'] * fold_stats['mean'] + 30 * fold_mean) /
                (fold_stats['count'] + 30)
            )
            val_col = X_train[col].iloc[val_idx]
            oof_mean.iloc[val_idx] = val_col.map(fold_stats['smoothed']).fillna(fold_mean)
            oof_median.iloc[val_idx] = val_col.map(fold_stats['median']).fillna(fold_y.median())
            oof_std.iloc[val_idx] = val_col.map(fold_stats['std'].fillna(0)).fillna(fold_y.std())

        X_train[f'{feat_name}_mean'] = oof_mean.astype(float)
        X_train[f'{feat_name}_median'] = oof_median.astype(float)
        X_train[f'{feat_name}_std'] = oof_std.astype(float)

        # Test: dung global map
        X_test[f'{feat_name}_mean'] = X_test[col].map(agg_maps[col]['mean_map']).fillna(agg_maps[col]['default_mean'])
        X_test[f'{feat_name}_median'] = X_test[col].map(agg_maps[col]['median_map']).fillna(agg_maps[col]['default_median'])
        X_test[f'{feat_name}_std'] = X_test[col].map(agg_maps[col]['std_map']).fillna(agg_maps[col]['default_std'])

    return X_train, X_test, agg_maps


# ============================================================
# Feature lists
# ============================================================
FEAT_NUM = [
    # Core numeric
    'log_area', 'log_width', 'Width', 'Length', 'Bedrooms', 'Bathrooms', 'Floors',
    'Latitude', 'Longitude', 'Alley Width',
    # Spatial distances
    'd_hn', 'd_hcm', 'd_dn', 'd_min', 'log_d_min',
    # Derived numeric
    'aspect_ratio', 'total_rooms', 'area_per_floor', 'log_usable',
    'bed_density', 'rooms_per_floor', 'bath_ratio', 'width_x_floors', 'log_wl',
    # Squared
    'log_area_sq', 'log_d_min_sq',
    # Interactions
    'area_x_front', 'area_x_dist', 'rooms_x_area', 'front_x_dist',
    'alley_x_area', 'legal_x_area', 'front_x_area_x_dist',
    # VN-specific
    'legal_status', 'is_frontage', 'is_alley', 'road_width', 'log_road_width', 'is_owner',
    # Frequency encoding
    'log_prov_count', 'log_dist_count', 'log_ward_count', 'type_code',
    # Missing indicators
    'Width_na', 'Bedrooms_na', 'Bathrooms_na', 'Floors_na',
    'Latitude_na', 'Longitude_na', 'Direction_na', 'Position_na',
] + TEXT_COLS + TFIDF_COLS

FEAT_CAT = ['prov_grp', 'dist_grp', 'ward_dist_grp', 'Direction', 'Position', 'Road Type', 'geo_cluster']

# Neighborhood price aggregation columns (added after encoding)
NBR_PRICE_COLS = ['geo_cluster', 'prov_grp', 'dist_grp', 'ward_dist_grp']
NBR_FEAT_NAMES = []
for c in NBR_PRICE_COLS:
    for stat in ['mean', 'median', 'std']:
        NBR_FEAT_NAMES.append(f'nbr_price_{c}_{stat}')


def build_features(df):
    """Pipeline hoan chinh tao features."""
    print("[FEATURES] Building text features + TF-IDF...")
    df = build_text_features(df)

    print("[FEATURES] Building VN-specific features...")
    df = build_vn_specific_features(df)

    print("[FEATURES] Building spatial features...")
    df = build_spatial_features(df, n_clusters=40)

    print("[FEATURES] Building numeric features...")
    df = build_numeric_features(df)

    n_total = len(FEAT_NUM) + len(FEAT_CAT) + len(NBR_FEAT_NAMES)
    print(f"[FEATURES] Total: {len(FEAT_NUM)} numeric + {len(FEAT_CAT)} cat + {len(NBR_FEAT_NAMES)} neighborhood = {n_total} features")
    return df
