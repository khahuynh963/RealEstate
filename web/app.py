"""
Flask Backend v3 — v8 model integration
========================================
- Uses v8 per-type Ridge stacking (LGBM + XGB + CatBoost)
- Target: log(price) -> expm1 = price directly
- KFold target encoding (dict-based maps)
- TF-IDF + Neighborhood pricing features
"""
import os, sys
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ============================================================
# GPS lookup
# ============================================================
PROVINCE_GPS = {
    'ha-noi': (21.0285, 105.8542), 'tp-ho-chi-minh': (10.7769, 106.7009),
    'da-nang': (16.0544, 108.2022), 'binh-duong': (11.0623, 106.6534),
    'dong-nai': (10.9453, 106.8243), 'khanh-hoa': (12.2388, 109.1967),
    'long-an': (10.5560, 106.6500), 'dak-lak': (12.7100, 108.0557),
    'lam-dong': (11.9404, 108.4583), 'ba-ria-vung-tau': (10.3460, 107.0843),
    'hai-phong': (20.8449, 106.6881), 'can-tho': (10.0452, 105.7469),
    'thanh-hoa': (19.8067, 105.7852), 'quang-ninh': (21.0064, 107.2925),
    'nghe-an': (18.6793, 105.6813), 'binh-dinh': (13.7765, 109.2237),
    'gia-lai': (13.9833, 108.0000), 'binh-thuan': (10.9289, 108.1004),
    'tay-ninh': (11.3351, 106.1098), 'quang-nam': (15.5394, 108.0191),
    'ba-ria': (10.4114, 107.1362),
    'other': (14.0583, 108.2772),
}
DISTRICT_GPS = {
    'Ba Đình':(21.0373,105.8120),'Hoàn Kiếm':(21.0285,105.8542),
    'Hai Bà Trưng':(21.0113,105.8598),'Đống Đa':(21.0167,105.8283),
    'Tây Hồ':(21.0690,105.8150),'Cầu Giấy':(21.0340,105.7946),
    'Thanh Xuân':(20.9939,105.8150),'Hoàng Mai':(20.9820,105.8570),
    'Long Biên':(21.0457,105.8906),'Hà Đông':(20.9710,105.7760),
    'Nam Từ Liêm':(21.0170,105.7550),'Bắc Từ Liêm':(21.0700,105.7550),
    'Quận 1':(10.7769,106.7009),'Quận 3':(10.7835,106.6883),
    'Quận 7':(10.7340,106.7200),'Bình Thạnh':(10.8090,106.7110),
    'Gò Vấp':(10.8380,106.6630),'Tân Bình':(10.8030,106.6520),
    'Thủ Đức':(10.8530,106.7580),'Bình Tân':(10.7650,106.6040),
    'Quận 12':(10.8670,106.6420),'Nhà Bè':(10.6810,106.7350),
    'Hải Châu':(16.0544,108.2022),'Sơn Trà':(16.1100,108.2300),
}

def get_gps(province, district):
    if district in DISTRICT_GPS:
        return DISTRICT_GPS[district]
    if province in PROVINCE_GPS:
        return PROVINCE_GPS[province]
    return (14.0583, 108.2772)

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    d1 = np.radians(lat2 - lat1); d2 = np.radians(lon2 - lon1)
    a = np.sin(d1/2)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(d2/2)**2
    return R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

HN, HCM, DN = (21.0285, 105.8542), (10.7769, 106.7009), (16.0544, 108.2022)

# ============================================================
# Text keywords (same as training)
# ============================================================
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

# ============================================================
# Load v8 models
# ============================================================
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
TYPE_MAP = {'Đất': 'dat', 'Nhà riêng': 'nha', 'Căn hộ chung cư': 'chungcu'}

LOADED = {}
CONFIG = {}
ENCODER_MAPS = {}
NBR_MAPS = {}
TFIDF = None
TFIDF_SVD = None
KMEANS = None
FEATURES_LIST = None
MODELS_LOADED = False

def load_all():
    global LOADED, CONFIG, ENCODER_MAPS, NBR_MAPS, TFIDF, TFIDF_SVD, KMEANS, FEATURES_LIST, MODELS_LOADED

    # Config
    config_path = os.path.join(MODEL_DIR, 'config.pkl')
    if os.path.exists(config_path):
        CONFIG.update(joblib.load(config_path))
        print(f"  Config: {CONFIG.get('version', '?')}")

    # Encoder maps (dict-based OOF target encoding)
    enc_path = os.path.join(MODEL_DIR, 'global_encoder.pkl')
    if os.path.exists(enc_path):
        loaded_enc = joblib.load(enc_path)
        if isinstance(loaded_enc, dict):
            ENCODER_MAPS.update(loaded_enc)
            print(f"  Encoder: dict-based ({len(ENCODER_MAPS)} cols)")

    # Neighborhood price maps
    nbr_path = os.path.join(MODEL_DIR, 'global_nbr_maps.pkl')
    if os.path.exists(nbr_path):
        NBR_MAPS.update(joblib.load(nbr_path))
        print(f"  Neighborhood maps: {len(NBR_MAPS)} groups")

    # TF-IDF
    tfidf_path = os.path.join(MODEL_DIR, 'tfidf.pkl')
    svd_path = os.path.join(MODEL_DIR, 'tfidf_svd.pkl')
    if os.path.exists(tfidf_path) and os.path.exists(svd_path):
        TFIDF = joblib.load(tfidf_path)
        TFIDF_SVD = joblib.load(svd_path)
        print("  TF-IDF + SVD loaded")

    # KMeans
    km_path = os.path.join(MODEL_DIR, 'kmeans.pkl')
    if os.path.exists(km_path):
        KMEANS = joblib.load(km_path)

    # Features list
    feat_path = os.path.join(MODEL_DIR, 'global_features.pkl')
    if os.path.exists(feat_path):
        FEATURES_LIST = joblib.load(feat_path)
        print(f"  Features: {len(FEATURES_LIST)} columns")

    # Load per-type models
    for ptype, tk in TYPE_MAP.items():
        models = {}
        for mtype in ['lgbm', 'xgb', 'catboost']:
            p = os.path.join(MODEL_DIR, f'{tk}_{mtype}.pkl')
            if os.path.exists(p):
                models[mtype] = joblib.load(p)

        ridge_path = os.path.join(MODEL_DIR, f'{tk}_ridge.pkl')
        ridge = joblib.load(ridge_path) if os.path.exists(ridge_path) else None

        if models:
            LOADED[tk] = {'models': models, 'ridge': ridge}
            print(f"  [OK] {tk}: {list(models.keys())} + ridge={'yes' if ridge else 'no'}")

    MODELS_LOADED = len(LOADED) > 0

print("[*] Loading v8 models...")
try:
    load_all()
except Exception as e:
    print(f"[!] Error: {e}")
    import traceback; traceback.print_exc()
print(f"{'[OK] Ready: ' + ', '.join(LOADED.keys()) if MODELS_LOADED else '[!] Demo mode'}")

# ============================================================
# Data
# ============================================================
PROVINCES = [
    ('ha-noi','Hà Nội'),('tp-ho-chi-minh','TP. Hồ Chí Minh'),
    ('da-nang','Đà Nẵng'),('binh-duong','Bình Dương'),
    ('dong-nai','Đồng Nai'),('khanh-hoa','Khánh Hòa'),
    ('long-an','Long An'),('dak-lak','Đắk Lắk'),
    ('lam-dong','Lâm Đồng'),('ba-ria-vung-tau','Bà Rịa - Vũng Tàu'),
    ('hai-phong','Hải Phòng'),('can-tho','Cần Thơ'),
    ('thanh-hoa','Thanh Hóa'),('quang-ninh','Quảng Ninh'),
    ('nghe-an','Nghệ An'),('binh-dinh','Bình Định'),
    ('gia-lai','Gia Lai'),('binh-thuan','Bình Thuận'),
    ('tay-ninh','Tây Ninh'),('quang-nam','Quảng Nam'),
    ('other','Tỉnh khác'),
]
PROPERTY_TYPES = ['Nhà riêng', 'Đất', 'Căn hộ chung cư']
DIRECTIONS = ['Nam','Bắc','Đông','Tây','Đông Nam','Đông Bắc','Tây Nam','Tây Bắc','NA']
POSITIONS = ['Đường chính', 'Trong hẻm', 'NA']
ROAD_TYPES = ['Đường nhựa','Đường bê tông','Đường đất','Đường đá','NA']

# ============================================================
# Build features for prediction (must match training exactly)
# ============================================================
def build_prediction_features(data):
    """Build all v8 features for a single prediction."""
    area = float(data.get('area', 80))
    beds = float(data.get('bedrooms', 3))
    baths = float(data.get('bathrooms', 2))
    floors = float(data.get('floors', 4))
    width = float(data.get('width', 4))
    length = float(data.get('length', 20))
    province = data.get('province', 'ha-noi')
    district = data.get('district', '').strip()
    ward = data.get('ward', '').strip()
    prop_type = data.get('property_type', 'Nhà riêng')
    direction = data.get('direction', 'NA')
    position = data.get('position', 'NA')
    road_type = data.get('road_type', 'NA')
    title = data.get('title', '')

    lat, lon = get_gps(province, district)
    alley_w = float(data.get('alley_width', 0))
    if alley_w == 0 and ('hẻm' in position.lower() or 'hem' in position.lower()):
        alley_w = 3.0

    d_hn = haversine(lat, lon, *HN)
    d_hcm = haversine(lat, lon, *HCM)
    d_dn = haversine(lat, lon, *DN)
    d_min = min(d_hn, d_hcm, d_dn)

    is_front = 1 if position in ('Đường chính', 'Duong chinh') else 0
    is_alley_val = 1 if position in ('Trong hẻm', 'Trong hem') else 0
    type_map_num = {'Đất': 0, 'Nhà riêng': 1, 'Căn hộ chung cư': 2}

    title_low = title.lower() if title else ''

    # Text keyword features
    txt_feats = {}
    for feat, kws in TEXT_KW.items():
        txt_feats[feat] = 1 if any(kw in title_low for kw in kws) else 0

    # VN-specific
    legal = 1 if any(kw in title_low for kw in ['sổ đỏ', 'so do', 'sổ hồng', 'so hong', 'chính chủ', 'chinh chu']) else 0
    is_owner = 1 if any(kw in title_low for kw in ['chính chủ', 'chinh chu']) else 0

    # Geo cluster
    geo_cluster_str = '0'
    if KMEANS is not None:
        try:
            geo_cluster_str = str(KMEANS.predict([[lat, lon]])[0])
        except:
            pass

    # Build full feature dict
    row = {
        'log_area': np.log1p(area),
        'log_width': np.log1p(max(width, 0)),
        'Width': width, 'Length': length,
        'Bedrooms': beds, 'Bathrooms': baths, 'Floors': floors,
        'Latitude': lat, 'Longitude': lon,
        'Alley Width': alley_w,
        'd_hn': d_hn, 'd_hcm': d_hcm, 'd_dn': d_dn,
        'd_min': d_min, 'log_d_min': np.log1p(d_min),
        'aspect_ratio': width / max(length, 0.1),
        'total_rooms': beds + baths,
        'area_per_floor': area / max(floors, 1),
        'log_usable': np.log1p(area * max(floors, 1)),
        'bed_density': beds / max(area, 1),
        'rooms_per_floor': (beds + baths) / max(floors, 1),
        'bath_ratio': baths / max(beds, 1),
        'width_x_floors': width * floors,
        'log_wl': np.log1p(max(width * length, 0)),
        'log_area_sq': np.log1p(area) ** 2,
        'log_d_min_sq': np.log1p(d_min) ** 2,
        'area_x_front': np.log1p(area) * is_front,
        'area_x_dist': np.log1p(area) * np.log1p(d_min),
        'rooms_x_area': (beds + baths) * np.log1p(area),
        'front_x_dist': is_front * np.log1p(d_min),
        'alley_x_area': alley_w * np.log1p(area),
        'legal_x_area': legal * np.log1p(area),
        'front_x_area_x_dist': is_front * np.log1p(area) * np.log1p(d_min),
        'legal_status': legal,
        'is_frontage': is_front,
        'is_alley': is_alley_val,
        'road_width': alley_w,
        'log_road_width': np.log1p(alley_w),
        'is_owner': is_owner,
        'log_prov_count': np.log1p(1000),
        'log_dist_count': np.log1p(100),
        'log_ward_count': np.log1p(50),
        'type_code': type_map_num.get(prop_type, 3),
        'Width_na': 0, 'Bedrooms_na': 0, 'Bathrooms_na': 0, 'Floors_na': 0,
        'Latitude_na': 0, 'Longitude_na': 0,
        'Direction_na': 1 if direction == 'NA' else 0,
        'Position_na': 1 if position == 'NA' else 0,
        # Categorical (will be target-encoded below)
        'prov_grp': province,
        'dist_grp': district if district else 'other',
        'ward_dist_grp': f'{district}_{province}' if district else 'other',
        'Direction': direction,
        'Position': position,
        'Road Type': road_type,
        'geo_cluster': geo_cluster_str,
    }

    # Text keyword features
    row.update(txt_feats)

    # TF-IDF SVD features
    n_tfidf = 20
    if TFIDF is not None and TFIDF_SVD is not None and title_low:
        try:
            tfidf_vec = TFIDF.transform([title_low])
            svd_vec = TFIDF_SVD.transform(tfidf_vec)[0]
            for i in range(min(len(svd_vec), n_tfidf)):
                row[f'tfidf_{i}'] = float(svd_vec[i])
        except:
            for i in range(n_tfidf):
                row[f'tfidf_{i}'] = 0.0
    else:
        for i in range(n_tfidf):
            row[f'tfidf_{i}'] = 0.0

    # Create DataFrame
    df = pd.DataFrame([row])

    # Apply dict-based target encoding
    cat_cols = ['prov_grp', 'dist_grp', 'ward_dist_grp', 'Direction', 'Position', 'Road Type', 'geo_cluster']
    for col in cat_cols:
        if col in ENCODER_MAPS and isinstance(ENCODER_MAPS[col], dict):
            enc_map = ENCODER_MAPS[col].get('map', {})
            default = ENCODER_MAPS[col].get('default', 0)
            orig_val = df[col].iloc[0]
            df[col] = enc_map.get(orig_val, default)
        else:
            df[col] = 0.0

    # Neighborhood price features
    for col_name, maps in NBR_MAPS.items():
        orig_val = row.get(col_name, 'other')
        for stat in ['mean', 'median', 'std']:
            feat_name = f'nbr_price_{col_name}_{stat}'
            stat_map = maps.get(f'{stat}_map', {})
            default_key = f'default_{stat}'
            default = maps.get(default_key, 0)
            df[feat_name] = stat_map.get(str(orig_val), default)

    # Align columns to match exactly what the model expects
    if FEATURES_LIST:
        for f in FEATURES_LIST:
            if f not in df.columns:
                df[f] = 0.0
        df = df[FEATURES_LIST]

    df = df.fillna(0).replace([np.inf, -np.inf], 0)

    return df, area, province, district, ward, prop_type

# ============================================================
# Routes
# ============================================================
@app.route('/')
def index():
    return render_template('index.html',
        provinces=PROVINCES, property_types=PROPERTY_TYPES,
        directions=DIRECTIONS, positions=POSITIONS,
        road_types=ROAD_TYPES, models_loaded=MODELS_LOADED
    )

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        df, area, province, district, ward, prop_type = build_prediction_features(data)

        lat, lon = get_gps(province, district)
        d_hn = haversine(lat, lon, *HN)
        d_hcm = haversine(lat, lon, *HCM)
        d_dn = haversine(lat, lon, *DN)

        parts = [p for p in [ward, district, dict(PROVINCES).get(province, province)] if p]
        address = ', '.join(parts)

        if not MODELS_LOADED:
            est = area * 50
            if 'ho-chi-minh' in province or 'ha-noi' in province:
                est *= 1.5
            return jsonify({
                'success': True, 'demo_mode': True,
                'predictions': [{'name': 'Demo', 'price': round(est)}],
                'best_price': round(est), 'best_price_ty': round(est / 1000, 2),
                'address': address, 'model_type': 'demo',
                'distances': {'hanoi': round(d_hn, 1), 'hcm': round(d_hcm, 1), 'danang': round(d_dn, 1)}
            })

        # Select model by property type
        type_key = TYPE_MAP.get(prop_type, 'nha')
        if type_key not in LOADED:
            type_key = list(LOADED.keys())[0] if LOADED else 'nha'

        model_data = LOADED.get(type_key)
        if not model_data:
            return jsonify({'success': False, 'error': 'No model available'}), 400

        predictions = []
        base_preds = []

        # Base model predictions
        for mtype in ['lgbm', 'xgb', 'catboost']:
            model = model_data['models'].get(mtype)
            if model:
                try:
                    pred_log = model.predict(df)[0]
                    price = max(float(np.expm1(pred_log)), 0)
                    predictions.append({'name': mtype.upper(), 'price': round(price)})
                    base_preds.append(pred_log)
                except Exception as e:
                    print(f"[!] {mtype}: {e}")

        # Ridge stacking (ensemble)
        ridge = model_data.get('ridge')
        best_price = 0
        if ridge and len(base_preds) > 0:
            try:
                stack_input = np.array(base_preds).reshape(1, -1)
                ridge_pred_log = ridge.predict(stack_input)[0]
                ridge_price = max(float(np.expm1(ridge_pred_log)), 0)
                predictions.insert(0, {'name': 'ENSEMBLE', 'price': round(ridge_price)})
                best_price = ridge_price
            except Exception as e:
                print(f"[!] Ridge: {e}")
                best_price = predictions[0]['price'] if predictions else 0
        elif predictions:
            best_price = predictions[0]['price']

        return jsonify({
            'success': True, 'demo_mode': False,
            'predictions': predictions,
            'best_price': round(best_price),
            'best_price_ty': round(best_price / 1000, 2),
            'address': address,
            'model_type': type_key,
            'model_version': CONFIG.get('version', 'v8'),
            'distances': {'hanoi': round(d_hn, 1), 'hcm': round(d_hcm, 1), 'danang': round(d_dn, 1)},
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    print("\n[*] Real Estate Price Prediction v3 (v8 model)")
    print("    R2=0.7347 | MAPE=24.4%")
    print("    http://localhost:5000\n")
    app.run(debug=True, port=5000)
