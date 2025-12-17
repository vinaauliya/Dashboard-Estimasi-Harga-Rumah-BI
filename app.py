import pandas as pd
import numpy as np
import joblib
import sys
import traceback
import shap
from flask import Flask, render_template, request, jsonify
from sklearn.neighbors import NearestNeighbors

# import modul bokeh
from bokeh.plotting import figure
from bokeh.embed import components
from bokeh.models import ColumnDataSource, HoverTool
#from bokeh.layouts import column

# Inisialisasi variabel dan fitur
app = Flask(__name__)

# Nama file model dan data
model_linear = 'pipeline_lin.joblib'
model_lgbm = 'pipeline_lgbm.joblib'
sample_data = 'sample_data.csv'
fitur_penuh = 'feature_column.joblib'
nilai_default = 'default_values_full.joblib'

# Fitur yang Diprioritaskan (10 fitur penting untuk input)
fitur_penting = [
    'GrLivArea', 'TotalBsmtSF', 'GarageArea', 'BsmtFinSF1',
    'LotArea', '1stFlrSF', 'OpenPorchSF', 'MasVnrArea',
    'BsmtUnfSF', 'LotFrontage'
]
fitur_kolom = fitur_penting

# Placeholder untuk fitur lengkap dan nilai default
FITUR_LENGKAP = []
NILAI_DEFAULT = {}

# memuat aset dan model
pipeline_lin = None
pipeline_lgbm = None
sample_data_df = None
SHAP_EXPLAINER = None
BASE_VALUE_SHAP = 0.0 # E[f(x)]


# Jika BASE_VALUE_SHAP adalah numpy.float64, ubah ke float standar
try:
    BASE_VALUE_SHAP = float(BASE_VALUE_SHAP)
except TypeError:
    # Tangani jika BASE_VALUE_SHAP sudah diubah atau bukan ndarray
    pass

# Rentang nilai fitur yang ditentukan
RENTANG_FITUR = {
    'GrLivArea': (334, 5642), 'TotalBsmtSF': (0, 6110), 'GarageArea': (0, 1418),
    'BsmtFinSF1': (0, 5644), 'LotArea': (1300, 215245), '1stFlrSF': (334, 4692), 
    'OpenPorchSF': (0, 547), 'MasVnrArea': (0, 1600), 'BsmtUnfSF': (0, 2336),
    'LotFrontage': (21, 313)
}

#fungsi transformasi data 
def get_transformed_feature_names(column_transformer):
    """
    Mengekstrak nama fitur setelah melewati ColumnTransformer
    """
    # mengambil nama kolom secara otomatis
    if hasattr(column_transformer, 'get_feature_names_out'):
        # Pastikan kita hanya mendapatkan transformer 
        try:
            return list(column_transformer.get_feature_names_out())
        except:
            pass 

    # Metode Fallback (Jika get_feature_names_out tidak ada atau gagal)
    output_features = []
    
    # Iterasi melalui setiap transformer yang didefinisikan
    for name, transformer, features in column_transformer.transformers_:
        if transformer == 'drop' or transformer == 'passthrough':
            continue
            
        # Untuk OneHotEncoder 
        if hasattr(transformer, 'get_feature_names_out'): # Cek pada sub-transformer
             # Jika transformer punya get_feature_names_out, gunakan
             names = transformer.get_feature_names_out(features)
             output_features.extend(names)
        elif hasattr(transformer, 'categories_'):
            # Jika itu OneHotEncoder 
            for i, feature_name in enumerate(features):
                for category in transformer.categories_[i]:
                    output_features.append(f'{feature_name}_{category}')
        else:
            # Untuk scaler atau transformer sederhana, gunakan nama fitur asli
            output_features.extend(features)
            
    return output_features

try:
    # Muat Model
    pipeline_lin = joblib.load(model_linear)
    pipeline_lgbm = joblib.load(model_lgbm)

    # Muat aset fitur lengkap & nilai default
    FITUR_LENGKAP = joblib.load(fitur_penuh)
    NILAI_DEFAULT = joblib.load(nilai_default)

    # Muat data sample (train) dengan fitur penting
    sample_data_df = pd.read_csv(sample_data)

    #memisahkan model dan transformer
    try:
        model_lgbm = pipeline_lgbm.named_steps['estimator']
        pipeline_transformer = pipeline_lgbm[:-1] # Mengambil semua langkah transformer sebelum model akhir

        # Ambil ColumnTransformer dari pipeline_transformer
        if hasattr(pipeline_transformer, 'steps') and len(pipeline_transformer.steps) > 0:
            column_transformer = pipeline_transformer.steps[0][1] # Mengambil objek ColumnTransformer
        else:
            # Jika pipeline_lgbm hanya ColumnTransformer diikuti model:
            column_transformer = pipeline_lgbm['preprocessor']

        # menyimpan ke variabel global
        global FITUR_LENGKAP_TRANSFORMED
        FITUR_LENGKAP_TRANSFORMED = get_transformed_feature_names(column_transformer)
        print(f"Total Fitur setelah transformasi: {len(FITUR_LENGKAP_TRANSFORMED)}", file=sys.stderr)    
    except KeyError:
        # Jika pipeline hanya berisi model
        model_lgbm = pipeline_lgbm
        pipeline_transformer = None

    # INISIALISASI SHAP TREEEXPLAINER
    SHAP_EXPLAINER = shap.TreeExplainer(model_lgbm)

    # Tentukan Base Value SHAP / nilai rata-rata seluruh ouput (E[f(x)])
    if isinstance(SHAP_EXPLAINER.expected_value, list):
        BASE_VALUE_SHAP = SHAP_EXPLAINER.expected_value[0]
    else:
        BASE_VALUE_SHAP = SHAP_EXPLAINER.expected_value
        
    print(f"SHAP Explainer berhasil diinisialisasi. Base value: ${int(BASE_VALUE_SHAP):,}.")


    # PEMBERSIHAN DATA AWAL & VALIDASI SalePrice
    # Kolom yang diperlukan: 10 fitur penting + SalePrice
    kolom_yang_diperlukan = list(set(fitur_penting) | set(['SalePrice']))
    # Filter kolom yang benar-benar ada di DataFrame
    kolom_tersedia = [col for col in kolom_yang_diperlukan if col in sample_data_df.columns]
    
    # Jika SalePrice hilang, set sample_data_df ke None
    if 'SalePrice' not in sample_data_df.columns:
        print("PERINGATAN KRITIS: Kolom 'SalePrice' hilang dari sample_data.csv! Kinerja rata-rata akan N/A.", file=sys.stderr)
        sample_data_df = None 
    else:
        # Saring DataFrame hanya untuk kolom yang diperlukan dan membuat salinan
        # Gunakan hanya kolom yang tersedia untuk menghindari KeyError
        sample_data_df = sample_data_df[kolom_tersedia].copy()

        # Kolom yang akan divalidasi dan diubah ke numerik
        subset_cols_to_check = [col for col in fitur_penting if col in sample_data_df.columns] + ['SalePrice']

        # Konversi semua kolom fitur yang relevan ke numerik dan hapus nilai tak terhingga (Inf)
        for col in subset_cols_to_check:
            # Mengabaikan error jika ada kolom non-numerik (string/object)
            sample_data_df[col] = pd.to_numeric(sample_data_df[col], errors='coerce')

        # Hapus baris dengan nilai hilang (NaN) dari kolom yang diperlukan (setelah konversi numerik)
        sample_data_df.dropna(subset=subset_cols_to_check, how='any', inplace=True)

        # Pastikan tidak ada Inf/NaN setelah konversi (kemungkinan besar sudah teratasi dengan dropna)
        sample_data_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        sample_data_df.dropna(subset=subset_cols_to_check, how='any', inplace=True)

        # Setelah pembersihan, cek lagi
        if sample_data_df.empty:
            print("PERINGATAN KRITIS: Data sampel kosong setelah pembersihan! Kinerja rata-rata akan N/A.", file=sys.stderr)
            sample_data_df = None # Set ke None jika kosong

    # Tambahkan logging status
    if sample_data_df is not None:
        print(f"Jumlah sampel data yang valid: {len(sample_data_df)} baris.", file=sys.stderr)
    else:
        print("Data sampel tidak valid atau kosong, Kinerja Dinamis dinonaktifkan.", file=sys.stderr)

    print("Semua aset model dan data berhasil dimuat.")
except FileNotFoundError as e:
    print(f"Error: File aset tidak ditemukan. Detail: {e}", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f"Error tak terduga saat memuat aset: {e}", file=sys.stderr)
    # Cetak traceback untuk detail error
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)

LAST_PREDICT_INPUT = {}


#Membuat plot garis dampak satu fitur
def buat_plot_fitur_dampak(model, feature_to_sim, base_input_dict, feature_ranges, prediction_input_dict=None, n_points=50):
    if model is None:
        p = figure(height=350, sizing_mode="stretch_width", title="Kurva Dampak (Model Tidak Tersedia)")
        return p
    try:
        # Tentukan rentang dan nilai default
        min_val, max_val = feature_ranges.get(feature_to_sim, (0, 1000))
        
        # Buat 50 titik di antara min dan max
        sim_values = np.linspace(min_val, max_val, n_points)

        #hitung harga input saat ini dan current value
        base_df = buat_input_df_whatif(base_input_dict)
        base_price_whatif = np.maximum(0, model.predict(base_df)[0])
        current_val_whatif = float(base_input_dict.get(feature_to_sim, NILAI_DEFAULT.get(feature_to_sim, 0)))

        # Siapkan array prediksi
        predicted_prices = []
        
        # Buat DataFrame input dasar 
        base_df_dict = {}
        for k, v in base_input_dict.items():
             try:
                base_df_dict[k] = float(v) if v is not None else NILAI_DEFAULT.get(k, 0)
             except:
                base_df_dict[k] = NILAI_DEFAULT.get(k, 0)

        # Iterasi dan Prediksi
        for sim_val in sim_values:
            # Buat salinan input dasar untuk prediksi
            sim_input_dict = base_df_dict.copy()
            
            # Timpa nilai fitur yang disimulasikan
            sim_input_dict[feature_to_sim] = sim_val

            # Buat DataFrame lengkap untuk prediksi
            sim_df = buat_input_df_whatif(sim_input_dict)
            
            # Lakukan Prediksi
            price = model.predict(sim_df)[0]
            predicted_prices.append(np.maximum(0, price))

        # Buat Bokeh Plot
        source = ColumnDataSource(data={
            'feature_val': sim_values,
            'price_pred': predicted_prices
        })
        
        # Hover untuk menampilkan Nilai Fitur dan Harga Prediksi
        hover_curve = HoverTool(
            tooltips=[
                (feature_to_sim, "@feature_val{0,0}"),
                ("Harga Prediksi", "$@price_pred{0,0}")
            ]
        )

        p = figure(
            height=400,
            sizing_mode="stretch_width",
            title=f"Kurva Dampak Harga: Perubahan {feature_to_sim}",
            x_axis_label=feature_to_sim,
            y_axis_label="Harga Prediksi ($)",
            tools=[hover_curve, "pan,wheel_zoom,box_zoom,reset,save"]
        )

        # Plot Garis
        p.line(x='feature_val', y='price_pred', source=source, line_width=3, color="#007bff", legend_label="Dampak Harga")
        
        #marker whatif
        marker_source_whatif = ColumnDataSource(data={
            'x' : [current_val_whatif],
            'y' : [base_price_whatif],
            'label' : [f"Input saat ini ({int(current_val_whatif):,})"]
        })

        marker_renderer_whatif = p.scatter(
            x='x', 
            y='y', 
            source=marker_source_whatif,
            size=15, 
            marker="circle_dot",
            fill_color="#ffc107", 
            line_color="black", 
            line_width=2,
            legend_label=f"Input Saat Ini ({int(current_val_whatif):,})"
        )

        # Tambahkan Hover tool khusus untuk marker ini
        hover_marker_whatif = HoverTool(
            tooltips=[
                ("Status", "@label"),
                ("Prediksi", f"$ {int(base_price_whatif):,}")
            ],
            renderers=[marker_renderer_whatif]
        )

        p.add_tools(hover_marker_whatif)

        #Marker Estimasi awal
        if prediction_input_dict and prediction_input_dict.get(feature_to_sim):
            base_df_predict = buat_input_df_whatif(prediction_input_dict)
            predict_price = np.maximum(0, model.predict(base_df_predict)[0])
            predict_val = float(prediction_input_dict.get(feature_to_sim, NILAI_DEFAULT.get(feature_to_sim, 0)))

            marker_source_predict = ColumnDataSource(data={
            'x' : [predict_val],
            'y' : [predict_price],
            'label' : [f"Input Estimasi ({int(predict_val):,})"]
            })

            marker_renderer_predict = p.scatter(
                x='x', 
                y='y', 
                source=marker_source_predict,
                size=15, 
                marker="diamond_cross",
                fill_color="#dc3545", 
                line_color="black", 
                line_width=2,
                legend_label=f"Input Estimasi ({int(predict_val):,})"
            )

            # Tambahkan Hover tool khusus untuk marker ini
            hover_marker_predict = HoverTool(
                tooltips=[
                    ("Status", "@label"),
                    ("Prediksi", f"$ {int(predict_price):,}")
                ],
                renderers=[marker_renderer_predict]
            )

            p.add_tools(hover_marker_predict)

        p.legend.location = "bottom_right"
        p.xgrid.grid_line_color = None

        return p

    except Exception as e:
        print(f"Error saat membuat Kurva Dampak Fitur: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return figure(height=1, width=1, toolbar_location=None)


#Fungsi untuk plot dampak fitur
@app.route('/simulate_feature_impact', methods=['POST'])
def simulate_feature_impact():
    """Menghitung dan mengembalikan Plot Kurva Dampak Fitur (PDP 1-D) dalam format Bokeh."""
    global LAST_PREDICT_INPUT

    if pipeline_lgbm is None or not FITUR_LENGKAP or not RENTANG_FITUR:
        return jsonify({'error': 'Model atau data aset belum dimuat.'}), 500

    try:
        data = request.form
        print(f"DEBUG: Data yang diterima untuk simulasi: {data}", file=sys.stderr)


        # Tentukan fitur yang akan disimulasikan
        # ambil dari input AJAX 
        feature_to_sim = data.get('whatifFeature') 
        if feature_to_sim not in fitur_penting:
            print(f"DEBUG ERROR: Fitur {feature_to_sim} tidak ada di fitur_penting.", file=sys.stderr)
            return jsonify({'error': f"Fitur '{feature_to_sim}' tidak valid untuk simulasi."}), 400

        # Ambil semua input saat ini (nilai dasar)
        # Gunakan semua data form sebagai base_input_dict
        base_input_dict = {key: data.get(key) for key in data if key in fitur_penting}

        print(f"DEBUG: Fitur disimulasikan: {feature_to_sim}, Nilai Dasar: {base_input_dict}", file=sys.stderr)


        # Buat Plot Kurva Dampak
        impact_plot = buat_plot_fitur_dampak(
            pipeline_lgbm, 
            feature_to_sim, 
            base_input_dict, 
            RENTANG_FITUR,
            prediction_input_dict=LAST_PREDICT_INPUT
        )
        
        # Dapatkan komponen Bokeh
        script_impact, div_impact = components(impact_plot)

        return jsonify({
            'bokeh_script': script_impact,
            'bokeh_div': div_impact
        })

    except Exception as e:
        print(f"Error di /simulate_feature_impact: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return jsonify({'error': 'Terjadi error internal server saat simulasi kurva dampak.'}), 500

# Fungsi plot SHAP
def create_shap_waterfall_plot(shap_values, feature_names, base_value, predicted_price):
    """
    Membuat SHAP Waterfall Plot kustom menggunakan Bokeh untuk satu prediksi
    """
    if shap_values is None or base_value is None or predicted_price is None:
        p = figure(height=350, sizing_mode="stretch_width", title="SHAP Plot (Data Tidak Valid)")
        p.text(x=[1], y=[0], text=['SHAP Data Tidak Tersedia'], alpha=0.5)
        return p
    
    # Gabungkan fitur dan nilai SHAP
    df_shap = pd.DataFrame({
        'feature' : feature_names,
        'shap_value' : shap_values
    })

    # Hapus fitur dengan kontribusi nol, lalu urutkan
    df_shap = df_shap[df_shap['shap_value'].abs() > 0.001].sort_values(
        by='shap_value', 
        key=lambda x: np.abs(x), 
        ascending=True 
    ).tail(10) # Ambil 10 fitur teratas

    if df_shap.empty:
        p = figure(height=350, sizing_mode="stretch_width", title="SHAP Waterfall Plot")
        p.text(x=[1], y=[0], text=['Semua Fitur Memiliki Kontribusi SHAP Nol'], alpha=0.5)
        return p

    # Urutkan ulang berdasarkan kontribusi SHAP agar plot lebih intuitif
    df_shap = df_shap.sort_values(by='shap_value', ascending=False)
    
    # Hitung posisi start bar(konsep waterfall)
    df_shap['start_bar'] = base_value
    # Menghitung kumulatif SHAP
    df_shap['cumulative_shap'] = df_shap['shap_value'].cumsum()
    # Menghitung posisi akhir bar (End)
    df_shap['end'] = base_value + df_shap['cumulative_shap']
    # Menghitung posisi awal bar (Start) - geser ke bawah 1 baris, mulai dari base_value
    df_shap['start'] = df_shap['end'].shift(fill_value=base_value)
    

    # Warna: Merah (meningkatkan harga), Hijau (menurunkan harga)
    df_shap['color'] = np.where(df_shap['shap_value'] > 0, "#E57373", "#4CAF50")

    source = ColumnDataSource(df_shap)

    p = figure(
        y_range = df_shap['feature'].tolist(),
        height = 400,
        sizing_mode = "stretch_width",
        title = "Kontribusi Fitur (SHAP Waterfall)",
        x_axis_label = "Perubahan Nilai Prediksi ($)",
        tools = "pan, wheel_zoom, box_zoom, reset, save"
    )

    # Plot waterfall 
    p.hbar(
        y='feature',
        left='start', # Menggunakan start yang sudah di-shift
        right='end',
        height=0.7,
        source=source,
        color='color',
        alpha=0.7,
        legend_label="Kontribusi Fitur"
    )

    # Garis Base Value (E[f(x)])
    p.line(
        x=[base_value, base_value], 
        y=[0, len(df_shap['feature']) - 1], 
        line_width=2, 
        line_color='black', 
        line_dash='dotted',
        legend_label=f"Rata-rata Dasar (${int(base_value):,})"
    )

    # Garis Prediksi Akhir (f(x))
    p.line(
        x=[predicted_price, predicted_price], 
        y=[0, len(df_shap['feature']) - 1], 
        line_width=2, 
        line_color='blue', 
        line_dash='solid',
        legend_label=f"Harga Prediksi (${int(predicted_price):,})"
    )

    # Hover Tool
    hover_shap = HoverTool(
        tooltips=[
            ("Fitur", "@feature"),
            ("Kontribusi SHAP", "$@shap_value{0,0}"),
            ("Prediksi Kumulatif", "$@end{0,0}")
        ]
    )
    p.add_tools(hover_shap)

    p.legend.location = "bottom_right"
    p.yaxis.axis_label = "Fitur"
    
    return p

#Fungsi penerjemah antara input yang diberikan pengguna di website, agar bisa input 10 data saja
def buat_input_df_whatif(input_dict_hanya_penting):
    """
    Mengisi dictionary lengkap dengan nilai default, lalu menimpa dengan
    10 fitur penting dari input pengguna. Memastikan input non-negatif.
    """
    input_dict_lengkap = NILAI_DEFAULT.copy()

    for key in input_dict_hanya_penting:
        if key in FITUR_LENGKAP:
            val = input_dict_hanya_penting.get(key)
            try:
                # Pastikan konversi ke float/numerik 
                numeric_val = float(val)
                # Memastikan nilai tidak negatif (asumsi fitur properti harus >= 0)
                input_dict_lengkap[key] = np.maximum(0, numeric_val)
            except (ValueError, TypeError):
                # Fallback ke nilai default jika konversi gagal
                input_dict_lengkap[key] = NILAI_DEFAULT.get(key, 0)
                print(f"Warning: Nilai input '{val}' untuk '{key}' tidak valid. Menggunakan default.", file=sys.stderr)

    # Memastikan DataFrame dibuat dengan kolom yang benar
    return pd.DataFrame([input_dict_lengkap], columns=FITUR_LENGKAP)


# Fungsi Mencari Sampel Terdekat untuk referensi data digunakan untuk evaluasi Kinerja Dinamis
def cari_sampel_terdekat(df_sample, input_data_dict, k=20):
    """
    Mencari k data sampel yang paling mirip dengan input pengguna (berdasarkan 10 fitur penting).
    """
    if df_sample is None or df_sample.empty or 'SalePrice' not in df_sample.columns:
        print("Gagal NN: Data sampel kosong atau SalePrice hilang.", file=sys.stderr)
        return None

    # Siapkan data sampel (hanya fitur penting)
    feature_cols = [col for col in fitur_penting if col in df_sample.columns]

    # Validasi Jumlah Fitur NN
    if len(feature_cols) == 0:
        print("Error NN: Tidak ada fitur penting yang tersedia untuk perbandingan.", file=sys.stderr)
        return None

    # Gunakan .values untuk numpy array
    X_sample = df_sample[feature_cols].values

    # Siapkan input pengguna dalam bentuk array (menggunakan fitur penting yang tersedia)
    input_values = []
    for col in feature_cols: # Hanya ulangi kolom yang benar-benar ada
        val = input_data_dict.get(col) # Ambil dari input pengguna
        if val is None:
             # Fallback ke nilai default jika input tidak ada
             val = NILAI_DEFAULT.get(col, 0)

        try:
            # Memastikan input_values juga float dan terhindar dari NaN/Inf
            float_val = float(val)
            # Batasi agar tidak negatif
            float_val = np.maximum(0, float_val)

            if np.isnan(float_val) or np.isinf(float_val):
                float_val = NILAI_DEFAULT.get(col, 0) # Fallback
            input_values.append(float_val)
        except (ValueError, TypeError):
             # Fallback jika input tidak bisa dikonversi
             input_values.append(NILAI_DEFAULT.get(col, 0))

    X_new = np.array([input_values])

    # Cek konsistensi bentuk array
    if X_sample.shape[1] != X_new.shape[1]:
        print(f"Gagal NN: Jumlah kolom tidak konsisten (Sampel: {X_sample.shape[1]}, Input: {X_new.shape[1]}).", file=sys.stderr)
        return None

    # Gunakan Nearest Neighbors untuk mencari k terdekat
    n_neighbors = min(k, len(df_sample))

    # Penanganan n_neighbors < 1
    if n_neighbors < 1:
        print("Gagal NN: Jumlah sampel valid terlalu sedikit untuk diuji.", file=sys.stderr)
        return None

    try:
        if X_sample.size == 0 or X_new.size == 0:
            print("Gagal NN: X_sample atau X_new kosong sebelum fit.", file=sys.stderr)
            return None

        # Gunakan NearestNeighbors
        nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto')
        nn.fit(X_sample)

        # Jarak dan indeks k tetangga terdekat
        distances, indices = nn.kneighbors(X_new)

        # Ambil subset data sampel yang relevan
        df_terdekat = df_sample.iloc[indices[0]].copy()
        print(f"Sukses mencari {len(df_terdekat)} sampel terdekat.", file=sys.stdout)
        return df_terdekat
    except Exception as e:
        print(f"Error mencari sampel terdekat. Detail: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return None


# Fungsi Menghitung Perbedaan Estimasi vs Aktual (Kinerja Lokal/Dinamis)
def hitung_perbedaan_estimasi_vs_aktual(df_subset, model):
    """
    Menghitung rata-rata selisih absolut (MAE) dan % error dari df_subset
    dengan memprediksi nilai 'SalePrice' menggunakan model.
    """
    if df_subset is None or model is None or df_subset.empty:
        print("DEBUG: df_subset kosong atau model None.", file=sys.stderr)
        return {'average_diff': 'N/A (SUBSET KOSONG)', 'average_percent_error': 'N/A (SUBSET KOSONG)', 'average_residual': 0.0}

    if 'SalePrice' not in df_subset.columns:
        print("DEBUG: Kolom SalePrice hilang di df_subset.", file=sys.stderr)
        return {'average_diff': 'N/A (TARGET HILANG)', 'average_percent_error': 'N/A (TARGET HILANG)', 'average_residual': 0.0}

    N_SAMPLES = len(df_subset)

    try:
        actual_prices = df_subset['SalePrice'].values

        # Siapkan dataframe input kosong lengkap 
        data_for_prediction = pd.DataFrame([NILAI_DEFAULT.copy()] * N_SAMPLES, columns=FITUR_LENGKAP)

        # Identifikasi kolom untuk disalin
        cols_to_copy = [col for col in FITUR_LENGKAP if col in df_subset.columns]

        # Salin data dari subset ke dataframe input
        data_for_prediction.loc[:, cols_to_copy] = df_subset[cols_to_copy].values

        # prediksi
        estimated_prices = model.predict(data_for_prediction)

        # Pastikan output prediksi tidak negatif
        estimated_prices = np.maximum(0, estimated_prices)

        # Hitung metrik
        absolute_diff = np.abs(estimated_prices - actual_prices)
        # Tambahkan epsilon kecil (1e-6) untuk menghindari pembagian dengan nol
        percent_error = (absolute_diff / (actual_prices + 1e-6)) * 100

        avg_diff = np.mean(absolute_diff)
        avg_percent_error = np.mean(percent_error)
        
        # Hitung rata-rata residual (Actual - Prediction)
        residual = actual_prices - estimated_prices
        avg_residual = np.mean(residual) # Nilai ini akan digunakan untuk y marker What-If/Current

        # Konversi avg_residual ke float standar Python
        return {
            'average_diff': f"$ {int(avg_diff):,}",
            'average_percent_error': f"{avg_percent_error:.2f}%",
            'average_residual': float(avg_residual) 
        }

    except Exception as e:
        print(f"Error tak terduga saat hitung perbedaan estimasi subset: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        # Pastikan juga fallback return value adalah float standar
        return {'average_diff': 'Error Dinamis', 'average_percent_error': 'Error Dinamis', 'average_residual': 0.0}
    
# Fungsi hitung rekomendasi nilai tiap fitur
def hitung_rekomendasi(current_input_dict):
    """
    Menghitung rekomendasi perubahan fitur yang memberikan dampak harga terbesar.
    """
    if pipeline_lgbm is None:
        return []

    delta_to_test = [10, 50, 100]

    # Pastikan input dikonversi ke float untuk perhitungan harga dasar
    input_dict_base_float = {}
    for k, v in current_input_dict.items():
        try:
            input_dict_base_float[k] = float(v) if v is not None else NILAI_DEFAULT.get(k, 0)
        except (ValueError, TypeError):
            input_dict_base_float[k] = NILAI_DEFAULT.get(k, 0)

    # Ambil input saat ini 
    base_df = buat_input_df_whatif(input_dict_base_float)
    base_price_raw = pipeline_lgbm.predict(base_df)
    base_price = np.maximum(1.0, base_price_raw[0])

    rekomendasi_list = []

    for feature in fitur_penting:
        current_val = input_dict_base_float.get(feature, NILAI_DEFAULT.get(feature, 0))

        best_scenario = {'increase_percent': -1.0}

        for delta_value in delta_to_test:
            sim_input_dict = input_dict_base_float.copy()

            new_sim_val = np.maximum(0, current_val + delta_value)

            max_val = RENTANG_FITUR.get(feature, (0, new_sim_val))[1]
            # Batasi nilai baru agar tidak melebihi rentang maksimum
            sim_input_dict[feature] = np.minimum(new_sim_val, max_val)

            sim_df = buat_input_df_whatif(sim_input_dict)

            sim_price_raw = pipeline_lgbm.predict(sim_df)
            if sim_price_raw.size == 0:
                continue
            sim_price = np.maximum(0, sim_price_raw[0])

            price_increase = sim_price - base_price
            price_increase = np.maximum(0, price_increase)

            increase_percent = 0.0
            if base_price > 100:
                increase_percent = (price_increase / base_price) * 100

            if increase_percent > best_scenario.get('increase_percent', -1.0):
                best_scenario = {
                    'feature': feature,
                    'increase_percent': increase_percent,
                    'perubahan_str': f"+{delta_value} dari {int(current_val):,}",
                    'increase_amount': f"$ {int(price_increase):,}",
                    'increase_percent_str': f"{increase_percent:.2f}%"
                }

        if best_scenario.get('increase_percent', -1.0) >= 0.0:
            rekomendasi_list.append({
                'feature': best_scenario['feature'],
                'perubahan_str': best_scenario['perubahan_str'],
                'increase_amount': best_scenario['increase_amount'],
                'increase_percent': best_scenario['increase_percent_str']
                })

    rekomendasi_list.sort(key=lambda x: float(x['increase_percent'].replace('%', '').replace(',', '')), reverse=True)

    return rekomendasi_list

 
# Routing Flask
@app.route('/', methods=['GET'])
def index():
    """Halaman utama dashboard."""

    if sample_data_df is None or pipeline_lgbm is None or pipeline_lin is None:
        return "Aplikasi tidak dapat dimuat. Cek log server untuk FileNotFoundError atau masalah data.", 500

    # Tentukan Harga Awal Default (untuk Estimasi)
    input_base_default = {}

    if sample_data_df is not None and not sample_data_df.empty: 
        for feature in fitur_penting:
            # Pastikan fitur ada di sampel sebelum mencoba mengambilnya
            if feature in sample_data_df.columns:
                 val = sample_data_df.iloc[0].get(feature, NILAI_DEFAULT.get(feature, 0))
            else:
                 val = NILAI_DEFAULT.get(feature, 0)
            
            try:
                input_base_default[feature] = float(val)
            except (ValueError, TypeError):
                input_base_default[feature] = NILAI_DEFAULT.get(feature, 0)
    else:
        for feature in fitur_penting:
            input_base_default[feature] = NILAI_DEFAULT.get(feature, 0)

    df_base_default = buat_input_df_whatif(input_base_default)
    base_price_initial = np.maximum(0, pipeline_lgbm.predict(df_base_default)[0])


    # Hitung Marker Default untuk Residual Plot
    # Pada saat load, gunakan input_base_default. 
    # Kita cari residual rata-rata dari sampel terdekat.
    marker_x_initial = base_price_initial 
    marker_y_initial = 0.0

    if sample_data_df is not None and not sample_data_df.empty:
        df_relevan_initial = cari_sampel_terdekat(sample_data_df, input_base_default, k=20)
        if df_relevan_initial is not None and not df_relevan_initial.empty:
            eval_initial = hitung_perbedaan_estimasi_vs_aktual(df_relevan_initial, pipeline_lgbm)
            eval_initial.get('average_residual') 
            marker_y_initial = eval_initial.get('average_residual', 0.0)
    
    # Placeholder untuk SHAP Plot saat load awal
    shap_plot_initial = figure(height=400, sizing_mode="stretch_width", title="SHAP Plot akan ditampilkan setelah prediksi pertama")
    script_shap_initial, div_shap_initial = components(shap_plot_initial)


    # Dapatkan komponen Bokeh
    # Membuat figure kosong untuk variabel yang tidak digunakan agar tidak terjadi NameError
    scatter = figure(height=1, width=1, toolbar_location=None, outline_line_color=None, min_border=0)
    comparison_plot = figure(height=1, width=1, toolbar_location=None, outline_line_color=None, min_border=0)

    script_scatter, div_scatter = components(scatter)
    script_comparison, div_comparison = components(comparison_plot)

    # Gabungkan semua script yang ada
    full_script =  script_scatter + script_comparison + script_shap_initial

    # Hitung metrik kinerja sampel awal (KINERJA GLOBAL)
    if sample_data_df is not None and not sample_data_df.empty:
        perbedaan_lgbm = hitung_perbedaan_estimasi_vs_aktual(sample_data_df, pipeline_lgbm)
        perbedaan_lin = hitung_perbedaan_estimasi_vs_aktual(sample_data_df, pipeline_lin)
    else:
        perbedaan_lgbm = {'average_diff': 'N/A (DATA TIDAK ADA)', 'average_percent_error': 'N/A (DATA TIDAK ADA)', 'average_residual': 0.0}
        perbedaan_lin = {'average_diff': 'N/A (DATA TIDAK ADA)', 'average_percent_error': 'N/A (DATA TIDAK ADA)', 'average_residual': 0.0}

    sample_evaluation_metrics = {
        'LightGBM': {
             'average_diff': perbedaan_lgbm['average_diff'],
             'average_percent_error': perbedaan_lgbm['average_percent_error'],
             'average_residual': float(perbedaan_lgbm.get('average_residual', 0.0))
        },
        'Linear Regression': {
             'average_diff': perbedaan_lin['average_diff'],
             'average_percent_error': perbedaan_lin['average_percent_error'],
             'average_residual': float(perbedaan_lin.get('average_residual', 0.0))
        }
    }

    # Kirim data ke template
    return render_template(
        'dashboard.html',
        bokeh_script=full_script,
        bokeh_div_scatter=div_scatter, 
        bokeh_div_comparison=div_comparison,
        bokeh_div_shap=div_shap_initial,
        feature_columns=fitur_kolom, 
        sample_evaluation=sample_evaluation_metrics,
        feature_ranges=RENTANG_FITUR,
        default_base_price=f"$ {int(base_price_initial):,}",
        base_value_shap_initial=float(BASE_VALUE_SHAP) # Kirim Base Value SHAP awal
)

@app.route('/predict', methods=['POST'])
def predict():
    global LAST_PREDICT_INPUT

    # --- INISIALISASI FALLBACK ---
    script_shap = ""
    div_shap = "<div>Gagal memuat SHAP Plot atau Plot kosong.</div>" 
    rekomendasi_list = []
    perbedaan_lgbm = {'average_diff': 'N/A (ERROR)', 'average_percent_error': 'N/A (ERROR)', 'average_residual': 0.0, 'count': 0}
    perbedaan_lin = {'average_diff': 'N/A (ERROR)', 'average_percent_error': 'N/A (ERROR)', 'average_residual': 0.0, 'count': 0}

    try:
        form_data = request.get_json() if request.is_json else request.form.to_dict()
        input_dict_for_base_df = {}

        # Validasi Input Pengguna
        for key in fitur_penting:
            val = form_data.get(key)
            if val is not None and str(val).strip() != '':
                try:
                    input_dict_for_base_df[key] = np.maximum(0, float(val))
                except ValueError:
                    input_dict_for_base_df[key] = NILAI_DEFAULT.get(key, 0)
            else:
                input_dict_for_base_df[key] = NILAI_DEFAULT.get(key, 0)

        LAST_PREDICT_INPUT = input_dict_for_base_df.copy()
        
        input_df_final = buat_input_df_whatif(input_dict_for_base_df)

        if pipeline_lgbm is None or pipeline_lin is None:
            raise Exception("Model prediksi belum dimuat.")

        price_lgbm = pipeline_lgbm.predict(input_df_final)[0]
        price_lin = pipeline_lin.predict(input_df_final)[0]

        price_lgbm = np.maximum(0, price_lgbm)
        price_lin = np.maximum(0, price_lin)

        # Hitung Kinerja Lokal/Dinamis
        avg_residual_lgbm = 0.0 # Default
        
        if sample_data_df is not None and not sample_data_df.empty:
            # Cari 20 sampel yang paling relevan
            df_relevan = cari_sampel_terdekat(sample_data_df, input_dict_for_base_df, k=20)

            if df_relevan is not None and not df_relevan.empty:
                # Hitung metrik lokal menggunakan sampel yang relevan (KINERJA DINAMIS)
                perbedaan_lgbm = hitung_perbedaan_estimasi_vs_aktual(df_relevan, pipeline_lgbm)
                perbedaan_lin = hitung_perbedaan_estimasi_vs_aktual(df_relevan, pipeline_lin)
                
                # Ambil residual rata-rata yang sudah float
                avg_residual_lgbm = perbedaan_lgbm.get('average_residual', 0.0) 
                
                ## Tambahkan info jumlah sampel lokal yang ditemukan
                perbedaan_lgbm['count'] = len(df_relevan)
                perbedaan_lin['count'] = len(df_relevan)
            else:
                # Jika gagal mencari sampel relevan
                perbedaan_lgbm = {'average_diff': 'N/A (SAMPEL LOKAL KOSONG)', 'average_percent_error': 'N/A (SAMPEL LOKAL KOSONG)', 'average_residual': 0.0, 'count': 0}
                perbedaan_lin = {'average_diff': 'N/A (SAMPEL LOKAL KOSONG)', 'average_percent_error': 'N/A (SAMPEL LOKAL KOSONG)', 'average_residual': 0.0, 'count': 0}
        else:
            # Jika data sampel awal sudah None
            perbedaan_lgbm = {'average_diff': 'N/A (DATA UTAMA KOSONG)', 'average_percent_error': 'N/A (DATA UTAMA KOSONG)', 'average_residual': 0.0, 'count': 0}
            perbedaan_lin = {'average_diff': 'N/A (DATA UTAMA KOSONG)', 'average_percent_error': 'N/A (DATA UTAMA KOSONG)', 'average_residual': 0.0, 'count': 0}

        best_model_name = 'LightGBM'
        

        # Logika SHAP dan Rekomendasi 
        try:
            # Transformasi Data Input
            X_input = input_df_final.copy()
            if pipeline_transformer is not None:
                # Transformasi input: Buat salinan input_df_final untuk mencegah side effect
                X_input_transformed = pipeline_transformer.transform(X_input)
            else:
                # Jika tidak ada transformer (hanya model)
                X_input_transformed = X_input

            # Pastikan input SHAP adalah numpy array 2D
            if isinstance(X_input_transformed, pd.DataFrame):
                 X_input_for_shap = X_input_transformed.values
            elif isinstance(X_input_transformed, np.ndarray):
                 X_input_for_shap = X_input_transformed
            elif 'scipy.sparse' in str(type(X_input_transformed)):
                # Konversi sparse matrix ke dense array (jika diperlukan oleh LightGBM Explainer)
                 X_input_for_shap = X_input_transformed.toarray()
            else:
                 X_input_for_shap = X_input_transformed
                 print("Warning: Input SHAP bukan DataFrame atau NumPy array.", file=sys.stderr)


            # Hitung SHAP Values
            if SHAP_EXPLAINER is None:
                raise Exception("SHAP Explainer belum diinisialisasi.")
                
            shap_values_result = SHAP_EXPLAINER.shap_values(X_input_for_shap)
            
            if isinstance(shap_values_result, list):
                # LightGBM TreeExplainer untuk model regresi sering mengembalikan [array_shap_values]
                shap_values_raw = shap_values_result[0]
            elif isinstance(shap_values_result, np.ndarray):
                # Untuk model single-output, langsung array
                shap_values_raw = shap_values_result
            else:
                raise TypeError(f"Tipe data SHAP values tidak terduga: {type(shap_values_result)}")

            # Jika shap_values_raw adalah array 2D
            if shap_values_raw.ndim > 1:
                shap_values_raw = shap_values_raw.flatten()
            
            # Tentukan 10 Fitur Teratas untuk Plot (Logika tetap sama)
            abs_shap_values = np.abs(shap_values_raw)
            # Urutkan semua indeks berdasarkan nilai absolut SHAP (dari terkecil ke terbesar)
            sorted_indices = np.argsort(abs_shap_values)

            # Ambil 10 indeks teratas, terlepas dari apakah nilainya > 1e-6 atau tidak.
            top_indices = sorted_indices[-10:]
            
            # Cek apakah ada fitur yang memiliki kontribusi SHAP
            if len(top_indices) == 0:
                print("Warning: SHAP values tidak memiliki dimensi. Menggunakan fallback plot.", file=sys.stderr)                
                # Biarkan script_shap dan div_shap tetap pada nilai fallback di awal fungsi.
                # Lanjutkan ke perhitungan rekomendasi (jika rekomendasi tidak tergantung SHAP)
                # 5. Hitung Rekomendasi
                rekomendasi_list = hitung_rekomendasi(input_dict_for_base_df)
                
            else:
                  
                # Saring fitur dan nilai SHAP
                top_shap_values = [shap_values_raw[i] for i in top_indices]
                # Gunakan FITUR_LENGKAP
                top_feature_names = [FITUR_LENGKAP_TRANSFORMED[i] for i in top_indices] 

                # Buat Plot SHAP
                # Pastikan BASE_VALUE_SHAP dikonversi ke float Python standar untuk fungsi create_shap_waterfall_plot
                base_value_float = float(BASE_VALUE_SHAP[0]) 

                shap_plot = create_shap_waterfall_plot(
                    top_shap_values, 
                    top_feature_names, 
                    base_value_float, 
                    price_lgbm
                )
                
                # Konversi Plot Bokeh ke components
                script_shap, div_shap = components(shap_plot) 

                # Hitung Rekomendasi
                rekomendasi_list = hitung_rekomendasi(input_dict_for_base_df)
                
        except Exception as e:
            print(f"Error pada blok SHAP/Rekomendasi. Menggunakan fallback plot. Detail: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            # Fallback sudah diatur di awal fungsi predict
        

        # Menggabungkan semua hasil
        # Pastikan semua nilai numerik dikonversi ke float/int PYTHON standar
        result = {
            'lgbm_price': f"$ {int(price_lgbm):,}",
            'lin_reg_price': f"$ {int(price_lin):,}",
            'best_model_name': best_model_name,

            # Metrik Kinerja Sampel (MAE/% Error dari Sampel LOKAL) - KINERJA DINAMIS
            'sample_evaluation': {
                'LightGBM': {
                    'average_diff': perbedaan_lgbm['average_diff'],
                    'average_percent_error': perbedaan_lgbm['average_percent_error'],
                    'average_residual': float(perbedaan_lgbm.get('average_residual', 0.0)),
                    'count': perbedaan_lgbm.get('count', 0)
                },
                'Linear Regression': {
                    'average_diff': perbedaan_lin['average_diff'],
                    'average_percent_error': perbedaan_lin['average_percent_error'],
                    'average_residual': float(perbedaan_lin.get('average_residual', 0.0)),
                    'count': perbedaan_lin.get('count', 0)
                }
            },
            
            # Output Plot SHAP BARU
            'bokeh_div_shap': div_shap,
            'bokeh_script_shap': script_shap, # Kirim skrip murni
            
            # Konversi Base Value SHAP ke float Python standar
            'base_value_shap': float(BASE_VALUE_SHAP[0]) if isinstance(BASE_VALUE_SHAP, np.ndarray) and BASE_VALUE_SHAP.size > 0 else float(BASE_VALUE_SHAP),
            
            # Kirim Rekomendasi
            'rekomendasi': rekomendasi_list
        }

        return jsonify(result)

    except Exception as e:
        error_msg = f"Gagal saat estimasi: {type(e).__name__}: {str(e)}"
        traceback.print_exc(file=sys.stderr)
        # Mengembalikan 500 dengan pesan error yang aman (non-numpy)
        return jsonify({'error': error_msg, 'type': type(e).__name__}), 500

# ROUTE /predict_whatif (MMenggunakan Residual Rata-rata dari Sampel Terdekat)
@app.route('/predict_whatif', methods=['POST'])
def predict_whatif():
    try:
        if pipeline_lgbm is None:
            raise Exception("Model LightGBM belum dimuat.")

        form_data = request.form.to_dict()

        # Mengumpulkan nilai dari 10 fitur input dan memvalidasinya (Input Base)
        fitur_input_dict_base = {}
        for k in fitur_penting:
            v = form_data.get(k)
            try:
                # Jika v kosong/None, gunakan default. Jika tidak, konversi ke float.
                val = float(v) if v and str(v).strip() else NILAI_DEFAULT.get(k, 0)
            except (ValueError, TypeError):
                val = NILAI_DEFAULT.get(k, 0)
            fitur_input_dict_base[k] = np.maximum(0, val) # Nilai fitur BASE/Awal (numerik)

        # itung Harga DASAR (Base Price)
        input_df_base = buat_input_df_whatif(fitur_input_dict_base)
        base_price_raw = pipeline_lgbm.predict(input_df_base)
        base_price = np.maximum(0, base_price_raw[0]) # HARGA NUMERIK

        # Persiapan What-If
        fitur_input_dict_whatif = fitur_input_dict_base.copy()
        selected_feature = form_data.get('whatifFeature')
        new_value_str = form_data.get('whatifValue')

        # Penanganan Jika Input What-If Kosong/Tidak Valid
        is_whatif_valid = False
        base_value_of_feature = fitur_input_dict_base.get(selected_feature, 0.0)
        new_value_for_output = base_value_of_feature # Default: tidak ada perubahan

        if selected_feature in fitur_penting and new_value_str and str(new_value_str).strip():
            try:
                new_value = float(new_value_str)
                # Amankan agar nilai tidak melebihi rentang maksimum yang ditentukan
                max_val = RENTANG_FITUR.get(selected_feature, (0, new_value))[1]
                final_whatif_value = np.minimum(np.maximum(0, new_value), max_val)

                fitur_input_dict_whatif[selected_feature] = final_whatif_value
                is_whatif_valid = True
                new_value_for_output = final_whatif_value # Update output value (numerik)
            except ValueError:
                pass

        # Hitung Harga WHAT-IF
        if is_whatif_valid:
            input_df_whatif = buat_input_df_whatif(fitur_input_dict_whatif)
            price_lgbm_raw = pipeline_lgbm.predict(input_df_whatif)
            price_lgbm = np.maximum(0, price_lgbm_raw[0]) # HARGA NUMERIK
        else:
            # Jika What-If tidak valid, harga What-If sama dengan harga Base
            price_lgbm = base_price # HARGA NUMERIK

        # 6. HITUNG RESIDUAL BERDASARKAN SAMPEL AKTUAL TERDEKAT (K = 20)
        current_pred_x = price_lgbm 
        current_pred_y = 0.0 # Default: Residual = 0
        
        if sample_data_df is not None and not sample_data_df.empty:
            # Cari properti terdekat dari data sampel (menggunakan input_dict_whatif)
            k = 20
            # Gunakan input What-If yang telah dimodifikasi untuk mencari sampel terdekat
            df_relevan = cari_sampel_terdekat(sample_data_df, fitur_input_dict_whatif, k=k)
            
            if df_relevan is not None and not df_relevan.empty:
                # Hitung Residual Rata-rata dari sampel terdekat (Actual - Prediction)
                # Gunakan hitung_perbedaan_estimasi_vs_aktual yang telah di-update
                eval_lokal = hitung_perbedaan_estimasi_vs_aktual(df_relevan, pipeline_lgbm)
                
                # Ambil Residual Rata-rata sebagai koordinat Y marker
                current_pred_y = eval_lokal.get('average_residual', 0.0)
                
                print(f"Residual Rata-rata dari {len(df_relevan)} sampel terdekat (Y marker): {current_pred_y:,.0f}", file=sys.stdout)
                
        # Hitung Rekomendasi
        rekomendasi = hitung_rekomendasi(fitur_input_dict_whatif)

        # Kembalikan hasil (termasuk komponen plot baru)
        return jsonify({
            'estimated_price': price_lgbm,
            'base_price': base_price,
            'recommendations': rekomendasi,
            
            # Variabel untuk catatan/display di frontend
            'selected_feature': selected_feature,
            'new_value': new_value_for_output,
            'base_value_before_whatif': base_value_of_feature,
            'residual_marker': current_pred_y 
        })
        # -------------------------------------------------------------

    except Exception as e:
        error_msg = f"Gagal saat estimasi What-If: {type(e).__name__}: {str(e)}"
        traceback.print_exc(file=sys.stderr)
        return jsonify({'error': error_msg}), 500


if __name__ == '__main__':
    app.run(debug=True)