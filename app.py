import os
import secrets
import io
import base64
import warnings
import logging
from logging.handlers import RotatingFileHandler
import time
import shutil
import platform
from datetime import datetime


def load_env_file(path='.env'):
    """Charge un fichier .env simple (KEY=VALUE) sans dépendance externe."""
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key, value)
    except Exception:
        # Ne pas bloquer le démarrage si le fichier .env est invalide
        pass


load_env_file()

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify, session
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import func

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error

import plotly.express as px
import plotly.graph_objects as go

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

warnings.filterwarnings('ignore')

# ---------- CONFIGURATION DES LOGS ----------
def setup_logging():
    logger = logging.getLogger()
    logger.setLevel(os.environ.get('LOG_LEVEL', 'INFO').upper())
    if logger.handlers:
        return
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s')
    file_handler = RotatingFileHandler('agrivision.log', maxBytes=1_000_000, backupCount=3, encoding='utf-8')
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)


setup_logging()


def log_action(action, details=""):
    logging.getLogger('agrivision').info("%s - %s", action, details)

# ---------- INITIALISATION FLASK ----------
from config import Config

app = Flask(__name__)
app.config.from_object(Config)
db = SQLAlchemy(app)

# Migrations (optionnel si Flask-Migrate est installé)
try:
    from flask_migrate import Migrate
    migrate = Migrate(app, db)
except Exception:
    migrate = None

ADMIN_PASSWORD = app.config.get('ADMIN_PASSWORD', '')

def login_required_for_write():
    """Protection simple optionnelle: active seulement si ADMIN_PASSWORD est défini."""
    if not ADMIN_PASSWORD:
        return None
    if session.get('logged_in'):
        return None
    if request.endpoint in {'login', 'static', 'health_check'}:
        return None
    # Protéger les actions d'écriture et les actions sensibles
    protected_endpoints = {'add_entry', 'edit_entry', 'delete_entry', 'import_csv', 'backup', 'reset_demo'}
    if request.method != 'GET' or request.endpoint in protected_endpoints:
        return redirect(url_for('login', next=request.path))
    return None

@app.before_request
def _ensure_csrf():
    if 'csrf_token' not in session:
        session['csrf_token'] = secrets.token_hex(16)


@app.context_processor
def inject_csrf():
    return {'csrf_token': session.get('csrf_token', '')}


@app.before_request
def _protect_writes():
    return login_required_for_write()


@app.before_request
def _csrf_protect():
    if request.method == 'POST':
        # API JSON endpoints are exempt
        if request.path.startswith('/api/'):
            return None
        if app.config.get('TESTING') or os.environ.get('DISABLE_CSRF') == '1':
            return None
        token = session.get('csrf_token')
        form_token = request.form.get('csrf_token')
        if not token or not form_token or form_token != token:
            flash('❌ Session expirée ou requête invalide (CSRF). Veuillez réessayer.', 'error')
            return redirect(request.referrer or url_for('index'))
    return None


# ---------- SYSTÈME DE CACHE ----------
_plot_cache = {}
_cache_time = {}
CACHE_DURATION = 300

def get_cached_plot(key, generate_func):
    current_time = time.time()
    if key in _plot_cache and (current_time - _cache_time.get(key, 0) < CACHE_DURATION):
        return _plot_cache[key]
    plot = generate_func()
    _plot_cache[key] = plot
    _cache_time[key] = current_time
    return plot

def clear_cache():
    global _plot_cache, _cache_time
    _plot_cache.clear()
    _cache_time.clear()

# ---------- DONNÉES AGRONOMIQUES ----------
from crop_data import CULTURAL_CALENDAR, CROP_BENCHMARKS

def get_crop_advice(culture_name):
    return CULTURAL_CALENDAR.get(culture_name)

# ---------- MODÈLE DE DONNÉES ----------
class AgriData(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    date = db.Column(db.String(10), nullable=False, default=datetime.now().strftime("%Y-%m-%d"))
    region = db.Column(db.String(50), nullable=False, default="Centre")
    type_culture = db.Column(db.String(50), nullable=False)
    surface_ha = db.Column(db.Float, nullable=False)
    pluviometrie_mm = db.Column(db.Float, nullable=False)
    engrais_kg = db.Column(db.Float, nullable=False)
    rendement_tonnes = db.Column(db.Float, nullable=False)
    qualite = db.Column(db.String(20), nullable=True)
    prix_vente_fcfa = db.Column(db.Float, nullable=True, default=0)

# ---------- VALIDATION ----------
def validate_input(data):
    errors = []
    cultures_valides = ['Maïs', 'Cacao', 'Banane Plantain', 'Manioc', 'Tomate', 'Arachide', 'Coton']
    
    if data.get('type_culture') not in cultures_valides:
        errors.append("🌱 Culture non reconnue")
    
    surface = data.get('surface_ha', 0)
    if surface <= 0:
        errors.append("📐 La surface doit être positive")
    elif surface > 1000:
        errors.append("📐 Surface maximale : 1000 hectares")
    
    pluie = data.get('pluviometrie_mm', -1)
    if pluie < 0:
        errors.append("🌧️ La pluviométrie ne peut pas être négative")
    elif pluie > 3000:
        errors.append("🌧️ Pluviométrie maximale : 3000 mm")
    
    engrais = data.get('engrais_kg', -1)
    if engrais < 0:
        errors.append("🧪 L'engrais ne peut pas être négatif")
    elif engrais > 2000:
        errors.append("🧪 Engrais maximal : 2000 kg/ha")
    
    rendement = data.get('rendement_tonnes', -1)
    if rendement <= 0:
        errors.append("🌾 Le rendement doit être positif")
    elif rendement > 100:
        errors.append("🌾 Rendement maximal : 100 tonnes/ha")
    
    if surface > 0 and rendement > 0:
        production_totale = surface * rendement
        if production_totale > 10000:
            errors.append(f"⚠️ Production totale ({production_totale:.0f} tonnes) semble irréaliste")
    
    return errors

# ---------- RECOMMANDATIONS PERSONNALISÉES ----------
def get_personalized_recommendation(entry):
    recs = []
    bench = CROP_BENCHMARKS.get(entry.type_culture, {})

    # Eau / irrigation
    pluie_min = bench.get('pluie_min', 900)
    pluie_max = bench.get('pluie_max', 1600)
    if entry.pluviometrie_mm < pluie_min:
        manque = pluie_min - entry.pluviometrie_mm
        recs.append(f"💧 Pluviométrie faible pour {entry.type_culture} ({entry.pluviometrie_mm:.0f} mm). Il manque environ {manque:.0f} mm. Prévoir irrigation, paillage et rigoles de rétention d'eau.")
    elif entry.pluviometrie_mm > pluie_max:
        recs.append(f"🌧️ Pluviométrie élevée ({entry.pluviometrie_mm:.0f} mm). Risque d'asphyxie racinaire/maladies: prévoir drainage, billons et éviter les excès d'azote.")
    else:
        recs.append(f"✅ Pluviométrie adaptée à {entry.type_culture} ({entry.pluviometrie_mm:.0f} mm).")

    # Engrais
    eng_min = bench.get('engrais_min', 150)
    eng_max = bench.get('engrais_max', 350)
    if entry.engrais_kg < eng_min:
        recs.append(f"🧪 Engrais insuffisant ({entry.engrais_kg:.0f} kg/ha). Cible recommandée: {eng_min}-{eng_max} kg/ha. Fractionner l'apport (semis + croissance).")
    elif entry.engrais_kg > eng_max:
        recs.append(f"⚠️ Engrais excessif ({entry.engrais_kg:.0f} kg/ha). Réduire vers {eng_min}-{eng_max} kg/ha pour limiter les coûts et la pollution.")
    else:
        recs.append(f"✅ Dose d'engrais adaptée ({entry.engrais_kg:.0f} kg/ha) pour {entry.type_culture}.")

    # Rendement vs référence
    ref = bench.get('rendement_moyen')
    if ref:
        ratio = (entry.rendement_tonnes / ref) * 100
        if ratio < 80:
            recs.append(f"📉 Rendement ({entry.rendement_tonnes:.2f} t/ha) en dessous du potentiel ({ref:.1f} t/ha). Vérifier semences, densité, sarclage et calendrier cultural.")
        elif ratio > 120:
            recs.append(f"📈 Excellent rendement ({entry.rendement_tonnes:.2f} t/ha), au-dessus de la moyenne de référence ({ref:.1f} t/ha). Conservez ces bonnes pratiques.")
        else:
            recs.append(f"👍 Rendement proche de la moyenne de référence ({ref:.1f} t/ha). Une optimisation eau/engrais peut encore l'améliorer.")

    # Finance
    prix = entry.prix_vente_fcfa or bench.get('prix_ref', 0)
    if prix and prix > 0:
        production_kg = entry.surface_ha * entry.rendement_tonnes * 1000
        revenu = production_kg * prix
        recs.append(f"💰 Revenu estimé : {revenu:,.0f} FCFA (prix utilisé: {prix:,.0f} FCFA/kg, production: {production_kg:,.0f} kg).")
        # conseil vente
        recs.append("🛒 Conseil vente: groupez la vente (coopérative), comparez les prix du marché local, et stockez au sec pour vendre au meilleur moment.")

    # Conseil pratique général
    calendar = CULTURAL_CALENDAR.get(entry.type_culture, {})
    if calendar.get('conseils'):
        recs.append(f"🌱 Astuce {entry.type_culture}: {calendar['conseils'][0]}")

    return recs

# ---------- SAUVEGARDE ET EXPORT ----------
def backup_database():
    try:
        backup_dir = 'backups'
        os.makedirs(backup_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file = f"{backup_dir}/agrivision_backup_{timestamp}.db"
        uri = app.config.get('SQLALCHEMY_DATABASE_URI', '')
        if uri.startswith('sqlite:///'):
            db_relative = uri[len('sqlite:///'):]
            db_path = db_relative if os.path.isabs(db_relative) else os.path.join(app.instance_path, db_relative)
        else:
            db_path = 'agrivision.db'
        shutil.copy(db_path, backup_file)
        return True, backup_file
    except:
        return False, None

def export_data_csv():
    try:
        data = AgriData.query.all()
        rows = []
        for d in data:
            prix = d.prix_vente_fcfa or 0
            production_kg = d.surface_ha * d.rendement_tonnes * 1000
            revenu = production_kg * prix if prix > 0 else 0
            rows.append({
                'date': d.date, 'region': d.region, 'culture': d.type_culture,
                'surface_ha': d.surface_ha, 'pluviometrie_mm': d.pluviometrie_mm,
                'engrais_kg': d.engrais_kg, 'rendement_tonnes': d.rendement_tonnes,
                'qualite': d.qualite, 'prix_fcfa_kg': prix,
                'production_kg': round(production_kg, 2),
                'revenu_estime_fcfa': round(revenu, 2)
            })
        df = pd.DataFrame(rows)
        export_dir = 'exports'
        os.makedirs(export_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_file = f"{export_dir}/agrivision_export_{timestamp}.csv"
        df.to_csv(csv_file, index=False, encoding='utf-8')
        return csv_file
    except:
        return None

# ---------- DONNÉES DE DÉMO ----------
def generate_demo_data():
    np.random.seed(42)
    demo_data = []
    cultures = ['Maïs', 'Cacao', 'Banane Plantain', 'Manioc', 'Tomate']
    regions = ['Centre', 'Littoral', 'Ouest', 'Sud', 'Est']
    prix_ref = {'Maïs': 250, 'Cacao': 1500, 'Banane Plantain': 300, 'Manioc': 200, 'Tomate': 500}
    
    for i in range(60):
        culture = np.random.choice(cultures)
        region = np.random.choice(regions)
        surface = np.random.uniform(0.5, 20)
        pluie = np.random.uniform(800, 1800)
        engrais = np.random.uniform(50, 400)
        
        base = {'Maïs': 2.5, 'Cacao': 0.8, 'Banane Plantain': 15, 'Manioc': 12, 'Tomate': 20}.get(culture, 5)
        rendement = base + (pluie - 1000) * 0.002 + (engrais - 200) * 0.01 + np.random.normal(0, base * 0.1)
        rendement = max(base * 0.5, min(rendement, base * 1.8))
        
        qualite = 'Faible' if rendement < base * 0.7 else ('Moyenne' if rendement < base * 1.2 else 'Bonne')
        prix = prix_ref.get(culture, 300)
        
        demo_data.append(AgriData(
            region=region, type_culture=culture,
            surface_ha=round(surface, 2), pluviometrie_mm=round(pluie, 1),
            engrais_kg=round(engrais, 1), rendement_tonnes=round(rendement, 2), 
            qualite=qualite, prix_vente_fcfa=prix
        ))
    return demo_data

# ---------- INITIALISATION BDD ----------
# Flux recommandé: flask db upgrade
# Fallback: création automatique si la table n'existe pas encore (installation neuve)
with app.app_context():
    try:
        inspector = db.inspect(db.engine)
        tables = inspector.get_table_names()
        if 'agri_data' not in tables:
            db.create_all()
            print("📊 Base de données créée (fallback create_all).")
        count = AgriData.query.count()
        print(f"📊 Base de données prête. {count} parcelles existantes.")
        if count == 0 and os.environ.get('SEED_DEMO_DATA', '1') == '1':
            print("🌾 Génération des données agricoles de démonstration...")
            demo = generate_demo_data()
            for d in demo:
                db.session.add(d)
            db.session.commit()
            print(f"✅ {len(demo)} parcelles ajoutées")
    except Exception as e:
        logging.getLogger('agrivision').exception("Erreur d'initialisation de la base: %s", e)
        print(f"⚠️ Erreur d'initialisation de la base: {e}")

# ---------- FONCTION GRAPHIQUE ----------
def create_plot():
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight', dpi=120, facecolor='white')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close()
    return plot_url

# ---------- RECOMMANDATIONS GLOBALES ----------
def generate_recommendations(df):
    recommendations = []
    avg_pluie = df['Pluviométrie (mm)'].mean()
    avg_engrais = df['Engrais (kg/ha)'].mean()
    avg_rendement = df['Rendement (t/ha)'].mean()

    if avg_pluie < 1000:
        recommendations.append({'icon': '💧', 'title': 'Irrigation recommandée', 'desc': f'Pluviométrie moyenne ({avg_pluie:.0f} mm) faible. Action: paillage, arrosage matin/soir, rigoles de captage d’eau.', 'color': 'info'})
    elif avg_pluie > 1800:
        recommendations.append({'icon': '🌧️', 'title': 'Risque d’excès d’eau', 'desc': f'Pluviométrie moyenne ({avg_pluie:.0f} mm) élevée. Action: drainage, billons, surveillance maladies fongiques.', 'color': 'warning'})
    else:
        recommendations.append({'icon': '✅', 'title': 'Pluviométrie satisfaisante', 'desc': f'Pluviométrie moyenne ({avg_pluie:.0f} mm) dans une zone favorable. Maintenir le paillage.', 'color': 'success'})

    if avg_engrais < 200:
        recommendations.append({'icon': '🧪', 'title': 'Augmenter les intrants', 'desc': f'Engrais moyen ({avg_engrais:.0f} kg/ha) bas. Action: viser 200-300 kg/ha selon la culture, en 2 apports.', 'color': 'warning'})
    elif avg_engrais > 500:
        recommendations.append({'icon': '⚠️', 'title': 'Surplus d’engrais', 'desc': f'Engrais moyen ({avg_engrais:.0f} kg/ha) élevé. Action: réduire la dose, faire analyse du sol, privilégier matière organique.', 'color': 'danger'})
    else:
        recommendations.append({'icon': '✅', 'title': 'Gestion d’engrais optimale', 'desc': f'Engrais moyen ({avg_engrais:.0f} kg/ha) correct. Continuer le fractionnement et l’apport de matière organique.', 'color': 'success'})

    best_culture = df.groupby('Culture')['Rendement (t/ha)'].mean().idxmax()
    best_rendement = df.groupby('Culture')['Rendement (t/ha)'].mean().max()
    recommendations.append({'icon': '🏆', 'title': f'Culture star : {best_culture}', 'desc': f'Rendement moyen de {best_rendement:.1f} t/ha. Action: prioriser cette culture sur les parcelles les plus maîtrisées.', 'color': 'success'})

    low = df[df['Rendement (t/ha)'] < avg_rendement * 0.7]
    if len(low) > 0:
        recommendations.append({'icon': '📉', 'title': 'Parcelles à risque', 'desc': f'{len(low)} parcelle(s) sous 70% du rendement moyen. Action: contrôler semences, mauvaises herbes, ravageurs et drainage.', 'color': 'danger'})
    else:
        recommendations.append({'icon': '🌿', 'title': 'Parcelles homogènes', 'desc': 'Peu d’écarts extrêmes observés. Action: standardiser les bonnes pratiques sur toutes les parcelles.', 'color': 'success'})

    recommendations.append({'icon': '📅', 'title': 'Planification culturale', 'desc': 'Consultez le calendrier cultural et la page Conseils pour adapter semis, fertilisation et récolte à chaque culture.', 'color': 'info'})
    return recommendations

# ---------- ANALYSE COMPLÈTE ----------
def generate_full_analysis():
    data = AgriData.query.all()
    
    if len(data) < 10:
        return {'error': 'not_enough_data', 'count': len(data)}
    
    try:
        df_data = []
        for d in data:
            df_data.append({
                'Surface (ha)': d.surface_ha, 'Pluviométrie (mm)': d.pluviometrie_mm,
                'Engrais (kg/ha)': d.engrais_kg, 'Rendement (t/ha)': d.rendement_tonnes,
                'Qualité': d.qualite, 'Culture': d.type_culture, 'Région': d.region,
                'Date': d.date
            })
        df = pd.DataFrame(df_data)
        
        results = {}
        results['count'] = len(df)
        results['cultures'] = df['Culture'].unique().tolist()
        results['regions'] = df['Région'].unique().tolist()
        results['recommendations'] = generate_recommendations(df)
        results['desc'] = df[['Surface (ha)', 'Pluviométrie (mm)', 'Engrais (kg/ha)', 'Rendement (t/ha)']].describe().to_html(classes='table table-striped table-sm', border=0)

        # Finance / indicateurs utiles agriculteur
        prix_map = {k: v.get('prix_ref', 0) for k, v in CROP_BENCHMARKS.items()}
        df_fin = df.copy()
        # récupérer prix depuis la base
        prix_by_row = []
        for d in data:
            prix_by_row.append(d.prix_vente_fcfa or prix_map.get(d.type_culture, 0))
        df_fin['Prix (FCFA/kg)'] = prix_by_row
        df_fin['Production (kg)'] = df_fin['Surface (ha)'] * df_fin['Rendement (t/ha)'] * 1000
        df_fin['Revenu estimé (FCFA)'] = df_fin['Production (kg)'] * df_fin['Prix (FCFA/kg)']
        total_revenu = float(df_fin['Revenu estimé (FCFA)'].sum())
        total_production = float(df_fin['Production (kg)'].sum())
        avg_rendement = float(df_fin['Rendement (t/ha)'].mean())
        best_region = df_fin.groupby('Région')['Rendement (t/ha)'].mean().idxmax()
        low_count = int((df_fin['Rendement (t/ha)'] < avg_rendement * 0.7).sum())
        results['finance'] = {
            'total_revenu': round(total_revenu, 0),
            'total_production_kg': round(total_production, 0),
            'avg_rendement': round(avg_rendement, 2),
            'best_region': best_region,
            'low_count': low_count,
            'avg_revenu_parcelle': round(total_revenu / max(len(df_fin), 1), 0)
        }
        # Actions prioritaires simples
        actions = []
        avg_pluie_val = float(df_fin['Pluviométrie (mm)'].mean())
        if avg_pluie_val < 1000:
            actions.append("Mettre en place l'irrigation/paillage sur les parcelles les plus sèches.")
        if float(df_fin['Engrais (kg/ha)'].mean()) < 200:
            actions.append("Augmenter progressivement la fertilisation (fractionnée) selon la culture.")
        if low_count > 0:
            actions.append(f"Inspecter {low_count} parcelle(s) à faible rendement (semences, sarclage, ravageurs).")
        actions.append("Enregistrer le prix de vente pour chaque parcelle afin de suivre la rentabilité réelle.")
        actions.append("Consulter la page Conseils pour le calendrier, les doses d’engrais et la lutte contre les maladies.")
        results['top_actions'] = actions[:5]
        
        features = ['Surface (ha)', 'Pluviométrie (mm)', 'Engrais (kg/ha)']
        X = df[features].values
        y = df['Rendement (t/ha)'].values
        
        # Module 1 : Régression simple
        try:
            X_simple = df[['Pluviométrie (mm)']].values
            model_simple = LinearRegression()
            model_simple.fit(X_simple, y)
            y_pred = model_simple.predict(X_simple)
            r2_simple = r2_score(y, y_pred)
            
            plt.figure(figsize=(8, 6))
            plt.scatter(X_simple, y, alpha=0.6, c='#2E7D32', edgecolor='white', s=70)
            plt.plot(X_simple, y_pred, color='#FF8F00', linewidth=2, label=f'R²={r2_simple:.3f}')
            plt.xlabel('Pluviométrie (mm/mois)', fontsize=12)
            plt.ylabel('Rendement (tonnes/ha)', fontsize=12)
            plt.title('Module 1 : Régression Simple', fontsize=14)
            plt.legend()
            plt.grid(True, alpha=0.3)
            results['reg_simple_plot'] = create_plot()
            results['reg_simple_eq'] = f"Rendement = {model_simple.intercept_:.2f} + {model_simple.coef_[0]:.4f} × Pluviométrie"
            results['reg_simple_r2'] = round(r2_simple, 3)
        except:
            results['reg_simple_plot'] = ''
            results['reg_simple_eq'] = 'Erreur'
            results['reg_simple_r2'] = 0
        
        # Module 2 : Régression multiple
        try:
            model_multi = LinearRegression()
            model_multi.fit(X, y)
            y_pred_multi = model_multi.predict(X)
            r2_multi = r2_score(y, y_pred_multi)
            
            plt.figure(figsize=(8, 6))
            plt.scatter(y, y_pred_multi, alpha=0.6, c='#1B5E20', edgecolor='white', s=70)
            min_v, max_v = min(y.min(), y_pred_multi.min()), max(y.max(), y_pred_multi.max())
            plt.plot([min_v, max_v], [min_v, max_v], '#FF8F00', linestyle='--', linewidth=2)
            plt.xlabel('Rendement réel (t/ha)', fontsize=12)
            plt.ylabel('Rendement prédit (t/ha)', fontsize=12)
            plt.title(f'Module 2 : Régression Multiple\nR²={r2_multi:.3f}', fontsize=14)
            plt.grid(True, alpha=0.3)
            results['reg_multi_plot'] = create_plot()
            coef = model_multi.coef_
            results['reg_multi_eq'] = f"Rendement = {model_multi.intercept_:.2f} + {coef[0]:.3f}×Surface + {coef[1]:.4f}×Pluie + {coef[2]:.3f}×Engrais"
            results['reg_multi_r2'] = round(r2_multi, 3)
            results['model_coef'] = {'intercept': model_multi.intercept_, 'surface': coef[0], 'pluie': coef[1], 'engrais': coef[2]}
        except:
            results['reg_multi_plot'] = ''
            results['reg_multi_eq'] = 'Erreur'
            results['reg_multi_r2'] = 0
            results['model_coef'] = {'intercept': 2.5, 'surface': 0.1, 'pluie': 0.002, 'engrais': 0.01}
        
        # Standardisation
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df[features + ['Rendement (t/ha)']].values)
        
        # Module 3 : ACP
        try:
            pca = PCA(n_components=2)
            components = pca.fit_transform(X_scaled)
            pca_df = pd.DataFrame(data=components, columns=['PC1', 'PC2'])
            pca_df['Qualité'] = df['Qualité']
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            colors = {'Faible': '#C62828', 'Moyenne': '#F9A825', 'Bonne': '#2E7D32'}
            for qualite in colors:
                idx = pca_df['Qualité'] == qualite
                if idx.any():
                    ax1.scatter(pca_df.loc[idx, 'PC1'], pca_df.loc[idx, 'PC2'], c=colors[qualite], label=qualite, alpha=0.7, edgecolor='white', s=70)
            ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
            ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
            ax1.set_title('Projection ACP des parcelles')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            ax2.bar(range(1, 3), pca.explained_variance_ratio_, color='#2E7D32')
            ax2.plot(range(1, 3), np.cumsum(pca.explained_variance_ratio_), 'ro-', label='Cumul')
            ax2.set_xlabel('Composante Principale')
            ax2.set_ylabel('Variance expliquée')
            ax2.set_title('Variance par composante')
            ax2.legend()
            ax2.set_xticks([1, 2])
            plt.tight_layout()
            results['pca_plot'] = create_plot()
            results['pca_var'] = round(sum(pca.explained_variance_ratio_[:2])*100, 1)
        except:
            results['pca_plot'] = ''
            results['pca_var'] = 0
        
        # Module 4 : Classification
        try:
            le = LabelEncoder()
            y_class = le.fit_transform(df['Qualité'])
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_class, test_size=0.3, random_state=42)
            
            logreg = LogisticRegression(multi_class='ovr', max_iter=1000)
            logreg.fit(X_train, y_train)
            acc_log = accuracy_score(y_test, logreg.predict(X_test))
            
            knn = KNeighborsClassifier(n_neighbors=3)
            knn.fit(X_train, y_train)
            acc_knn = accuracy_score(y_test, knn.predict(X_test))
            
            results['class_sup_log_acc'] = round(acc_log*100, 1)
            results['class_sup_knn_acc'] = round(acc_knn*100, 1)
            results['classes_labels'] = le.classes_.tolist()
        except:
            results['class_sup_log_acc'] = 0
            results['class_sup_knn_acc'] = 0
            results['classes_labels'] = []
        
        # Module 5 : Clustering
        try:
            inertias = []
            K_range = range(1, 8)
            for k in K_range:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans.fit(X_scaled)
                inertias.append(kmeans.inertia_)
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            ax1.plot(K_range, inertias, 'o-', color='#2E7D32', markersize=8)
            ax1.set_xlabel('Nombre de clusters K')
            ax1.set_ylabel('Inertie')
            ax1.set_title('Méthode du Coude')
            ax1.grid(True, alpha=0.3)
            
            kmeans_final = KMeans(n_clusters=3, random_state=42, n_init=10)
            clusters = kmeans_final.fit_predict(X_scaled)
            
            pca_viz = PCA(n_components=2)
            X_viz = pca_viz.fit_transform(X_scaled)
            scatter = ax2.scatter(X_viz[:, 0], X_viz[:, 1], c=clusters, cmap='viridis', edgecolor='k', s=70)
            ax2.set_xlabel('PC1')
            ax2.set_ylabel('PC2')
            ax2.set_title('Clustering K-Means (K=3)')
            plt.colorbar(scatter, ax=ax2, label='Cluster')
            plt.tight_layout()
            results['clustering_plot'] = create_plot()
            
            df_temp = df.copy()
            df_temp['Cluster'] = clusters
            cluster_summary = df_temp.groupby('Cluster')[features + ['Rendement (t/ha)']].mean().round(2)
            results['cluster_table'] = cluster_summary.to_html(classes='table table-sm table-bordered', border=0)
        except:
            results['clustering_plot'] = ''
            results['cluster_table'] = '<p>Erreur</p>'
        
        # Matrice de corrélation
        try:
            plt.figure(figsize=(7, 6))
            corr = df[features + ['Rendement (t/ha)']].corr()
            sns.heatmap(corr, annot=True, cmap='YlGn', center=0, fmt='.2f', square=True)
            plt.title('Matrice de Corrélation', fontsize=14)
            plt.tight_layout()
            results['corr_plot'] = create_plot()
        except:
            results['corr_plot'] = ''
        
        return results
        
    except Exception as e:
        return {'error': 'analysis_failed', 'message': str(e)[:100], 'count': len(data)}

# ---------- GESTIONNAIRES D'ERREURS ----------
@app.errorhandler(404)
def not_found_error(error):
    return render_template('error.html', error_code=404, error_message="Page non trouvée"), 404

@app.errorhandler(500)
def internal_error(error):
    db.session.rollback()
    return render_template('error.html', error_code=500, error_message="Erreur interne"), 500

# ---------- ROUTES PRINCIPALES ----------
@app.route('/')
def index():
    cultures = ['Maïs', 'Cacao', 'Banane Plantain', 'Manioc', 'Tomate', 'Arachide', 'Coton']
    regions = ['Centre', 'Littoral', 'Ouest', 'Sud', 'Est', 'Nord', 'Extrême-Nord', 'Nord-Ouest', 'Sud-Ouest', 'Adamaoua']
    return render_template('index.html', cultures=cultures, regions=regions)

@app.route('/add', methods=['POST'])
def add_entry():
    try:
        data = {
            'type_culture': request.form.get('type_culture', ''),
            'surface_ha': float(request.form.get('surface_ha', 0)),
            'pluviometrie_mm': float(request.form.get('pluviometrie_mm', 0)),
            'engrais_kg': float(request.form.get('engrais_kg', 0)),
            'rendement_tonnes': float(request.form.get('rendement_tonnes', 0)),
            'prix_vente_fcfa': float(request.form.get('prix_vente_fcfa', 0) or 0)
        }
        region = request.form.get('region', 'Centre')
        
        errors = validate_input(data)
        if errors:
            for error in errors:
                flash(error, 'error')
            return redirect(url_for('index'))
        
        qualite = 'Faible' if data['rendement_tonnes'] < 5 else ('Moyenne' if data['rendement_tonnes'] < 12 else 'Bonne')
        
        new_entry = AgriData(
            region=region, type_culture=data['type_culture'],
            surface_ha=data['surface_ha'], pluviometrie_mm=data['pluviometrie_mm'],
            engrais_kg=data['engrais_kg'], rendement_tonnes=data['rendement_tonnes'], 
            qualite=qualite, prix_vente_fcfa=data['prix_vente_fcfa']
        )
        db.session.add(new_entry)
        db.session.commit()
        clear_cache()
        
        flash(f'✅ Parcelle enregistrée ! {data["rendement_tonnes"]} t/ha - Qualité {qualite}', 'success')
        
        # 🆕 Recommandations personnalisées
        personalized_recs = get_personalized_recommendation(new_entry)
        for rec in personalized_recs:
            flash(rec, 'info')
        
    except ValueError:
        flash('❌ Erreur : Veuillez saisir des nombres valides', 'error')
    except Exception as e:
        flash(f'❌ Erreur : {str(e)}', 'error')
    
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    analysis = generate_full_analysis()
    return render_template('dashboard.html', analysis=analysis)

@app.route('/data')
def view_data():
    page = request.args.get('page', 1, type=int)
    per_page = 15
    
    query = AgriData.query
    region_filter = request.args.get('region', '')
    culture_filter = request.args.get('culture', '')
    qualite_filter = request.args.get('qualite', '')
    
    if region_filter:
        query = query.filter(AgriData.region == region_filter)
    if culture_filter:
        query = query.filter(AgriData.type_culture == culture_filter)
    if qualite_filter:
        query = query.filter(AgriData.qualite == qualite_filter)
    
    pagination = query.order_by(AgriData.date.desc()).paginate(page=page, per_page=per_page, error_out=False)
    regions = db.session.query(AgriData.region).distinct().all()
    cultures = db.session.query(AgriData.type_culture).distinct().all()
    
    return render_template('data.html', pagination=pagination, 
                          regions=[r[0] for r in regions], cultures=[c[0] for c in cultures],
                          current_filters={'region': region_filter, 'culture': culture_filter, 'qualite': qualite_filter})

@app.route('/edit/<int:id>', methods=['GET', 'POST'])
def edit_entry(id):
    entry = AgriData.query.get_or_404(id)
    cultures = ['Maïs', 'Cacao', 'Banane Plantain', 'Manioc', 'Tomate', 'Arachide', 'Coton']
    regions = ['Centre', 'Littoral', 'Ouest', 'Sud', 'Est', 'Nord', 'Extrême-Nord', 'Nord-Ouest', 'Sud-Ouest', 'Adamaoua']
    
    if request.method == 'POST':
        try:
            data = {
                'type_culture': request.form.get('type_culture', ''),
                'surface_ha': float(request.form.get('surface_ha', 0)),
                'pluviometrie_mm': float(request.form.get('pluviometrie_mm', 0)),
                'engrais_kg': float(request.form.get('engrais_kg', 0)),
                'rendement_tonnes': float(request.form.get('rendement_tonnes', 0)),
                'prix_vente_fcfa': float(request.form.get('prix_vente_fcfa', 0) or 0)
            }
            errors = validate_input(data)
            if errors:
                for error in errors:
                    flash(error, 'error')
                return render_template('edit.html', entry=entry, cultures=cultures, regions=regions)
            
            entry.region = request.form.get('region', 'Centre')
            entry.type_culture = data['type_culture']
            entry.surface_ha = data['surface_ha']
            entry.pluviometrie_mm = data['pluviometrie_mm']
            entry.engrais_kg = data['engrais_kg']
            entry.rendement_tonnes = data['rendement_tonnes']
            entry.prix_vente_fcfa = data['prix_vente_fcfa']
            entry.qualite = 'Faible' if data['rendement_tonnes'] < 5 else ('Moyenne' if data['rendement_tonnes'] < 12 else 'Bonne')
            
            db.session.commit()
            clear_cache()
            flash(f'✅ Entrée #{id} modifiée !', 'success')
            return redirect(url_for('view_data'))
        except ValueError:
            flash('❌ Erreur : nombres invalides', 'error')
    
    return render_template('edit.html', entry=entry, cultures=cultures, regions=regions)

@app.route('/delete/<int:id>')
def delete_entry(id):
    entry = AgriData.query.get_or_404(id)
    try:
        db.session.delete(entry)
        db.session.commit()
        clear_cache()
        flash(f'✅ Entrée #{id} supprimée !', 'success')
    except Exception as e:
        flash(f'❌ Erreur : {str(e)}', 'error')
    return redirect(url_for('view_data'))

@app.route('/export')
def export():
    csv_file = export_data_csv()
    if csv_file:
        return send_file(csv_file, as_attachment=True, download_name=os.path.basename(csv_file))
    flash('❌ Erreur lors de l\'export', 'error')
    return redirect(url_for('dashboard'))


@app.route('/import', methods=['POST'])
def import_csv():
    file = request.files.get('file')
    if not file or not file.filename:
        flash('❌ Aucun fichier CSV sélectionné.', 'error')
        return redirect(url_for('view_data'))
    if not file.filename.lower().endswith('.csv'):
        flash('❌ Le fichier doit être au format .csv.', 'error')
        return redirect(url_for('view_data'))

    try:
        df = pd.read_csv(file)
        cols = {str(c).strip().lower(): c for c in df.columns}

        def pick(*names):
            for n in names:
                if n in cols:
                    return cols[n]
            return None

        mapping = {
            'region': pick('région', 'region'),
            'type_culture': pick('culture', 'type_culture'),
            'surface_ha': pick('surface (ha)', 'surface_ha', 'surface'),
            'pluviometrie_mm': pick('pluie (mm)', 'pluviometrie_mm', 'pluviometrie', 'pluie'),
            'engrais_kg': pick('engrais (kg)', 'engrais_kg', 'engrais'),
            'rendement_tonnes': pick('rendement (t/ha)', 'rendement_tonnes', 'rendement'),
            'prix_vente_fcfa': pick('prix (fcfa/kg)', 'prix_vente_fcfa', 'prix'),
            'date': pick('date'),
        }
        required = ['region', 'type_culture', 'surface_ha', 'pluviometrie_mm', 'engrais_kg', 'rendement_tonnes']
        missing = [k for k in required if mapping.get(k) is None]
        if missing:
            flash(f"❌ Colonnes manquantes: {', '.join(missing)}", 'error')
            return redirect(url_for('view_data'))

        added, errors = 0, 0
        for _, row in df.iterrows():
            try:
                culture = str(row[mapping['type_culture']]).strip()
                region = str(row[mapping['region']]).strip() or 'Centre'
                surface = float(row[mapping['surface_ha']])
                pluie = float(row[mapping['pluviometrie_mm']])
                engrais = float(row[mapping['engrais_kg']])
                rendement = float(row[mapping['rendement_tonnes']])
                prix = float(row[mapping['prix_vente_fcfa']]) if mapping['prix_vente_fcfa'] and pd.notna(row[mapping['prix_vente_fcfa']]) else 0.0
                date = str(row[mapping['date']]).strip() if mapping['date'] and pd.notna(row[mapping['date']]) else datetime.now().strftime('%Y-%m-%d')
                if not culture or surface <= 0 or pluie <= 0 or engrais < 0 or rendement <= 0:
                    errors += 1
                    continue
                qualite = 'Faible' if rendement < 5 else ('Moyenne' if rendement < 12 else 'Bonne')
                db.session.add(AgriData(
                    date=date, region=region, type_culture=culture, surface_ha=surface,
                    pluviometrie_mm=pluie, engrais_kg=engrais, rendement_tonnes=rendement,
                    qualite=qualite, prix_vente_fcfa=prix
                ))
                added += 1
            except Exception:
                errors += 1

        if added:
            db.session.commit()
            clear_cache()
            log_action('Import CSV', f'{added} importées, {errors} ignorées')
        if added:
            flash(f'✅ {added} parcelle(s) importée(s).' + (f' {errors} ligne(s) ignorée(s).' if errors else ''), 'success')
        else:
            flash('❌ Aucune ligne valide importée. Vérifiez le format du CSV.', 'error')
    except Exception as e:
        db.session.rollback()
        flash(f"❌ Erreur lors de l'import: {str(e)}", 'error')

    return redirect(url_for('view_data'))

@app.route('/backup')
def backup():
    success, backup_file = backup_database()
    if success:
        flash(f'✅ Sauvegarde effectuée', 'success')
    else:
        flash('❌ Erreur lors de la sauvegarde', 'error')
    return redirect(url_for('dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if not ADMIN_PASSWORD:
        flash("✅ L'authentification n'est pas activée (ADMIN_PASSWORD non défini).", 'success')
        return redirect(url_for('index'))
    error = None
    if request.method == 'POST':
        password = request.form.get('password', '')
        if password == ADMIN_PASSWORD:
            session['logged_in'] = True
            flash('✅ Connexion réussie.', 'success')
            nxt = request.args.get('next') or url_for('index')
            return redirect(nxt)
        error = 'Mot de passe incorrect.'
    return render_template('login.html', error=error)


@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    flash('✅ Déconnecté.', 'success')
    return redirect(url_for('index'))


@app.route('/health')
def health_check():
    health = {
        'status': 'OK',
        'database': 'Connectée',
        'records_count': AgriData.query.count(),
        'disk_usage': f"{psutil.disk_usage('/').percent}%" if PSUTIL_AVAILABLE else 'N/A',
        'memory_usage': f"{psutil.virtual_memory().percent}%" if PSUTIL_AVAILABLE else 'N/A',
        'python_version': platform.python_version(),
        'last_backup': 'Aucune'
    }
    backup_dir = 'backups'
    if os.path.exists(backup_dir):
        backups = sorted([f for f in os.listdir(backup_dir) if f.endswith('.db')])
        if backups:
            health['last_backup'] = backups[-1]
    return render_template('health.html', health=health)

@app.route('/about')
def about():
    return render_template('about.html')

# 🆕 CALENDRIER CULTURAL
@app.route('/calendar')
def cultural_calendar():
    culture = request.args.get('culture', '')
    info = CULTURAL_CALENDAR.get(culture, None) if culture else None
    return render_template('calendar.html', calendar=CULTURAL_CALENDAR, selected=culture, info=info)

# 🆕 CONSEILS PRATIQUES POUR AGRICULTEURS
@app.route('/conseils')
def conseils():
    culture = request.args.get('culture', '')
    info = CULTURAL_CALENDAR.get(culture, None) if culture else None
    benchmark = CROP_BENCHMARKS.get(culture, None) if culture else None
    return render_template('conseils.html', calendar=CULTURAL_CALENDAR, benchmarks=CROP_BENCHMARKS,
                           selected=culture, info=info, benchmark=benchmark)

@app.route('/api/advice/<culture>')
def api_advice(culture):
    info = CULTURAL_CALENDAR.get(culture)
    bench = CROP_BENCHMARKS.get(culture)
    if not info:
        return jsonify({'error': 'Culture inconnue'}), 404
    return jsonify({'culture': culture, 'advice': info, 'benchmark': bench})

# 🆕 GRAPHIQUES INTERACTIFS PLOTLY
@app.route('/interactive')
def interactive_plots():
    data = AgriData.query.all()
    if len(data) < 5:
        flash('⚠️ Pas assez de données pour les graphiques interactifs', 'warning')
        return redirect(url_for('dashboard'))
    
    df = pd.DataFrame([{
        'Culture': d.type_culture, 'Région': d.region,
        'Surface (ha)': d.surface_ha, 'Pluviométrie (mm)': d.pluviometrie_mm,
        'Engrais (kg/ha)': d.engrais_kg, 'Rendement (t/ha)': d.rendement_tonnes,
        'Qualité': d.qualite
    } for d in data])
    
    # Graphique 1 : Boxplot rendement par culture
    fig1 = px.box(df, x='Culture', y='Rendement (t/ha)', color='Culture',
                  title='Distribution des rendements par culture')
    plot1 = fig1.to_html(full_html=False)
    
    # Graphique 2 : Surface vs Rendement
    fig2 = px.scatter(df, x='Surface (ha)', y='Rendement (t/ha)', color='Qualité',
                      size='Engrais (kg/ha)', hover_data=['Culture', 'Région'],
                      title='Relation Surface vs Rendement')
    plot2 = fig2.to_html(full_html=False)
    
    # Graphique 3 : Rendement moyen par région
    region_avg = df.groupby('Région')['Rendement (t/ha)'].mean().reset_index()
    fig3 = px.bar(region_avg, x='Région', y='Rendement (t/ha)', color='Région',
                  title='Rendement moyen par région')
    plot3 = fig3.to_html(full_html=False)
    
    return render_template('interactive.html', plot1=plot1, plot2=plot2, plot3=plot3)

# ============================================================
# ROUTES API
# ============================================================

@app.route('/api/region-stats')
def region_stats():
    data = AgriData.query.all()
    if not data:
        return jsonify({'stats': {}})
    df = pd.DataFrame([{'region': d.region, 'rendement': d.rendement_tonnes} for d in data])
    stats = df.groupby('region')['rendement'].mean().round(2).to_dict()
    return jsonify({'stats': stats})

@app.route('/api/culture-stats')
def culture_stats():
    data = AgriData.query.all()
    if not data:
        return jsonify({'stats': {}})
    df = pd.DataFrame([{'culture': d.type_culture, 'rendement': d.rendement_tonnes} for d in data])
    stats = df.groupby('culture')['rendement'].mean().round(2).to_dict()
    return jsonify({'stats': stats})

@app.route('/api/trend')
def trend():
    data = AgriData.query.order_by(AgriData.date).all()
    if not data:
        return jsonify({'dates': [], 'rendements': []})
    df = pd.DataFrame([{'date': d.date, 'rendement': d.rendement_tonnes} for d in data])
    trend = df.groupby('date')['rendement'].mean().round(2)
    return jsonify({'dates': trend.index.tolist(), 'rendements': trend.values.tolist()})

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        surface = float(data.get('surface', 5))
        pluie = float(data.get('pluie', 1200))
        engrais = float(data.get('engrais', 250))
        prix = float(data.get('prix', 0) or 0)

        analysis = generate_full_analysis()
        if analysis and 'model_coef' in analysis:
            coef = analysis['model_coef']
            rendement = coef['intercept'] + coef['surface'] * surface + coef['pluie'] * pluie + coef['engrais'] * engrais
        else:
            rendement = 2.5 + 0.1 * surface + 0.002 * pluie + 0.01 * engrais

        rendement = max(0.5, round(rendement, 2))
        total_tonnes = round(rendement * surface, 2)
        revenu = round(total_tonnes * 1000 * prix, 0) if prix > 0 else None
        return jsonify({'rendement': rendement, 'total': total_tonnes, 'revenu': revenu, 'prix': prix})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/alerts')
def get_alerts():
    data = AgriData.query.all()
    alerts = []
    if data:
        df = pd.DataFrame([{
            'rendement': d.rendement_tonnes, 'pluie': d.pluviometrie_mm,
            'engrais': d.engrais_kg, 'culture': d.type_culture, 'region': d.region
        } for d in data])
        avg_rendement = df['rendement'].mean()
        avg_pluie = df['pluie'].mean()
        avg_engrais = df['engrais'].mean()

        if avg_rendement < 5:
            alerts.append("⚠️ Rendement moyen faible. Action: vérifier semences, sarclage, fertilisation et irrigation.")
        elif avg_rendement > 15:
            alerts.append("🎉 Excellent rendement moyen ! Continuez vos bonnes pratiques et documentez-les.")

        if avg_pluie < 900:
            alerts.append("🌧️ Pluviométrie moyenne faible. Plan d'action: paillage + irrigation + variétés tolérantes à la sécheresse.")
        if avg_pluie > 1800:
            alerts.append("💦 Pluviométrie moyenne très élevée. Risque maladies: améliorer drainage et aération des parcelles.")

        if avg_engrais < 150:
            alerts.append("🧪 Engrais moyen insuffisant. Pensez à fractionner les apports (base + croissance).")
        elif avg_engrais > 450:
            alerts.append("⚠️ Engrais moyen trop élevé. Réduire les doses pour protéger le sol et la marge.")

        # alerte par culture la plus faible
        worst = df.groupby('culture')['rendement'].mean().sort_values().head(1)
        if len(worst) > 0:
            c = worst.index[0]
            v = float(worst.iloc[0])
            bench = CROP_BENCHMARKS.get(c, {}).get('rendement_moyen')
            if bench and v < bench * 0.8:
                alerts.append(f"📌 {c}: rendement moyen ({v:.1f} t/ha) sous la référence ({bench:.1f} t/ha). Voir page Conseils.")

    if not alerts:
        alerts.append("✅ Aucun signal critique détecté. Continuez le suivi régulier des parcelles.")
    return jsonify({'alerts': alerts})

@app.route('/reset-demo')
def reset_demo():
    try:
        count_before = AgriData.query.count()
        AgriData.query.delete()
        db.session.commit()
        demo = generate_demo_data()
        for d in demo:
            db.session.add(d)
        db.session.commit()
        clear_cache()
        flash(f'✅ {count_before} données supprimées, {len(demo)} données de démo recréées !', 'success')
    except Exception as e:
        flash(f'❌ Erreur : {str(e)}', 'error')
    return redirect(url_for('dashboard'))

# ---------- LANCEMENT ----------
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', '0') == '1'
    print("=" * 70)
    print("🌾 AgriVision - Tableau de bord agricole")
    print("=" * 70)
    print(f"📍 Accueil        : http://127.0.0.1:{port}")
    print(f"📊 Dashboard      : http://127.0.0.1:{port}/dashboard")
    print(f"📋 Données        : http://127.0.0.1:{port}/data")
    print(f"💡 Conseils       : http://127.0.0.1:{port}/conseils")
    print(f"📅 Calendrier     : http://127.0.0.1:{port}/calendar")
    print(f"📊 Interactif     : http://127.0.0.1:{port}/interactive")
    print(f"📄 À propos       : http://127.0.0.1:{port}/about")
    print("=" * 70)
    app.run(host='0.0.0.0', port=port, debug=debug)
