from flask import Flask, render_template, request, redirect, session
import pandas as pd
import numpy as np
import sqlite3
import uuid

app = Flask(__name__)
app.secret_key = 'key_2024'
DB_PATH = 'reviews.db'

models = None
best_model = None

def init_models():
    global models, best_model
    
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT user_id, product, rating FROM user_interactions", conn)
    conn.close()
    
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    
    df_text = pd.read_csv('flipkart_product.csv', encoding='latin-1')
    df_text.columns = ['product', 'price', 'rating', 'review', 'summary']
    df_text = df_text[df_text['review'].notna() & df_text['rating'].notna()].copy()
    df_text['rating'] = pd.to_numeric(df_text['rating'], errors='coerce')
    df_text = df_text[df_text['rating'].notna()].copy()
    df_text['rating'] = df_text['rating'].astype(int)
    df_text['text'] = df_text['summary'].fillna('') + ' ' + df_text['review'].fillna('')
    df_text['sentiment'] = df_text['rating'].apply(lambda x: 1 if x >= 4 else (0 if x <= 2 else None))
    df_binary = df_text[df_text['sentiment'].notna()].sample(n=min(20000, len(df_text)), random_state=42)
    
    X = df_binary['text'].values
    y = df_binary['sentiment'].values.astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    }
    try:
        from xgboost import XGBClassifier
        models['XGBoost'] = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    except:
        pass
    
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
    
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test_vec)
        results.append({'Model': name, 'Accuracy': accuracy_score(y_test, y_pred), 'F1': f1_score(y_test, y_pred, average='weighted')})
    
    best_model_name = max(results, key=lambda x: x['F1'])['Model']
    best_model = models[best_model_name]
    best_model.vectorizer = vectorizer
    
    return best_model

def predict(text):
    if best_model is None:
        init_models()
    vec = best_model.vectorizer
    X = vec.transform([text])
    p = best_model.predict(X)[0]
    proba = best_model.predict_proba(X)[0]
    return "positive" if p == 1 else "negative", proba[int(p)], proba[0], proba[1]

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def get_stats():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM user_interactions")
    total = cur.fetchone()[0]
    cur.execute("SELECT AVG(rating) FROM user_interactions")
    avg = round(cur.fetchone()[0] or 0, 2)
    cur.execute("SELECT COUNT(DISTINCT user_id) FROM user_interactions")
    users = cur.fetchone()[0]
    cur.execute("SELECT COUNT(DISTINCT product) FROM user_interactions")
    products = cur.fetchone()[0]
    cur.execute("""
        SELECT product, AVG(rating) as ar, COUNT(*) as rc,
               SUM(CASE WHEN rating >= 4 THEN 1 ELSE 0 END) as pos
        FROM user_interactions GROUP BY product ORDER BY rc DESC
    """)
    prod_stats = cur.fetchall()
    conn.close()
    return {'total': total, 'avg': avg, 'users': users, 'products': products, 'prod_stats': list(prod_stats)}

def get_recs(user_id, n=5):
    conn = get_db()
    data = conn.execute("SELECT user_id, product, rating FROM user_interactions").fetchall()
    conn.close()
    if not data:
        return []
    
    user_dict = {}
    for r in data:
        uid = str(r['user_id'])
        if uid not in user_dict:
            user_dict[uid] = {}
        user_dict[uid][r['product']] = r['rating']
    
    all_prod = list(set(p for u in user_dict.values() for p in u))
    uid = str(user_id)
    
    if uid not in user_dict:
        pop = {}
        for u in user_dict.values():
            for p, r in u.items():
                pop[p] = pop.get(p, []) + [r]
        return sorted(pop, key=lambda x: np.mean(pop[x]), reverse=True)[:n]
    
    vec = np.array([user_dict[uid].get(p, 0) for p in all_prod])
    sims = []
    for u, prods in user_dict.items():
        if u != uid:
            v = np.array([prods.get(p, 0) for p in all_prod])
            n1, n2 = np.linalg.norm(vec), np.linalg.norm(v)
            if n1 > 0 and n2 > 0:
                sims.append((u, np.dot(vec, v) / (n1 * n2), prods))
    
    recs = {}
    for _, s, prods in sorted(sims, key=lambda x: x[1], reverse=True)[:10]:
        for p, r in prods.items():
            if p not in user_dict[uid]:
                recs[p] = recs.get(p, []) + [r * s]
    if not recs:
        return list(user_dict[uid].keys())[:n]
    return sorted(recs, key=lambda x: np.mean(recs[x]), reverse=True)[:n]

@app.route('/')
def index():
    if 'uid' not in session:
        session['uid'] = str(uuid.uuid4())
    
    stats = get_stats()
    recs = get_recs(session['uid'], 5)
    
    conn = get_db()
    hist = conn.execute("SELECT product, rating FROM user_interactions WHERE user_id = ? ORDER BY timestamp DESC LIMIT 10", (session['uid'],)).fetchall()
    conn.close()
    
    pred = session.pop('pred', None)
    
    return render_template('index.html', 
                         uid=session['uid'][:8],
                         stats=stats,
                         recs=recs,
                         hist=list(hist),
                         pred=pred)

@app.route('/predict', methods=['POST'])
def do_predict():
    text = request.form.get('text', '')
    if text:
        label, conf, neg_prob, pos_prob = predict(text)
        session['pred'] = {'label': label.upper(), 'conf': f"{conf:.1%}", 'neg': f"{neg_prob:.1%}", 'pos': f"{pos_prob:.1%}"}
        session['pred_text'] = text
    return redirect('/')

@app.route('/add', methods=['POST'])
def do_add():
    product = request.form.get('product', '')
    rating = request.form.get('rating', 3)
    if product:
        conn = get_db()
        conn.execute("INSERT OR REPLACE INTO user_interactions (user_id, product, rating, timestamp) VALUES (?, ?, ?, datetime('now'))", (session['uid'], product, int(rating)))
        conn.commit()
        conn.close()
    return redirect('/')

@app.route('/stats')
def stats_page():
    return render_template('stats.html', stats=get_stats())

if __name__ == '__main__':
    print("ML система анализа отзывов")
    print("Веб-интерфейс: http://127.0.0.1:5000")
    print("Загрузка моделей...")
    init_models()
    print("Модели загружены")
    app.run(debug=True, port=5000)