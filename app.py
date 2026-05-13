import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import sqlite3
import pickle

print("ML система анализа отзывов Flipkart")

df_original = pd.read_csv('flipkart_product.csv', encoding='latin-1')
df = df_original.copy()
df.columns = ['product', 'price', 'rating', 'review', 'summary']
df = df[df['review'].notna() & df['rating'].notna()].copy()
df['rating'] = pd.to_numeric(df['rating'], errors='coerce').dropna().astype(int)
df = df[df['rating'].notna()].copy()
df['rating'] = df['rating'].astype(int)
df['text'] = df['summary'].fillna('') + ' ' + df['review'].fillna('')
df['sentiment'] = df['rating'].apply(lambda x: 1 if x >= 4 else (0 if x <= 2 else None))
df['user_id'] = np.random.randint(1, 5001, size=len(df))
df['date'] = [datetime.now() - timedelta(days=np.random.randint(0, 181)) for _ in range(len(df))]

print(f"Загружено записей: {len(df)}")
pos = len(df[df['sentiment']==1])
neg = len(df[df['sentiment']==0])
neu = len(df[df['sentiment'].isna()])
print(f"Позитивных (4-5): {pos}, Негативных (1-2): {neg}, Нейтральных (3): {neu}")

print("\nСОЗДАНИЕ БАЗЫ ДАННЫХ")

conn = sqlite3.connect('reviews.db')
cursor = conn.cursor()
cursor.execute('''CREATE TABLE IF NOT EXISTS reviews (id INTEGER PRIMARY KEY, user_id TEXT, product TEXT, rating INTEGER, review_text TEXT, sentiment INTEGER, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
cursor.execute('''CREATE TABLE IF NOT EXISTS user_interactions (id INTEGER PRIMARY KEY, user_id TEXT, product TEXT, rating INTEGER, timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP, UNIQUE(user_id, product))''')
for _, row in df.iterrows():
    cursor.execute('''INSERT OR IGNORE INTO user_interactions (user_id, product, rating) VALUES (?, ?, ?)''', (str(row['user_id']), row['product'], int(row['rating'])))
conn.commit()
conn.close()
print("База данных создана: reviews.db")

print("\nКЛАССИФИКАЦИЯ ТОНАЛЬНОСТИ")

df_binary = df[df['sentiment'].notna()].sample(n=min(20000, len(df)), random_state=42)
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

results = []
print("\nОбучение моделей")
for name, model in models.items():
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    results.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1})

print("\nСравнение моделей:")
print(f"{'Модель':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
for r in results:
    print(f"{r['Model']:<25} {r['Accuracy']:<12.4f} {r['Precision']:<12.4f} {r['Recall']:<12.4f} {r['F1']:<12.4f}")

best_model_name = max(results, key=lambda x: x['F1'])['Model']
best_model = models[best_model_name]
print(f"\nЛучшая модель: {best_model_name}")

def predict_sentiment(text):
    X_new = vectorizer.transform([text])
    pred = best_model.predict(X_new)[0]
    proba = best_model.predict_proba(X_new)[0][int(pred)]
    return "positive" if pred == 1 else "negative", proba

print("\nПримеры предсказаний:")
test_phrases = [
    "This product is amazing! Highly recommend it.",
    "Terrible quality, complete waste of money.",
    "It's okay, nothing special."
]
for phrase in test_phrases:
    label, conf = predict_sentiment(phrase)
    print(f'  "{phrase[:40]}..." -> {label} ({conf:.1%})')

print("\nЗАЩИТА ПЕРСОНАЛЬНЫХ ДАННЫХ")
print("Маскирование данных:")
def mask_user_id(uid):
    s = str(uid)
    return s[:2] + "***" + s[-2:]
print(f"  user_12345 -> {mask_user_id('user_12345')}")

print("\nПРОГНОЗИРОВАНИЕ КОЛИЧЕСТВА ОТЗЫВОВ")

df_ts = df.copy()
daily_counts = df_ts.groupby(df_ts['date'].dt.date).size().reset_index(name='count')
daily_counts.columns = ['date', 'count']
daily_counts['date'] = pd.to_datetime(daily_counts['date'])
daily_counts = daily_counts.sort_values('date')
for lag in [1, 2, 3, 7]:
    daily_counts[f'lag_{lag}'] = daily_counts['count'].shift(lag)
daily_counts['day_of_week'] = daily_counts['date'].dt.dayofweek
daily_counts = daily_counts.dropna()

if len(daily_counts) >= 14:
    feature_cols = ['day_of_week', 'lag_1', 'lag_2', 'lag_3', 'lag_7']
    train_size = len(daily_counts) - 7
    ts_model = LinearRegression()
    ts_model.fit(daily_counts[feature_cols].iloc[:train_size], daily_counts['count'].iloc[:train_size])
    predictions = ts_model.predict(daily_counts[feature_cols].iloc[train_size:])
    print(f"\nПрогноз на 7 дней:")
    for i in range(7):
        print(f"  День {i+1}: Факт={int(daily_counts['count'].iloc[-7+i])} | Прогноз={int(predictions[i])}")

print("\nРЕКОМЕНДАТЕЛЬНАЯ СИСТЕМА")

conn = sqlite3.connect('reviews.db')
ratings_df = pd.read_sql_query("SELECT user_id, product, rating FROM user_interactions", conn)
conn.close()

user_product_matrix = ratings_df.pivot_table(index='user_id', columns='product', values='rating', fill_value=0)
user_similarity = cosine_similarity(user_product_matrix)
user_sim_df = pd.DataFrame(user_similarity, index=user_product_matrix.index, columns=user_product_matrix.index)

def get_user_recommendations(user_id, top_n=5):
    if user_id not in user_product_matrix.index:
        return list(ratings_df.groupby('product')['rating'].mean().sort_values(ascending=False).head(top_n).index)
    user_ratings = user_product_matrix.loc[user_id]
    similar_users = user_sim_df[user_id].sort_values(ascending=False).iloc[1:11]
    recommendations = {}
    for sim_user, sim_score in similar_users.items():
        sim_user_ratings = user_product_matrix.loc[sim_user]
        for product, rating in sim_user_ratings.items():
            if user_ratings.get(product, 0) == 0:
                if product not in recommendations:
                    recommendations[product] = []
                recommendations[product].append(rating * sim_score)
    if not recommendations:
        return list(ratings_df.groupby('product')['rating'].mean().sort_values(ascending=False).head(top_n).index)
    avg_rec = {prod: np.mean(scores) for prod, scores in recommendations.items()}
    return [prod for prod, _ in sorted(avg_rec.items(), key=lambda x: x[1], reverse=True)[:top_n]]

print("\nПримеры рекомендаций:")
for user in list(user_product_matrix.index[:3]):
    recs = get_user_recommendations(user, 3)
    print(f"\n  Пользователь {user}:")
    for r in recs:
        print(f"    - {r[:50]}...")

print("\nСТАТИСТИКА")

product_stats = df_binary.groupby('product').agg({'sentiment': ['sum', 'count']}).reset_index()
product_stats.columns = ['product', 'positive', 'total']
product_stats['positive_rate'] = product_stats['positive'] / product_stats['total']
top_positive = product_stats.sort_values('positive_rate', ascending=False).head(10)

print("\nТоп-10 товаров по доле позитивных отзывов:")
for i, row in top_positive.iterrows():
    print(f"  {row['product'][:45]}... - {row['positive_rate']:.1%}")

neg_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
neg_text = ' '.join(df_binary[df_binary['sentiment'] == 0]['text'].values)
neg_X = neg_vectorizer.fit_transform([neg_text])
words = dict(zip(neg_vectorizer.get_feature_names_out(), neg_X.toarray()[0]))
stopwords = {'product', 'good', 'quality', 'use', 'used', 'like', 'one', 'would', 'get', 'got', 'don'}
negative_words = [(w, s) for w, s in sorted(words.items(), key=lambda x: x[1], reverse=True) if w.lower() not in stopwords][:5]

print("\nТоп-5 слов в негативных отзывах:")
for word, score in negative_words:
    print(f"  '{word}' - score: {score:.2f}")

print("\nГЕНЕРАЦИЯ ОТЧЕТА")

fig = plt.figure(figsize=(20, 24))

ax1 = fig.add_subplot(4, 3, 1)
ax1.bar(df['rating'].value_counts().sort_index().index, df['rating'].value_counts().sort_index().values, color=['#ff6b6b', '#ffa07a', '#ffd93d', '#6bcf6b', '#4ecdc4'])
ax1.set_title('Rating Distribution')
ax1.set_xlabel('Rating')
ax1.set_ylabel('Count')

ax2 = fig.add_subplot(4, 3, 2)
ax2.plot(daily_counts['date'], daily_counts['count'])
ax2.set_title('Reviews per Day')
ax2.tick_params(axis='x', rotation=45)

ax3 = fig.add_subplot(4, 3, 3)
if len(daily_counts) >= 7:
    ax3.bar(range(7), daily_counts['count'].iloc[-7:].values, alpha=0.6, label='Actual', width=0.4)
    ax3.bar([x+0.4 for x in range(7)], predictions, alpha=0.6, label='Forecast', width=0.4)
    ax3.legend()
    ax3.set_title('Forecast vs Actual')

ax4 = fig.add_subplot(4, 3, 4)
cm = confusion_matrix(y_test, best_model.predict(X_test_vec))
ax4.imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2):
        ax4.text(j, i, cm[i, j], ha='center', va='center', fontsize=16)
ax4.set_title(f'Confusion Matrix ({best_model_name})')
ax4.set_xticks([0, 1])
ax4.set_yticks([0, 1])
ax4.set_xticklabels(['Negative', 'Positive'])
ax4.set_yticklabels(['Negative', 'Positive'])

ax5 = fig.add_subplot(4, 3, 5)
top_prod = df['product'].value_counts().head(10)
ax5.barh(range(len(top_prod)), top_prod.values)
ax5.set_yticks(range(len(top_prod)))
ax5.set_yticklabels([p[:30] for p in top_prod.index], fontsize=8)
ax5.set_title('Top 10 Products')
ax5.invert_yaxis()

ax6 = fig.add_subplot(4, 3, 6)
sent_counts = df_binary['sentiment'].value_counts()
ax6.pie(sent_counts.values, labels=['Positive' if i==1 else 'Negative' for i in sent_counts.index], colors=['lightgreen', 'coral'], autopct='%1.1f%%')
ax6.set_title('Sentiment Distribution')

ax7 = fig.add_subplot(4, 3, 7)
ax7.barh(range(len(top_positive)), top_positive['positive_rate'].values)
ax7.set_yticks(range(len(top_positive)))
ax7.set_yticklabels([p[:35] for p in top_positive['product']], fontsize=8)
ax7.set_title('Top Products by Positive Rate')
ax7.invert_yaxis()

ax8 = fig.add_subplot(4, 3, 8)
words_list = [w for w, _ in negative_words]
scores_list = [s for _, s in negative_words]
ax8.barh(range(len(words_list)), scores_list)
ax8.set_yticks(range(len(words_list)))
ax8.set_yticklabels(words_list)
ax8.set_title('Top Words in Negative Reviews')
ax8.invert_yaxis()

ax9 = fig.add_subplot(4, 3, 9)
results_df = pd.DataFrame(results)
results_df.set_index('Model')[['Accuracy', 'Precision', 'Recall', 'F1']].plot(kind='bar', ax=ax9)
ax9.set_title('Model Comparison')
ax9.set_ylabel('Score')
ax9.tick_params(axis='x', rotation=0)
ax9.set_ylim(0, 1.1)

ax10 = fig.add_subplot(4, 3, 10)
neg_wc = WordCloud(width=400, height=200, background_color='white', colormap='Reds', max_words=50).generate(neg_text)
ax10.imshow(neg_wc)
ax10.axis('off')
ax10.set_title('Word Cloud (Negative)')

ax11 = fig.add_subplot(4, 3, 11)
pos_text = ' '.join(df_binary[df_binary['sentiment'] == 1]['text'].values[:5000])
pos_wc = WordCloud(width=400, height=200, background_color='white', colormap='Greens', max_words=50).generate(pos_text)
ax11.imshow(pos_wc)
ax11.axis('off')
ax11.set_title('Word Cloud (Positive)')

ax12 = fig.add_subplot(4, 3, 12)
prod_stats = df.groupby('product').agg({'rating': 'mean', 'user_id': 'count'}).reset_index()
prod_stats.columns = ['product', 'avg_rating', 'review_count']
prod_stats = prod_stats.sort_values('review_count', ascending=False).head(10)
ax12.scatter(prod_stats['review_count'], prod_stats['avg_rating'], s=100, alpha=0.6, c='purple')
ax12.set_title('Reviews vs Avg Rating')
ax12.set_xlabel('Review Count')
ax12.set_ylabel('Avg Rating')

plt.suptitle('Flipkart Reviews Analysis', fontsize=20, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('student_report.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

print("\nОтчет сохранен: student_report.png")

print("\nРЕЗУЛЬТАТЫ:")
print(f"Датасет: Flipkart ({len(df)} записей)")
print(f"Классификация: {len(models)} модели")
print(f"Лучшая модель: {best_model_name}")
print(f"База данных: reviews.db")
print(f"Отчет: student_report.png")
print("\nДля запуска веб-интерфейса: python flask_app.py")