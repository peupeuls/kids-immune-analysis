import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler


df = pd.read_excel(" /Users/sofiamorozova/Desktop/kids-immune-analysis/kids-immune-analysis/больные-послеболезни.xlsx", header=0)


print(df.head())
print(f"Размерность данных: {df.shape}")
print(f"Количество после болезни (1): {df['target'].sum()}")
print(f"Количество больных (0): {len(df) - df['target'].sum()}")

X = df.drop('target', axis=1)
y = df['target']

print(f"признаки: {X.shape}")
print(f"целевая переменная: {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print(f"тренировочная выборка: {X_train.shape}")
print(f"тестовая выборка: {X_test.shape}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

lda = LinearDiscriminantAnalysis()
lda.fit(X_scaled, y)

y_pred = lda.predict(X_scaled)
apparent_accuracy = accuracy_score(y, y_pred)

cm = confusion_matrix(y, y_pred)
print("\nМАТРИЦА ОШИБОК:")
print(cm)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Матрица ошибок классификации')
plt.ylabel('Истинные классы')
plt.xlabel('Предсказанные классы')
plt.show()

importance = pd.DataFrame({
    'Признак': X.columns,
    'Коэффициент': lda.coef_[0],
    'Важность': abs(lda.coef_[0])
}).sort_values('Важность', ascending=False)

from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(lda, X_scaled, y, cv=5)
print(f"Перекрестная проверка (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")


top_features = importance.head(5)

print("РЕШАЮЩЕЕ ПРАВИЛО:")
print("SCORE = ", end="")


for i, row in top_features.iterrows():
    coef = row['Коэффициент']
    sign = "+" if coef >= 0 and i > 0 else ""
    print(f"{sign}{coef:.3f}*{row['Признак']}_std ", end="")

print(f"+ {lda.intercept_[0]:.3f}")
 

print("\nКОЭФФИЦИЕНТЫ:")
for i, row in top_features.iterrows():
    print(f"{row['Признак']}: {row['Коэффициент']:.3f}")
print(f"Константа: {lda.intercept_[0]:.3f}")



import numpy as np
from scipy.stats import f

print("\n\n===== ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ КАЧЕСТВА LDA =====")


X_used = X_scaled
y_used = y.values

classes = np.unique(y_used)
n, p = X_used.shape
g = len(classes)


overall_mean = np.mean(X_used, axis=0)

W = np.zeros((p, p))
B = np.zeros((p, p))

for c in classes:
    Xc = X_used[y_used == c]
    mean_c = np.mean(Xc, axis=0)
    W += (Xc - mean_c).T @ (Xc - mean_c)   # внутриклассовая
    nc = Xc.shape[0]
    diff = (mean_c - overall_mean).reshape(-1, 1)
    B += nc * (diff @ diff.T)              # межклассовая


lambda_wilks = np.linalg.det(W) / np.linalg.det(W + B)
print(f"\nWilks’ λ = {lambda_wilks:.6f}")

df1 = p * (g - 1)
df2 = n - 1 - (p + g) / 2

chi2 = - (n - 1 - (p + g) / 2) * np.log(lambda_wilks)
F_stat = (chi2 / df1) / (1 + 2*(df1 - df2)/(df2*(df1 + 2)))
p_value = 1 - f.cdf(F_stat, df1, df2)

print(f"F-статистика = {F_stat:.4f}")
print(f"Степени свободы: df1={df1:.1f}, df2={df2:.1f}")
print(f"p-value = {p_value:.6f}")

if p_value < 0.05:
    print("➡ Модель LDA статистически значима (классы различимы).")
else:
    print("➡ Модель LDA НЕ показывает статистически значимых различий.")

lda_proj = lda.transform(X_used)

def entropy_component(v):
    hist, _ = np.histogram(v, bins=30, density=True)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log(hist))

entropies = [entropy_component(lda_proj[:, i]) for i in range(lda_proj.shape[1])]
print("\nЭНТРОПИЯ LDA-КОМПОНЕНТ:")
for i, e in enumerate(entropies, 1):
    print(f"Компонента {i}: энтропия = {e:.4f}")

print("\nИнтерпретация:")
print("ЧЕМ НИЖЕ энтропия – тем более структурированно разделяются классы в этой компоненте.")
print("Высокая энтропия – перемешивание и слабое разделение.")