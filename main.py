import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, adjusted_rand_score, silhouette_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
#Загрузка данных
data = load_wine()
X, y = data.data, data.target #признаки и метки
target_names = data.target_names
print(f"Датасет Wine: {X.shape[0]} образцов, {X.shape[1]} признаков")
print(f"Классы: {target_names}, распределение: {np.bincount(y)}\n")
#Категоризация (сырые данные)
discretizer_raw = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='uniform') #encode = ordinal - кожирование интервалов числами 0,1,2
X_cat_raw = discretizer_raw.fit_transform(X).astype(int)
#Обучение на сырых категоризованных данных
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X_cat_raw, y, test_size=0.2, random_state=42, stratify=y) #тест 20 и обучение 80
cnb_raw = CategoricalNB() #инициализация наивного байевского классификатора
cnb_raw.fit(X_train_raw, y_train_raw) #обучение
y_pred_raw = cnb_raw.predict(X_test_raw) #предсказание
acc_raw = accuracy_score(y_test_raw, y_pred_raw) #доля правильных ответов
kfold = KFold(n_splits=5, shuffle=True, random_state=42) #кросс-валидация
cv_raw = cross_val_score(cnb_raw, X_cat_raw, y, cv=kfold)

print("Результаты на сырых данных")
print(f"Точность (test): {acc_raw:.4f}")
print(f"5-блочная кросс-валидация: среднее = {cv_raw.mean():.4f}, ст.откл. = {cv_raw.std():.4f}")
print("Отчёт о классификации:")
print(classification_report(y_test_raw, y_pred_raw, target_names=target_names))
print()
#Предобработка (удаление выбросов + нормализация + quantile-дискретизация)
Q1, Q3 = np.percentile(X, 25, axis=0), np.percentile(X, 75, axis=0)
IQR = Q3 - Q1
mask = np.all((X >= Q1 - 1.5*IQR) & (X <= Q3 + 1.5*IQR), axis=1) #предобработка по выбросу данных, выбрасываются образцы у которых хотя бы один признак выходит за границы ((X >= Q1 - 1.5*IQR) и (X <= Q3 + 1.5*IQR)
X_clean, y_clean = X[mask], y[mask]
print(f"Удалено выбросов: {X.shape[0] - X_clean.shape[0]} (осталось {X_clean.shape[0]})")

scaler = StandardScaler() # вычисление среднего и квадратного отклонения
X_scaled = scaler.fit_transform(X_clean)
discretizer_opt = KBinsDiscretizer(n_bins=4, encode='ordinal', strategy='quantile')
X_cat_opt = discretizer_opt.fit_transform(X_scaled).astype(int)
#Обучение на предобработанных данных
X_train_opt, X_test_opt, y_train_opt, y_test_opt = train_test_split(
    X_cat_opt, y_clean, test_size=0.2, random_state=42, stratify=y_clean)
cnb_opt = CategoricalNB()
cnb_opt.fit(X_train_opt, y_train_opt)
y_pred_opt = cnb_opt.predict(X_test_opt)
acc_opt = accuracy_score(y_test_opt, y_pred_opt)
cv_opt = cross_val_score(cnb_opt, X_cat_opt, y_clean, cv=kfold) #повторение как в обучении на сырых данных

print("\nРезультаты на предобработанных данных")
print(f"Точность (test): {acc_opt:.4f}")
print(f"5-блочная кросс-валидация: среднее = {cv_opt.mean():.4f}, ст.откл. = {cv_opt.std():.4f}")
print("Отчёт о классификации:")
print(classification_report(y_test_opt, y_pred_opt, target_names=target_names))
print()
#Сравнительная таблица
results = pd.DataFrame({
    'Данные': ['Сырые', 'Предобработанные'],
    'Точность (split)': [acc_raw, acc_opt],
    'CV среднее': [cv_raw.mean(), cv_opt.mean()],
    'CV ст.откл.': [cv_raw.std(), cv_opt.std()]
})
print("Сравнение моделей:")
print(results.to_string(index=False))
print()
# Матрица ошибок для предобработанных данных
cm = confusion_matrix(y_test_opt, y_pred_opt)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names)
plt.title('Матрица ошибок (предобработанные данные)')
plt.xlabel('Предсказанный класс')
plt.ylabel('Истинный класс')
plt.tight_layout()
plt.show()
# Сравнение кросс-валидационных точностей
plt.figure(figsize=(8,5))
plt.plot(range(1,6), cv_raw, 'o-', label='Сырые данные', color='red')
plt.plot(range(1,6), cv_opt, 's-', label='Предобработанные данные', color='green')
plt.axhline(cv_raw.mean(), color='red', linestyle='--', alpha=0.6, label='Среднее (сырые)')
plt.axhline(cv_opt.mean(), color='green', linestyle='--', alpha=0.6, label='Среднее (предобр.)')
plt.xlabel('Номер фолда')
plt.ylabel('Точность')
plt.title('Сравнение кросс-валидации (5 фолдов)')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
# Кластеризация KMeans с методом локтя
# Метод локтя
inertia = []
K_range = range(1, 11)
for k in K_range:
    kmeans_elbow = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_elbow.fit(X)  # используем исходные непрерывные данные
    inertia.append(kmeans_elbow.inertia_)

plt.figure(figsize=(7,5))
plt.plot(K_range, inertia, 'bo-')
plt.xlabel('Число кластеров k')
plt.ylabel('Инерция (сумма квадратов расстояний)')
plt.title('Метод локтя для выбора k (KMeans)')
plt.xticks(K_range)
plt.grid(alpha=0.3)
plt.show()

#KMeans с оптимальным k = 3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X)
ari = adjusted_rand_score(y, clusters)
sil = silhouette_score(X, clusters)

print("Кластеризация KMeans (k=3)")
print(f"Индекс корректированного ранда (ARI): {ari:.4f}")
print(f"Коэффициент силуэта: {sil:.4f}")
cross_tab = pd.crosstab(y, clusters, colnames=['Кластер'])
print("Таблица сопряжённости (истинный класс vs кластер):")
print(cross_tab)
print()

#Визуализация кластеров с помощью PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.scatter(X_pca[:,0], X_pca[:,1], c=y, cmap='viridis', edgecolor='k', alpha=0.7)
plt.title('Истинные классы')
plt.xlabel('Первая главная компонента')
plt.ylabel('Вторая главная компонента')

plt.subplot(1,2,2)
plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap='viridis', edgecolor='k', alpha=0.7)
plt.title('Кластеры KMeans (k=3)')
plt.xlabel('Первая главная компонента')
plt.ylabel('Вторая главная компонента')

plt.tight_layout()
plt.show()
