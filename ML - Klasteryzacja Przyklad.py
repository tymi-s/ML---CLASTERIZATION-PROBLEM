import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 350)

X = pd.read_csv('wzrost_waga_klasteryzacja.csv')

print(X.head())

X = X.dropna()
Y_wykres = X['wzrost_cm']
X_wykres = X['waga_kg']
print(X_wykres.head())

plt.scatter(X_wykres, Y_wykres,color='red')
plt.legend(['waga_kg','wzrost_cm'])
plt.title('Rozmieszczenie danych w przestrzeni')
plt.xlabel('waga_kg')
plt.ylabel('wzrost_cm')
plt.show()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("==================================================== K MEANS=================================================")

model1 = KMeans(n_clusters=2, random_state=0)
model1.fit(X_scaled)
labels = model1.predict(X_scaled)
plt.scatter(X['waga_kg'],X['wzrost_cm'],c=labels)
plt.title('K-Means Clustering')
plt.legend(['waga_kg','wzrost_cm'])
plt.xlabel('waga_kg')
plt.ylabel('wzrost_cm')
plt.show()

print("Wyniki silhoute_score dla KMeans: \n",silhouette_score(X_scaled,labels))



print("==================================================== K MEANS=================================================")

model2 = DBSCAN(eps=0.5, min_samples = 5)
model2.fit(X_scaled)
labels2 = model2.labels_
plt.scatter(X['waga_kg'],X['wzrost_cm'],c=labels2)
plt.title('DBSCAN Clustering')
plt.legend(['waga_kg','wzrost_cm'])
plt.xlabel('waga_kg')
plt.ylabel('wzrost_cm')
plt.show()

print("Wynik Silhoute_Score dla DBSCAN: \n",silhouette_score(X_scaled,labels2))


