"""Etapa 4: segmentação por RFM (regras de quantis) e por K-Means, comparadas."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from features import rfm
from limpeza import carregar_limpo

CORTE = "2026-06-30"
SAIDA = Path(__file__).resolve().parent.parent / "resultados"
SAIDA.mkdir(exist_ok=True)

clientes, pedidos, _ = carregar_limpo()
df = rfm(pedidos, CORTE)
print("clientes ativos (12m antes de", CORTE, "):", len(df))
print(df.describe().round(1).to_string())

# ---------- A) RFM por quantis ----------
def quintil(s, ascendente=True):
    r = s.rank(method="first", ascending=ascendente)
    return pd.qcut(r, 5, labels=[1, 2, 3, 4, 5]).astype(int)

df["R"] = quintil(df.recencia, ascendente=False)  # menos dias = nota maior
df["F"] = quintil(df.frequencia)
df["M"] = quintil(df.valor)

def nome_rfm(l):
    if l.R >= 4 and l.F >= 4:
        return "Campeões"
    if l.R >= 3 and l.F >= 3:
        return "Leais"
    if l.R >= 4 and l.F <= 2:
        return "Novos / promissores"
    if l.R <= 2 and l.F >= 4:
        return "Em risco (eram bons)"
    if l.R <= 2:
        return "Adormecidos"
    return "Compra única, sem retorno recente"

df["seg_rfm"] = df.apply(nome_rfm, axis=1)

# ---------- B) K-Means ----------
X = StandardScaler().fit_transform(np.log1p(df[["recencia", "frequencia", "valor"]]))
print("\n--- escolha do k (silhueta e estabilidade) ---")
rng = np.random.default_rng(7)
res = []
for k in range(2, 9):
    km = KMeans(k, n_init=10, random_state=7).fit(X)
    sil = silhouette_score(X, km.labels_, sample_size=3000, random_state=7)
    # estabilidade: ajusta em 2 subamostras de 70% e compara os rótulos no conjunto todo
    aris = []
    for _ in range(5):
        a = KMeans(k, n_init=5, random_state=int(rng.integers(1e6))).fit(X[rng.random(len(X)) < 0.7])
        b = KMeans(k, n_init=5, random_state=int(rng.integers(1e6))).fit(X[rng.random(len(X)) < 0.7])
        aris.append(adjusted_rand_score(a.predict(X), b.predict(X)))
    res.append((k, sil, np.mean(aris)))
    print(f"k={k}: silhueta={sil:.3f}  estabilidade(ARI)={np.mean(aris):.3f}  inércia={km.inertia_:.0f}")

K = 4
km = KMeans(K, n_init=20, random_state=7).fit(X)
df["cluster"] = km.labels_

print(f"\n--- perfil dos clusters (k={K}) ---")
perfil = df.groupby("cluster").agg(n=("recencia", "size"), recencia=("recencia", "median"),
                                   frequencia=("frequencia", "median"), valor=("valor", "median")).round(1)
print(perfil.to_string())
print("\n--- perfil dos segmentos RFM ---")
print(df.groupby("seg_rfm").agg(n=("recencia", "size"), recencia=("recencia", "median"),
                                frequencia=("frequencia", "median"), valor=("valor", "median")).round(1).to_string())
print("\nconcordância RFM x K-Means (ARI):", round(adjusted_rand_score(df.seg_rfm, df.cluster), 3))
print(pd.crosstab(df.seg_rfm, df.cluster).to_string())

df.to_csv(SAIDA / "segmentos.csv")
pd.DataFrame(res, columns=["k", "silhueta", "estabilidade_ari"]).to_csv(SAIDA / "kmeans_selecao_k.csv", index=False)
