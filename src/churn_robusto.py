"""Etapa 5b: avaliação em vários cortes de teste (rolling origin) + intervalo de confiança por bootstrap.

Para cada corte de teste T, o treino empilha cortes mensais cujo rótulo (120 dias à frente) termina
ANTES de T: nada do futuro do teste entra no treino. Um cliente aparece uma vez por corte (empilhado).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pathlib import Path

from dataset_churn import montar_dataset
from features import JANELA_CHURN
from limpeza import carregar_limpo

TESTES = ["2026-03-31", "2026-05-31", "2026-07-31"]
PRIMEIRO_CORTE = pd.Timestamp("2024-12-31")  # primeiro corte com 12 meses completos de histórico
N_BOOT = 500
SAIDA = Path(__file__).resolve().parent.parent / "resultados"

clientes, pedidos, _ = carregar_limpo()
pedidos = pedidos.sort_values(["cliente_id", "data_pedido"])
cache = {}


def ds(c):
    c = pd.Timestamp(c)
    if c not in cache:
        cache[c] = montar_dataset(pedidos, clientes, c)
    return cache[c]


def pontos(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


rng = np.random.default_rng(7)
linhas = []
for T in TESTES:
    T = pd.Timestamp(T)
    cortes_treino = pd.date_range(PRIMEIRO_CORTE, T - pd.Timedelta(days=JANELA_CHURN), freq="ME")
    parts = [ds(c) for c in cortes_treino]
    Xtr = pd.concat([x for x, _ in parts]).fillna(0.0)
    ytr = pd.concat([y for _, y in parts])
    Xte, yte = ds(T)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)).fit(Xtr, ytr)
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250,
                                        l2_regularization=1.0, random_state=7).fit(Xtr, ytr)
    P = {"regra: só recência": Xte.recencia.values.astype(float),
         "regressão logística": lr.predict_proba(Xte)[:, 1],
         "gradient boosting": gb.predict_proba(Xte)[:, 1]}
    y = yte.values
    # bootstrap por cliente, o mesmo sorteio para os 3 modelos (permite comparar diferenças pareadas)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    boot = {m: np.array([pontos(y[i], p[i]) for i in idx]) for m, p in P.items()}
    print(f"\nteste {T.date()} | treino: {len(cortes_treino)} cortes, {len(Xtr)} linhas | n_teste={len(y)} churn={y.mean():.1%}")
    for m, p in P.items():
        auc, pr = pontos(y, p)
        a, b = np.percentile(boot[m][:, 0], [2.5, 97.5]), np.percentile(boot[m][:, 1], [2.5, 97.5])
        print(f"  {m:22s} AUC {auc:.3f} [{a[0]:.3f}-{a[1]:.3f}]  PR-AUC {pr:.3f} [{b[0]:.3f}-{b[1]:.3f}]")
        linhas.append(dict(corte_teste=T.date(), modelo=m, n=len(y), churn=y.mean(), auc=auc, auc_lo=a[0], auc_hi=a[1],
                           pr_auc=pr, pr_lo=b[0], pr_hi=b[1]))
    for a_, b_ in [("gradient boosting", "regra: só recência"), ("gradient boosting", "regressão logística")]:
        d = boot[a_][:, 0] - boot[b_][:, 0]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  ganho de AUC {a_} - {b_}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")

pd.DataFrame(linhas).to_csv(SAIDA / "churn_robustez.csv", index=False)
