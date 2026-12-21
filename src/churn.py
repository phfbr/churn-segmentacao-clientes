"""Etapa 5: previsão de churn (sem compra nos 120 dias após o corte), com validação temporal."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import JANELA_ATIVO, JANELA_CHURN, rfm
from limpeza import carregar_limpo

CORTE_TREINO, CORTE_TESTE = "2025-12-31", "2026-06-30"
SAIDA = Path(__file__).resolve().parent.parent / "resultados"
SAIDA.mkdir(exist_ok=True)
clientes, pedidos, _ = carregar_limpo()
pedidos = pedidos.sort_values(["cliente_id", "data_pedido"])


from dataset_churn import montar_dataset


def montar(corte):
    return montar_dataset(pedidos, clientes, corte)



Xtr, ytr = montar(CORTE_TREINO)
Xte, yte = montar(CORTE_TESTE)
Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
print(f"treino {CORTE_TREINO}: n={len(Xtr)} churn={ytr.mean():.1%} | teste {CORTE_TESTE}: n={len(Xte)} churn={yte.mean():.1%}")


def avaliar(nome, p):
    k = int(len(p) * 0.2)
    top = np.argsort(-p)[:k]
    prec = yte.values[top].mean()
    r = dict(modelo=nome, roc_auc=roc_auc_score(yte, p), pr_auc=average_precision_score(yte, p),
             brier=brier_score_loss(yte, p), precisao_top20=prec, lift_top20=prec / yte.mean(),
             recall_top20=yte.values[top].sum() / yte.sum())
    print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
    return r


res = []
# baseline 0: regra simples, "quanto maior a recência, maior o risco"
res.append(avaliar("regra: só recência", Xte.recencia.values / Xte.recencia.max()))
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)).fit(Xtr, ytr)
p_lr = lr.predict_proba(Xte)[:, 1]
res.append(avaliar("regressão logística", p_lr))
gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=1.0,
                                    random_state=7).fit(Xtr, ytr)
p_gb = gb.predict_proba(Xte)[:, 1]
res.append(avaliar("gradient boosting", p_gb))

print("\n--- calibração (gradient boosting, teste): risco previsto x churn observado por decil ---")
dec = pd.qcut(pd.Series(p_gb).rank(method="first"), 10, labels=False)
cal = pd.DataFrame({"previsto": p_gb, "real": yte.values, "d": dec}).groupby("d").mean().round(3)
print(cal.to_string())

print("\n--- importância por permutação (gradient boosting, teste; queda de PR-AUC) ---")
pi = permutation_importance(gb, Xte, yte, scoring="average_precision", n_repeats=5, random_state=7)
imp = pd.Series(pi.importances_mean, index=Xte.columns).sort_values(ascending=False)
print(imp.head(10).round(4).to_string())

out = pd.DataFrame({"p": p_gb, "churn": yte.values}, index=Xte.index)
GABARITO = Path(__file__).resolve().parent.parent / "gabarito" / "gabarito_clientes.csv"
if GABARITO.exists():  # só existe na máquina de quem gerou a base; não vai ao repositório público
    print("\n--- conferência com o gabarito (não entra no modelo) ---")
    g = pd.read_csv(GABARITO, index_col=0).reindex(Xte.index)
    chk = out.assign(perfil=g.perfil_verdadeiro.values)
    print(chk.groupby("perfil")[["p", "churn"]].mean().round(3).to_string())

pd.DataFrame(res).to_csv(SAIDA / "churn_metricas.csv", index=False)
out.to_csv(SAIDA / "churn_previsoes_teste.csv")
imp.to_csv(SAIDA / "churn_importancia.csv", header=["queda_pr_auc"])
