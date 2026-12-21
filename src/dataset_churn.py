"""Monta a tabela de churn para uma data de corte: features só do passado, alvo só do futuro."""
import pandas as pd

from features import JANELA_ATIVO, JANELA_CHURN, rfm


def montar_dataset(pedidos, clientes, corte):
    corte = pd.Timestamp(corte)
    X = rfm(pedidos, corte)
    h = pedidos[pedidos.data_pedido <= corte]
    h12 = h[h.data_pedido > corte - pd.Timedelta(days=JANELA_ATIVO)]
    g = h12.groupby("cliente_id")
    X["ticket_medio"] = g.valor.mean().reindex(X.index).fillna(h12.valor.mean())
    X["desconto_medio"] = g.desconto_pct.mean()
    X["pct_atrasados"] = g.dias_atraso.apply(lambda s: (s >= 5).mean())
    ult = h12.groupby("cliente_id").tail(1).set_index("cliente_id")
    X["ultimo_atraso"] = ult.dias_atraso
    X["ultimo_desconto"] = ult.desconto_pct
    gap = h12.groupby("cliente_id").data_pedido.apply(lambda s: s.diff().dt.days.mean())
    X["gap_medio"] = gap.reindex(X.index).fillna(JANELA_ATIVO)  # 1 pedido só: sem intervalo observável
    X["recencia_sobre_gap"] = X.recencia / X.gap_medio.clip(lower=7)
    c = clientes.set_index("cliente_id").loc[X.index]
    X["tempo_de_casa"] = (corte - c.data_cadastro).dt.days
    X["canal"] = c.canal_aquisicao
    X["uf"] = c.uf
    X = pd.get_dummies(X, columns=["canal", "uf"], dtype=float)
    fut = pedidos[(pedidos.data_pedido > corte) & (pedidos.data_pedido <= corte + pd.Timedelta(days=JANELA_CHURN))]
    y = (~X.index.isin(fut.cliente_id.unique())).astype(int)  # 1 = churn
    return X, pd.Series(y, index=X.index, name="churn")
