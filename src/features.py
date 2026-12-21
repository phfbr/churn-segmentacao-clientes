"""Features de recência/frequência/valor (RFM) calculadas SÓ com pedidos até a data de corte."""
import numpy as np
import pandas as pd

JANELA_CHURN = 120   # dias sem comprar após o corte = churn (decisão da etapa 3)
JANELA_ATIVO = 365   # cliente ativo = comprou nos 12 meses antes do corte


def rfm(pedidos, corte):
    corte = pd.Timestamp(corte)
    h = pedidos[pedidos.data_pedido <= corte]
    h = h[h.data_pedido > corte - pd.Timedelta(days=JANELA_ATIVO)]
    g = h.groupby("cliente_id")
    out = pd.DataFrame({
        "recencia": (corte - g.data_pedido.max()).dt.days,
        "frequencia": g.size(),
        "valor": g.valor.sum(min_count=1).fillna(0.0),  # pedidos sem valor não entram na soma
    })
    return out
