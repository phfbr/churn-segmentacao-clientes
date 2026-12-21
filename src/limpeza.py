"""Leitura e limpeza das bases. Cada regra está documentada e contada (nada é descartado em silêncio)."""
from pathlib import Path

import pandas as pd

DADOS = Path(__file__).resolve().parent.parent / "dados"


def carregar_limpo(verbose=False):
    clientes = pd.read_csv(DADOS / "clientes.csv", parse_dates=["data_cadastro"])
    pedidos = pd.read_csv(DADOS / "pedidos.csv", parse_dates=["data_pedido"])
    log = {"pedidos_brutos": len(pedidos)}

    # 1) duplicatas exatas de pedido_id: mantém a primeira ocorrência
    dup = pedidos.duplicated("pedido_id").sum()
    pedidos = pedidos.drop_duplicates("pedido_id")
    log["duplicados_removidos"] = int(dup)

    # 2) cancelados não são compra concluída: não contam como atividade do cliente
    canc = (pedidos["status"] == "cancelado").sum()
    pedidos = pedidos[pedidos["status"] == "entregue"].copy()
    log["cancelados_removidos"] = int(canc)

    # 3) valor ausente: o pedido CONTINUA contando para recência/frequência (a compra existiu),
    #    mas o valor fica NaN e é ignorado nas somas/médias monetárias (não inventamos valor)
    log["pedidos_valor_ausente_mantidos"] = int(pedidos["valor"].isna().sum())

    # 4) UF ausente vira categoria própria
    log["clientes_uf_ausente"] = int(clientes["uf"].isna().sum())
    clientes["uf"] = clientes["uf"].fillna("desconhecida")

    log["pedidos_limpos"] = len(pedidos)
    if verbose:
        for k, v in log.items():
            print(f"{k}: {v}")
    return clientes, pedidos, log
