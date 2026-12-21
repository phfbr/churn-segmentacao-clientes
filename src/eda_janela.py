"""Etapa 3: exploração e escolha da janela de churn a partir dos dados (não de um número chutado)."""
import numpy as np
import pandas as pd

from limpeza import carregar_limpo

clientes, pedidos, log = carregar_limpo(verbose=True)
pedidos = pedidos.sort_values(["cliente_id", "data_pedido"])

print("\n--- visão geral ---")
print("clientes com >=1 pedido entregue:", pedidos.cliente_id.nunique(), "de", len(clientes))
por_cli = pedidos.groupby("cliente_id").size()
print("pedidos por cliente (mediana / média / %só 1):",
      por_cli.median(), round(por_cli.mean(), 2), round((por_cli == 1).mean(), 3))

print("\n--- intervalo entre compras consecutivas (dias) ---")
gap = pedidos.groupby("cliente_id")["data_pedido"].diff().dt.days.dropna()
print("n intervalos:", len(gap))
print(gap.describe(percentiles=[.5, .75, .9, .95]).round(1).to_string())

print("\n--- que % dos intervalos cabe em cada janela ---")
for j in (30, 60, 90, 120, 150, 180):
    print(f"{j:>3} dias: {(gap <= j).mean():.1%}")

print("\n--- churn por janela, no corte 2026-06-30 ---")
corte = pd.Timestamp("2026-06-30")
hist = pedidos[pedidos.data_pedido <= corte]
base = hist[hist.data_pedido > corte - pd.Timedelta(days=365)].cliente_id.unique()
print("clientes ativos nos 12m antes do corte:", len(base))
for j in (60, 90, 120, 150):
    fim = corte + pd.Timedelta(days=j)
    if fim > pedidos.data_pedido.max():
        print(f"{j} dias: sem dados suficientes")
        continue
    volta = pedidos[(pedidos.data_pedido > corte) & (pedidos.data_pedido <= fim)].cliente_id.unique()
    ch = 1 - np.isin(base, volta).mean()
    print(f"janela {j:>3}d: churn = {ch:.1%}")

print("\n--- história do atraso (jul-set/2025, RS/PR/BA) ---")
m = pedidos.merge(clientes[["cliente_id", "uf"]], on="cliente_id")
m["prox"] = m.groupby("cliente_id")["data_pedido"].shift(-1)
m["voltou_120d"] = (m["prox"] - m["data_pedido"]).dt.days <= 120
m = m[m.data_pedido <= pd.Timestamp("2026-07-31")]  # só pedidos com 120d observáveis
m["atrasado"] = m.dias_atraso >= 5
print(m.groupby("atrasado").voltou_120d.mean().round(3).to_string())
sul = m.uf.isin(["RS", "PR", "BA"]) & m.data_pedido.between("2025-07-01", "2025-09-30")
print("% pedidos atrasados>=5d no grupo plantado:", round(m[sul].atrasado.mean(), 3),
      "| fora:", round(m[~sul].atrasado.mean(), 3))
