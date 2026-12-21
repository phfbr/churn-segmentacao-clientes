"""Gera a base FICTÍCIA da loja online "Grão Fino" (cafés especiais).

Todos os dados são sintéticos. A semente é fixa: rodar de novo gera exatamente os mesmos arquivos.

Saídas:
  dados/clientes.csv   -> 1 linha por cliente
  dados/pedidos.csv    -> 1 linha por pedido (inclui cancelados e algumas linhas sujas)
  gabarito/            -> verdade oculta usada só para conferir o modelo (NÃO vai ao repositório público)

O comportamento é simulado por um processo de compra com "abandono" latente: depois de cada pedido
o cliente pode sair para sempre. O rótulo de churn usado na análise NÃO é lido daqui; ele é
reconstruído só a partir das datas dos pedidos, como seria num caso real.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEMENTE = 2026
N_CLIENTES = 8000
INICIO = pd.Timestamp("2024-01-01")
FIM = pd.Timestamp("2026-11-30")  # último dia com dados

RAIZ = Path(__file__).parent
PASTA_DADOS = RAIZ / "dados"
PASTA_GABARITO = RAIZ / "gabarito"

# perfil: (peso, intervalo médio entre compras em dias, prob. base de abandono por pedido,
#          ticket médio em R$, desconto médio)
PERFIS = {
    "fiel":     (0.12, 32, 0.015, 142, 0.03),
    "regular":  (0.33, 70, 0.060, 118, 0.05),
    "ocasional": (0.40, 150, 0.200, 96, 0.06),
    "promo":    (0.15, 120, 0.350, 62, 0.30),  # atraído por desconto
}
UFS = ["GO", "SP", "MG", "RJ", "DF", "PR", "BA", "RS"]
PESO_UF = [0.14, 0.30, 0.14, 0.10, 0.08, 0.08, 0.08, 0.08]


def gerar_clientes(rng):
    n = N_CLIENTES
    # cadastros crescem ao longo do tempo, com pico na Black Friday de 2024 (história 2)
    dias = (FIM - INICIO).days - 60
    base = rng.integers(0, dias, n)
    data_cad = INICIO + pd.to_timedelta(base, unit="D")
    bf = (data_cad >= pd.Timestamp("2024-11-22")) & (data_cad <= pd.Timestamp("2024-12-02"))
    # reforça o pico: ~900 clientes extras na janela da Black Friday 2024
    extra = 900
    dias_bf = rng.integers(0, 11, extra)
    data_cad = data_cad.append(pd.DatetimeIndex(pd.Timestamp("2024-11-22") + pd.to_timedelta(dias_bf, unit="D")))
    n_total = len(data_cad)
    is_bf = (data_cad >= pd.Timestamp("2024-11-22")) & (data_cad <= pd.Timestamp("2024-12-02"))

    canal = rng.choice(["site", "marketplace", "indicacao", "redes_sociais"], n_total,
                       p=[0.45, 0.25, 0.12, 0.18])
    uf = rng.choice(UFS, n_total, p=PESO_UF)

    nomes = list(PERFIS)
    pesos = np.array([PERFIS[k][0] for k in nomes])
    perfil = rng.choice(nomes, n_total, p=pesos / pesos.sum())
    # História 2: quem entra na Black Friday 2024 é, na maioria, "promo"
    sorteio = rng.random(n_total)
    perfil = np.where(is_bf & (sorteio < 0.80), "promo", perfil)
    # História 1: indicação traz mais clientes fiéis
    sorteio2 = rng.random(n_total)
    perfil = np.where((canal == "indicacao") & (sorteio2 < 0.25) & (perfil != "promo"), "fiel", perfil)

    clientes = pd.DataFrame({
        "cliente_id": [f"C{i:05d}" for i in range(1, n_total + 1)],
        "data_cadastro": data_cad,
        "canal_aquisicao": canal,
        "uf": uf,
    })
    return clientes, perfil


def simular_pedidos(rng, clientes, perfil):
    linhas = []
    abandono_verdade = []
    for i, c in enumerate(clientes.itertuples(index=False)):
        p = perfil[i]
        _, intervalo, p_ab, ticket, desc = PERFIS[p]
        # História 3: marketplace abandona mais (+40% na prob. base)
        if c.canal_aquisicao == "marketplace":
            p_ab *= 1.4
        data = c.data_cadastro
        n_ped = 0
        saiu = False
        while data <= FIM:
            n_ped += 1
            valor = max(25.0, rng.normal(ticket, ticket * 0.25))
            desconto = float(np.clip(rng.normal(desc, 0.03), 0, 0.5))
            # História 4: atrasos na entrega em jul-set/2025 (problema com transportadora, sobretudo no Sul/Nordeste)
            atraso = 0
            base_atraso = 0.06
            if pd.Timestamp("2025-07-01") <= data <= pd.Timestamp("2025-09-30") and c.uf in ("RS", "PR", "BA"):
                base_atraso = 0.45
            if rng.random() < base_atraso:
                atraso = int(rng.integers(3, 14))
            status = "cancelado" if rng.random() < 0.02 else "entregue"
            itens = int(np.clip(round(valor / rng.normal(48, 8)), 1, 12))
            linhas.append((c.cliente_id, data, round(valor, 2), itens, round(desconto, 3), atraso, status))
            if status == "cancelado":
                # pedido cancelado não conta como compra concluída, mas o cliente segue o fluxo
                pass
            # abandono depois deste pedido
            prob = p_ab
            if atraso >= 5:
                prob = min(0.9, prob * 2.8 + 0.10)  # História 4: atraso grande derruba retenção
            if n_ped == 1 and p == "promo":
                prob = min(0.9, prob + 0.25)  # promo: muitos nunca voltam
            if rng.random() < prob:
                saiu = True
                break
            gap = rng.gamma(shape=4.0, scale=intervalo / 4.0)
            data = data + pd.Timedelta(days=int(max(3, round(gap))))
        abandono_verdade.append(saiu)
    pedidos = pd.DataFrame(linhas, columns=["cliente_id", "data_pedido", "valor", "itens",
                                            "desconto_pct", "dias_atraso", "status"])
    return pedidos, np.array(abandono_verdade)


def sujar(rng, clientes, pedidos):
    """Pequenas imperfeições realistas, para existir etapa de limpeza."""
    pedidos = pedidos.sort_values(["data_pedido", "cliente_id"]).reset_index(drop=True)
    pedidos.insert(0, "pedido_id", [f"P{i:06d}" for i in range(1, len(pedidos) + 1)])
    # duplicatas exatas (~0,3%)
    dup = pedidos.sample(frac=0.003, random_state=SEMENTE)
    pedidos = pd.concat([pedidos, dup], ignore_index=True).sort_values("pedido_id").reset_index(drop=True)
    # valores ausentes em ~0,4% dos pedidos
    idx = rng.choice(pedidos.index, int(len(pedidos) * 0.004), replace=False)
    pedidos.loc[idx, "valor"] = np.nan
    # UF ausente em ~1% dos clientes
    idx_c = rng.choice(clientes.index, int(len(clientes) * 0.01), replace=False)
    clientes.loc[idx_c, "uf"] = None
    return clientes, pedidos


def main():
    rng = np.random.default_rng(SEMENTE)
    clientes, perfil = gerar_clientes(rng)
    pedidos, abandono = simular_pedidos(rng, clientes, perfil)

    gabarito = pd.DataFrame({"cliente_id": clientes["cliente_id"], "perfil_verdadeiro": perfil,
                             "abandonou_de_verdade": abandono})

    clientes, pedidos = sujar(rng, clientes.copy(), pedidos)

    PASTA_DADOS.mkdir(exist_ok=True)
    PASTA_GABARITO.mkdir(exist_ok=True)
    clientes.to_csv(PASTA_DADOS / "clientes.csv", index=False)
    pedidos.to_csv(PASTA_DADOS / "pedidos.csv", index=False)
    gabarito.to_csv(PASTA_GABARITO / "gabarito_clientes.csv", index=False)
    print(f"clientes: {len(clientes)} | pedidos: {len(pedidos)} | "
          f"período: {pedidos['data_pedido'].min().date()} a {pedidos['data_pedido'].max().date()}")


if __name__ == "__main__":
    main()
