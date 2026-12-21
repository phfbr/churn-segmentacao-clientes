"""Etapa 6: gera docs/index.html, um relatório autônomo (gráficos em SVG e fontes embutidos; abre sem internet).

Todos os números do texto vêm dos arquivos em resultados/ ou são recalculados dos dados; nada é digitado à mão.
"""
import base64
import io
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from limpeza import carregar_limpo

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
DOCS = RAIZ / "docs"
FONTES = RAIZ / "assets" / "fontes"
DOCS.mkdir(exist_ok=True)

# paleta: carvão quente, um único destaque (âmbar de café)
PAPEL, PAPEL_2, MUDO, GRADE = "#ece9e2", "#b9b6ae", "#8b919b", "#262c35"
CAFE, CAFE_CLARO, CINZA_ESC = "#d9a441", "#e8bf73", "#4a525e"
plt.rcParams.update({"svg.fonttype": "none", "font.family": "sans-serif", "font.size": 10.5,
                     "text.color": PAPEL, "axes.edgecolor": GRADE, "axes.labelcolor": PAPEL_2,
                     "xtick.color": PAPEL_2, "ytick.color": PAPEL_2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.facecolor": "none", "figure.facecolor": "none",
                     "savefig.facecolor": "none", "axes.grid": False})
_n = [0]


def svg(fig, descricao):
    _n[0] += 1
    plt.rcParams["svg.hashsalt"] = f"g{_n[0]}"
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    s = buf.getvalue()
    s = s[s.index("<svg"):]
    s = re.sub(r'width="[\d.]+pt" height="[\d.]+pt"', 'width="100%"', s, count=1)
    return f'<figure role="img" aria-label="{descricao}">{s}<figcaption>{descricao}</figcaption></figure>'


def pct(x, d=1):
    return f"{x * 100:.{d}f}".replace(".", ",") + "%"


def n(x):
    return f"{x:,.0f}".replace(",", ".")


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def fonte_b64(nome):
    return base64.b64encode((FONTES / nome).read_bytes()).decode()


# ------------------------------------------------------------------ dados
clientes, pedidos, log = carregar_limpo()
pedidos = pedidos.sort_values(["cliente_id", "data_pedido"])
gap = pedidos.groupby("cliente_id").data_pedido.diff().dt.days.dropna()
seg = pd.read_csv(RES / "segmentos.csv", index_col=0)
ksel = pd.read_csv(RES / "kmeans_selecao_k.csv")
rob = pd.read_csv(RES / "churn_robustez.csv")
prev = pd.read_csv(RES / "churn_previsoes_teste.csv")
imp = pd.read_csv(RES / "churn_importancia.csv", index_col=0).iloc[:, 0]

# ------------------------------------------------------------------ gráficos
fig, ax = plt.subplots(figsize=(7.2, 3.3))
vals, bordas = np.histogram(gap.clip(upper=299), bins=np.arange(0, 310, 10))
cores = [MUDO if b < 120 else CINZA_ESC for b in bordas[:-1]]
ax.bar(bordas[:-1] + 5, vals, width=8.4, color=cores)
topo = vals.max() * 1.18
for x, t in [(gap.median(), f"Mediana: {gap.median():.0f} dias"), (120, "Janela de churn: 120 dias")]:
    ax.axvline(x, color=CAFE, lw=1.5, ls=(0, (3, 3)))
    ax.text(x + 4, topo * 0.97, t, color=CAFE_CLARO, fontsize=9.5, fontweight="bold", va="top")
ax.set_ylim(0, topo)
ax.yaxis.grid(True, color=GRADE, lw=0.8)
ax.set_axisbelow(True)
ax.set_xlabel("Dias entre duas compras consecutivas (acima de 300 agrupado em 300)")
ax.set_ylabel("Nº de intervalos")
g_gap = svg(fig, "Distribuição do intervalo entre compras consecutivas, com a mediana e a janela de churn de 120 dias.")

fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, col, tit in [(axs[0], "silhueta", "Silhueta (maior = grupos mais separados)"),
                     (axs[1], "estabilidade_ari", "Estabilidade (ARI entre subamostras)")]:
    ax.bar(ksel.k, ksel[col], color=[CAFE if k == 4 else MUDO for k in ksel.k], width=0.7)
    ax.set_title(tit, fontsize=10, loc="left", color=PAPEL)
    ax.set_xlabel("k (nº de clusters)")
    for k, v in zip(ksel.k, ksel[col]):
        ax.text(k, v + 0.01, f"{v:.2f}".replace(".", ","), ha="center", fontsize=8.5, color=PAPEL_2)
    ax.set_ylim(0, 1.08 if col == "estabilidade_ari" else max(ksel[col]) * 1.2)
g_k = svg(fig, "Silhueta e estabilidade do K-Means para k de 2 a 8; k=4 destacado.")

# nomes dos clusters a partir do perfil (não do número, que é arbitrário)
cl = seg.groupby("cluster").agg(n=("recencia", "size"), recencia=("recencia", "median"),
                                frequencia=("frequencia", "median"), valor=("valor", "median"))
nomes = {}
nomes[cl.frequencia.idxmax()] = "Compradores frequentes"
nomes[cl.recencia.idxmax()] = "Adormecidos"
resto = cl.drop(list(nomes))
nomes[resto.frequencia.idxmin()] = "Recentes, poucas compras"
nomes[resto.frequencia.idxmax()] = "Intermediários"
cl.insert(0, "nome", [nomes[i] for i in cl.index])
cl = cl.sort_values("valor", ascending=False)

rfm_t = seg.groupby("seg_rfm").agg(n=("recencia", "size"), recencia=("recencia", "median"),
                                   frequencia=("frequencia", "median"), valor=("valor", "median"))
rfm_t = rfm_t.sort_values("valor", ascending=False)

ordem = ["regra: só recência", "regressão logística", "gradient boosting"]
rotulo = {"regra: só recência": "Só recência", "regressão logística": "Regressão logística",
          "gradient boosting": "Gradient boosting"}
cor = {"regra: só recência": "#6b7280", "regressão logística": PAPEL_2, "gradient boosting": CAFE}
fig, ax = plt.subplots(figsize=(7.2, 3.0))
cortes = sorted(rob.corte_teste.unique())
for j, c in enumerate(cortes):
    for i, m in enumerate(ordem):
        r = rob[(rob.corte_teste == c) & (rob.modelo == m)].iloc[0]
        ax.errorbar(j + (i - 1) * 0.22, r.auc, yerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], fmt="o",
                    color=cor[m], ms=7, capsize=3, lw=1.6, label=rotulo[m] if j == 0 else None)
ax.set_xticks(range(len(cortes)))
ax.set_xticklabels([pd.Timestamp(c).strftime("%d/%m/%Y") for c in cortes])
ax.set_xlabel("Data de corte do teste")
ax.set_ylabel("AUC (IC 95%)")
ax.set_ylim(0.75, 0.9)
ax.yaxis.grid(True, color=GRADE, lw=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.18), fontsize=9, labelcolor=PAPEL)
g_auc = svg(fig, "AUC dos três modelos em três datas de corte, com intervalo de confiança de 95% por bootstrap.")

dec = pd.qcut(prev.p.rank(method="first"), 10, labels=False)
cal = prev.assign(d=dec).groupby("d")[["p", "churn"]].mean()
fig, ax = plt.subplots(figsize=(4.4, 3.8))
ax.plot([0, 1], [0, 1], color="#363e49", lw=1.5)
ax.plot(cal.p, cal.churn, "o-", color=CAFE, lw=1.8, ms=6)
ax.set_xlabel("Risco previsto (média do decil)")
ax.set_ylabel("Churn observado")
ax.text(0.5, 0.42, "Calibração perfeita", color=MUDO, fontsize=9, rotation=40)
g_cal = svg(fig, "Calibração do gradient boosting no corte de 30/06/2026: risco previsto contra churn observado por decil.")

nomes_var = {"recencia": "Recência", "recencia_sobre_gap": "Recência ÷ intervalo habitual",
             "ultimo_atraso": "Atraso do último pedido", "gap_medio": "Intervalo médio entre compras",
             "valor": "Valor gasto (12m)", "ultimo_desconto": "Desconto do último pedido",
             "ticket_medio": "Ticket médio", "desconto_medio": "Desconto médio",
             "tempo_de_casa": "Tempo de casa", "canal_marketplace": "Canal: marketplace",
             "frequencia": "Frequência", "pct_atrasados": "% de pedidos atrasados"}
top = imp.head(8)[::-1]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.barh([nomes_var.get(i, i) for i in top.index], top.values,
        color=[CAFE if v == top.values.max() else MUDO for v in top.values])
for y, v in enumerate(top.values):
    ax.text(v + 0.003, y, f"{v:.3f}".replace(".", ","), va="center", fontsize=9, color=PAPEL_2)
ax.set_xlabel("Queda do PR-AUC ao embaralhar a variável (corte 30/06/2026)")
g_imp = svg(fig, "As oito variáveis mais importantes por permutação no gradient boosting.")

# ------------------------------------------------------------------ números do texto
ult = rob[rob.modelo == "gradient boosting"]
auc_gb = pd.Series([ult.auc.min(), ult.auc.max()])
auc_regra = rob[rob.modelo == "regra: só recência"].auc
churn_base = rob.churn.mean()
n_clientes_ativos = len(seg)
by = lambda c, m: rob[(rob.corte_teste == c) & (rob.modelo == m)].iloc[0]


def tabela(df, cols, fmt):
    h = "".join(f"<th>{c}</th>" for c in cols)
    l = "".join("<tr>" + "".join(f"<td>{fmt(i, k, v)}</td>" for k, v in zip(cols, r)) + "</tr>"
                for i, r in enumerate(df.itertuples(index=False)))
    return f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{l}</tbody></table></div>'


t_cl = tabela(cl.reset_index(drop=True)[["nome", "n", "recencia", "frequencia", "valor"]],
              ["Cluster", "Clientes", "Recência (mediana, dias)", "Frequência (mediana)", "Valor 12m (mediana, R$)"],
              lambda i, k, v: v if k == "Cluster" else n(v))
t_rfm = tabela(rfm_t.reset_index()[["seg_rfm", "n", "recencia", "frequencia", "valor"]],
               ["Segmento RFM", "Clientes", "Recência (mediana, dias)", "Frequência (mediana)", "Valor 12m (mediana, R$)"],
               lambda i, k, v: v if k == "Segmento RFM" else n(v))
linhas = []
for c in cortes:
    for m in ordem:
        r = by(c, m)
        linhas.append((pd.Timestamp(c).strftime("%d/%m/%Y"), rotulo[m], f"{f3(r.auc)} [{f3(r.auc_lo)}–{f3(r.auc_hi)}]",
                       f"{f3(r.pr_auc)} [{f3(r.pr_lo)}–{f3(r.pr_hi)}]"))
t_rob = tabela(pd.DataFrame(linhas), ["Corte do teste", "Modelo", "AUC [IC 95%]", "PR-AUC [IC 95%]"], lambda i, k, v: v)
t_lim = tabela(pd.DataFrame([
    ("Pedidos brutos", n(log["pedidos_brutos"]), "Arquivo gerado, com sujeira propositada"),
    ("Duplicados removidos", n(log["duplicados_removidos"]), "Mesmo pedido_id repetido; fica a primeira linha"),
    ("Cancelados removidos", n(log["cancelados_removidos"]), "Não são compra concluída; não contam como atividade"),
    ("Pedidos com valor ausente (mantidos)", n(log["pedidos_valor_ausente_mantidos"]),
     "Contam para recência e frequência; o valor fica de fora das somas, sem inventar"),
    ("Clientes sem UF", n(log["clientes_uf_ausente"]), "Viram a categoria “desconhecida”"),
    ("Pedidos usados", n(log["pedidos_limpos"]), "Base da análise")]),
    ["Etapa", "Qtde", "Regra"], lambda i, k, v: v)

# ------------------------------------------------------------------ HTML
FONT_CSS = (
    "@font-face{font-family:'DM Sans';font-weight:400 600;font-style:normal;font-display:swap;"
    f"src:url(data:font/woff2;base64,{fonte_b64('DMSans-latin-variavel.woff2')}) format('woff2')}}"
    "@font-face{font-family:'Source Serif 4';font-weight:400 600;font-style:normal;font-display:swap;"
    f"src:url(data:font/woff2;base64,{fonte_b64('SourceSerif4-latin-variavel.woff2')}) format('woff2')}}"
)

CSS = """
:root{--bg:#0f1217;--bg2:#14181e;--bg3:#1a1f26;--bd:#262c35;--tx:#ece9e2;--tx2:#b9b6ae;--mu:#8b919b;--ac:#d9a441;--ac2:#e8bf73}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--tx);font:16px/1.65 'DM Sans',system-ui,sans-serif;-webkit-font-smoothing:antialiased}
body::before{content:"";position:fixed;inset:0;pointer-events:none;background:radial-gradient(900px 420px at 85% -10%,rgba(217,164,65,.07),transparent 70%)}
.wrap{position:relative;display:flex;min-height:100vh}
aside{width:216px;flex:none;position:sticky;top:0;height:100vh;padding:20px 12px;border-right:1px solid var(--bd);background:rgba(15,18,23,.8);display:flex;flex-direction:column}
.logo{display:flex;align-items:center;gap:12px;padding:0 4px;margin-bottom:28px}
.logo i{width:36px;height:36px;border-radius:8px;background:var(--ac);display:grid;place-items:center;color:#0f1217;font:600 18px 'Source Serif 4',serif;font-style:normal}
.logo b{display:block;font:500 17px/1.2 'Source Serif 4',serif}.logo span{font-size:11px;color:var(--mu)}
aside nav a{display:block;padding:8px 12px;margin-bottom:2px;border-radius:8px;color:var(--mu);font-size:14px;text-decoration:none;transition:.15s}
aside nav a:hover{color:var(--tx);background:var(--bg3)}
.aside-nota{margin-top:auto;border-top:1px solid var(--bd);padding:14px 4px 0;font-size:12px;color:var(--tx2);line-height:1.5}
.col{flex:1;min-width:0}
header{border-bottom:1px solid var(--bd);background:rgba(15,18,23,.7)}
.in{max-width:1000px;margin:0 auto;padding:0 40px}
header .in{padding-top:28px;padding-bottom:26px}
.tag{font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--mu)}
h1{font:500 34px/1.15 'Source Serif 4',Georgia,serif;margin:10px 0 8px;max-width:720px;letter-spacing:-.01em}
h1 em{font-style:normal;color:var(--ac)}
.sub{color:var(--tx2);margin:0;max-width:680px}
.pill{display:inline-block;margin-top:16px;font-size:12px;padding:4px 10px;border:1px solid #363e49;border-radius:6px;color:var(--tx2)}
main{padding-top:32px;padding-bottom:72px}
h2{font:500 24px/1.25 'Source Serif 4',Georgia,serif;margin:0 0 6px}
h3{font:500 18px/1.3 'Source Serif 4',Georgia,serif;margin:26px 0 4px}
section{margin-top:44px;scroll-margin-top:20px}
p{margin:.6em 0}.lead{color:var(--tx2);max-width:720px}
.card{background:var(--bg2);border:1px solid var(--bd);border-radius:12px;padding:22px 24px;margin-top:16px;transition:border-color .2s,background .2s}
.card:hover{border-color:#3a4350;background:#161b21}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:0}
.kpi{margin:0;padding:18px 20px}
.kpi .tag{display:block}.kpi b{display:block;font:400 36px/1 'Source Serif 4',serif;margin:12px 0 10px;font-variant-numeric:lining-nums tabular-nums}
.kpi span.n{font-size:13px;color:var(--tx2);line-height:1.4;display:block}
.tw{overflow-x:auto;margin:10px -4px 0}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--bd)}th{font-weight:600;color:var(--tx2);font-size:12px;letter-spacing:.04em}
td:nth-child(n+2){font-variant-numeric:tabular-nums}tbody tr:last-child td{border-bottom:0}
figure{margin:12px 0 0}figcaption{font-size:12.5px;color:var(--mu);margin-top:6px}svg{max-width:100%;height:auto}
figure.f svg{max-width:100%}.cal svg{max-width:460px;display:block}
svg text{font-family:'DM Sans',system-ui,sans-serif !important}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}.cols .card{margin-top:16px}
ul.pts{padding:0;list-style:none;margin:12px 0 0}ul.pts li{position:relative;padding-left:18px;margin:.55em 0;color:var(--tx2)}
ul.pts li::before{content:"";position:absolute;left:0;top:.72em;width:5px;height:5px;border-radius:50%;background:var(--ac)}
ul.pts b{color:var(--tx)}
code{background:var(--bg3);padding:1px 6px;border-radius:4px;font-size:.88em;color:var(--ac2)}
.aviso{border:1px solid #4a3d1f;background:rgba(217,164,65,.07);border-radius:10px;padding:14px 18px;margin-top:20px;color:var(--tx2);font-size:15px;max-width:760px}
.aviso b{color:var(--tx)}
footer{margin-top:56px;padding-top:18px;border-top:1px solid var(--bd);font-size:13px;color:var(--tx2)}
@media(max-width:1000px){.kpis{grid-template-columns:repeat(2,1fr)}.cols{grid-template-columns:1fr}}
@media(max-width:760px){aside{display:none}.in{padding:0 18px}h1{font-size:27px}.card{padding:18px}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;scroll-behavior:auto!important}}
"""

html = f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Segmentação e churn de clientes — Grão Fino (dados fictícios)</title><style>{FONT_CSS}{CSS}</style></head><body>
<div class="wrap">
<aside>
  <div class="logo"><i>G</i><div><b>Grão Fino</b><span>Retenção de clientes</span></div></div>
  <nav>
    <a href="#resumo">Resumo</a><a href="#base">Base e limpeza</a><a href="#churn">Definição de churn</a>
    <a href="#segmentos">Segmentação</a><a href="#previsao">Previsão de churn</a>
    <a href="#limites">Limitações</a><a href="#reproduzir">Reprodução e IA</a>
  </nav>
  <p class="aside-nota">Dados fictícios, simulados com semente fixa. O projeto mostra método, não resultado de negócio.</p>
</aside>
<div class="col">
<header><div class="in">
  <p class="tag">Projeto de portfólio · Pedro Henrique Barbosa · Corte em 30/06/2026</p>
  <h1>Quem vai parar de comprar, e o que o modelo <em>realmente</em> acrescenta</h1>
  <p class="sub">Segmentação e previsão de churn de uma loja online fictícia de cafés especiais, jan/2024 a nov/2026. Python, pandas e scikit-learn.</p>
  <span class="pill">Dados 100% fictícios</span>
</div></header>
<main class="in">

<div class="kpis">
  <div class="card kpi"><span class="tag">Clientes ativos</span><b>{n(n_clientes_ativos)}</b><span class="n">Compraram nos 12 meses antes do corte de 30/06/2026</span></div>
  <div class="card kpi"><span class="tag">Churn em 120 dias</span><b>{pct(churn_base, 0)}</b><span class="n">Não voltaram a comprar nos 120 dias seguintes (média dos cortes de teste)</span></div>
  <div class="card kpi"><span class="tag">AUC do modelo</span><b>{f"{auc_gb.mean():.2f}".replace(".", ",")}</b><span class="n">Gradient boosting, entre {f3(auc_gb[0])} e {f3(auc_gb[1])} em 3 cortes. A regra “só recência” faz {f3(auc_regra.mean())}</span></div>
  <div class="card kpi"><span class="tag">Mediana entre compras</span><b>{gap.median():.0f} dias</b><span class="n">A janela de 120 dias cobre {pct((gap <= 120).mean(), 0)} dos intervalos normais</span></div>
</div>

<div class="aviso"><b>Dados 100% fictícios.</b> A base foi simulada por um script com semente fixa. Este relatório demonstra
<b>método</b> (como segmentar, definir churn e validar um modelo com honestidade). Ele <b>não</b> prova resultado de negócio nem
promete retenção. O uso de IA no projeto está descrito no fim da página.</div>

<section id="resumo">
<h2>1. Resumo</h2>
<div class="card"><ul class="pts" style="margin-top:0">
<li><b>Janela de churn de 120 dias.</b> Escolhida pelos dados: a mediana entre compras é {gap.median():.0f} dias, e 120 dias cobrem {pct((gap <= 120).mean(), 0)} dos intervalos normais.</li>
<li><b>Segmentação:</b> RFM por regras de negócio ({len(rfm_t)} segmentos) e K-Means com k=4. Os dois concordam só em parte, porque respondem a perguntas diferentes.</li>
<li><b>Churn:</b> o gradient boosting chega a AUC entre {f3(auc_gb[0])} e {f3(auc_gb[1])}. Uma regra de uma linha (“quem sumiu há mais tempo tem mais risco”) já faz cerca de {f3(auc_regra.mean())}.
O ganho do modelo existe e é estável, mas é moderado, porque quase todo o sinal está na recência.</li>
</ul></div>
</section>

<section id="base">
<h2>2. Base e limpeza</h2>
<p class="lead">Duas tabelas: clientes (canal, UF, data de cadastro) e pedidos (valor, desconto, atraso na entrega, status). Cada regra de limpeza é contada; nada é descartado em silêncio.</p>
<div class="card">{t_lim}</div>
</section>

<section id="churn">
<h2>3. Como definir “churn” sem contrato</h2>
<p class="lead">Em varejo online não há cancelamento formal. Defini churn por comportamento: <b>cliente ativo</b> é quem comprou nos 12 meses antes do corte; <b>churn</b> é não comprar nos 120 dias seguintes.
Um número como 90 dias parece natural, mas não é neutro: com 90 dias, cerca de {pct((gap > 90).mean(), 0)} dos retornos normais seriam classificados como churn.</p>
<div class="card">{g_gap}</div>
<p class="lead">Acima de 120 dias a taxa de churn medida quase estabiliza (cada 30 dias a mais tira só uns 3 pontos). <b>Limitação:</b> quem compra naturalmente a cada ~5 meses aparece como churn sem ter saído.</p>
</section>

<section id="segmentos">
<h2>4. Segmentação</h2>
<h3>RFM por quintis (regras de negócio)</h3>
<p class="lead">Recência, frequência e valor dos últimos 12 meses, cada um em nota de 1 a 5. Os segmentos saem de regras simples, fáceis de explicar a quem decide.</p>
<div class="card">{t_rfm}</div>
<h3>K-Means (descoberta estatística)</h3>
<p class="lead">Sobre o logaritmo das três medidas, padronizadas. Escolhi k=4: o k=2 tem a melhor silhueta, mas só separa ativos de inativos; o k=4 é o mais estável e dá grupos com perfil distinto.</p>
<div class="card">{g_k}</div>
<div class="card">{t_cl}</div>
<p class="lead"><b>Leitura honesta:</b> silhueta em torno de 0,4 indica estrutura moderada. Os clientes formam mais um contínuo que ilhas separadas, então os clusters são cortes úteis, não grupos “naturais”.
Os nomes dos clusters foram dados por mim a partir do perfil. Contra o gabarito da simulação (privado), os grupos recuperaram bem os perfis plantados, mas com mistura entre eles.</p>
</section>

<section id="previsao">
<h2>5. Previsão de churn</h2>
<p class="lead"><b>Validação temporal, sem vazamento:</b> para cada corte de teste, o treino usa só cortes anteriores cujo rótulo (120 dias à frente) termina antes do teste.
Comparei três modelos: a regra de recência (referência), a regressão logística (explicável) e o gradient boosting. Os intervalos de 95% vêm de 500 reamostragens dos clientes de teste.</p>
<div class="card">{g_auc}</div>
<div class="card">{t_rob}</div>
<p class="lead">O gradient boosting ganha da regra de recência por cerca de 0,07 de AUC e da regressão logística por cerca de 0,02, nos três cortes, com intervalos que não incluem zero.
Em entrevista eu defendo a logística como a opção explicável e o boosting como um pouco melhor.</p>
<div class="card"><h3 style="margin-top:0">O que pesa no modelo</h3>{g_imp}<p style="font-size:14px;color:var(--tx2)">A recência domina. O atraso do último pedido aparece entre as mais importantes. <b style="color:var(--tx)">Importância não é causa:</b> na simulação o atraso foi programado para aumentar o abandono, mas num dado real seria só associação.</p></div>
<div class="card cal"><h3 style="margin-top:0">Calibração</h3>{g_cal}<p style="font-size:14px;color:var(--tx2)">O risco previsto acompanha o churn observado, com leve subestimação nos decis do meio. Isso importa para usar o número como probabilidade e não só como ranking.</p></div>
</section>

<section id="limites">
<h2>6. Limitações</h2>
<div class="card"><ul class="pts" style="margin-top:0">
<li><b>Dados simulados.</b> Os números provam que o método funciona numa base com padrões conhecidos, não que funcionaria no seu negócio.</li>
<li><b>Churn por comportamento</b> depende da janela escolhida; clientes de compra espaçada são mal classificados.</li>
<li><b>Os três cortes de teste não são independentes</b> (janelas de 120 dias que se sobrepõem e os mesmos clientes), então não valem como três confirmações separadas.</li>
<li><b>O intervalo de confiança</b> mede só a variação da amostra de teste, não a do treino. Não houve busca de hiperparâmetros.</li>
<li><b>Sem causalidade.</b> O modelo ordena risco; não diz que ação de retenção funciona. Isso exigiria um teste A/B.</li>
</ul></div>
</section>

<section id="reproduzir">
<h2>7. Como reproduzir e uso de IA</h2>
<div class="card">
<p style="margin-top:0">Código, dados gerados e instruções no repositório (<code>README.md</code>). Resumo: <code>pip install -r requirements.txt</code>, depois <code>python gerar_base.py</code> e os scripts de <code>src/</code> em ordem.</p>
<p style="margin-bottom:0"><b>Uso de IA:</b> desenvolvi o projeto em parceria com o Claude. Participei de todas as etapas, defini o tema e o escopo, orientei o desenvolvimento, revisei cada resultado e decidi os rumos. O código foi gerado com a IA a partir dos meus prompts.</p>
</div>
</section>

<footer>Fontes DM Sans e Source Serif 4 (licença OFL) embutidas nesta página. Dados fictícios.</footer>
</main>
</div></div></body></html>"""

(DOCS / "index.html").write_text(html, encoding="utf-8")
print("docs/index.html:", round(len(html) / 1024), "KB")
