# Segmentação e previsão de churn de clientes (Python)

Projeto de portfólio de análise de dados: segmentar clientes de uma loja online e prever quem tende a parar de comprar, com avaliação honesta do modelo.

**Relatório (abre direto no navegador):** _link do GitHub Pages, a ser preenchido após a publicação_

> **Dados 100% fictícios.** A loja "Grão Fino" (cafés especiais) e todos os seus clientes e pedidos foram simulados por `gerar_base.py`, com semente fixa. O projeto demonstra **método**; não prova resultado de negócio nem promete retenção.

## O que o projeto responde

1. **Quando considerar que um cliente saiu?** Não há contrato nem cancelamento. Defini churn por comportamento: cliente ativo é quem comprou nos 12 meses antes da data de corte; churn é não comprar nos **120 dias** seguintes. A janela vem dos dados (mediana entre compras de 48 dias; 120 dias cobrem 88% dos intervalos normais), não de um número escolhido por hábito.
2. **Que tipos de cliente existem?** Segmentação por **RFM** (regras de quantis, fáceis de explicar) e por **K-Means** (k=4, escolhido por silhueta e estabilidade), comparadas.
3. **Dá para prever o churn?** Regressão logística e gradient boosting, contra uma referência simples (só recência), com validação temporal em 3 datas de corte e intervalos de confiança por bootstrap.

## Resultados (dados simulados)

| Modelo | AUC nos 3 cortes de teste |
|---|---|
| Regra: só recência | 0,79 a 0,80 |
| Regressão logística | 0,85 |
| Gradient boosting | 0,865 a 0,871 |

- O modelo ganha da regra de recência por cerca de 0,07 de AUC e da logística por cerca de 0,02, com intervalos que não incluem zero. O ganho é real, mas **moderado**: quase todo o sinal está na recência.
- A calibração é boa (risco previsto próximo do churn observado por decil).
- Importância de variável não é causa. O atraso na entrega aparece como relevante porque foi programado na simulação.

## Limitações (leia antes de confiar nos números)

- **Dados simulados.** Provam que o método funciona numa base com padrões conhecidos, não que funcionaria num negócio real.
- **Churn por comportamento** depende da janela; quem compra naturalmente a cada ~5 meses é classificado como churn sem ter saído.
- **Os 3 cortes de teste não são independentes** (janelas que se sobrepõem, mesmos clientes).
- **O intervalo de confiança** mede só a variação da amostra de teste, não a do treino. Não houve busca de hiperparâmetros.
- **Clusters moderados:** silhueta ~0,4. Os clientes formam um contínuo; os segmentos são cortes úteis, não grupos naturais.
- **Sem causalidade.** O modelo ordena risco; saber que ação de retenção funciona exigiria teste A/B.

## Decisões de método (e por quê)

| Decisão | Motivo |
|---|---|
| Base simulada com semente fixa | Reprodutível, sem dados pessoais, e permite conferir se a análise encontra o que foi plantado (conferência feita com um gabarito privado, fora do repositório) |
| Janela de churn de 120 dias | Cobre 88% dos intervalos normais; 90 dias classificaria ~22% dos retornos normais como churn |
| Validação temporal | O treino só usa cortes cujo rótulo termina antes do teste: sem vazamento do futuro |
| Referência simples (só recência) | Mostra quanto o modelo realmente acrescenta |
| PR-AUC, AUC e calibração, não acurácia | Com ~47% de churn, a acurácia engana e a probabilidade precisa ser confiável |
| Limpeza contada | Duplicados, cancelados e valores ausentes têm regra explícita; nada é descartado em silêncio |

## Estrutura

```
gerar_base.py         gera dados/clientes.csv e dados/pedidos.csv (semente fixa)
dados/                base fictícia gerada
src/limpeza.py        leitura e limpeza com contagem de cada regra
src/features.py       recência, frequência e valor (RFM) até a data de corte
src/dataset_churn.py  monta features (só passado) e alvo (só futuro) por corte
src/eda_janela.py     exploração e escolha da janela de 120 dias
src/segmentacao.py    RFM e K-Means
src/churn.py          modelos de churn em um corte de teste (calibração e importância)
src/churn_robusto.py  3 cortes de teste + intervalos de confiança por bootstrap
src/relatorio.py      gera docs/index.html (SVG e fontes embutidos; abre sem internet)
assets/fontes/        fontes DM Sans e Source Serif 4 (licença OFL), embutidas no relatório
resultados/           saídas em CSV
docs/index.html       relatório autônomo
```

## Como reproduzir

Testado com Python 3.12.10 no Windows 11.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gerar_base.py
.\.venv\Scripts\python.exe src\eda_janela.py
.\.venv\Scripts\python.exe src\segmentacao.py
.\.venv\Scripts\python.exe src\churn.py
.\.venv\Scripts\python.exe src\churn_robusto.py
.\.venv\Scripts\python.exe src\relatorio.py
```

Nota: `churn.py` confere o resultado com `gabarito/` se a pasta existir (ela é criada por `gerar_base.py` na sua máquina e não vai para o repositório); sem ela, o passo é apenas pulado.

## Uso de IA

Desenvolvi o projeto em parceria com o Claude. Participei de todas as etapas, defini o tema e o escopo, orientei o desenvolvimento, revisei cada resultado e decidi os rumos. O código foi gerado com a IA a partir dos meus prompts.

## Autor

Pedro Henrique Barbosa, Goiânia/GO. [github.com/phfbr](https://github.com/phfbr)
