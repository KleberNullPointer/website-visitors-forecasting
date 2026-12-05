"""
plots.py - Gráficos do trabalho (matplotlib e seaborn).

Cada função devolve a figura e, se `salvar_como` for informado (ex.: "curvas_lstm.png"),
também a grava em reports/figures/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RAIZ = Path(__file__).resolve().parents[1]
FIGURAS_DIR = RAIZ / "reports" / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def _finalizar(fig, salvar_como):
    fig.tight_layout()
    if salvar_como:
        FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURAS_DIR / salvar_como, dpi=150, bbox_inches="tight")
    return fig


def plot_curvas_perda(historico, titulo="Curvas de perda", salvar_como=None):
    """Perda de treino e de validação por época, com a melhor época marcada."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(historico["epoca"], historico["loss_treino"], label="treino")
    ax.plot(historico["epoca"], historico["loss_val"], label="validação")

    melhor = historico.attrs.get("melhor_epoca")
    if melhor:
        ax.axvline(melhor, color="gray", linestyle="--", linewidth=1,
                   label=f"melhor época ({melhor})")
    ax.set(title=titulo, xlabel="Época", ylabel="MSE (escala padronizada)")
    ax.legend()
    return _finalizar(fig, salvar_como)


def plot_curvas_comparadas(historicos, titulo="Perda de validação por época", salvar_como=None):
    """historicos: dict {nome: DataFrame de histórico}. Compara a perda de validação."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for nome, h in historicos.items():
        ax.plot(h["epoca"], h["loss_val"], label=nome)
    ax.set(title=titulo, xlabel="Época", ylabel="MSE de validação (padronizado)")
    ax.legend()
    return _finalizar(fig, salvar_como)


def plot_previsoes(datas, y_real, previsoes, ultimos=90,
                   titulo="Previsão x valor real (teste)", salvar_como=None):
    """
    Série real contra as previsões dos modelos, nos últimos `ultimos` dias.
    previsoes: dict {nome: array}, na escala original.
    """
    datas = pd.DatetimeIndex(datas)[-ultimos:]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(datas, np.asarray(y_real)[-ultimos:], color="black", linewidth=2, label="real")
    for nome, pred in previsoes.items():
        ax.plot(datas, np.asarray(pred)[-ultimos:], linewidth=1.4, alpha=0.85, label=nome)
    ax.set(title=titulo, xlabel="Data", ylabel="Visitantes únicos")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))  # legenda fora, sem cobrir a série
    fig.autofmt_xdate()
    return _finalizar(fig, salvar_como)


def plot_real_vs_previsto(y_real, y_pred, titulo="Real x previsto", salvar_como=None):
    """Dispersão real x previsto; quanto mais perto da diagonal, melhor."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_real, y_pred, s=12, alpha=0.5)
    lim = [min(np.min(y_real), np.min(y_pred)), max(np.max(y_real), np.max(y_pred))]
    ax.plot(lim, lim, color="black", linestyle="--", linewidth=1)
    ax.set(title=titulo, xlabel="Real", ylabel="Previsto")
    return _finalizar(fig, salvar_como)


def plot_boxplot_seeds(df, metrica="mae_val", titulo=None, salvar_como=None):
    """Distribuição de uma métrica entre seeds, uma caixa por configuração (coluna 'nome')."""
    ordem = df.groupby("nome")[metrica].median().sort_values().index
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(ordem)), 4.5))
    sns.boxplot(data=df, x="nome", y=metrica, order=ordem, ax=ax)
    sns.stripplot(data=df, x="nome", y=metrica, order=ordem, color="black", size=4, ax=ax)
    ax.set(title=titulo or f"{metrica} por configuração", xlabel="", ylabel=metrica)
    ax.tick_params(axis="x", rotation=30)
    return _finalizar(fig, salvar_como)


def plot_impacto(df, coluna, metrica="mae_val", hue="tipo", titulo=None, salvar_como=None):
    """
    Impacto de um hiperparâmetro (ex.: 't_batch_size', 'm_hidden_size', 'janela')
    em uma métrica, com média e desvio entre seeds. Funciona para a métrica de
    desempenho (mae_val) e para o tempo de convergência (tempo_ate_melhor).
    """
    dados = df.copy()
    dados[coluna] = dados[coluna].astype(str)
    ordem = sorted(dados[coluna].unique(), key=lambda v: (len(v), v))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.pointplot(data=dados, x=coluna, y=metrica, hue=hue, order=ordem,
                  errorbar="sd", dodge=dados[hue].nunique() > 1, capsize=0.1, ax=ax)
    ax.set(title=titulo or f"Impacto de {coluna} em {metrica}", xlabel=coluna, ylabel=metrica)
    return _finalizar(fig, salvar_como)


def plot_erro_dia_semana(erros, titulo="MAE por dia da semana", salvar_como=None):
    """erros: dict {nome: Series de erro_por_dia_semana}."""
    tabela = pd.DataFrame(erros).reset_index(names="dia").melt(
        id_vars="dia", var_name="modelo", value_name="mae")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=tabela, x="dia", y="mae", hue="modelo", ax=ax)
    ax.set(title=titulo, xlabel="", ylabel="MAE (visitantes)")
    return _finalizar(fig, salvar_como)