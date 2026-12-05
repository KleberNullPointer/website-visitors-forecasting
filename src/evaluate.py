"""
evaluate.py - Métricas (MSE, RMSE, MAE, MAPE), previsões, baselines ingênuas
e tabelas de comparação entre modelos.

Todas as métricas são calculadas na ESCALA ORIGINAL (número de visitantes),
usando dados.inverter_alvo, para que os valores sejam interpretáveis.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)

from src.data import ALVO

METRICAS = ["mse", "rmse", "mae", "mape"]


def metricas(y_real, y_pred):
    """Calcula MSE, RMSE, MAE e MAPE (em %) entre valores reais e previstos."""
    y_real = np.asarray(y_real, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_real, y_pred)
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_real, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_real, y_pred) * 100),
    }


@torch.no_grad()
def prever(modelo, X, device=None, batch_size=512):
    """Roda o modelo sobre X (numpy) e devolve as previsões padronizadas (numpy, shape (N,))."""
    device = device or next(modelo.parameters()).device
    modelo.eval()
    saidas = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        saidas.append(modelo(xb).cpu().numpy())
    return np.concatenate(saidas)


def avaliar_modelo(modelo, dados, split, device=None):
    """
    Avalia o modelo em um split ("treino", "val" ou "teste").
    Retorna (dict de métricas na escala original, previsões originais, valores reais originais).
    """
    y_pred = dados.inverter_alvo(prever(modelo, dados.rnn(split), device))
    y_real = dados.inverter_alvo(dados.y[split])
    return metricas(y_real, y_pred), y_pred, y_real


# ---------------------------------------------------------------------------
# Baselines ingênuas (sem aprendizado)
# ---------------------------------------------------------------------------
def prever_baseline(dados, split, tipo):
    """
    Baselines calculadas a partir da própria janela de entrada (sem vazar o futuro):

    - "persistencia": prevê que o valor futuro será igual ao do último dia da janela.
      (para horizonte 1: "amanhã = hoje")
    - "sazonal_7": prevê o valor do mesmo dia da semana na semana anterior
      ("amanhã = o mesmo dia da semana passada"). Exige horizonte <= 7 e janela >= 8 - horizonte.

    Retorna as previsões na escala original.
    """
    X = dados.rnn(split)
    col = dados.features.index(ALVO)
    janela, h = dados.janela, dados.horizonte

    if tipo == "persistencia":
        padronizado = X[:, -1, col]
    elif tipo == "sazonal_7":
        if h > 7 or janela < 8 - h:
            raise ValueError("baseline sazonal exige horizonte <= 7 e janela >= 8 - horizonte")
        padronizado = X[:, janela - 1 - (7 - h), col]
    else:
        raise ValueError(f"baseline desconhecida: '{tipo}'")

    # O alvo e a coluna ALVO da entrada foram padronizados com a mesma média/desvio (treino)
    return dados.inverter_alvo(padronizado)


def avaliar_baselines(dados, split="teste"):
    """Tabela com as métricas das baselines ingênuas em um split."""
    y_real = dados.inverter_alvo(dados.y[split])
    linhas = {}
    for nome in ("persistencia", "sazonal_7"):
        try:
            linhas[nome] = metricas(y_real, prever_baseline(dados, split, nome))
        except ValueError:
            continue
    return pd.DataFrame(linhas).T


# ---------------------------------------------------------------------------
# Tabelas de comparação
# ---------------------------------------------------------------------------
def tabela_comparacao(resultados):
    """
    resultados: dict {nome: dict de métricas}. Retorna DataFrame ordenado por MAE.
    Ex.: tabela_comparacao({"MLP": m1, "LSTM": m2, "persistencia": m3})
    """
    return pd.DataFrame(resultados).T[METRICAS].sort_values("mae")


def resumir_por_configuracao(df, colunas_metricas=("mae_val", "rmse_val", "mae_teste", "tempo_ate_melhor"),
                             agrupar_por="nome"):
    """
    Agrega os experimentos por configuração (média e desvio entre seeds).
    df: DataFrame com uma linha por (configuração, seed), como o gerado em train.py.
    """
    colunas = list(colunas_metricas)
    resumo = df.groupby(agrupar_por)[colunas].agg(["mean", "std"])
    resumo.columns = [f"{m}_{estat}" for m, estat in resumo.columns]
    ordem = f"{colunas[0]}_mean"
    return resumo.sort_values(ordem)


def erro_por_dia_semana(datas, y_real, y_pred):
    """MAE por dia da semana: mostra onde o modelo erra mais (dias úteis x fim de semana)."""
    nomes = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]
    df = pd.DataFrame({
        "dia": pd.DatetimeIndex(datas).dayofweek,
        "erro_abs": np.abs(np.asarray(y_real) - np.asarray(y_pred)),
    })
    saida = df.groupby("dia")["erro_abs"].mean()
    saida.index = [nomes[i] for i in saida.index]
    return saida.rename("mae")