"""
train.py - Loop de treino com early stopping, cronometragem e registro de experimentos.

Uso típico:
    from src.data import preparar_dados
    from src.train import executar_experimento, registrar_resultado

    dados = preparar_dados(janela=14, horizonte=1)
    res = executar_experimento(
        dados, tipo="lstm", nome="lstm_h64",
        params_modelo={"hidden_size": 64, "num_layers": 1},
        params_treino={"otimizador": "adam", "lr": 1e-3, "batch_size": 32},
        seed=0,
    )
    registrar_resultado(res["linha"])
"""
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import avaliar_modelo
from src.models import contar_parametros, criar_modelo

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS_DIR = RAIZ / "experiments" / "results"
RESULTADOS_CSV = RESULTADOS_DIR / "resultados.csv"


def fixar_seed(seed):
    """Fixa as sementes para tornar o treino reprodutível."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def escolher_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def criar_otimizador(nome, parametros, lr=1e-3, weight_decay=0.0, momentum=0.9):
    """nome em {"adam", "rmsprop", "sgd"}. O SGD usa momentum."""
    nome = nome.lower()
    if nome == "adam":
        return torch.optim.Adam(parametros, lr=lr, weight_decay=weight_decay)
    if nome == "rmsprop":
        return torch.optim.RMSprop(parametros, lr=lr, weight_decay=weight_decay)
    if nome == "sgd":
        return torch.optim.SGD(parametros, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"otimizador desconhecido: '{nome}'")


@torch.no_grad()
def _perda_media(modelo, X, y, criterio, device, batch_size=512):
    """MSE médio (na escala padronizada) de um conjunto, sem atualizar pesos."""
    modelo.eval()
    total = 0.0
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[i:i + batch_size], dtype=torch.float32, device=device)
        total += criterio(modelo(xb), yb).item() * len(xb)
    return total / len(X)


def treinar(
    modelo, X_treino, y_treino, X_val, y_val,
    otimizador="adam", lr=1e-3, batch_size=32, max_epocas=200,
    paciencia=15, clip_grad=1.0, weight_decay=0.0, seed=0, device=None, verbose=True,
):
    """
    Treina com MSE e early stopping na perda de validação.
    Ao final, o modelo volta aos pesos da MELHOR época (menor perda de validação).

    Retorna (modelo, historico), em que historico é um DataFrame com uma linha por época
    (perda de treino, perda de validação, tempo acumulado) e atributos .attrs com o resumo:
    melhor_epoca, melhor_loss_val, tempo_total, tempo_ate_melhor, epocas_executadas.
    """
    fixar_seed(seed)
    device = device or escolher_device()
    modelo = modelo.to(device)
    criterio = nn.MSELoss()
    opt = criar_otimizador(otimizador, modelo.parameters(), lr=lr, weight_decay=weight_decay)

    gerador = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.as_tensor(X_treino, dtype=torch.float32),
                      torch.as_tensor(y_treino, dtype=torch.float32)),
        batch_size=batch_size, shuffle=True, generator=gerador,
    )  # embaralhar janelas é válido: o split já é temporal e cada janela é independente

    historico = []
    melhor_loss, melhor_epoca, melhores_pesos = np.inf, 0, None
    sem_melhora = 0
    t0 = time.perf_counter()
    tempo_ate_melhor = 0.0

    for epoca in range(1, max_epocas + 1):
        modelo.train()
        soma, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            perda = criterio(modelo(xb), yb)
            perda.backward()
            if clip_grad:
                nn.utils.clip_grad_norm_(modelo.parameters(), clip_grad)
            opt.step()
            soma += perda.item() * len(xb)
            n += len(xb)

        loss_treino = soma / n
        loss_val = _perda_media(modelo, X_val, y_val, criterio, device)
        tempo = time.perf_counter() - t0
        historico.append({"epoca": epoca, "loss_treino": loss_treino,
                          "loss_val": loss_val, "tempo": tempo})

        if loss_val < melhor_loss - 1e-6:
            melhor_loss, melhor_epoca, sem_melhora = loss_val, epoca, 0
            melhores_pesos = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
            tempo_ate_melhor = tempo
        else:
            sem_melhora += 1

        if verbose and (epoca == 1 or epoca % 10 == 0):
            print(f"  época {epoca:3d} | treino {loss_treino:.4f} | val {loss_val:.4f}")
        if sem_melhora >= paciencia:
            if verbose:
                print(f"  early stopping na época {epoca} (melhor: {melhor_epoca})")
            break

    modelo.load_state_dict(melhores_pesos)
    df = pd.DataFrame(historico)
    df.attrs.update(
        melhor_epoca=melhor_epoca, melhor_loss_val=melhor_loss,
        tempo_total=time.perf_counter() - t0, tempo_ate_melhor=tempo_ate_melhor,
        epocas_executadas=len(df),
    )
    return modelo, df


def executar_experimento(dados, tipo, nome, params_modelo=None, params_treino=None,
                         seed=0, device=None, verbose=False):
    """
    Treina um modelo e o avalia em validação e teste (escala original).

    nome: identificador da configuração (as seeds de uma mesma configuração
          devem compartilhar o nome, para agregar média e desvio depois).
    Retorna dict com:
        "linha":      dict plano, pronto para virar uma linha do CSV de resultados
        "historico":  DataFrame com as curvas por época
        "pred_teste": previsões do teste na escala original
        "modelo":     modelo treinado (pesos da melhor época)
    """
    params_modelo = dict(params_modelo or {})
    params_treino = dict(params_treino or {})
    device = device or escolher_device()

    fixar_seed(seed)  # mesma seed na inicialização dos pesos e no treino
    n_features = dados.rnn("treino").shape[-1]
    modelo = criar_modelo(tipo, n_features=n_features, janela=dados.janela, **params_modelo)

    modelo, hist = treinar(
        modelo, dados.rnn("treino"), dados.y["treino"], dados.rnn("val"), dados.y["val"],
        seed=seed, device=device, verbose=verbose, **params_treino,
    )

    m_val, _, _ = avaliar_modelo(modelo, dados, "val", device)
    m_teste, pred_teste, _ = avaliar_modelo(modelo, dados, "teste", device)

    linha = {
        "nome": nome, "tipo": tipo, "seed": seed,
        "janela": dados.janela, "horizonte": dados.horizonte,
        "n_parametros": contar_parametros(modelo),
        **{f"m_{k}": str(v) for k, v in params_modelo.items()},
        **{f"t_{k}": str(v) for k, v in params_treino.items()},
        **{f"{k}_val": v for k, v in m_val.items()},
        **{f"{k}_teste": v for k, v in m_teste.items()},
        "melhor_epoca": hist.attrs["melhor_epoca"],
        "epocas_executadas": hist.attrs["epocas_executadas"],
        "tempo_total": hist.attrs["tempo_total"],
        "tempo_ate_melhor": hist.attrs["tempo_ate_melhor"],
    }
    return {"linha": linha, "historico": hist, "pred_teste": pred_teste, "modelo": modelo}


def registrar_resultado(linha, path=RESULTADOS_CSV):
    """Acrescenta uma linha ao CSV de resultados (cria o arquivo e a pasta se não existirem)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    novo = pd.DataFrame([linha])
    if path.exists():
        antigo = pd.read_csv(path)
        novo = pd.concat([antigo, novo], ignore_index=True)  # alinha colunas novas automaticamente
    novo.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    # Teste rápido, a partir da raiz do projeto: python -m src.train
    from src.data import preparar_dados

    dados = preparar_dados(janela=14, horizonte=1, verbose=False)
    for tipo in ("mlp", "lstm"):
        print(f"Treinando {tipo}...")
        res = executar_experimento(dados, tipo, nome=f"{tipo}_teste", params_treino={"max_epocas": 30},
                                   verbose=True)
        l = res["linha"]
        print(f"  MAE val {l['mae_val']:.1f} | MAE teste {l['mae_teste']:.1f} | "
              f"melhor época {l['melhor_epoca']} | {l['tempo_total']:.1f}s")