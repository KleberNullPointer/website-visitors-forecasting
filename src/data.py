"""
data.py - Leitura, limpeza, features, janelamento e split temporal
do dataset Daily Website Visitors (previsão de visitantes únicos).

Fluxo:
    CSV bruto -> carregar_dados -> limpar_dados -> adicionar_features_calendario
              -> split temporal + normalização (só com o treino)
              -> janelamento -> arrays prontos para MLP (2D) e RNN (3D)

Uso típico (a partir da raiz do projeto):
    from src.data import preparar_dados
    dados = preparar_dados(janela=14, horizonte=1)
    X_mlp = dados.mlp("treino")   # (N, janela * n_features)
    X_rnn = dados.rnn("treino")   # (N, janela, n_features)
    y     = dados.y["treino"]     # (N,)
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Caminhos relativos à raiz do projeto, independentes de onde o código é executado
RAIZ = Path(__file__).resolve().parents[1]
RAW_PATH = RAIZ / "data" / "raw" / "daily-website-visitors.csv"
PROCESSED_DIR = RAIZ / "data" / "processed"

ALVO = "unique_visits"
COLS_CONTINUAS = ["unique_visits", "page_loads", "first_time_visits", "returning_visits"]
COLS_CALENDARIO = [
    "dow_sin", "dow_cos", "month_sin", "month_cos", "doy_sin", "doy_cos", "is_weekend",
]


# ---------------------------------------------------------------------------
# 1. Leitura
# ---------------------------------------------------------------------------
def carregar_dados(path=RAW_PATH):
    """Lê o CSV bruto, padroniza nomes de colunas, converte datas e ordena."""
    df = pd.read_csv(path, thousands=",")  # trata números como "2,146"
    df.columns = [c.strip().lower().replace(".", "_") for c in df.columns]

    try:
        df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    except ValueError:
        df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)
    return df[["date"] + COLS_CONTINUAS]


# ---------------------------------------------------------------------------
# 2. Limpeza
# ---------------------------------------------------------------------------
def limpar_dados(df, verbose=True):
    """
    - remove datas duplicadas
    - garante uma linha por dia (reindexa para frequência diária)
    - preenche dias faltantes/NaN por interpolação linear no tempo
    - valida que não há valores negativos
    """
    n_orig = len(df)
    df = df.drop_duplicates(subset="date", keep="first").set_index("date").sort_index()
    n_duplicadas = n_orig - len(df)

    df = df.asfreq("D")  # cria linhas NaN para dias que não existem
    n_faltantes = int(df[COLS_CONTINUAS].isna().any(axis=1).sum())

    df[COLS_CONTINUAS] = (
        df[COLS_CONTINUAS].interpolate(method="time").bfill().ffill().round()
    )

    n_negativos = int((df[COLS_CONTINUAS] < 0).sum().sum())
    if n_negativos:
        df[COLS_CONTINUAS] = df[COLS_CONTINUAS].clip(lower=0)

    if verbose:
        print(
            f"[limpeza] linhas originais: {n_orig} | duplicadas removidas: {n_duplicadas} | "
            f"dias faltantes/NaN preenchidos: {n_faltantes} | negativos corrigidos: {n_negativos}"
        )
        print(f"[limpeza] período: {df.index.min().date()} a {df.index.max().date()} "
              f"({len(df)} dias)")
    return df


# ---------------------------------------------------------------------------
# 3. Features de calendário
# ---------------------------------------------------------------------------
def adicionar_features_calendario(df):
    """
    Codifica dia da semana, mês e dia do ano de forma cíclica (seno/cosseno),
    para que o modelo saiba que domingo e segunda são vizinhos, assim como
    dezembro e janeiro. Captura a sazonalidade semanal e o calendário acadêmico.
    """
    df = df.copy()
    dow = df.index.dayofweek.to_numpy()
    mes = df.index.month.to_numpy()
    doy = df.index.dayofyear.to_numpy()

    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    df["month_sin"] = np.sin(2 * np.pi * (mes - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (mes - 1) / 12)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["is_weekend"] = (dow >= 5).astype(float)
    return df


# ---------------------------------------------------------------------------
# 4. Janelamento
# ---------------------------------------------------------------------------
def criar_janelas(valores, alvo, janela, horizonte=1):
    """
    Transforma a série em amostras supervisionadas.

    valores: (T, n_features)  matriz de entrada
    alvo:    (T,)             série a ser prevista
    janela:  nº de dias passados usados como entrada
    horizonte: quantos dias à frente prever (1 = amanhã)

    Retorna X (N, janela, n_features), y (N,) e idx_alvo (N,), com o índice
    (posição na série) do dia previsto em cada amostra.
    """
    X, y, idx_alvo = [], [], []
    for fim in range(janela - 1, len(valores) - horizonte):
        X.append(valores[fim - janela + 1: fim + 1])
        y.append(alvo[fim + horizonte])
        idx_alvo.append(fim + horizonte)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(idx_alvo)


# ---------------------------------------------------------------------------
# 5. Pipeline completo
# ---------------------------------------------------------------------------
@dataclass
class DadosPreparados:
    X: dict            # {"treino"|"val"|"teste": (N, janela, n_features)}
    y: dict            # {"treino"|"val"|"teste": (N,)}  em escala padronizada
    datas: dict        # {"treino"|"val"|"teste": datas dos dias previstos}
    scaler_y: StandardScaler
    features: list
    janela: int
    horizonte: int

    def rnn(self, split):
        """Entrada 3D (N, janela, n_features) para RNN/LSTM/GRU."""
        return self.X[split]

    def mlp(self, split):
        """Entrada 2D (N, janela * n_features) para o MLP (janela achatada)."""
        x = self.X[split]
        return x.reshape(len(x), -1)

    def inverter_alvo(self, y_padronizado):
        """Volta o alvo para a escala original (nº de visitantes) para calcular MSE/MAE reais."""
        arr = np.asarray(y_padronizado).reshape(-1, 1)
        return self.scaler_y.inverse_transform(arr).ravel()


def preparar_dados(
    path=RAW_PATH,
    janela=14,
    horizonte=1,
    prop_treino=0.70,
    prop_val=0.15,
    colunas_continuas=COLS_CONTINUAS,
    verbose=True,
):
    """
    Executa todo o pipeline. O split é cronológico (sem embaralhar) e os
    normalizadores são ajustados SÓ com o treino, para não vazar informação
    do futuro. Amostras de validação/teste podem usar dias do período anterior
    como entrada (isso é legítimo: são dados passados), mas o dia previsto
    sempre pertence ao próprio conjunto.
    """
    df = limpar_dados(carregar_dados(path), verbose=verbose)
    df = adicionar_features_calendario(df)

    n = len(df)
    fim_treino = int(n * prop_treino)
    fim_val = int(n * (prop_treino + prop_val))

    # Normalização ajustada apenas no treino
    scaler_x = StandardScaler().fit(df[colunas_continuas].iloc[:fim_treino])
    scaler_y = StandardScaler().fit(df[[ALVO]].iloc[:fim_treino])

    df_esc = df.copy()
    df_esc[colunas_continuas] = scaler_x.transform(df[colunas_continuas])

    features = list(colunas_continuas) + COLS_CALENDARIO
    valores = df_esc[features].to_numpy(dtype=np.float32)
    alvo = scaler_y.transform(df[[ALVO]]).ravel().astype(np.float32)

    X, y, idx_alvo = criar_janelas(valores, alvo, janela, horizonte)

    mascaras = {
        "treino": idx_alvo < fim_treino,
        "val": (idx_alvo >= fim_treino) & (idx_alvo < fim_val),
        "teste": idx_alvo >= fim_val,
    }
    dados = DadosPreparados(
        X={k: X[m] for k, m in mascaras.items()},
        y={k: y[m] for k, m in mascaras.items()},
        datas={k: df.index[idx_alvo[m]] for k, m in mascaras.items()},
        scaler_y=scaler_y,
        features=features,
        janela=janela,
        horizonte=horizonte,
    )

    if verbose:
        print(f"[dados] janela={janela} dias | horizonte={horizonte} dia(s) | "
              f"features por dia: {len(features)}")
        for k in ("treino", "val", "teste"):
            d = dados.datas[k]
            print(f"[dados] {k:>6}: {len(d):4d} amostras | alvo de {d.min().date()} a {d.max().date()} "
                  f"| X rnn {dados.rnn(k).shape} | X mlp {dados.mlp(k).shape}")
    return dados


def salvar_processado(path=None):
    """Salva o CSV limpo (com features de calendário) em data/processed/."""
    df = adicionar_features_calendario(limpar_dados(carregar_dados()))
    path = Path(path) if path else PROCESSED_DIR / "visitors_clean.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path