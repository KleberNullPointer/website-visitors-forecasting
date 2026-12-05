"""
models.py - Arquiteturas do trabalho: MLP (baseline) e RNN (Vanilla RNN, LSTM ou GRU).

Os dois modelos recebem a mesma janela de entrada, com formato (N, janela, n_features),
e devolvem um vetor (N,) com a previsão (na escala padronizada).

Uso:
    from src.models import criar_modelo, contar_parametros
    mlp = criar_modelo("mlp", n_features=11, janela=14, hidden_dims=(64, 32))
    lstm = criar_modelo("lstm", n_features=11, janela=14, hidden_size=64, num_layers=1)
"""
import torch
from torch import nn

ATIVACOES = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


class MLP(nn.Module):
    """Rede densa. Achata a janela (janela * n_features) e passa por camadas lineares."""

    def __init__(self, input_dim, hidden_dims=(64, 32), dropout=0.1, ativacao="relu"):
        super().__init__()
        camadas = []
        anterior = input_dim
        for h in hidden_dims:
            camadas += [nn.Linear(anterior, h), ATIVACOES[ativacao](), nn.Dropout(dropout)]
            anterior = h
        camadas.append(nn.Linear(anterior, 1))
        self.rede = nn.Sequential(*camadas)

    def forward(self, x):
        # Aceita (N, janela, n_features) ou (N, janela * n_features)
        x = x.reshape(x.size(0), -1)
        return self.rede(x).squeeze(-1)


class RNNRegressor(nn.Module):
    """
    Rede recorrente para regressão. Lê a janela dia a dia e usa o estado oculto
    do ÚLTIMO passo para prever o dia seguinte.

    celula: "rnn" (Vanilla, tanh), "lstm" ou "gru".
    """

    CELULAS = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}

    def __init__(self, n_features, hidden_size=64, num_layers=1, celula="lstm", dropout=0.1):
        super().__init__()
        celula = celula.lower()
        if celula not in self.CELULAS:
            raise ValueError(f"celula deve ser uma de {list(self.CELULAS)}, recebi '{celula}'")

        self.rnn = self.CELULAS[celula](
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,                              # entrada (N, janela, n_features)
            dropout=dropout if num_layers > 1 else 0.0,    # dropout entre camadas recorrentes
        )
        self.dropout = nn.Dropout(dropout)
        self.saida = nn.Linear(hidden_size, 1)

    def forward(self, x):
        saidas, _ = self.rnn(x)          # (N, janela, hidden_size)
        ultimo = saidas[:, -1, :]        # estado do último dia da janela
        return self.saida(self.dropout(ultimo)).squeeze(-1)


def criar_modelo(tipo, n_features, janela, **kwargs):
    """Fábrica: tipo em {"mlp", "rnn", "lstm", "gru"}; kwargs vão para o construtor."""
    tipo = tipo.lower()
    if tipo == "mlp":
        return MLP(input_dim=n_features * janela, **kwargs)
    if tipo in ("rnn", "lstm", "gru"):
        return RNNRegressor(n_features=n_features, celula=tipo, **kwargs)
    raise ValueError(f"tipo desconhecido: '{tipo}'")


def contar_parametros(modelo):
    """Número de parâmetros treináveis (útil para comparar a capacidade dos modelos)."""
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Teste de sanidade, a partir da raiz do projeto: python -m src.models
    x = torch.randn(8, 14, 11)  # 8 amostras, janela de 14 dias, 11 features
    for tipo in ("mlp", "rnn", "lstm", "gru"):
        m = criar_modelo(tipo, n_features=11, janela=14)
        print(f"{tipo:>5} | saída {tuple(m(x).shape)} | parâmetros: {contar_parametros(m)}")