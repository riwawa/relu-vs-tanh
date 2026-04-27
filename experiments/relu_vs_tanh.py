import torch.nn as nn
import matplotlib.pyplot as plt

from src.model import SimpleNN
from src.train import train
from src.utils import get_data, calculate_sparsity
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Carregar dados
train_loader, test_loader = get_data()

"""
Criamos dois modelos:

1. ReLU → tende a gerar sparsity
2. Tanh → ativa tudo (menos zeros)
"""

relu_model = SimpleNN(nn.ReLU())
tanh_model = SimpleNN(nn.Tanh())

# Treinar modelos
print("Treinando modelo com ReLU")
train(relu_model, train_loader)

print("Treinando modelo com Tanh")
train(tanh_model, train_loader)

"""
Agora vamos medir sparsity

Isso é o coração do projeto
"""
relu_sparsity = calculate_sparsity(relu_model.activations)
tanh_sparsity = calculate_sparsity(tanh_model.activations)

print("\nResultados:")
print(f"ReLU Sparsity: {relu_sparsity:.4f}")
print(f"Tanh Sparsity: {tanh_sparsity:.4f}")

"""
Visualização (importante pra portfólio)

Gráfico simples comparando sparsity
"""
labels = ["ReLU", "Tanh"]
values = [relu_sparsity, tanh_sparsity]

plt.bar(labels, values)
plt.title("Comparação de Sparsity entre funções de ativação")
plt.ylabel("Porcentagem de zeros")
plt.show()