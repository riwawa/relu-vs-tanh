import torch
import torch.nn as nn

class SimpleNN(nn.Module):
    """
    Rede neural simples (Fully Connected)

    Estrutura:
    Input (784) → 256 → 128 → 10

    Vamos testar diferentes funções de ativação:
    - ReLU
    - Tanh
    """

    def __init__(self, activation):
        super().__init__()

        # Camadas lineares (multiplicação de matriz)
        self.fc1 = nn.Linear(28*28, 256)  # entrada → camada 1
        self.fc2 = nn.Linear(256, 128)    # camada 1 → camada 2
        self.fc3 = nn.Linear(128, 10)     # saída (10 classes)

        """
        activation é passada como parâmetro

        Isso permite testar:
        - nn.ReLU()
        - nn.Tanh()
        - nn.Sigmoid()
        """
        self.activation = activation

        """
        Vamos salvar as ativações de cada camada

        Isso é ESSENCIAL para medir sparsity
        """
        self.activations = []

    def forward(self, x):
        """
        Forward pass = como os dados passam pela rede
        """

        # Flatten: transforma imagem 28x28 → vetor 784
        x = x.view(x.size(0), -1)

        # Camada 1
        x = self.fc1(x)
        x = self.activation(x)

        """
        Salvamos a ativação dessa camada

        detach() = remove do grafo de gradiente
        (economiza memória)
        """
        self.activations.append(x.detach())

        # Camada 2
        x = self.fc2(x)
        x = self.activation(x)
        self.activations.append(x.detach())

        # Camada final (sem ativação)
        x = self.fc3(x)

        return x