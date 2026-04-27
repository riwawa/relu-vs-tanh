import torch
import torch.nn as nn
import torch.optim as optim

def train(model, train_loader, epochs=5):
    """
    Função de treino da rede neural

    Aqui acontece o aprendizado:
    - forward pass
    - cálculo do erro
    - backpropagation
    - atualização dos pesos
    """

    # Função de perda (classificação)
    criterion = nn.CrossEntropyLoss()

    """
    Otimizador (como os pesos são atualizados)

    Adam = padrão moderno (rápido e eficiente)
    """
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        total_loss = 0

        for data, target in train_loader:
            """
            data = imagens
            target = rótulos (0–9)
            """

            # Zera gradientes acumulados
            optimizer.zero_grad()

            # Forward pass (previsão)
            output = model(data)

            # Calcula erro
            loss = criterion(output, target)

            """
            Backpropagation:
            calcula gradientes (derivadas)
            """
            loss.backward()

            """
            Atualiza pesos com base no gradiente
            """
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")