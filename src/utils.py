import torch
from torchvision import datasets, transforms

def get_data():
    """
    Essa função baixa e prepara o dataset MNIST.

    MNIST = dataset clássico de dígitos (0–9)
    Cada imagem tem 28x28 pixels (total: 784 entradas)

    Aqui estamos transformando as imagens em tensores (matrizes numéricas),
    que é o formato que o PyTorch entende.
    """

    # Converte imagem para tensor (valores entre 0 e 1)
    transform = transforms.ToTensor()
    
    # Dataset de treino
    train = datasets.MNIST(
        root='./data',        # pasta onde os dados serão salvos
        train=True,           # define como treino
        download=True,        # baixa automaticamente se não existir
        transform=transform   # aplica transformação
    )

    # Dataset de teste
    test = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    """
    DataLoader:
    Divide os dados em "lotes" (batches)

    Por que isso é importante?
    - Mais eficiente computacionalmente
    - Permite usar GPU
    - Estabiliza o treino
    """

    train_loader = torch.utils.data.DataLoader(
        train,
        batch_size=64,   # 64 imagens por vez
        shuffle=True     # embaralha os dados (evita viés)
    )

    test_loader = torch.utils.data.DataLoader(
        test,
        batch_size=64
    )

    return train_loader, test_loader


def calculate_sparsity(activations):
    """
    Calcula a SPARSITY (esparsidade) das ativações.

    Sparsity = porcentagem de valores iguais a zero

    Isso é MUITO importante porque:
    - ReLU tende a gerar muitos zeros
    - Isso simula comportamento do cérebro (poucos neurônios ativos)
    """

    total = 0   # total de valores
    zeros = 0   # quantos são zero

    for act in activations:
        """
        act é um tensor contendo as ativações de uma camada

        Exemplo:
        [0.0, 1.2, 0.0, 3.4, 0.0]
        """
        total += act.numel()  # número total de elementos
        
        # Conta quantos elementos são exatamente zero
        zeros += (act == 0).sum().item()

    sparsity = zeros / total

    return sparsity