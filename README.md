# Comparando ReLU vs Tanh na prática

Este é um mini projeto que desenvolvi para entender melhor, na prática, como diferentes funções de ativação impactam o treinamento de redes neurais.

A ideia foi aplicar um conceito apresentado no artigo *Deep Sparse Rectifier Neural Networks* (Glorot, Bordes, Bengio), que discute o uso de funções ReLU e sua relação com **sparsity (esparsidade)** em redes profundas.

---

## Objetivo

Comparar o comportamento de duas funções de ativação:

- **ReLU (Rectified Linear Unit)**
- **Tanh (Tangente Hiperbólica)**

Focando em dois pontos principais:
- Convergência do treinamento (loss)
- Sparsity das ativações

---

## Metodologia

- Dois modelos com a **mesma arquitetura**
- Única diferença: função de ativação (ReLU vs Tanh)
- Treinamento por 5 épocas
- Avaliação da:
  - Loss por época
  - Sparsity (proporção de ativações iguais a zero)

---

## 📉 Resultados

### Treinamento

**ReLU**
Epoch 1, Loss: 262.1470
Epoch 2, Loss: 99.4430
Epoch 3, Loss: 66.8408
Epoch 4, Loss: 46.7260
Epoch 5, Loss: 36.7936


**Tanh**
Epoch 1, Loss: 272.6607
Epoch 2, Loss: 125.1423
Epoch 3, Loss: 83.9351
Epoch 4, Loss: 59.8294
Epoch 5, Loss: 44.9013


---

### Sparsity

- **ReLU:** 0.4927 (~49%)
- **Tanh:** 0.0000

---

## Interpretação

- A **ReLU convergiu mais rápido** e atingiu menor loss final
- A **Tanh teve aprendizado mais lento**
- A **ReLU gerou sparsity significativa (~50%)**, enquanto a Tanh não gerou ativações nulas

Isso acontece porque:

- A ReLU “desliga” neurônios quando a entrada é negativa
- Já a Tanh sempre produz valores diferentes de zero

---

## Conexão com o artigo

O artigo mostra que redes com ReLU:

- Criam representações esparsas (com zeros reais)
- Facilitam o fluxo de gradiente
- Podem treinar melhor redes profundas

Esse comportamento apareceu claramente neste experimento.

---

## Aprendizados

Esse projeto foi importante para:

- Entender na prática o impacto da função de ativação
- Ver como conceitos teóricos aparecem nos dados reais
- Explorar a ideia de **sparsity em redes neurais**

---

## Próximos passos

- Testar mais épocas
- Avaliar outros datasets
- Comparar com outras funções (Leaky ReLU, ELU)
- Medir impacto em métricas além da loss

---

## Referência

- Glorot, X., Bordes, A., Bengio, Y.  
  *Deep Sparse Rectifier Neural Networks* (2011)