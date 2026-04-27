# Comparing ReLU vs Tanh in Practice

This is a mini project I developed to better understand, in practice, how different activation functions impact the training of neural networks.

The idea was to apply a concept from the paper *Deep Sparse Rectifier Neural Networks* (Glorot, Bordes, Bengio), which discusses the use of ReLU functions and their relationship with **sparsity** in deep networks.

---

## Objective

To compare the behavior of two activation functions:

- **ReLU (Rectified Linear Unit)**
- **Tanh (Hyperbolic Tangent)**

Focusing on two main aspects:
- Training convergence (loss)
- Activation sparsity

---

## Methodology

- Two models with the **same architecture**
- Only difference: activation function (ReLU vs Tanh)
- Training for 5 epochs
- Evaluation based on:
  - Loss per epoch
  - Sparsity (proportion of zero activations)

---

## -> Results

### Training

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

## Interpretation

- **ReLU converged faster** and reached a lower final loss
- **Tanh showed slower learning**
- **ReLU produced significant sparsity (~50%)**, while Tanh produced no zero activations

This happens because:

- ReLU “turns off” neurons when the input is negative
- Tanh always produces non-zero outputs

---

## Connection with the Paper

The paper shows that ReLU networks:

- Create sparse representations (with real zeros)
- Improve gradient flow
- Can train deep networks more effectively

This behavior clearly appeared in this experiment.

---

## Learnings

This project helped me:

- Understand the practical impact of activation functions
- See how theoretical concepts show up in real experiments
- Explore the idea of **sparsity in neural networks**

---

## Next Steps

- Train for more epochs
- Test on different datasets
- Compare with other activations (Leaky ReLU, ELU)
- Evaluate beyond loss metrics

---

## Reference

- Glorot, X., Bordes, A., Bengio, Y.  
  *Deep Sparse Rectifier Neural Networks* (2011)