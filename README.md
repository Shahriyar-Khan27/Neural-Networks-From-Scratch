# Neural Networks — From Scratch to Hands-on Projects

A personal learning collection of notebooks where I built neural networks step by step — starting from a single neuron written by hand, all the way to training real models on real datasets using Keras.

---

## What I Learned

This series helped me truly understand what's happening inside a neural network — not just using a library, but actually coding the math myself before moving to higher-level tools.

---

## My Learning Path

### Step 1 — `NeuralNetworks_Coding_From_Scratch_Part1.ipynb`
**The very basics — just Python and NumPy, nothing else.**

This is where I started. No frameworks, no shortcuts — just coding neurons manually to understand what's actually happening.

- Coded a single neuron from scratch: `output = sum(w*x) + bias`
- Extended it to 4 inputs, then a full layer of 3 neurons
- Used loops with `zip(weights, biases)` to understand the structure
- Switched to NumPy: `np.dot(weights, inputs) + bias`
- Understood **why we transpose weights** when processing a batch of inputs
- Built a two-layer network using only NumPy

---

### Step 2 — `Coding layers Neural Network (3).ipynb`
**Building a full neural network library from scratch using OOP.**

After understanding the math, I organized everything into proper classes — the way real libraries are structured internally.

| Class | What it does |
|---|---|
| `Layer_Dense` | Random weight init, zero biases, forward pass |
| `Activation_ReLU` | `max(0, x)` applied element-wise |
| `Activation_Softmax` | Numerically stable: `exp(x - max(x)) / sum(exp)` |
| `Loss_CategoricalCrossentropy` | Manual cross-entropy with log |
| Accuracy metric | `argmax` comparison between predictions and targets |

- Used `nnfs` library to generate a spiral dataset (3 classes, non-linearly separable)
- Ran the full pipeline: `Dense → ReLU → Dense → Softmax → Loss → Accuracy`

---

### Step 3 — `_2_Hands_on_Projects_Vizuara_AI_Neural_Networks (1).ipynb`
**First real projects using Keras — two complete end-to-end problems.**

This is where things got exciting. I applied everything I learned to actual datasets.

#### Mini Project 1: Fashion MNIST Classification
- Dataset: 60,000 training images (28×28 grayscale), 10 clothing categories
- Classes: T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot
- Preprocessing: normalized pixels to [0, 1], split into train (55k) / val (5k) / test (10k)
- Architecture: `Flatten → Dense(300, ReLU) → Dense(100, ReLU) → Dense(10, Softmax)`
- Trained for 30 epochs; plotted loss and accuracy curves
- Evaluated on test set and visually compared predictions on sample images

#### Mini Project 2: California Housing Price Prediction
- Dataset: sklearn California Housing (8 features like income, house age, location)
- Task: Predict median house price (regression)
- Preprocessing: `StandardScaler` normalization, `random_state=42` splits
- Architecture: `Dense(30, ReLU) → Dense(1)`
- Loss: MSE | Optimizer: SGD (lr=1e-3) | Epochs: 20
- Plotted train vs. validation loss; compared predicted vs. actual prices

---

### Step 4 — `California housing Dataset.ipynb`
**A deeper dive into the California Housing project.**

Went back and explored the dataset more carefully before jumping into training.

- Inspected dataset shape at every split stage
- Viewed features as a labeled Pandas DataFrame
- Documented the `StandardScaler` step more explicitly
- Ran a per-sample prediction vs. actual comparison loop
- Also included Fashion MNIST as Part 1 for completeness

---

## Technologies Used

| Library | What I used it for |
|---|---|
| `tensorflow / keras` | Building and training models with the Sequential API |
| `numpy` | Manual neural network math and matrix operations |
| `matplotlib` | Visualizing training curves and sample predictions |
| `pandas` | Data inspection and history plotting |
| `scikit-learn` | California Housing dataset, train/val/test splits, StandardScaler |
| `nnfs` | Spiral dataset generation for from-scratch practice |

---

## Key Concepts I Understood

- How a single neuron computes its output (weighted sum + bias)
- Why we transpose the weight matrix when using batches
- How ReLU and Softmax activations work mathematically
- The difference between cross-entropy loss (classification) and MSE (regression)
- How to build neural networks using both raw NumPy and Keras
- What `compile → fit → evaluate → predict` actually does under the hood
- Data preprocessing: normalization, scaling, and proper train/val/test splits
- How to interpret training curves (overfitting, underfitting)

---

## Setup

```bash
pip install tensorflow numpy matplotlib pandas scikit-learn nnfs
```

Run notebooks in the order listed in the learning path above for the best experience.

---

## Reference

- *Neural Networks from Scratch* — [nnfs.io](https://nnfs.io)
- [Keras Documentation](https://keras.io)
- [Fashion MNIST Dataset](https://github.com/zalandoresearch/fashion-mnist)
- [scikit-learn California Housing](https://scikit-learn.org/stable/datasets/real_world.html)

---

## Credits

Learned this under the guidance of **Dr. Raj Dandekar**, Co-Founder of [Vizuara](https://vizuara.ai). His teaching made these complex concepts approachable and easy to understand.
