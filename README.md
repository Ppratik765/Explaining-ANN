# Explaining-ANN

## 1. Role of Layers and Nodes
An Artificial Neural Network (ANN) consists of structural layers, where each layer contains a set of nodes (neurons).

* Input Layer: This layer represents raw data. It performs no mathematical operations. Each node holds a single scalar value from the input vector $\vec{x}$.
* Hidden Layers: This layer extracts features and creates abstract representations of data. Each node acts as a local mathematical function. It computes a weighted sum of all inputs from the previous layer, adds a bias, and runs the result through a non-linear activation function.
* Output Layer: This layer formulates the final prediction. Nodes translate hidden features into probabilities for classification tasks or continuous values for regression tasks.

------------------------------
## 2. Forward Propagation (The Matrix Math)
Information passes forward through matrix multiplications. The mathematical operations from layer $l-1$ to layer $l$ follow two primary steps.
## Step A: The Weighted Sum (Linear Transformation)
Every node in layer $l$ is connected to every node in layer $l-1$. Each connection has a weight. To calculate the raw input $z$ for a node, the network multiplies each input by its weight and adds a bias.
For a single node $j$ in layer $l$:
$$z_j^l = \sum_{k} (w_{jk}^l \cdot a_k^{l-1}) + b_j^l$$ 
For the entire layer, this is written efficiently using matrix multiplication:
$$\vec{z}^l = W^l \vec{a}^{l-1} + \vec{b}^l$$ 

* $\vec{a}^{l-1}$ is the vector of activations from the previous layer.
* $W^l$ is the Weight Matrix where row $j$ contains the weights for node $j$.
* $\vec{b}^l$ is the Bias Vector for layer $l$.
* $\vec{z}^l$ is the Weighted Input Vector.

## Step B: Activation Function (Non-Linearity)
Without non-linear transformations, a deep network collapses mathematically into a single linear equation ($y = mx + c$). The network passes $\vec{z}^l$ through a non-linear Activation Function ($\sigma$) to learn complex boundaries.
$$\vec{a}^l = \sigma(\vec{z}^l)$$ 
Common activation functions include:

* ReLU (Rectified Linear Unit): $f(z) = \max(0, z)$ (Prevents vanishing gradients in hidden layers).
* Sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}$ (Squashes values between $0$ and $1$, used for binary probability).
* Softmax: Used in the final output layer for multi-class classification to turn raw scores into probabilities that sum to 1. [1] 

------------------------------
## 3. Measuring Error: The Loss Function
Once data reaches the final layer $L$, the network outputs its prediction $\vec{a}^L$ (or $\hat{y}$). It calculates error against the true target $\vec{y}$ using a Loss Function ($C$).

* Mean Squared Error (MSE) (For Regression):
$$C = \frac{1}{2} \Vert{}\vec{y} - \vec{a}^L\Vert{}^2$$ 
* Cross-Entropy Loss (For Classification):
$$C = -\sum_{i} y_i \ln(a_i^L)$$ 

------------------------------
## 4. Backpropagation (The Calculus)
To minimize the loss $C$, the network calculates how sensitive the error is to changes in every single weight ($w_{jk}^l$) and bias ($b_j^l$). This is calculated using the Calculus Chain Rule.
The gradient of the loss with respect to a weight in layer $l$ is calculated as:
$$\frac{\partial C}{\partial w_{jk}^l} = \frac{\partial C}{\partial a_j^l} \cdot \frac{\partial a_j^l}{\partial z_j^l} \cdot \frac{\partial z_j^l}{\partial w_{jk}^l}$$ 
Breaking down these three derivatives:

   1. How much the output affects the loss: $\frac{\partial C}{\partial a_j^l}$
   2. How much the weighted sum affects the output: $\frac{\partial a_j^l}{\partial z_j^l} = \sigma'(z_j^l)$ (The derivative of the activation function).
   3. How much the weight affects the weighted sum: $\frac{\partial z_j^l}{\partial w_{jk}^l} = a_k^{l-1}$

#### Combining these terms gives the error gradient for that specific weight:
#### $$\frac{\partial C}{\partial w_{jk}^l} = \delta_j^l \cdot a_k^{l-1}$$ 
#### (Where $\delta_j^l = \frac{\partial C}{\partial z_j^l}$ represents the total error vector of layer $l$).
------------------------------
## 5. Optimization: Gradient Descent
Once calculus provides the gradients (the direction of steepest error increase), the system takes a step in the opposite direction to reduce the error. [2] 
Every weight and bias is updated using a parameter called the Learning Rate ($\eta$), which controls the step size: [3] 
$$w_{jk}^l \leftarrow w_{jk}^l - \eta \frac{\partial C}{\partial w_{jk}^l}$$ 
$$b_j^l \leftarrow b_j^l - \eta \frac{\partial C}{\partial b_j^l}$$ 
If $\eta$ is too large, the network overshoots the minimum error. If it is too small, training requires too much computational time.
