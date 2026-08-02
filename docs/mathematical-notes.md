# Mathematical notes

Full derivations for the three backward passes that are easy to get
wrong and hard to debug without gradient checking. Everything here has
a corresponding numerical gradient check in `tests/`.

## Softmax backward

For a single row `x` with `w = softmax(x)`:

```
w_i = exp(x_i) / sum_j exp(x_j)
```

Differentiating `w_i` with respect to `x_j`:

```
d(w_i)/d(x_j) = w_i * (1[i=j] - w_j)
```

(product rule on `exp(x_i) / sum_j exp(x_j)`; the `1[i=j]` term comes
from the numerator, the `-w_j` term from the denominator's dependence
on every `x_j`.)

Given an upstream gradient `dw` (the gradient of the loss with respect
to `w`), the vector-Jacobian product is:

```
dx_i = sum_j dw_j * d(w_j)/d(x_i)
     = sum_j dw_j * w_j * (1[i=j] - w_i)
     = dw_i * w_i - w_i * sum_j dw_j * w_j
     = w_i * (dw_i - sum_j dw_j * w_j)
```

In vector form, per row:

```
dx = w * (dw - sum(dw * w))
```

This is `softmax_cross_entropy`'s and `scaled_dot_product_attention`'s
softmax backward, in `trainer.py` and `attention.py` respectively.

## Layer norm backward

Forward pass, per row, over the last axis:

```
mu    = mean(x)
var   = mean((x - mu)^2)
x_hat = (x - mu) / sqrt(var + eps)
y     = gamma * x_hat + beta
```

`mu` and `var` both depend on every element of `x`, so `dx` is not
simply `d_output * gamma / std`. Start from `dx_hat = d_output * gamma`
and differentiate `x_hat = (x - mu) / std` with respect to `x_k`,
accounting for `mu` and `var`'s dependence on `x_k`:

```
d(x_hat_i)/d(x_k) = (1[i=k] - 1/n) / std
                     - (x_i - mu) * (x_k - mu) / (n * std^3)
                   = (1[i=k] - 1/n) / std - x_hat_i * x_hat_k / (n * std)
```

Contracting with `dx_hat` and summing over `i`:

```
dx_k = sum_i dx_hat_i * d(x_hat_i)/d(x_k)
     = (1/std) * (dx_hat_k - mean(dx_hat) - x_hat_k * mean(dx_hat * x_hat))
```

In array form, per row, with `n` the feature dimension:

```
dx = (1/n) * std_inv * (n * dx_hat - sum(dx_hat) - x_hat * sum(dx_hat * x_hat))
```

which is what `LayerNorm.backward` computes. `d_gamma` and `d_beta` are
plain sums of `d_output * x_hat` and `d_output` over every row, since
`gamma` and `beta` are shared across rows.

## Scaled dot-product attention backward

Forward pass:

```
scores  = (Q K^T) / sqrt(d_k) + mask
weights = softmax(scores)
output  = weights V
```

Working backward from `d_output`:

**dV.** `output = weights @ V`, linear in `V`, so:

```
dV = weights^T @ d_output
```

**d_weights.** Also linear in `weights`:

```
d_weights = d_output @ V^T
```

**d_scores.** `weights = softmax(scores)`, so apply the softmax
backward derived above, row by row:

```
d_scores = weights * (d_weights - sum(d_weights * weights, axis=-1))
```

The additive mask has zero gradient (it is a constant, not a learned
value), so it drops out here.

**dQ and dK.** `scores = (Q K^T) / sqrt(d_k)` before the mask is added.
For `C = A B^T`: `dA = dC @ B` and `dB = dC^T @ A`. With
`A = Q / sqrt(d_k)` and `B = K` (equivalently, absorbing the scale into
`d_scores` directly):

```
dQ = (d_scores / sqrt(d_k)) @ K
dK = (d_scores / sqrt(d_k))^T @ Q
```

`scaled_dot_product_attention_backward` computes exactly these three,
reusing `Q`, `K`, `V`, and `weights` cached from the forward pass.
