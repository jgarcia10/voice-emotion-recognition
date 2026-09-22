# "A guide to convolution arithmetic for deep learning" — slide-ready summary

Source: Vincent Dumoulin & Francesco Visin, *A guide to convolution arithmetic for deep learning*,
arXiv:1603.07285 (fetched 2026-09-22; PDF saved as `conv-arithmetic.pdf`, source saved as `conv-arithmetic-src.tar.gz`).
Animated GIFs from https://github.com/vdumoulin/conv_arithmetic (MIT licence, see `conv-arithmetic-LICENSE.txt`).

---

## Output-size relationships (padding / stride)

Notation: `i` = input size, `k` = kernel size, `s` = stride, `p` = zero-padding (per side), `o` = output size, all per spatial dimension.

- **No padding, unit stride** (Relationship 1): `o = (i − k) + 1`
- **Zero padding, unit stride** (Relationship 2): `o = (i − k) + 2p + 1`
- **"Same" padding** (odd kernel, `k = 2n+1`, output size = input size) (Relationship 3): achieved with `p = ⌊k/2⌋`, giving `o = i`
- **Full padding** (`p = k − 1`, unit stride) (Relationship 4): `o = i + (k − 1)`
- **No padding, arbitrary stride** (Relationship 5): `o = ⌊(i − k) / s⌋ + 1`
- **General case — zero padding + arbitrary stride** (Relationship 6):

```
o = ⌊(i + 2p − k) / s⌋ + 1
```

This is the same formula as CS231n's `(W − F + 2P)/S + 1` (the paper adds an explicit floor to handle strides that don't divide evenly). Pooling follows the analogous relationship with no padding (Relationship 7): `o = ⌊(i − k)/s⌋ + 1`.

---

## Dilated convolution: definition and effective kernel size

**Definition.** A dilated (a.k.a. "atrous") convolution inserts `d − 1` spaces between consecutive kernel elements, where `d` is the dilation rate (`d = 1` is an ordinary, non-dilated convolution). This lets a kernel cover a much larger area of the input without adding parameters or computation — only cheaper "gaps" are added.

**Effective kernel size:**

```
k̂ = k + (k − 1)(d − 1)
```

**General output-size formula with dilation (Relationship 15), combining padding, stride, and dilation:**

```
o = ⌊(i + 2p − k − (k − 1)(d − 1)) / s⌋ + 1
```

i.e. Relationship 6 with `k` replaced by the effective kernel size `k̂`.

---

## Receptive-field growth for stacked dilated convolutions (dilations 1, 2, 4, 8, …)

**Plain-English explanation.** Stacking several dilated convolutional layers with exponentially increasing dilation rates (1, 2, 4, 8, 16, 32, …) — the scheme popularized by WaveNet for raw audio — lets the receptive field of the stack grow *exponentially* with depth while keeping the parameter count per layer fixed (small kernels, e.g. 3×3 or a 3-tap 1-D filter). Each additional dilated layer adds `(k̂ − 1)` to the total receptive field, where `k̂` is that layer's own effective kernel size — so doubling the dilation at each layer roughly doubles the "reach" added per layer, giving receptive field that grows far faster than a plain (non-dilated) stack of the same depth, where each layer would only add `(k − 1)`.

**Worked example — 3×3 kernels, dilations 1, 2, 4, 8, 16, 32 (stride 1, unit-strided stack):**

For `k = 3`, effective kernel size at dilation `d`: `k̂(d) = 3 + 2(d − 1) = 2d + 1`.

| Layer | dilation d | k̂ = 2d+1 | RF after this layer = RF_prev + (k̂ − 1) |
|---|---|---|---|
| 1 | 1  | 3  | 1 + 2  = 3   |
| 2 | 2  | 5  | 3 + 4  = 7   |
| 3 | 4  | 9  | 7 + 8  = 15  |
| 4 | 8  | 17 | 15 + 16 = 31 |
| 5 | 16 | 33 | 31 + 32 = 63 |
| 6 | 32 | 65 | 63 + 64 = **127** |

**Result: receptive field = 127** after 6 stacked 3×3 convolutions with dilations 1, 2, 4, 8, 16, 32 — matching the target check. (General closed form for this doubling scheme starting from RF=1 with kernel 3: `RF = 2^(n+1) − 1` after `n` layers with dilations `1, 2, …, 2^(n−1)`; for `n = 6`: `2^7 − 1 = 127`.)
