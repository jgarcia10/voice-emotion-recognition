# CS231n "Convolutional Networks" — slide-ready summary

Source: Stanford CS231n course notes, *Convolutional Neural Networks (CNNs / ConvNets)*
https://cs231n.github.io/convolutional-networks/ (fetched 2026-09-22; full text saved as `cs231n-convnets.md`)

---

## (a) Convolution layer: local connectivity, receptive field, filters/depth, parameter sharing

**Plain-English explanation.** Instead of connecting every input pixel to every neuron (as a fully-connected layer would — impossibly expensive for images), a convolutional layer connects each neuron only to a small local patch of the input, called its **receptive field** (equal to the filter's width/height), but to the *full depth* of the input volume. A layer uses a whole bank of such filters ("depth" of the output = number of filters); each filter slides across the image and produces one 2-D activation map, and the maps are stacked to form the output volume. Crucially, all neurons within one activation map share the same filter weights (**parameter sharing**), which encodes the assumption that a useful feature detector (e.g. an edge detector) is useful everywhere in the image, and it cuts parameter count enormously (e.g. from ~105M to ~35K weights for AlexNet's first layer).

**Formula (parameter count):** for a filter of size F×F, input depth D₁, and K filters, the layer has F·F·D₁ weights per filter → (F·F·D₁)·K weights + K biases total (with parameter sharing).

---

## (b) Output size formula and worked 2-D example

**Plain-English explanation.** Three hyperparameters control the spatial size of a conv layer's output: the filter/receptive-field size **F**, the **stride S** (how many pixels the filter moves each step), and the zero-**padding P** added around the input border. Padding lets you control how much the spatial size shrinks (or preserve it exactly), and stride controls how much the output is subsampled. Not every combination of W, F, S, P produces an integer output size — if it doesn't, the configuration is invalid ("neurons don't fit neatly").

**Exact formula (per spatial dimension):**

```
output_size = (W − F + 2P) / S + 1
```

where W = input size, F = filter size, S = stride, P = zero-padding (applied to both sides).

**Worked 2-D example (from the notes):** input volume W₁=5, H₁=5, D₁=3; CONV layer with K=2 filters of size F=3×3, stride S=2, padding P=1.
- Spatial output size: (5 − 3 + 2·1)/2 + 1 = 4/2 + 1 = **3**
- Output volume: 3 × 3 × 2 (K=2 depth, one activation map per filter)

**1-D sanity example (also in the notes):** input size W=7, filter F=3, stride S=1, pad P=0 → (7−3+0)/1+1 = 5×5... i.e. output 5. With stride S=2 → output 3.

**Constraint example:** W=10, F=3, P=0, S=2 → (10−3+0)/2+1 = 4.5 → not an integer → invalid configuration.

---

## (c) Pooling

**Plain-English explanation.** A pooling layer sits between conv layers and downsamples each depth slice independently along width and height (depth is untouched), reducing the spatial size (hence parameter count and computation) and providing a small amount of translation robustness. The dominant form is **max pooling** with 2×2 filters and stride 2, which discards 75% of the activations by keeping only the maximum value in each 2×2 window.

**Formula (per spatial dimension), same idea as conv but usually no padding:**

```
output_size = (W − F) / S + 1
```

Common configuration: F=2, S=2 (non-overlapping) or F=3, S=2 (overlapping, less common). Depth D₂ = D₁ unchanged.

---

## (d) Conv → ReLU → Pool stack and why depth builds hierarchical features

**Plain-English explanation.** A typical ConvNet architecture stacks blocks of `CONV → RELU`, periodically followed by `POOL`, repeated several times, and finished with one or more fully-connected layers for classification (e.g. `INPUT → [[CONV → RELU]*N → POOL?]*M → [FC → RELU]*K → FC`). The convolution extracts local features and the non-linearity (ReLU) lets the network represent non-linear functions; pooling shrinks the spatial resolution so later layers see a larger effective portion of the original image cheaply. Because each layer's receptive field builds on the previous layer's already-local features, stacking many such layers lets the network progressively compose low-level features (edges, colors) in early layers into mid-level parts (textures, motifs) and eventually high-level, whole-object or whole-pattern representations in deeper layers — a hierarchy of increasingly abstract, increasingly large-receptive-field features.

---

## (e) Treating a spectrogram as an image, and "translation invariance"

**Plain-English explanation.** A spectrogram is a 2-D array of magnitude/energy values indexed by **time** (one axis) and **frequency** (the other axis) — formally just like a grayscale (or multi-channel, e.g. mel-band) image, so a CNN can be applied to it exactly as it would to a photograph: small filters slide over local time-frequency patches, and depth stacks multiple learned feature maps. "Translation invariance" in this context means: because the same filter weights are shared across all positions (parameter sharing, see (a)), a pattern the network has learned to detect — e.g. a particular harmonic structure, formant transition, or vowel-like energy pattern — is detected wherever in time (and, less naturally, wherever in frequency) it occurs, without needing to relearn it at every position. This is useful for speech/emotion features that can occur at different moments in an utterance, though note that *frequency*-axis translation is not physically meaningful the way *time*-axis translation is (shifting frequency changes pitch/timbre), so full 2-D translation invariance is a convenient approximation rather than an exact physical symmetry, and some architectures pool only across time for this reason.

---

## Licence / terms of the CS231n notes site

The fetched page (https://cs231n.github.io/convolutional-networks/) carries **no explicit licence or copyright statement in its own text or footer** — checked directly in the saved HTML (`cs231n-raw.html`); the footer only contains social-media links, no copyright/licence line.

The GitHub repository that hosts the site, `cs231n/cs231n.github.io`, does contain a `LICENSE` file at its root stating the **MIT License, Copyright (c) 2015 Andrej Karpathy** (verified via GitHub API, https://github.com/cs231n/cs231n.github.io/blob/master/LICENSE). This MIT license most directly covers the Jekyll site *code/template*; it is ambiguous whether it is intended to cover the lecture-note *text content* itself (course notes are commonly treated as "free to use for teaching with attribution" but Stanford/instructor practice for this specific repo does not state this explicitly on the notes page).

**Recommended slide citation (safe, attribution-based) given this ambiguity — see `deck/sources/README.md` for the exact one-line string to use.**
