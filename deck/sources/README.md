# CNN teaching sources for the class deck

Gathered 2026-09-22. Two free sources, each distilled into a slide-ready summary. No code from
these sources is reused verbatim beyond short formulas/quotes for teaching purposes.

## Files

| File | Source URL | Licence | One-line slide attribution |
|---|---|---|---|
| `cs231n-raw.html` | https://cs231n.github.io/convolutional-networks/ | No explicit content licence stated on page; site repo's `LICENSE` file (MIT, Copyright (c) 2015 Andrej Karpathy) covers the Jekyll site code, ambiguous for note text — see caveat in `cs231n-summary.md` | Source: Stanford CS231n, "Convolutional Neural Networks (CNNs / ConvNets)" notes, cs231n.github.io/convolutional-networks/ |
| `cs231n-convnets.md` | (converted from `cs231n-raw.html` via pandoc) | same as above | same as above |
| `cs231n-summary.md` | derived/summarized from the above | own text, CC-style teaching use of underlying formulas which are standard/uncopyrightable facts | Source: Stanford CS231n course notes (cs231n.github.io/convolutional-networks/), summarized for teaching |
| `conv-arithmetic.pdf` | https://arxiv.org/pdf/1603.07285 | arXiv non-exclusive licence to distribute (standard arXiv terms; authors retain copyright) | Dumoulin & Visin, "A guide to convolution arithmetic for deep learning," arXiv:1603.07285, 2016 |
| `conv-arithmetic-src.tar.gz` | https://arxiv.org/e-print/1603.07285 | same as above | same as above |
| `conv-arithmetic-summary.md` | derived/summarized from `conv-arithmetic.pdf` | own text; formulas are standard technical facts | Source: Dumoulin & Visin, arXiv:1603.07285, summarized for teaching |
| `conv-arithmetic-LICENSE.txt` | https://raw.githubusercontent.com/vdumoulin/conv_arithmetic/master/LICENSE | MIT License, Copyright (c) 2016 (holder name left blank in upstream file; repo owned/authored by Vincent Dumoulin) | — (licence record, not slide content) |
| `gifs/no_padding_no_strides.gif` | https://raw.githubusercontent.com/vdumoulin/conv_arithmetic/master/gif/no_padding_no_strides.gif | MIT (see `conv-arithmetic-LICENSE.txt`) | Animation: Dumoulin & Visin, conv_arithmetic (github.com/vdumoulin/conv_arithmetic), MIT licence |
| `gifs/same_padding_no_strides.gif` | https://raw.githubusercontent.com/vdumoulin/conv_arithmetic/master/gif/same_padding_no_strides.gif | MIT (see `conv-arithmetic-LICENSE.txt`) | Animation: Dumoulin & Visin, conv_arithmetic (github.com/vdumoulin/conv_arithmetic), MIT licence |
| `gifs/padding_strides.gif` | https://raw.githubusercontent.com/vdumoulin/conv_arithmetic/master/gif/padding_strides.gif | MIT (see `conv-arithmetic-LICENSE.txt`) | Animation: Dumoulin & Visin, conv_arithmetic (github.com/vdumoulin/conv_arithmetic), MIT licence |
| `gifs/dilation.gif` | https://raw.githubusercontent.com/vdumoulin/conv_arithmetic/master/gif/dilation.gif | MIT (see `conv-arithmetic-LICENSE.txt`) | Animation: Dumoulin & Visin, conv_arithmetic (github.com/vdumoulin/conv_arithmetic), MIT licence |
| `frames/no_padding_no_strides-first.png`, `-mid.png` | extracted frame(s) of the GIF above (frame 0 and frame 2 of 4) | MIT (derivative of the GIF above) | Frame from Dumoulin & Visin, conv_arithmetic, MIT licence |
| `frames/same_padding_no_strides-first.png`, `-mid.png` | extracted frame(s) of the GIF above (frame 0 and frame 12 of 25) | MIT (derivative of the GIF above) | Frame from Dumoulin & Visin, conv_arithmetic, MIT licence |
| `frames/padding_strides-first.png`, `-mid.png` | extracted frame(s) of the GIF above (frame 0 and frame 4 of 9) | MIT (derivative of the GIF above) | Frame from Dumoulin & Visin, conv_arithmetic, MIT licence |
| `frames/dilation-first.png`, `-mid.png` | extracted frame(s) of the GIF above (frame 0 and frame 4 of 9) | MIT (derivative of the GIF above) | Frame from Dumoulin & Visin, conv_arithmetic, MIT licence |

## Notes

- The CS231n notes page itself states no explicit content licence; the hosting repository's
  `LICENSE` file (MIT, Andrej Karpathy) most directly covers the site's Jekyll template/code.
  Treat direct verbatim reuse of note text with normal academic fair-use / attribution practice
  (cite source clearly on the slide, as given above) rather than as unrestricted MIT content.
- arXiv preprints are distributed under arXiv's standard non-exclusive licence to distribute;
  the paper's own copyright is retained by Dumoulin & Visin (2016). Standard academic citation
  (as given above) is sufficient for classroom slide use.
- The `conv_arithmetic` GitHub repo (GIFs) is explicitly MIT-licensed and is safe to embed frames
  from directly in slides, with attribution as given above.
- Frame indices for `-mid.png` were chosen as the midpoint of each GIF's total frame count
  (`no_padding_no_strides`: 4 frames -> mid=2; `same_padding_no_strides`: 25 frames -> mid=12;
  `padding_strides`: 9 frames -> mid=4; `dilation`: 9 frames -> mid=4), all zero-indexed.
