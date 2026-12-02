# splotch.jl

[![Build Status](https://github.com/LudwigBoess/splotch.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/LudwigBoess/splotch.jl/actions/workflows/CI.yml?query=branch%3Amain)

**A modified Julia port of [Splotch](https://github.com/splotchviz/splotch)**, the ray tracer for
SPH simulations by K. Dolag, M. Reinecke, M. Rivi, C. Gheller, M. Krokos, T. Dykes and Z. Jin.
It renders Gadget/OpenGadget3 snapshots into images and movie frames on CPUs and on GPUs
(NVIDIA, AMD, Intel, Apple) through KernelAbstractions.jl.

This is not the original Splotch. The rendering model (Gaussian splats, emission/absorption along
the line of sight, Splotch colour maps and parameters) is the same, but the code is a new
implementation: parameters are TOML files, Gadget input goes through GadgetIO.jl, multi-process
rendering uses Distributed.jl, and several behaviours differ from C++ Splotch (listed below).
Output is meant to be visually equivalent to C++ Splotch, not bit-identical.

## Credits

Splotch was written by Klaus Dolag, Martin Reinecke, Marzia Rivi, Claudio Gheller, Mel Krokos,
Tim Dykes and Zhefan Jin. Please acknowledge Splotch as its authors request, and cite the code
papers:

- [Splotch: visualizing cosmological simulations](https://ui.adsabs.harvard.edu/abs/2008NJPh...10l5006D/abstract),
  New Journal of Physics 10, 125006 (2008).
- [High-performance astrophysical visualization using Splotch](https://ui.adsabs.harvard.edu/abs/2010arXiv1004.1302J/abstract),
  ICCS 2010.
- [CUDA-Splotch: GPU Visualization of Astrophysical Data](https://ui.adsabs.harvard.edu/abs/2013ASPC..475..103G/abstract),
  ADASS XXII (2013).

The palettes in `palettes/` are copied from C++ Splotch.

## License

GPL-2.0-or-later, like Splotch (see `LICENSE`).
