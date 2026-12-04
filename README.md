# splotch.jl

[![Build Status](https://github.com/LudwigBoess/splotch.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/LudwigBoess/splotch.jl/actions/workflows/CI.yml?query=branch%3Amain)

**A modified Julia port of [Splotch](https://github.com/splotchviz/splotch)**, the ray tracer for
SPH simulations by K. Dolag, M. Reinecke, M. Rivi, C. Gheller, M. Krokos, T. Dykes and Z. Jin.
It renders Gadget/OpenGadget3 snapshots into images and movie frames on CPUs and on GPUs
(NVIDIA, AMD, Intel, Apple) through KernelAbstractions.jl, on one or many processes.

This is not the original Splotch. The rendering model (Gaussian splats, emission and absorption
along the line of sight, Splotch colour maps and parameters) is the same, but the code is a new
implementation: parameters are TOML files, Gadget input goes through GadgetIO.jl, multi-process
rendering uses Distributed.jl, and several behaviours differ from C++ Splotch (see
[Differences from C++ Splotch](#differences-from-c-splotch)). Images are meant to be visually
equivalent to C++ Splotch, not bit-identical: on the regression cases with the classic projections
the 8-bit images agree with C++ Splotch to PSNR 64–85 dB (SSIM ≥ 0.9998).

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

The palettes in `palettes/` and the sample decks in `test/data/` are copied from C++ Splotch.

## Quick start

```julia
pkg> add https://github.com/LudwigBoess/splotch.jl     # or `dev` a local checkout
julia> using splotch
julia> render("examples/r1_gas_stars.toml")             # writes r1_gas_stars_00000.png
```

From the shell: `julia --project=<env> bin/splotch.jl params.toml`. Legacy decks work directly
(`bin/splotch.jl demo.par`) or can be converted: `bin/splotch.jl --convert demo.par demo.toml`
(the converter never overwrites an existing file unless `--force` is given and lists every key it
drops).

A minimal parameter file:

```toml
[input]
snapshot = "/path/snapdir_%03d/snap_%03d"     # %03d is replaced by the snapshot number
fidx = 45

[[species]]
name = "gas"
ptype = 0
size = { block = "HSML", fac = 0.5 }
color = { block = "TEMP", log = true }
intensity = { block = "RHO", log = true }
colormap = "inferno"                           # ColorSchemes.jl name, bundled palette or .pal file

[camera]
position = [0.0, 0.0, 20000.0]
lookat = [0.0, 0.0, 0.0]
sky = [0.0, 1.0, 0.0]
fov = 15.0

[output]
file = "frame_"
xres = 1920
yres = 1080
```

All parameters, their defaults and meanings: [docs/parameters.md](docs/parameters.md) (generated
with `splotch.parameter_reference()`). Unknown keys are an error. Examples in `examples/`: gas and
stars, independent absorption, a cosmic-ray quantity computed by a user function, a camera orbit
with time interpolation, a colour bar and time stamp in the frame, an Aurora multi-GPU job script
and frame → MP4 assembly.

## CPUs

`render.backend = "cpu"` (the default) renders with all Julia threads (`julia -t <n>`). On one
Aurora node (2 × 52 cores, `-t 104`) a frame of 2–4 million particles takes 0.10–0.16 s at 1080p
and 0.26–0.45 s at 4K, 1.1–1.3 times the time of C++ Splotch with 104 OpenMP threads (compositing
0.9–1.1 times).

## GPUs

Set `render.backend` to `"cuda"`, `"rocm"`, `"oneapi"` or `"metal"` and add the matching package
(CUDA.jl, AMDGPU.jl, oneAPI.jl, Metal.jl) to your environment; splotch loads it when needed. All
kernel arithmetic is Float32 and uses integer atomics only, so Metal works too.

**Aurora (Intel PVC):** `module use /soft/modulefiles; module load libraries/julia/1.13` configures
oneAPI.jl to use the system driver stack. One process per GPU tile: `ZE_AFFINITY_MASK=<0..11>`, or
let splotch select the tile from the launcher's local rank. The Intel compute runtime installs a
SIGSEGV handler that crashes multithreaded Julia at random; when splotch loads oneAPI it puts
Julia's handler back in front (splotch uses device memory only). If you load oneAPI yourself
before splotch, either run Julia with one thread or call `splotch.load_backend_package("oneapi")`
first. One PVC tile renders a 1080p frame of 2–4 million particles in 0.05–0.1 s.

**Checking a backend:** `julia validation/backend_check.jl cuda` (or `rocm`, `metal`, `oneapi`)
creates a temporary environment, renders five test scenes of a synthetic snapshot and compares
them with reference images rendered on the CPU (`test/reference/backend_check/`; criteria: 8-bit
SSIM ≥ 0.999 and mean absolute 8-bit difference ≤ 0.5 counts; the float rel L∞ is printed for
information, since one-ulp differences flip pixels at the hard splat edge). It prints a PASS/FAIL
table with render times and needs no external data.

## Movies

- **Frames:** a legacy scene table (`scenes.file`, header line names the parameters per column)
  or `[[scenes.frame]]` tables, each merged over the base configuration. Stereo pairs
  (`camera.eye_separation`) and cube faces (`camera.box`) as in C++ Splotch.
- **Time interpolation** between snapshots (`input.interpolation.mode` 1 linear, 2 cubic Hermite
  with velocities, 3 orbital); particles are matched by ID within each species, appearing and
  disappearing particles fade in and out.
- **No flicker:** `range = "first_frame"` freezes a field's normalisation range at the first frame.
- Particle data stay on the device for all frames that share them. With time interpolation the
  matched snapshot pair is uploaded once; interpolation, normalisation and colourisation of each
  frame run on the device. The next snapshot (pair) is read on another thread while frames render
  (`parallel.prefetch`), and image files are written on another thread while the next frame
  renders.
- Each frame writes its resolved parameters (`<frame>.toml`). Touching a file `stop` in the working
  directory ends the run after the current frame.
- **Colour bar and time stamp in the frame** (`[output.overlay]`, `examples/r1_overlay.toml`): a
  colour bar of one species over its final colour range, horizontal or vertical at any edge or
  corner, with white frame, ticks (decades and `m × 10ⁿ` minor ticks for `log` fields) and LaTeX
  tick labels and legend in New Computer Modern (MathTeXEngine + FreeType, no LaTeX installation
  needed); and a time stamp (cosmic age from the snapshot's cosmology, simulation time, redshift
  or scale factor). The overlay is drawn into the written 8-bit frames only (not the raw image),
  costs about 4 ms per new colour bar and 0.05 ms per frame once cached at 1080p, and is skipped
  for box faces. On dome masters it is laid out in a panel of given size in degrees along the
  front rim and wrapped onto the dome (`[output.overlay.dome]`): the colour bar follows a great
  circle, so it looks straight and parallel to the rim from the dome centre (`path = "elevation"`:
  constant height above the rim), and text keeps its size and shape on the dome. The final colour
  ranges of every frame are recorded in its `.toml` (`frame_info.color_range`).

  ```toml
  [[species]]
  colorbar = { label = 'T\;[\mathrm{K}]' }
  [output.overlay.colorbar]
  orientation = "vertical"
  position = "bottom_right"
  [output.overlay.time]
  quantity = "age"
  unit = "Gyr"
  ```
- `examples/frames_to_mp4.jl` assembles frames with FFMPEG.jl.
- **Combining two renders** (e.g. gas and shocks rendered separately) frame by frame:
  `merge_frames` writes per-channel weighted sums `clamp(wa·A + wb·B)`, reads each pair of input
  frames once (TGA from C++ Splotch, PNG, PPM) and uses all Julia threads. This replaces a shell
  loop of `composite -blend 100x15 gas shocks` and `composite -dissolve 20 shocks gas` calls with
  identical output:

  ```julia
  merge_frames("gas/dome_%04d.tga", "shocks/dome_%04d.tga", 0:962,
               "blended/dome_%04d.png" => (1.0, 0.15), "dissolved/dome_%04d.png" => (0.8, 0.2);
               alpha=true)
  ```

  or from the shell: `julia -t 16 bin/splotch.jl --merge gas/dome_%04d.tga shocks/dome_%04d.tga
  0:962 blended/dome_%04d.png=1,0.15 dissolved/dome_%04d.png=0.8,0.2 --alpha`. Both frames must
  have the same size.

## Many GPUs and nodes

```toml
[parallel]
manager = "elastic"        # "local" (processes on this host), "ssh" ($PBS_NODEFILE), "elastic" (mpiexec)
workers = 48
workers_per_node = 12
threads = 8
mode = "frame"             # "frame", "data", "hybrid" or "auto"
```

In frame mode every worker renders whole frames (no communication; scaling is limited only by the
number of frames). Data mode splits the particles over the workers and sums the images (additive
mode only); use it when one snapshot does not fit on one device. Hybrid mode uses groups of
`group_size` workers. `mode = "auto"` compares the particles of a frame (snapshot headers) with
the memory budget of the workers (`device_memory_fraction` of the device, `host_memory_fraction`
of the host memory shared by the workers on a node; `device_memory` and `memory` set them in
GiB) and takes frame mode if one worker holds them, else hybrid mode with the smallest groups that
hold them, else data mode.

**Snapshots larger than the memory** (`parallel.chunking`, default `"auto"`; also without
workers): when a process's share of the particles does not fit into its budget, it reads the
share in chunks; each chunk is rendered into a batch of frames and added to their float images in
host memory, and after the last chunk the images of the batch are summed over the group (frame k
on member k mod n, which also writes it). Frames with the same particle data form a batch; the
batch size follows from the host memory left for images, and each batch reads the share again
unless it fits into one chunk, which then stays loaded. `chunking = "always"` uses batches even
when the share fits: summing and writing are then spread over all workers instead of the
group's first one. Additive mode, Gadget input, no time interpolation. Give `min` and `max` of
every colour and intensity field, otherwise a first pass over the data finds the ranges.
Chunked frames equal the resident ones to Float32 summation order (largest difference 3·10⁻⁶ of
the image maximum on 9·10⁶ cells, identical 8-bit images). A small budget is exceeded by about
0.2 GiB of buffers and garbage (measured peaks 0.58 / 0.47 / 0.38 GiB for budgets of
0.6 / 0.3 / 0.15 GiB). With `manager = "elastic"` the master process starts the workers with
`mpiexec` (or `parallel.launcher`) and they connect back over the high-speed network; see
`examples/aurora_movie.pbs`.

## User functions

Quantities that are not stored as a block (temperatures, pressure ratios, spectra integrals),
particle filters and readers for other file formats are Julia functions in a file named by
`input.user_functions`: [docs/user_functions.md](docs/user_functions.md).

## Differences from C++ Splotch

Rendering semantics kept: camera frame and orientation (+sky maps downwards in the image, as in
C++; `output.flip_y` flips), perspective/orthographic projection, splat model (σ = 0.413·r,
truncation at 0.75·r, minimum pixel radius with the C++ intensity correction), normalisation
(log/asinh, ranges, clamping), colour maps, additive and compositing modes with the C++ sort
orders, post-processing order, periodic wrap, frame naming, 8-bit quantisation.

Changed:

- **Parameters** are TOML with strict keys (C++ ignores unknown keys). Defaults follow C++ except
  the output format (PNG). Each frame writes `<frame>.toml` instead of `<frame>.log`.
- **Renderer:** a tile-binned KernelAbstractions renderer on GPUs and, for `backend = "cpu"`, a
  threaded renderer that loops over each splat's pixels (separable Gaussian, vectorised compositing
  update; `render.cpu_renderer = "kernels"` selects the KernelAbstractions renderer on the CPU).
  Both evaluate the same splat model and agree to Float32 rounding. Native `exp` instead of the
  quantised table, circular footprints, Float32, arbitrary summation order in additive mode.
- **Gadget input:** every sub-file is read with its own INFO block (C++ uses sub-file 0 only and
  misreads OpenGadget3 snapshots whose sub-files differ in particle types). A block absent for a
  particle type selects the fallback value (C++ reads unrelated data). Vector colours with `log`
  treat values ≤ 0 like scalar colours.
- **Time interpolation:** particles are matched within each species, without the C++ gas/star ID
  patching; duplicate IDs pair in order of appearance. Missing partners in modes 2/3 are
  extrapolated with `x ± v·vfac` (C++ divides by `vfac`). The orbital solution uses the unique root
  in (0, 2π); for `x2 ≈ x1` it falls back to Hermite. Cosmic time from Cosmology.jl.
- **Independent absorption** (C++ compile option `INDEPENDENT_A`) is a runtime feature
  (`species.absorption`) with these C++ bugs fixed: absorption ignored without a dummy `A1` key,
  vector absorption read and normalised incorrectly and not scaled with the intensity, runs
  aborted for mixed absorption channels. Compositing uses the exact solution of the transfer
  equation for every particle. **C++ renders every particle whose absorption is below ≈ 0.0062 as
  pure emission**, which for typical cosmological renders drops most of the absorption. The
  default `render.absorption_taylor_limit = 0.0` (exact update for every particle) is deliberate;
  set it to `0.0062` to reproduce the C++ images.
- **Dome and panorama** projections render a cube map with the perspective renderer and resample
  it; the face splats are ellipses (the perspective image of a sphere), so splat sizes are
  continuous across faces. Additive mode only, as in C++. Compared with the C++ `new_renderer` the
  images have about 2 % more flux (the C++ angular kernel is truncated differently). Face splats
  that straddle a seam between two cube faces carry extra flux that grows with their angular
  size (about 1.4 % per degree of angular radius), so splats near the camera leave visible seams;
  on dome masters the particles above `camera.dome_exact_radius` (default 1°) are therefore drawn
  directly onto the master with the splat profile evaluated at the exact impact parameter of each
  pixel's ray, which is seamless and, for scenes with many large splats, faster than the cube
  faces. Panoramas still draw every particle through the cube faces.
- **Multi-process rendering** uses Distributed.jl instead of MPI, with frame/data/hybrid modes;
  workers read their share of the snapshot directly (no rank-0 reading).
- **Removed:** readers other than Gadget (use a custom reader), background images, the booster,
  the CUDA/OpenCL/MIC code paths, the previewer; compile-time options are runtime options
  (`NO_I_NORM` → `intensity.normalize = false`, `LONGIDS` is automatic).
- The `stop` file is honoured only when created or touched after the run started (C++ deletes it
  at start-up).

## Tests

`julia --project -e 'using Pkg; Pkg.test()'` runs on synthetic snapshots with the CPU backend
(including local Distributed workers). `SPLOTCH_TEST_DATA=1` adds tests on OpenGadget3 snapshots
at their Aurora paths.

## License

GPL-2.0-or-later, like Splotch (see `LICENSE`).
