# Parameter reference

Generated from the schema with `splotch.parameter_reference()`. Unknown keys are an error.

## `input`

`format = "gadget"` reads Gadget format 1/2 snapshots through GadgetIO. `snapshot` is a path template: every `%0Nd` (or `%d`) is replaced by the snapshot number. `format = "custom"` calls the user function `reader` on each file in `files` (or matching `glob`). `format = "none"` renders no particles (colour-bar previews).

| key | type | default |
|---|---|---|
| `format` | String | "gadget" |
| `snapshot` | String | "" |
| `fidx` | Float64 | 0.0 |
| `periodic` | Bool | true |
| `boxsize` | Float64 | 0.0 |
| `user_functions` | String | "" |
| `reader` | String | "" |
| `files` | array of String | [] |
| `glob` | String | "" |
| `units` | UnitsSpec | table (defaults below) |
| `interpolation` | InterpolationSpec | table (defaults below) |

## `input.units`

Unit system of the simulation (cgs per internal unit), used for user functions and velocities.

| key | type | default |
|---|---|---|
| `l_unit` | Float64 | 3.085678e21 |
| `m_unit` | Float64 | 1.989e43 |
| `v_unit` | Float64 | 100000.0 |

## `input.interpolation`

Time interpolation between snapshots. `mode`: 0 off, 1 linear, 2 cubic Hermite with velocities, 3 orbital. Snapshots `base1 = floor(fidx/spacing)·spacing` and `base2 = base1 + spacing` unless given.

| key | type | default |
|---|---|---|
| `mode` | Int64 | 0 |
| `spacing` | Int64 | 1 |
| `base1` | Int64 (optional) | unset |
| `base2` | Int64 (optional) | unset |

## `[[species]]`

One rendered species (`[[species]]`). `colormap` is a ColorSchemes.jl name (e.g. `"inferno"`) or a path to a Splotch `.pal` file (relative to the TOML file). Vector colours need no colour map. Species without `absorption` absorb with `a = e + render.absorption_fallback` in compositing mode; `absorption_factor = 0` makes a species emit only. `colorbar` holds the legend and ticks of the species in the frame overlay.

| key | type | default |
|---|---|---|
| `name` | String | "" |
| `ptype` | Int64 | 0 |
| `size` | FieldSpec | table (defaults below) |
| `color` | FieldSpec | table (defaults below) |
| `intensity` | FieldSpec | table (defaults below) |
| `absorption` | FieldSpec (optional) | unset |
| `colormap` | String | "" |
| `colormap_reverse` | Bool | false |
| `brightness` | Float64 | 1.0 |
| `absorption_colormap` | String | "" |
| `absorption_factor` | Float64 | 1.0 |
| `filter` | HookSpec (optional) | unset |
| `colorbar` | ColorbarLabelSpec | table (defaults below) |

## `species.size / color / intensity / absorption`

One particle quantity of a species (`size`, `color`, `intensity` or `absorption`).

|                                  key |                                                                                                                                                           meaning |
| ------------------------------------:| -----------------------------------------------------------------------------------------------------------------------------------------------------------------:|
|                              `block` |                                                                                          Gadget block name; `"XXXX"` or a block missing from a file selects `fix` |
|                           `function` |                                                                                               name of a user function returning the quantity (instead of `block`) |
|                               `args` |                                                                                                                   table passed to the user function as `ctx.args` |
|                                `fac` |                                                                                                                                  factor applied to the raw values |
|                                `fix` |                                                                        value used when the block is missing (default: size 1, color 1, intensity 1, absorption 0) |
|                             `vector` |                                                                                                                3-component quantity (colour or absorption as RGB) |
|                                `log` |                                                                              normalise `log10` of the values; values ≤ 0 are excluded from the range and map to 0 |
|                              `asinh` |                                                                                          normalise `asinh` of the values (colour only; ignored when `log = true`) |
|                         `min`, `max` |                                                                                                range limits in transformed (log/asinh) space; default: data range |
|                              `range` | `"per_frame"` (data range of each loaded snapshot), `"first_frame"` (range of the first load, reused for the whole movie) or `"fixed"` (requires `min` and `max`) |
|                          `normalize` |                                                                                                 intensity only: `false` skips the normalisation (C++ `NO_I_NORM`) |
|                            `present` |                                                                                               particle types stored in the block, for files without an INFO block |
| `allow_nonfinite`, `nonfinite_value` |                                                                                                      user functions: replace non-finite values instead of failing |
|                         `whole_file` |                                                                                                                user functions: never split a file between workers |

| key | type | default |
|---|---|---|
| `block` | String | "XXXX" |
| `function` | String | "" |
| `args` | table | {} |
| `fac` | Float64 | 1.0 |
| `fix` | Float64 (optional) | unset |
| `vector` | Bool | false |
| `log` | Bool | false |
| `asinh` | Bool | false |
| `min` | Float64 (optional) | unset |
| `max` | Float64 (optional) | unset |
| `range` | String | "per_frame" |
| `normalize` | Bool | true |
| `present` | array of Int64 (optional) | unset |
| `allow_nonfinite` | Bool | false |
| `nonfinite_value` | Float64 | 0.0 |
| `whole_file` | Bool | false |

## `species.filter`

User function reference with arguments (particle filters).

| key | type | default |
|---|---|---|
| `function` | String | **required** |
| `args` | table | {} |

## `species.colorbar`

Legend of a species in the frame overlay's colour bar (`output.overlay.colorbar`). `label` is LaTeX, typeset in math mode unless it contains `$` (e.g. `'T\;[\mathrm{K}]'`). `ticks` is `"auto"` or an array of tick values in data units (before `log`/`asinh`). `scale = "log10"` labels a colour field whose values are already log10 of the quantity (e.g. returned by a user function) like a `log = true` field; `"auto"` follows the field's `log`/`asinh`.

| key | type | default |
|---|---|---|
| `label` | String | "" |
| `ticks` | String | array of Float64 (optional) | "auto" |
| `scale` | String | "auto" |

## `camera`

Camera position, target and up vector (`sky`), horizontal field of view in degrees. `center` (default: `position`) shifts the projection centre (stereo). `projection` is `"perspective"`, `"orthographic"`, `"dome"` (fisheye) or `"panorama"` (equirectangular). Particles closer than `zmin` or farther than `zmax` along the view axis are dropped. `eye_separation` (degrees) renders a stereo pair, `box = true` the six 90° cube faces. Dome and panorama frames are rendered into cube faces of `cubemap_face_factor` × (output pixels per 90°) and resampled; on dome masters, particles with an angular radius 2r/d above `dome_exact_radius` degrees (r: splat radius, d: distance) are drawn directly onto the master with the splat profile evaluated at the exact impact parameter of each pixel's ray, so large splats near the camera show no cube-face seams (0: all particles through the cube faces).

| key | type | default |
|---|---|---|
| `position` | array of Float64 | [0.0, 0.0, 0.0] |
| `lookat` | array of Float64 | **required** |
| `sky` | array of Float64 | [0.0, 0.0, 1.0] |
| `center` | array of Float64 (optional) | unset |
| `fov` | Float64 | 45.0 |
| `projection` | String | "perspective" |
| `zmin` | Float64 | 0.0 |
| `zmax` | Float64 | 1.0e23 |
| `eye_separation` | Float64 | 0.0 |
| `box` | Bool | false |
| `dome_fov` | Float64 | 180.0 |
| `cubemap_face_factor` | Float64 | 1.25 |
| `dome_exact_radius` | Float64 | 1.0 |

## `render`

`backend`: `"cpu"`, `"cuda"`, `"rocm"`, `"oneapi"` or `"metal"`. `a_eq_e = true` renders emission = absorption additively (order-free, splittable over workers); `false` composites the particles in `sort` order (`"none"`, `"z"`, `"value"`, `"value_reverse"`, `"size"`) with grey absorption `gray_absorption` or independent absorption per species. `minrad_pix` is the minimum splat radius in pixels. `tile_size` (pixels per tile side; 0: 32 on GPUs, 16–64 on the CPU depending on image size and threads), `batch_size` and `max_pairs` tune the renderer; `cpu_renderer` selects the CPU renderer: `"threads"` (default, a threaded loop over each splat's pixels) or `"kernels"` (the KernelAbstractions renderer used on GPUs); `cull_threshold` drops particles whose peak contribution is below it (0 = off). `absorption_taylor_limit > 0` reproduces C++ `INDEPENDENT_A`: particles whose smallest absorption channel is below it are rendered as pure emission (C++ uses √(40/2²⁰) ≈ 0.0062); 0 (default) keeps the continuous update. Splats smaller than `minrad_pix` are enlarged to it; with `minrad_flux = true` their emission is scaled by (r/r*min)² so that they keep their total flux (as on dome and panorama frames, whose brightness then matches perspective frames of the same view), otherwise by r/r*min as in C++ Splotch, which brightens distant sub-pixel splats.

| key | type | default |
|---|---|---|
| `backend` | String | "cpu" |
| `a_eq_e` | Bool | true |
| `gray_absorption` | Float64 | 0.2 |
| `absorption_fallback` | Float64 | 0.001 |
| `sort` | String | "z" |
| `minrad_pix` | Float64 | 1.0 |
| `minrad_flux` | Bool | false |
| `tile_size` | Int64 | 0 |
| `batch_size` | Int64 | 256 |
| `max_pairs` | Int64 | 134217728 |
| `cull_threshold` | Float64 | 0.0 |
| `absorption_taylor_limit` | Float64 | 0.0 |
| `cpu_renderer` | String | "threads" |

## `output`

Frames are written to `dir/<prefix>file<frame number>.<format>` with `frame_digits` digits (`prefix` is `right_`/`left_` for stereo, `box1_`…`box6_` for box renders). `yres = 0` means `yres = xres`. Post-processing: colour bar, then `contrast · c^gamma + brightness`. `colorbar` adds C++ Splotch's 10-pixel colour-map rows at the bottom (top with `flip_y`); `overlay` draws a labelled colour bar and a time stamp (see `output.overlay`). `flip_y` flips the image vertically relative to C++ Splotch. `raw = true` also writes the linear Float32 image (`.f32`, 3 × xres × yres, little endian). `write_config` writes the resolved parameters of each frame next to it.

| key | type | default |
|---|---|---|
| `file` | String | **required** |
| `dir` | String | "" |
| `format` | String | "png" |
| `xres` | Int64 | 800 |
| `yres` | Int64 | 0 |
| `frame_digits` | Int64 | 5 |
| `colorbar` | Bool | false |
| `overlay` | OverlaySpec (optional) | unset |
| `gamma` | Float64 | 1.0 |
| `brightness` | Float64 | 0.0 |
| `contrast` | Float64 | 1.0 |
| `flip_y` | Bool | false |
| `raw` | Bool | false |
| `write_config` | Bool | true |

## `output.overlay`

Annotations drawn into the written frames after post-processing (not into the raw image): a colour bar (`[output.overlay.colorbar]`) and a time stamp (`[output.overlay.time]`), each present when its table is given. Text is LaTeX in New Computer Modern. `font_size` is a fraction of the frame height (or pixels if ≥ 1); `color` (a CSS colour name or `"#rrggbb"`) is used for text, bar frame and ticks. Box (cube-face) frames get no overlay; on dome masters the overlay is wrapped onto the dome or fitted into the circle (`[output.overlay.dome]`).

| key | type | default |
|---|---|---|
| `font_size` | Float64 | 0.04 |
| `color` | String | "white" |
| `colorbar` | ColorbarOverlaySpec (optional) | unset |
| `time` | TimeOverlaySpec (optional) | unset |
| `dome` | DomeOverlaySpec | table (defaults below) |

## `output.overlay.colorbar`

Colour bar of one species (`species`: its name; empty: the first species with a colour map) over the species' final colour range. `orientation` is `"horizontal"` or `"vertical"`; `position` is an edge (`"top"`, `"bottom"` for horizontal bars, `"left"`, `"right"` for vertical bars; the bar is centred along it) or a corner (`"top_left"`, `"top_right"`, `"bottom_left"`, `"bottom_right"`). Tick labels face the nearest frame edge, the legend is on the other side (rotated for vertical bars). `length` is the bar length as a fraction of the frame width (horizontal) or height (vertical), `thickness` the bar thickness and `margin` the gap between the frame edges and the outermost element (for horizontal bars: the tick-label band), both in font sizes. Ticks: whole decades for `log` fields (`1, 2, 5 × 10ⁿ` below two decades, every k-th decade above `max_labels` decades), nice linear values otherwise; `minor_ticks` adds `m × 10ⁿ` (log) or subdivisions (linear). On dome masters positions and lengths refer to the panel of `output.overlay.dome` (or to the master, fitted into its circle). Legend and explicit ticks: `species.colorbar`.

| key | type | default |
|---|---|---|
| `species` | String | "" |
| `orientation` | String | "horizontal" |
| `position` | String | "top" |
| `length` | Float64 | 0.8 |
| `thickness` | Float64 | 0.7 |
| `margin` | Float64 | 0.5 |
| `max_labels` | Int64 | 8 |
| `minor_ticks` | Bool | true |

## `output.overlay.time`

Time stamp of the frame. `quantity`: `"age"` (cosmic age at the frame's redshift for the snapshot's cosmology, cosmological runs only), `"time"` (simulation time × `l_unit/v_unit`; with `unit = ""` the time in internal units), `"redshift"` or `"scale_factor"`. `unit` (`"s"`, `"yr"`, `"kyr"`, `"Myr"`, `"Gyr"`; age default `"Gyr"`) is converted to and printed upright after the value; `format` is a printf format for the value; `offset` is added to the value (in `unit`). `prefix` is LaTeX in front of the value (default `t =`, `z =` or `a =`). `position`: `"bottom_left"`, `"bottom_right"`, `"top_left"`, `"top_right"`, `"bottom"` or `"top"`.

| key | type | default |
|---|---|---|
| `quantity` | String | "age" |
| `unit` | String | "" |
| `format` | String | "%.2f" |
| `prefix` | String (optional) | unset |
| `offset` | Float64 | 0.0 |
| `position` | String | "bottom_left" |

## `output.overlay.dome`

Overlay layout on dome masters. With `curved = true` the colour bar and time stamp are laid out as on a flat frame inside a panel of `width × height` degrees on the dome (their positions, lengths and margins refer to the panel) and each element is wrapped onto the dome around its centre, keeping its size and shape there. `path = "great_circle"`: the centre row of each element follows the great circle through its centre along the circle of constant elevation there, the other rows run parallel to it; seen from the dome centre a horizontal colour bar is straight and parallel to the rim. `path = "elevation"`: element rows follow circles of constant elevation (concentric with the master), columns the radial lines of the master; the bar keeps a constant height above the rim and bows upwards towards its ends when seen from the dome centre. The panel's bottom edge lies `elevation` degrees above the rim, its centre at `azimuth` degrees from the bottom of the written master, positive towards its right. `font_size` is the font size of the curved layout in degrees on the dome (0: `output.overlay.font_size`). With `curved = false` the flat layout of the whole master (font size `output.overlay.font_size`) is shortened (edge positions) or moved inwards (corners) to stay inside the circle.

| key | type | default |
|---|---|---|
| `curved` | Bool | true |
| `path` | String | "great_circle" |
| `font_size` | Float64 | 3.0 |
| `width` | Float64 | 120.0 |
| `height` | Float64 | 30.0 |
| `elevation` | Float64 | 5.0 |
| `azimuth` | Float64 | 0.0 |

## `scenes`

Frame list: a legacy Splotch scene table (`file`, header line names the parameters per column), or `[[scenes.frame]]` tables, each deep-merged over the base configuration. Rows `start`, `start + increment`, … below `last` are rendered.

| key | type | default |
|---|---|---|
| `file` | String | "" |
| `start` | Int64 | 0 |
| `increment` | Int64 | 1 |
| `last` | Int64 | 1000000 |
| `frame` | array of table | [] |

## `parallel`

`manager`: `"none"` (single process), `"local"` (`workers` local processes), `"elastic"` (workers started externally, e.g. by `mpiexec`, connect back) or `"ssh"` (machine file `$PBS_NODEFILE`). `mode`: `"frame"` (each worker renders whole frames), `"data"` (particles split over workers, images summed; additive mode only), `"hybrid"` (groups of `group_size` workers) or `"auto"`: frame mode if a frame's particles fit into the memory budget of one worker, else hybrid mode with the smallest groups that hold them, else data mode over all workers. `threads` is the number of Julia threads per worker, `workers_per_node` the processes per host (`ssh`, `elastic`), `launcher` replaces the default `mpiexec -n <workers> --ppn <workers_per_node> --cpu-bind depth -d <threads>` command of the elastic manager (the Julia command is appended).

Memory budgets per process: `device_memory_fraction` of the device memory (`device_memory` GiB, 0: the device's total memory; not used by the CPU backend) and `host_memory_fraction` of the host memory (`memory` GiB, 0: the memory available when rendering starts, shared equally by the splotch processes on the host). Particle counts are taken from the snapshot headers (before filters) of the first frame. `chunking`: `"auto"` reads and renders a process's share of the particles in chunks when it does not fit into these budgets, `"always"` always does, `"never"` never does. Chunked rendering (additive mode, Gadget input without time interpolation) sums the chunks' images of a batch of frames in host memory and writes the frames after the last chunk; frames with identical particle data (same input and species settings) share a batch. Every batch reads the share again, unless it was read as a single chunk, which then stays loaded. Without `min` and `max` for every colour and intensity field, one more pass over the data finds the ranges first. `chunk_particles` (particles per chunk after filters) and `batch_frames` (frames per batch) override the sizes derived from the budgets (0: derived).

| key | type | default |
|---|---|---|
| `manager` | String | "none" |
| `workers` | Int64 | 1 |
| `mode` | String | "auto" |
| `group_size` | Int64 | 1 |
| `threads` | Int64 | 1 |
| `device_memory_fraction` | Float64 | 0.5 |
| `prefetch` | Bool | true |
| `port` | Int64 | 9311 |
| `workers_per_node` | Int64 | 12 |
| `launcher` | String | "" |
| `connect_timeout` | Float64 | 600.0 |
| `memory` | Float64 | 0.0 |
| `host_memory_fraction` | Float64 | 0.6 |
| `device_memory` | Float64 | 0.0 |
| `chunking` | String | "auto" |
| `chunk_particles` | Int64 | 0 |
| `batch_frames` | Int64 | 0 |

## `diagnostics`

Diagnostics: `analyze_only` prints a starting configuration; `bbox` and `rth` print statistics.

| key | type | default |
|---|---|---|
| `analyze_only` | Bool | false |
| `bbox` | Bool | false |
| `rth` | Float64 | 0.0 |
| `timers` | Bool | true |
| `verbose` | Bool | true |

