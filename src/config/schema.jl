# TOML parameter schema. Every table is an `@option` struct: unknown keys are an error, integers
# convert to floats where a float is expected, and missing keys take the defaults below (the
# C++ Splotch defaults unless stated otherwise).

"""
    FieldSpec

One particle quantity of a species (`size`, `color`, `intensity` or `absorption`).

| key | meaning |
|---|---|
| `block` | Gadget block name; `"XXXX"` or a block missing from a file selects `fix` |
| `function` | name of a user function returning the quantity (instead of `block`) |
| `args` | table passed to the user function as `ctx.args` |
| `fac` | factor applied to the raw values |
| `fix` | value used when the block is missing (default: size 1, color 1, intensity 1, absorption 0) |
| `vector` | 3-component quantity (colour or absorption as RGB) |
| `log` | normalise `log10` of the values; values ≤ 0 are excluded from the range and map to 0 |
| `asinh` | normalise `asinh` of the values (colour only; ignored when `log = true`) |
| `min`, `max` | range limits in transformed (log/asinh) space; default: data range |
| `range` | `"per_frame"` (data range of each loaded snapshot), `"first_frame"` (range of the first load, reused for the whole movie) or `"fixed"` (requires `min` and `max`) |
| `normalize` | intensity only: `false` skips the normalisation (C++ `NO_I_NORM`) |
| `present` | particle types stored in the block, for files without an INFO block |
| `allow_nonfinite`, `nonfinite_value` | user functions: replace non-finite values instead of failing |
| `whole_file` | user functions: never split a file between workers |
"""
@option struct FieldSpec
    block::String = "XXXX"
    var"function"::String = ""
    args::Dict{String,Any} = Dict{String,Any}()
    fac::Float64 = 1.0
    fix::Union{Nothing,Float64} = nothing
    vector::Bool = false
    log::Bool = false
    asinh::Bool = false
    min::Union{Nothing,Float64} = nothing
    max::Union{Nothing,Float64} = nothing
    range::String = "per_frame"
    normalize::Bool = true
    present::Union{Nothing,Vector{Int}} = nothing
    allow_nonfinite::Bool = false
    nonfinite_value::Float64 = 0.0
    whole_file::Bool = false
end

"""User function reference with arguments (particle filters)."""
@option struct HookSpec
    var"function"::String
    args::Dict{String,Any} = Dict{String,Any}()
end

"""
    ColorbarLabelSpec

Legend of a species in the frame overlay's colour bar (`output.overlay.colorbar`). `label` is
LaTeX, typeset in math mode unless it contains `\$` (e.g. `'T\\;[\\mathrm{K}]'`). `ticks` is
`"auto"` or an array of tick values in data units (before `log`/`asinh`). `scale = "log10"`
labels a colour field whose values are already log10 of the quantity (e.g. returned by a user
function) like a `log = true` field; `"auto"` follows the field's `log`/`asinh`.
"""
@option struct ColorbarLabelSpec
    label::String = ""
    ticks::Union{String,Vector{Float64}} = "auto"
    scale::String = "auto"
end

"""
    SpeciesSpec

One rendered species (`[[species]]`). `colormap` is a ColorSchemes.jl name (e.g. `"inferno"`) or a
path to a Splotch `.pal` file (relative to the TOML file). Vector colours need no colour map.
Species without `absorption` absorb with `a = e + render.absorption_fallback` in compositing
mode; `absorption_factor = 0` makes a species emit only. `colorbar` holds the legend and ticks of
the species in the frame overlay.
"""
@option struct SpeciesSpec
    name::String = ""
    ptype::Int = 0
    size::FieldSpec = FieldSpec()
    color::FieldSpec = FieldSpec()
    intensity::FieldSpec = FieldSpec()
    absorption::Union{Nothing,FieldSpec} = nothing
    colormap::String = ""
    colormap_reverse::Bool = false
    brightness::Float64 = 1.0
    absorption_colormap::String = ""
    absorption_factor::Float64 = 1.0
    filter::Union{Nothing,HookSpec} = nothing
    colorbar::ColorbarLabelSpec = ColorbarLabelSpec()
end

"""Unit system of the simulation (cgs per internal unit), used for user functions and velocities."""
@option struct UnitsSpec
    l_unit::Float64 = 3.085678e21
    m_unit::Float64 = 1.989e43
    v_unit::Float64 = 1.0e5
end

"""
Time interpolation between snapshots. `mode`: 0 off, 1 linear, 2 cubic Hermite with velocities,
3 orbital. Snapshots `base1 = floor(fidx/spacing)·spacing` and `base2 = base1 + spacing` unless
given.
"""
@option struct InterpolationSpec
    mode::Int = 0
    spacing::Int = 1
    base1::Union{Nothing,Int} = nothing
    base2::Union{Nothing,Int} = nothing
end

"""
    InputSpec

`format = "gadget"` reads Gadget format 1/2 snapshots through GadgetIO. `snapshot` is a path
template: every `%0Nd` (or `%d`) is replaced by the snapshot number. `format = "custom"` calls the
user function `reader` on each file in `files` (or matching `glob`). `format = "none"` renders no
particles (colour-bar previews).
"""
@option struct InputSpec
    format::String = "gadget"
    snapshot::String = ""
    fidx::Float64 = 0.0
    periodic::Bool = true
    boxsize::Float64 = 0.0
    user_functions::String = ""
    reader::String = ""
    files::Vector{String} = String[]
    glob::String = ""
    units::UnitsSpec = UnitsSpec()
    interpolation::InterpolationSpec = InterpolationSpec()
end

"""
    CameraSpec

Camera position, target and up vector (`sky`), horizontal field of view in degrees. `center`
(default: `position`) shifts the projection centre (stereo). `projection` is `"perspective"`,
`"orthographic"`, `"dome"` (fisheye) or `"panorama"` (equirectangular). Particles closer than
`zmin` or farther than `zmax` along the view axis are dropped. `eye_separation` (degrees) renders
a stereo pair, `box = true` the six 90° cube faces. Dome and panorama frames are rendered into
cube faces of `cubemap_face_factor` × (output pixels per 90°) and resampled; on dome masters,
particles with an angular radius 2r/d above `dome_exact_radius` degrees (r: splat radius, d:
distance) are drawn directly onto the master with the splat profile evaluated at the exact impact
parameter of each pixel's ray, so large splats near the camera show no cube-face seams (0: all
particles through the cube faces).
"""
@option struct CameraSpec
    position::Vector{Float64} = [0.0, 0.0, 0.0]
    lookat::Vector{Float64}
    sky::Vector{Float64} = [0.0, 0.0, 1.0]
    center::Union{Nothing,Vector{Float64}} = nothing
    fov::Float64 = 45.0
    projection::String = "perspective"
    zmin::Float64 = 0.0
    zmax::Float64 = 1.0e23
    eye_separation::Float64 = 0.0
    box::Bool = false
    dome_fov::Float64 = 180.0
    cubemap_face_factor::Float64 = 1.25
    dome_exact_radius::Float64 = 1.0
end

"""
    RenderSpec

`backend`: `"cpu"`, `"cuda"`, `"rocm"`, `"oneapi"` or `"metal"`. `a_eq_e = true` renders
emission = absorption additively (order-free, splittable over workers); `false` composites the
particles in `sort` order (`"none"`, `"z"`, `"value"`, `"value_reverse"`, `"size"`) with grey
absorption `gray_absorption` or independent absorption per species. `minrad_pix` is the minimum
splat radius in pixels. `tile_size` (pixels per tile side; 0: 32 on GPUs, 16–64 on the CPU
depending on image size and threads), `batch_size` and `max_pairs` tune the renderer;
`cpu_renderer` selects the CPU renderer: `"threads"` (default, a threaded loop over each splat's
pixels) or `"kernels"` (the KernelAbstractions renderer used on GPUs);
`cull_threshold` drops particles whose peak contribution is below it (0 = off).
`absorption_taylor_limit > 0` reproduces C++ `INDEPENDENT_A`: particles whose smallest absorption
channel is below it are rendered as pure emission (C++ uses √(40/2²⁰) ≈ 0.0062); 0 (default)
keeps the continuous update. Splats smaller than `minrad_pix` are enlarged to it; with
`minrad_flux = true` their emission is scaled by (r/r_min)² so that they keep their total flux (as
on dome and panorama frames, whose brightness then matches perspective frames of the same view),
otherwise by r/r_min as in C++ Splotch, which brightens distant sub-pixel splats.
"""
@option struct RenderSpec
    backend::String = "cpu"
    a_eq_e::Bool = true
    gray_absorption::Float64 = 0.2
    absorption_fallback::Float64 = 0.001
    sort::String = "z"
    minrad_pix::Float64 = 1.0
    minrad_flux::Bool = false
    tile_size::Int = 0
    batch_size::Int = 256
    max_pairs::Int = 1 << 27
    cull_threshold::Float64 = 0.0
    absorption_taylor_limit::Float64 = 0.0
    cpu_renderer::String = "threads"
end

"""
    ColorbarOverlaySpec

Colour bar of one species (`species`: its name; empty: the first species with a colour map) over
the species' final colour range. `orientation` is `"horizontal"` or `"vertical"`; `position` is
an edge (`"top"`, `"bottom"` for horizontal bars, `"left"`, `"right"` for vertical bars; the bar
is centred along it) or a corner (`"top_left"`, `"top_right"`, `"bottom_left"`,
`"bottom_right"`). Tick labels face the nearest frame edge, the legend is on the other side
(rotated for vertical bars). `length` is the bar length as a fraction of the frame width
(horizontal) or height (vertical), `thickness` the bar thickness and `margin` the gap between the
frame edges and the outermost element (for horizontal bars: the tick-label band), both in font
sizes. Ticks: whole decades for `log` fields (`1, 2, 5 × 10ⁿ` below two decades, every k-th
decade above `max_labels` decades), nice linear values otherwise; `minor_ticks` adds `m × 10ⁿ`
(log) or subdivisions (linear). On dome masters positions and lengths refer to the panel of
`output.overlay.dome` (or to the master, fitted into its circle). Legend and explicit ticks:
`species.colorbar`.
"""
@option struct ColorbarOverlaySpec
    species::String = ""
    orientation::String = "horizontal"
    position::String = "top"
    length::Float64 = 0.8
    thickness::Float64 = 0.7
    margin::Float64 = 0.5
    max_labels::Int = 8
    minor_ticks::Bool = true
end

"""
    TimeOverlaySpec

Time stamp of the frame. `quantity`: `"age"` (cosmic age at the frame's redshift for the
snapshot's cosmology, cosmological runs only), `"time"` (simulation time × `l_unit/v_unit`; with
`unit = ""` the time in internal units), `"redshift"` or `"scale_factor"`. `unit` (`"s"`, `"yr"`,
`"kyr"`, `"Myr"`, `"Gyr"`; age default `"Gyr"`) is converted to and printed upright after the
value; `format` is a printf format for the value; `offset` is added to the value (in `unit`).
`prefix` is LaTeX in front of the value (default `t = `, `z = ` or `a = `). `position`:
`"bottom_left"`, `"bottom_right"`, `"top_left"`, `"top_right"`, `"bottom"` or `"top"`.
"""
@option struct TimeOverlaySpec
    quantity::String = "age"
    unit::String = ""
    format::String = "%.2f"
    prefix::Union{Nothing,String} = nothing
    offset::Float64 = 0.0
    position::String = "bottom_left"
end

"""
    DomeOverlaySpec

Overlay layout on dome masters. With `curved = true` the colour bar and time stamp are laid out as
on a flat frame inside a panel of `width × height` degrees on the dome (their positions, lengths
and margins refer to the panel) and each element is wrapped onto the dome around its centre,
keeping its size and shape there. `path = "great_circle"`: the centre row of each element follows
the great circle through its centre along the circle of constant elevation there, the other rows
run parallel to it; seen from the dome centre a horizontal colour bar is straight and parallel to
the rim. `path = "elevation"`: element rows follow circles of constant elevation (concentric with
the master), columns the radial lines of the master; the bar keeps a constant height above the
rim and bows upwards towards its ends when seen from the dome centre. The panel's bottom
edge lies `elevation` degrees above the rim, its centre at `azimuth` degrees from the bottom of the
written master, positive towards its right. `font_size` is the font size of the curved layout in
degrees on the dome (0: `output.overlay.font_size`). With `curved = false` the flat layout of the
whole master (font size `output.overlay.font_size`) is shortened (edge positions) or moved inwards
(corners) to stay inside the circle.
"""
@option struct DomeOverlaySpec
    curved::Bool = true
    path::String = "great_circle"
    font_size::Float64 = 3.0
    width::Float64 = 120.0
    height::Float64 = 30.0
    elevation::Float64 = 5.0
    azimuth::Float64 = 0.0
end

"""
    OverlaySpec

Annotations drawn into the written frames after post-processing (not into the raw image): a
colour bar (`[output.overlay.colorbar]`) and a time stamp (`[output.overlay.time]`), each present
when its table is given. Text is LaTeX in New Computer Modern. `font_size` is a fraction of the
frame height (or pixels if ≥ 1); `color` (a CSS colour name or `"#rrggbb"`) is used for text,
bar frame and ticks. Box (cube-face) frames get no overlay; on dome masters the overlay is
wrapped onto the dome or fitted into the circle (`[output.overlay.dome]`).
"""
@option struct OverlaySpec
    font_size::Float64 = 0.04
    color::String = "white"
    colorbar::Union{Nothing,ColorbarOverlaySpec} = nothing
    time::Union{Nothing,TimeOverlaySpec} = nothing
    dome::DomeOverlaySpec = DomeOverlaySpec()
end

"""
    OutputSpec

Frames are written to `dir/<prefix>file<frame number>.<format>` with `frame_digits` digits
(`prefix` is `right_`/`left_` for stereo, `box1_`…`box6_` for box renders). `yres = 0` means
`yres = xres`. Post-processing: colour bar, then `contrast · c^gamma + brightness`. `colorbar`
adds C++ Splotch's 10-pixel colour-map rows at the bottom (top with `flip_y`); `overlay` draws a
labelled colour bar and a time stamp (see `output.overlay`). `flip_y`
flips the image vertically relative to C++ Splotch. `raw = true` also writes the linear Float32
image (`.f32`, 3 × xres × yres, little endian). `write_config` writes the resolved parameters of
each frame next to it.
"""
@option struct OutputSpec
    file::String
    dir::String = ""
    format::String = "png"
    xres::Int = 800
    yres::Int = 0
    frame_digits::Int = 5
    colorbar::Bool = false
    overlay::Union{Nothing,OverlaySpec} = nothing
    gamma::Float64 = 1.0
    brightness::Float64 = 0.0
    contrast::Float64 = 1.0
    flip_y::Bool = false
    raw::Bool = false
    write_config::Bool = true
end

"""
    ScenesSpec

Frame list: a legacy Splotch scene table (`file`, header line names the parameters per column),
or `[[scenes.frame]]` tables, each deep-merged over the base configuration. Rows `start`,
`start + increment`, … below `last` are rendered.
"""
@option struct ScenesSpec
    file::String = ""
    start::Int = 0
    increment::Int = 1
    last::Int = 1000000
    frame::Vector{Dict{String,Any}} = Dict{String,Any}[]
end

"""
    ParallelSpec

`manager`: `"none"` (single process), `"local"` (`workers` local processes), `"elastic"`
(workers started externally, e.g. by `mpiexec`, connect back) or `"ssh"` (machine file
`\$PBS_NODEFILE`). `mode`: `"frame"` (each worker renders whole frames), `"data"` (particles split
over workers, images summed; additive mode only), `"hybrid"` (groups of `group_size` workers) or
`"auto"`: frame mode if a frame's particles fit into the memory budget of one worker, else
hybrid mode with the smallest groups that hold them, else data mode over all workers.
`threads` is the number of Julia threads per worker, `workers_per_node` the processes per host
(`ssh`, `elastic`), `launcher` replaces the default `mpiexec -n <workers> --ppn <workers_per_node>
--cpu-bind depth -d <threads>` command of the elastic manager (the Julia command is appended).

Memory budgets per process: `device_memory_fraction` of the device memory (`device_memory` GiB,
0: the device's total memory; not used by the CPU backend) and `host_memory_fraction` of the host
memory (`memory` GiB, 0: the memory available when rendering starts, shared equally by the
splotch processes on the host). Particle counts are taken from the snapshot headers (before
filters) of the first frame. `chunking`: `"auto"` reads and renders a process's share of the
particles in chunks when it does not fit into these budgets, `"always"` always does, `"never"`
never does. Chunked rendering (additive mode, Gadget input without time interpolation) sums the
chunks' images of a batch of frames in host memory and writes the frames after the last chunk;
frames with identical particle data (same input and species settings) share a batch. Every batch
reads the share again, unless it was read as a single chunk, which then stays loaded. Without
`min` and `max` for every colour and intensity field, one more pass over the data finds the
ranges first. `chunk_particles` (particles per chunk after filters) and `batch_frames` (frames
per batch) override the sizes derived from the budgets (0: derived).
"""
@option struct ParallelSpec
    manager::String = "none"
    workers::Int = 1
    mode::String = "auto"
    group_size::Int = 1
    threads::Int = 1
    device_memory_fraction::Float64 = 0.5
    prefetch::Bool = true
    port::Int = 9311
    workers_per_node::Int = 12
    launcher::String = ""
    connect_timeout::Float64 = 600.0
    memory::Float64 = 0.0
    host_memory_fraction::Float64 = 0.6
    device_memory::Float64 = 0.0
    chunking::String = "auto"
    chunk_particles::Int = 0
    batch_frames::Int = 0
end

"""Diagnostics: `analyze_only` prints a starting configuration; `bbox` and `rth` print statistics."""
@option struct DiagnosticsSpec
    analyze_only::Bool = false
    bbox::Bool = false
    rth::Float64 = 0.0
    timers::Bool = true
    verbose::Bool = true
end

"""Complete parameter set of one run (or of one frame after scene overrides)."""
@option struct Config
    input::InputSpec = InputSpec()
    species::Vector{SpeciesSpec} = SpeciesSpec[]
    camera::CameraSpec
    render::RenderSpec = RenderSpec()
    output::OutputSpec
    scenes::ScenesSpec = ScenesSpec()
    parallel::ParallelSpec = ParallelSpec()
    diagnostics::DiagnosticsSpec = DiagnosticsSpec()
end

const SORT_MODES = Dict("none" => 0, "z" => 1, "value" => 2, "value_reverse" => 3, "size" => 4)
const RANGE_MODES = ("per_frame", "first_frame", "fixed")
const PROJECTIONS = ("perspective", "orthographic", "dome", "panorama")
const BACKENDS = ("cpu", "cuda", "rocm", "oneapi", "metal")
const OUTPUT_FORMATS = ("png", "tga", "ppm")

"""Default `fix` value of a field when its block is missing."""
default_fix(field::Symbol) = field === :absorption ? 0.0 : 1.0
fixvalue(f::FieldSpec, field::Symbol) = something(f.fix, default_fix(field))

yres(o::OutputSpec) = o.yres > 0 ? o.yres : o.xres

"""
Tile size for an `xres × yres` image: `render.tile_size`, or when 0: 32 on GPUs and with the CPU
kernel renderer 16; with the threaded CPU renderer the largest of 64, 32 that gives at least
one tile per thread, else 16.
"""
function tile_size(r::RenderSpec, xres::Integer, yres::Integer)
    r.tile_size > 0 && return r.tile_size
    r.backend == "cpu" || return 32
    r.cpu_renderer == "threads" || return 16
    for T in (64, 32)
        cld(xres, T) * cld(yres, T) >= Threads.nthreads() && return T
    end
    return 16
end

"""Check value-level constraints that the schema types cannot express."""
function validate(c::Config)
    errs = String[]
    c.input.format in ("gadget", "custom", "none") || push!(errs, "input.format = \"$(c.input.format)\" is not one of gadget, custom, none")
    c.input.format == "gadget" && isempty(c.input.snapshot) && push!(errs, "input.snapshot is required for format = \"gadget\"")
    c.input.format == "custom" && isempty(c.input.reader) && push!(errs, "input.reader is required for format = \"custom\"")
    0 <= c.input.interpolation.mode <= 3 || push!(errs, "input.interpolation.mode must be 0..3")
    c.input.interpolation.spacing >= 1 || push!(errs, "input.interpolation.spacing must be ≥ 1")
    length(c.camera.lookat) == 3 || push!(errs, "camera.lookat needs 3 components")
    length(c.camera.position) == 3 || push!(errs, "camera.position needs 3 components")
    length(c.camera.sky) == 3 || push!(errs, "camera.sky needs 3 components")
    isnothing(c.camera.center) || length(c.camera.center) == 3 || push!(errs, "camera.center needs 3 components")
    c.camera.projection in PROJECTIONS || push!(errs, "camera.projection = \"$(c.camera.projection)\" is not one of $(join(PROJECTIONS, ", "))")
    0 < c.camera.fov < 180 || c.camera.projection in ("dome", "panorama") || push!(errs, "camera.fov must be in (0, 180)")
    c.camera.box && c.camera.eye_separation != 0 && push!(errs, "camera.box and camera.eye_separation cannot be combined")
    c.camera.dome_exact_radius >= 0 || push!(errs, "camera.dome_exact_radius must be ≥ 0 (degrees)")
    c.render.backend in BACKENDS || push!(errs, "render.backend = \"$(c.render.backend)\" is not one of $(join(BACKENDS, ", "))")
    haskey(SORT_MODES, c.render.sort) || push!(errs, "render.sort = \"$(c.render.sort)\" is not one of $(join(keys(SORT_MODES), ", "))")
    c.render.tile_size in (0, 8, 16, 32, 64) || push!(errs, "render.tile_size must be 0 (automatic), 8, 16, 32 or 64")
    c.render.tile_size == 64 && !(c.render.backend == "cpu" && c.render.cpu_renderer == "threads") &&
        push!(errs, "render.tile_size = 64 needs the threaded CPU renderer (backend = \"cpu\", cpu_renderer = \"threads\")")
    c.render.cpu_renderer in ("threads", "kernels") || push!(errs, "render.cpu_renderer must be \"threads\" or \"kernels\"")
    c.render.minrad_pix >= 0 || push!(errs, "render.minrad_pix must be ≥ 0")
    c.output.format in OUTPUT_FORMATS || push!(errs, "output.format = \"$(c.output.format)\" is not one of $(join(OUTPUT_FORMATS, ", "))")
    c.output.xres > 0 || push!(errs, "output.xres must be > 0")
    c.output.yres >= 0 || push!(errs, "output.yres must be ≥ 0")
    c.parallel.manager in ("none", "local", "elastic", "ssh") || push!(errs, "parallel.manager = \"$(c.parallel.manager)\" is not one of none, local, elastic, ssh")
    c.parallel.mode in ("auto", "frame", "data", "hybrid") || push!(errs, "parallel.mode = \"$(c.parallel.mode)\" is not one of auto, frame, data, hybrid")
    p = c.parallel
    p.chunking in ("auto", "always", "never") || push!(errs, "parallel.chunking = \"$(p.chunking)\" is not one of auto, always, never")
    p.memory >= 0 || push!(errs, "parallel.memory must be ≥ 0 (GiB; 0: detected)")
    p.device_memory >= 0 || push!(errs, "parallel.device_memory must be ≥ 0 (GiB; 0: the device's memory)")
    0 < p.host_memory_fraction <= 1 || push!(errs, "parallel.host_memory_fraction must be in (0, 1]")
    0 < p.device_memory_fraction <= 1 || push!(errs, "parallel.device_memory_fraction must be in (0, 1]")
    p.chunk_particles >= 0 || push!(errs, "parallel.chunk_particles must be ≥ 0 (0: from the memory budget)")
    p.batch_frames >= 0 || push!(errs, "parallel.batch_frames must be ≥ 0 (0: from the memory budget)")
    c.input.format != "none" && !c.diagnostics.analyze_only && isempty(c.species) && push!(errs, "at least one [[species]] is required")
    for (t, s) in enumerate(c.species)
        for fld in (:size, :color, :intensity, :absorption)
            f = getfield(s, fld)
            isnothing(f) && continue
            where = "species[$t] ($(s.name)).$fld"
            f.range in RANGE_MODES || push!(errs, "$where.range = \"$(f.range)\" is not one of $(join(RANGE_MODES, ", "))")
            f.range == "fixed" && (isnothing(f.min) || isnothing(f.max)) && push!(errs, "$where.range = \"fixed\" needs min and max")
            f.block != "XXXX" && !isempty(f.var"function") && push!(errs, "$where: give either block or function, not both")
            f.vector && fld in (:size, :intensity) && push!(errs, "$where: only color and absorption can be vectors")
        end
        0 <= s.ptype <= 5 || c.input.format != "gadget" || push!(errs, "species[$t].ptype must be 0..5")
        !s.color.vector && isempty(s.colormap) && c.input.format != "none" && push!(errs, "species[$t] ($(s.name)) needs a colormap (scalar color)")
        if !isnothing(s.absorption) && !s.absorption.vector && isempty(s.absorption_colormap)
            push!(errs, "species[$t] ($(s.name)) has a scalar absorption field but no absorption_colormap")
        end
        tk = s.colorbar.ticks
        tk isa String && tk != "auto" && push!(errs, "species[$t] ($(s.name)).colorbar.ticks must be \"auto\" or an array of values")
        s.colorbar.scale in ("auto", "log10") || push!(errs, "species[$t] ($(s.name)).colorbar.scale must be \"auto\" or \"log10\"")
        s.colorbar.scale == "log10" && (s.color.log || s.color.asinh) &&
            push!(errs, "species[$t] ($(s.name)).colorbar.scale = \"log10\" is for colour values that are already log10 (log = false, asinh = false)")
        tk isa Vector && (s.color.log || s.colorbar.scale == "log10") && any(<=(0), tk) &&
            push!(errs, "species[$t] ($(s.name)).colorbar.ticks must be positive for a log colour field")
    end
    validate_overlay!(errs, c)
    isempty(errs) || throw(ArgumentError("invalid configuration:\n  " * join(errs, "\n  ")))
    return c
end

const OVERLAY_POSITIONS = ("bottom_left", "bottom_right", "top_left", "top_right", "bottom", "top")
const TIME_QUANTITIES = ("age", "time", "redshift", "scale_factor")
const TIME_UNITS = Dict("s" => 1.0, "yr" => 3.15576e7, "kyr" => 3.15576e10, "Myr" => 3.15576e13, "Gyr" => 3.15576e16)

"""Index of the species shown in the overlay's colour bar (`nothing` if there is none)."""
function colorbar_species(c::Config)
    cb = c.output.overlay.colorbar
    return isempty(cb.species) ? findfirst(s -> !s.color.vector, c.species) : findfirst(s -> s.name == cb.species, c.species)
end

function validate_overlay!(errs::Vector{String}, c::Config)
    o = c.output.overlay
    isnothing(o) && return errs
    o.font_size > 0 || push!(errs, "output.overlay.font_size must be > 0")
    d = o.dome
    d.path in ("great_circle", "elevation") || push!(errs, "output.overlay.dome.path must be \"great_circle\" or \"elevation\"")
    d.font_size >= 0 || push!(errs, "output.overlay.dome.font_size must be ≥ 0")
    0 < d.width <= 360 || push!(errs, "output.overlay.dome.width must be in (0, 360] degrees")
    d.height > 0 || push!(errs, "output.overlay.dome.height must be > 0")
    d.elevation >= 0 || push!(errs, "output.overlay.dome.elevation must be ≥ 0")
    d.elevation + d.height < 90 || push!(errs, "output.overlay.dome.elevation + height must be < 90 degrees (below the zenith)")
    try
        parse(Colorant, o.color)
    catch
        push!(errs, "output.overlay.color = \"$(o.color)\" is not a colour name or \"#rrggbb\"")
    end
    edge = c.output.flip_y ? "top" : "bottom"          # edge of the written image with the C++ colour-bar rows
    cb = o.colorbar
    if !isnothing(cb)
        if cb.orientation == "horizontal"
            cb.position in ("top", "bottom", "top_left", "top_right", "bottom_left", "bottom_right") ||
                push!(errs, "output.overlay.colorbar.position = \"$(cb.position)\" is not one of top, bottom, top_left, top_right, bottom_left, bottom_right (horizontal)")
        elseif cb.orientation == "vertical"
            cb.position in ("left", "right", "top_left", "top_right", "bottom_left", "bottom_right") ||
                push!(errs, "output.overlay.colorbar.position = \"$(cb.position)\" is not one of left, right, top_left, top_right, bottom_left, bottom_right (vertical)")
        else
            push!(errs, "output.overlay.colorbar.orientation must be \"horizontal\" or \"vertical\"")
        end
        0 < cb.length <= 1 || push!(errs, "output.overlay.colorbar.length must be in (0, 1]")
        cb.thickness > 0 || push!(errs, "output.overlay.colorbar.thickness must be > 0")
        cb.margin >= 0 || push!(errs, "output.overlay.colorbar.margin must be ≥ 0")
        cb.max_labels >= 1 || push!(errs, "output.overlay.colorbar.max_labels must be ≥ 1")
        t = colorbar_species(c)
        if isnothing(t)
            push!(errs, isempty(cb.species) ? "output.overlay.colorbar: no species with a colour map" :
                        "output.overlay.colorbar.species = \"$(cb.species)\" is not the name of a species")
        elseif c.species[t].color.vector
            push!(errs, "output.overlay.colorbar.species = \"$(cb.species)\" has vector colours (no colour map)")
        end
        c.output.colorbar && startswith(cb.position, edge) &&
            push!(errs, "output.overlay.colorbar at the $edge would cover the output.colorbar rows (at the $edge of the image)")
    end
    tm = o.time
    if !isnothing(tm)
        tm.quantity in TIME_QUANTITIES || push!(errs, "output.overlay.time.quantity = \"$(tm.quantity)\" is not one of $(join(TIME_QUANTITIES, ", "))")
        if tm.quantity in ("redshift", "scale_factor")
            isempty(tm.unit) || push!(errs, "output.overlay.time.unit must be empty for quantity = \"$(tm.quantity)\"")
        else
            isempty(tm.unit) || haskey(TIME_UNITS, tm.unit) ||
                push!(errs, "output.overlay.time.unit = \"$(tm.unit)\" is not one of s, yr, kyr, Myr, Gyr")
        end
        tm.position in OVERLAY_POSITIONS || push!(errs, "output.overlay.time.position = \"$(tm.position)\" is not one of $(join(OVERLAY_POSITIONS, ", "))")
        ok = try
            f = Printf.Format(tm.format)
            Printf.format(f, 1.25)
            length(f.formats) == 1
        catch
            false
        end
        ok || push!(errs, "output.overlay.time.format = \"$(tm.format)\" is not a printf format for one number")
        c.output.colorbar && startswith(tm.position, edge) &&
            push!(errs, "output.overlay.time at the $edge would cover the output.colorbar rows (at the $edge of the image)")
    end
    return errs
end
