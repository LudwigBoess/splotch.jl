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
    SpeciesSpec

One rendered species (`[[species]]`). `colormap` is a ColorSchemes.jl name (e.g. `"inferno"`) or a
path to a Splotch `.pal` file (relative to the TOML file). Vector colours need no colour map.
Species without `absorption` absorb with `a = e + render.absorption_fallback` in compositing
mode; `absorption_factor = 0` makes a species emit only.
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
a stereo pair, `box = true` the six 90° cube faces.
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
keeps the continuous update.
"""
@option struct RenderSpec
    backend::String = "cpu"
    a_eq_e::Bool = true
    gray_absorption::Float64 = 0.2
    absorption_fallback::Float64 = 0.001
    sort::String = "z"
    minrad_pix::Float64 = 1.0
    tile_size::Int = 0
    batch_size::Int = 256
    max_pairs::Int = 1 << 27
    cull_threshold::Float64 = 0.0
    absorption_taylor_limit::Float64 = 0.0
    cpu_renderer::String = "threads"
end

"""
    OutputSpec

Frames are written to `dir/<prefix>file<frame number>.<format>` with `frame_digits` digits
(`prefix` is `right_`/`left_` for stereo, `box1_`…`box6_` for box renders). `yres = 0` means
`yres = xres`. Post-processing: colour bar, then `contrast · c^gamma + brightness`. `flip_y`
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
`"auto"` (frame mode if a frame's particles fit into `device_memory_fraction` of one device).
`threads` is the number of Julia threads per worker, `workers_per_node` the processes per host
(`ssh`, `elastic`), `launcher` replaces the default `mpiexec -n <workers> --ppn <workers_per_node>
--cpu-bind depth -d <threads>` command of the elastic manager (the Julia command is appended).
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
    end
    isempty(errs) || throw(ArgumentError("invalid configuration:\n  " * join(errs, "\n  ")))
    return c
end
