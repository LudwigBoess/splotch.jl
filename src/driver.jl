# Main loop: frames → data (cached per snapshot/time and species setup) → device → image → file.

"""
Rendering state of one process: backend, particle data on the device (raw buffers, resident
snapshot pair, render input), scratch buffers, range freezing, timers.
"""
mutable struct RenderState
    backend::Any
    scratch::RenderScratch
    data_key::Any
    meta::Union{Nothing,SnapshotMeta}
    npart::Int
    dev::Union{Nothing,DeviceParticles}
    buf::Union{Nothing,PrepBuffers}
    pair::Union{Nothing,DevicePair}
    layout::Any                     # (species index per particle, row segments per species)
    cmaps::Any
    ranges::RangeState
    final::Union{Nothing,Vector{SpeciesRanges}}   # final ranges of the resident data (transformed units)
    overlay::OverlayCache
    timer::TimerOutput
    io::Union{Nothing,IO}
    prefetch::Dict{Any,Task}
    read_hidden::Float64
    writes::Vector{Task}            # image files being written on other threads
end

function RenderState(backend; io::Union{Nothing,IO}=stdout)
    return RenderState(backend, RenderScratch(backend), nothing, nothing, 0, nothing, nothing, nothing, nothing, nothing,
                       RangeState(), nothing, OverlayCache(), TimerOutput(), io, Dict{Any,Task}(), 0.0, Task[])
end

"""Wait until at most `k` image writes are pending (rethrows errors of finished writes)."""
function wait_writes!(state::RenderState, k::Int=0)
    while length(state.writes) > k
        fetch(popfirst!(state.writes))
    end
    return nothing
end

"""Key of the host inputs a frame needs: its snapshot pair, or its (non-interpolated) data."""
input_key(c::Config) = interpolated(c) ? (:pair, source_key(c)) : (:raw, data_key(c))

"""Host inputs of a frame: the matched snapshot pair, or the raw slices and metadata."""
load_inputs(c::Config) = interpolated(c) ? pair_inputs(c) : load_raw(c)

"""
Start reading the host inputs of the first frame after `i` whose data differ from frame `i` on
another thread (one snapshot or snapshot pair ahead).
"""
function prefetch_next!(state::RenderState, frames::Vector{Frame}, i::Int)
    k = source_key(frames[i].cfg)
    j = findnext(f -> source_key(f.cfg) != k, frames, i + 1)
    isnothing(j) && return
    c = frames[j].cfg
    kj = input_key(c)
    haskey(state.prefetch, kj) && return
    state.prefetch[kj] = Threads.@spawn begin
        t0 = time()
        r = load_inputs(c)
        (r, time() - t0)
    end
    return
end

"""Host inputs for key `k`: from a prefetch task if one exists, else read now."""
function take_inputs!(state::RenderState, c::Config, k)
    t = state.timer
    haskey(state.prefetch, k) || return @timeit t "read" load_inputs(c)
    task = pop!(state.prefetch, k)
    tw = @elapsed ((r, tread) = @timeit t "read (waiting for prefetch)" fetch(task))
    state.read_hidden += max(tread - tw, 0.0)
    logmsg(state, "  prefetched read: $(round(tread; digits=2)) s, waited $(round(tw; digits=2)) s")
    return r
end

"""Snapshot numbers and interpolation fraction for `fidx` (C++ `fetchFiles`)."""
function snapshot_numbers(inp::InputSpec)
    sp = inp.interpolation.spacing
    s1 = floor(Int, inp.fidx / sp) * sp
    s1 = something(inp.interpolation.base1, s1)
    s2 = something(inp.interpolation.base2, s1 + sp)
    frac = (inp.fidx - s1) / (s2 - s1)
    return s1, s2, frac
end

"""Species setup as a dictionary without the overlay legend (which does not change the particle data)."""
species_key(s::SpeciesSpec) = (d = to_dict(s); delete!(d, "colorbar"); d)

"""Key identifying the particle data of a frame (input, species setup and absorption mode)."""
data_key(c::Config) = (to_dict(c.input), species_key.(c.species), uses_absorption(c), c.render.absorption_fallback)

logmsg(state::RenderState, msg) = (isnothing(state.io) || println(state.io, msg); nothing)

"""
    load_raw(cfg; part=1, nparts=1) -> (slices, meta)

Read this process's share of the particles of a frame (with time interpolation if configured):
`slices` is a vector of `species index => SpeciesRaw` in read order.
"""
function load_raw(cfg::Config; part::Int=1, nparts::Int=1, comm=nothing)
    inp = cfg.input
    if inp.format == "none"
        return Pair{Int,SpeciesRaw}[], SnapshotMeta(1.0, 0.0, inp.boxsize, 0.3, 0.7, 0.7)
    elseif inp.format == "custom"
        return read_custom(cfg; part, nparts)
    end
    s1, s2, frac = snapshot_numbers(inp)
    if inp.interpolation.mode == 0
        return read_snapshot_species(cfg, s1; part, nparts)
    end
    return interpolate_snapshots(cfg, s1, s2, frac; part, nparts, comm)
end

"""
    load_device_raw!(state, cfg)

Put the raw particles of `cfg` into the device buffers: interpolate the resident snapshot pair
(uploading the pair first if it changed), or upload the raw slices. Host inputs read ahead by a
prefetch task are used when available.
"""
function load_device_raw!(state::RenderState, cfg::Config)
    t = state.timer
    if interpolated(cfg)
        k = input_key(cfg)
        if isnothing(state.pair) || state.pair.key != k
            state.pair = nothing
            inp = take_inputs!(state, cfg, k)
            @timeit t "upload" build_pair!(state, cfg, inp, k)
        end
        _, _, frac = snapshot_numbers(cfg.input)
        @timeit t "interpolate" interpolate_raw!(state, cfg, frac)
    else
        slices, meta = take_inputs!(state, cfg, input_key(cfg))
        @timeit t "upload" upload_raw!(state, cfg, slices, meta)
    end
    return state.npart
end

"""
Load, normalise and colourise the particles of `cfg` on the device unless they are cached in
`state`; returns the number of particles.
"""
function ensure_data!(state::RenderState, cfg::Config)
    key = data_key(cfg)
    key == state.data_key && return state.npart
    t = state.timer
    state.dev = nothing; state.data_key = nothing
    load_device_raw!(state, cfg)
    @timeit t "normalize" begin
        data = raw_ranges(state, cfg)
        final = final_ranges(data, cfg, state.ranges)
        isnothing(state.io) || report_ranges(state.io, data, final, cfg)
        colorize_raw!(state, cfg, final)
        state.final = final
        KernelAbstractions.synchronize(state.backend)
    end
    state.data_key = key
    return state.npart
end

"""Colour-bar rows (`xres × nbars × 3`): one bar per species with a scalar colour (C++ order)."""
function colorbar_rows(cfg::Config, xres::Int)
    specs = filter(s -> !s.color.vector, cfg.species)
    bar = zeros(Float32, xres, max(length(specs), 1), 3)
    for (k, s) in enumerate(specs)
        cm = get_colormap(s.colormap; reverse=s.colormap_reverse)
        for x in 0:xres-1
            c = colormap_rgb(cm, x / xres)
            bar[x+1, k, 1] = c[1]; bar[x+1, k, 2] = c[2]; bar[x+1, k, 3] = c[3]
        end
    end
    return bar, length(specs)
end

"""Geometry of a frame configuration for the classic projections."""
function frame_geometry(cfg::Config; boxsize::Real)
    pos, look, sky, center = camera_vectors(cfg.camera)
    return frame_geometry(pos, look, sky, center; xres=cfg.output.xres, yres=yres(cfg.output), fov=cfg.camera.fov,
                          perspective=cfg.camera.projection != "orthographic", zmin=cfg.camera.zmin,
                          zmax=cfg.camera.zmax, minrad=cfg.render.minrad_pix, rcorr_power=cfg.render.minrad_flux ? 2 : 1,
                          periodic=cfg.input.periodic,
                          boxsize=boxsize, tile=tile_size(cfg.render, cfg.output.xres, yres(cfg.output)))
end

"""
    render_float!(state, cfg) -> device float image

Render the particles of `cfg` (loaded through the cache) into the linear float image: the optical
depth `Σ att·e` in additive mode, the composited colour otherwise.
"""
render_float!(state::RenderState, cfg::Config) = render_loaded!(state, cfg, ensure_data!(state, cfg))

"""Render the `n` particles loaded in `state` (render input on the device) with the view of `cfg`."""
function render_loaded!(state::RenderState, cfg::Config, n::Int)
    ensure_julia_segv_handler!("render")
    if n == 0                                    # no particles (e.g. format = "none"): empty image
        s = state.scratch
        ensure_image!(s, cfg.output.xres, yres(cfg.output), isnothing(s.bar) ? 0 : size(s.bar, 2))
        fill!(s.img, 0.0f0)
        return s.img
    end
    if cfg.camera.projection in ("dome", "panorama")
        return render_cubemap!(state, cfg)
    end
    g = frame_geometry(cfg; boxsize=state.meta.boxsize)
    cfg.diagnostics.bbox && report_bbox(state)
    img = render_image!(state.scratch, state.dev, g, cfg.render; timer=state.timer)
    cfg.diagnostics.rth != 0 && report_rth(state, cfg.diagnostics.rth)
    return img
end

"""
Post-process a device float image (tone map, colour bar, gamma) into a host 8-bit image and draw
the overlay (`output.overlay`) into it.
"""
function postprocess(state::RenderState, cfg::Config, img)
    b = state.backend
    xres, yres_ = size(img, 1), size(img, 2)
    s = state.scratch
    if isnothing(s.img8) || size(s.img8) != size(img)
        s.img8 = KernelAbstractions.allocate(b, UInt8, xres, yres_, 3)
    end
    nbars = 0
    if cfg.output.colorbar
        barh, nbars = colorbar_rows(cfg, xres)
        s.bar = KernelAbstractions.allocate(b, Float32, size(barh)...)
        copyto!(s.bar, barh)
    elseif isnothing(s.bar)
        s.bar = KernelAbstractions.zeros(b, Float32, 1, 1, 3)
    end
    o = cfg.output
    enhance = o.gamma != 1 || o.brightness != 0 || o.contrast != 1
    if b isa KernelAbstractions.CPU
        postprocess_cpu!(s.img8, img, s.bar, Int32(nbars), cfg.render.a_eq_e, enhance, Float32(o.gamma),
                         Float32(o.contrast), Float32(o.brightness))
    else
        postprocess_kernel!(b, (16, 16))(s.img8, img, s.bar, Int32(nbars), cfg.render.a_eq_e, enhance,
                                         Float32(o.gamma), Float32(o.contrast), Float32(o.brightness);
                                         ndrange=(xres, yres_))
        KernelAbstractions.synchronize(b)
    end
    img8 = Array(s.img8)
    isnothing(o.overlay) || @timeit state.timer "overlay" draw_overlay!(img8, state.overlay, cfg, state.final, state.meta)
    return img8
end

"""
Write the image, raw float image and resolved configuration of a frame; the frame information
in the configuration includes the final colour range of every species (transformed units).
"""
function write_frame_files(f::Frame, img8, rawimg, meta::SnapshotMeta, npart::Int,
                           ranges::Union{Nothing,Vector{SpeciesRanges}}=nothing)
    cfg = f.cfg
    isempty(cfg.output.dir) || mkpath(cfg.output.dir)
    p = write_image(f.name, img8, cfg.output.format; flip_y=cfg.output.flip_y)
    isnothing(rawimg) || write_raw(f.name * ".f32", rawimg)
    if cfg.output.write_config
        info = Dict{String,Any}("frame" => f.number, "time" => meta.time, "redshift" => meta.redshift, "particles" => npart)
        isnothing(ranges) || (info["color_range"] = [[short_float(r.color.min), short_float(r.color.max)] for r in ranges])
        write_resolved_config(f.name * ".toml", cfg; extra=info)
    end
    return p
end

"""Float32 value as the Float64 with the same shortest decimal representation."""
short_float(x::Float32) = parse(Float64, string(x))

"""
Render one frame and write its files; returns the image file name. With several Julia threads the
files are written on another thread while the next frame renders (at most two writes pending;
TGA, which goes through ImageMagick, is written directly).
"""
function render_frame!(state::RenderState, f::Frame)
    cfg = f.cfg
    t = state.timer
    img = render_float!(state, cfg)
    img8 = @timeit t "postprocess" postprocess(state, cfg, img)
    rawimg = cfg.output.raw ? Array(img) : nothing
    meta, npart, ranges = state.meta, state.npart, state.final
    if Threads.nthreads() > 1 && cfg.output.format != "tga"
        @timeit t "write (waiting)" wait_writes!(state, 1)
        push!(state.writes, Threads.@spawn write_frame_files(f, img8, rawimg, meta, npart, ranges))
        return f.name * "." * cfg.output.format
    end
    return @timeit t "write" write_frame_files(f, img8, rawimg, meta, npart, ranges)
end

"""Print the bounding box of the loaded particles (C++ `bbox`)."""
function report_bbox(state::RenderState)
    n = state.npart
    n == 0 && return
    for (name, v) in (("x", state.dev.x), ("y", state.dev.y), ("z", state.dev.z))
        h = Array(view(v, 1:n))
        logmsg(state, "min$name, max$name: $(minimum(h)) $(maximum(h))")
    end
end

"""Print the distribution of projected splat radii of active particles (C++ `rth`)."""
function report_rth(state::RenderState, rth::Real)
    s = state.scratch
    n = state.dev.n
    rad = Array(view(s.rad, 1:n)); nt = Array(view(s.ntile, 1:n))
    act = nt .> 0
    r = rad[act]
    logmsg(state, "NUMBER OF ACTIVE PARTICLES = $(count(act))")
    logmsg(state, "PARTICLES WITH r < 1 = $(count(<(1), r))")
    for k in (1, 2, 4, 8)
        logmsg(state, "PARTICLES WITH 1 <= r < $(k*rth) = $(count(x -> 1 <= x < k * rth, r))")
    end
    logmsg(state, "PARTICLES WITH r >= $(8rth) = $(count(>=(8rth), r))")
end

"""
    render(path; functions=Dict(), backend=nothing, io=stdout) -> Vector{String}
    render(cfg::Config, raw::Dict; ...)

Render all frames of a TOML (or legacy `.par`) parameter file. `functions` registers user
functions by name in addition to `input.user_functions`. Returns the written image files.
"""
function render(path::AbstractString; kwargs...)
    cfg, raw, _ = load_config(path)
    return render(cfg, raw; kwargs...)
end

function render(cfg::Config, raw::AbstractDict; functions::AbstractDict=Dict{String,Any}(), io::Union{Nothing,IO}=stdout)
    b = cfg.render.backend
    if b != "cpu" && isnothing(gpu_backend(Val(Symbol(b))))
        load_backend_package(b)                 # the extension's methods are only visible in a newer world
        return Base.invokelatest(render, cfg, raw; functions, io)
    end
    register_functions!(functions)
    load_user_functions(cfg.input.user_functions)
    cfg.diagnostics.analyze_only && return analyze_simulation(cfg; io)
    if cfg.parallel.manager != "none" || Distributed.workers() != [1]
        return render_distributed(cfg, raw; io)
    end
    frames = plan_frames(cfg, raw)
    backend = get_backend(cfg.render.backend)
    state = RenderState(backend; io)
    isnothing(io) || println(io, "splotch: $(length(frames)) frame(s) on $(device_name(backend))")
    stopfile = joinpath(pwd(), "stop")
    stop_mtime = isfile(stopfile) ? mtime(stopfile) : -Inf
    written = String[]
    if local_chunking(frames, backend, io)
        append!(written, render_chunked(LocalGroup(local_worker_state(state, cfg.render.backend, stop_mtime)), frames, io;
                                        stop=() -> isfile(stopfile) && mtime(stopfile) > stop_mtime))
    else
        for (i, f) in enumerate(frames)
            t0 = time()
            f.cfg.parallel.prefetch && f.cfg.input.format != "none" && prefetch_next!(state, frames, i)
            p = render_frame!(state, f)
            push!(written, p)
            isnothing(io) || println(io, "  frame $(f.number) -> $p ($(round(time() - t0; digits=2)) s)")
            if isfile(stopfile) && mtime(stopfile) > stop_mtime
                isnothing(io) || println(io, "stop file found, stopping")
                break
            end
        end
    end
    @timeit state.timer "write (waiting)" wait_writes!(state)
    state.read_hidden > 0 && !isnothing(io) && println(io, "read time hidden by prefetch: $(round(state.read_hidden; digits=2)) s")
    cfg.diagnostics.timers && !isnothing(io) && show(io, state.timer; compact=true, allocations=false)
    isnothing(io) || println(io)
    return written
end

"""
    analyze_simulation(cfg; io=stdout)

Print particle counts and a starting TOML snippet (camera on the bounding box of the configured
species, or of all particles) for a Gadget snapshot (C++ `AnalyzeSimulationOnly`).
"""
function analyze_simulation(cfg::Config; io::IO=stdout)
    s1, _, _ = snapshot_numbers(cfg.input)
    base = snapshot_name(cfg.input.snapshot, s1)
    files = snapshot_files(base)
    h = files[1].header
    println(io, base, ":")
    names = ("gas", "dm", "bndry", "bndry", "stars", "BHs")
    for t in 0:5
        println(io, "    Type $t ($(names[t+1])): ", sum(f -> Int(f.header.npart[t+1]), files))
    end
    types = isempty(cfg.species) ? [t for t in 0:5 if sum(f -> f.header.npart[t+1], files) > 0] :
            unique(s.ptype for s in cfg.species)
    lo = fill(Inf, 3); hi = fill(-Inf, 3); n = 0
    for f in files, t in types
        f.header.npart[t+1] == 0 && continue
        p = GadgetIO.read_block(f.path, "POS"; parttype=t, h=f.header,
                                info=block_info(f, "POS", t, nothing, 3))
        lo .= min.(lo, vec(minimum(p; dims=2))); hi .= max.(hi, vec(maximum(p; dims=2)))
        n += size(p, 2)
    end
    c = (lo .+ hi) ./ 2; d = hi .- lo
    l = cbrt(prod(d) / max(n, 1)) / 5
    println(io, "\n# starting configuration (camera along +y of the bounding box)")
    snippet = Dict{String,Any}(
        "input" => Dict{String,Any}("format" => "gadget", "snapshot" => cfg.input.snapshot, "fidx" => cfg.input.fidx),
        "species" => [Dict{String,Any}("name" => "gas", "ptype" => first(types),
                                       "size" => Dict{String,Any}("block" => first(types) == 0 ? "HSML" : "XXXX", "fix" => l),
                                       "color" => Dict{String,Any}("block" => first(types) == 0 ? "U" : "XXXX", "log" => true),
                                       "colormap" => "inferno", "brightness" => 2.0)],
        "camera" => Dict{String,Any}("position" => [c[1], c[2] + 1.5 * d[2], c[3]], "lookat" => c,
                                     "sky" => [0.0, 0.0, 1.0], "fov" => 30.0),
        "output" => Dict{String,Any}("file" => "demo", "xres" => 800, "colorbar" => true))
    TOML.print(io, snippet; sorted=true, by=toml_key_order)
    return String[]
end
