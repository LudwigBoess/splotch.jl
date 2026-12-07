# Memory budgets of a process and the plan of chunked rendering: whether a process's share of a
# frame's particles fits into its memory and, if not, how many particles it reads per chunk and
# for how many frames it accumulates images per pass over the data.

const GiB = 2.0^30

"""Bytes left below the memory limit of this process's cgroup (v2), or `nothing` without a limit."""
function cgroup_memory_left()
    try
        line = first(l for l in eachline("/proc/self/cgroup") if startswith(l, "0::"))
        dir = joinpath("/sys/fs/cgroup", lstrip(line[4:end], '/'))
        mx = strip(read(joinpath(dir, "memory.max"), String))
        mx == "max" && return nothing
        return parse(Float64, mx) - parse(Float64, strip(read(joinpath(dir, "memory.current"), String)))
    catch
        return nothing
    end
end

"""Host memory available in bytes: `MemAvailable` of /proc/meminfo (else `Sys.free_memory()`), at most the cgroup's remaining limit."""
function host_memory_available()
    avail = Float64(Sys.free_memory())
    if isfile("/proc/meminfo")
        for l in eachline("/proc/meminfo")
            if startswith(l, "MemAvailable:")
                avail = 1024 * parse(Float64, split(l)[2])
                break
            end
        end
    end
    lim = cgroup_memory_left()
    return isnothing(lim) ? avail : min(avail, lim)
end

"""
    memory_budgets(p::ParallelSpec, backend, nlocal) -> (device, host)

Bytes this process may use for particle data and images: `device_memory_fraction` of the device
memory (`device_memory` GiB or the device's total; `Inf` on the CPU backend, whose buffers are
host memory) and `host_memory_fraction` of the host memory (`memory` GiB, or the available host
memory shared by the `nlocal` splotch processes on the host).
"""
function memory_budgets(p::ParallelSpec, backend, nlocal::Integer)
    host = p.memory > 0 ? p.memory * GiB : host_memory_available() / max(nlocal, 1)
    dev = backend isa KernelAbstractions.CPU ? Inf :
          p.device_memory > 0 ? p.device_memory * GiB : Float64(device_memory(backend))
    return p.device_memory_fraction * dev, p.host_memory_fraction * host
end

"""
    MemoryModel(cfg, cpu; pair=cfg.input.interpolation.mode > 0)

Memory of rendering a frame's particles on one process. `pdev`, `phost`: bytes per particle on
the device (raw buffers, render input, projection scratch, ≈ 1 tile pair, dome flags; with
`pair` the resident snapshot pair) and on the host (raw slices of the chunk being rendered and,
with `parallel.prefetch`, of the next one; read buffers of a piece; on GPUs the upload staging
copy; on the CPU backend also the device buffers). `fdev`, `fhost`: bytes of the frame buffers
(float and 8-bit image; cube faces, resampled image and sampling map of dome and panorama
frames; 8-bit images being written). `img`: bytes of one accumulated float image (host).
"""
struct MemoryModel
    pdev::Float64
    phost::Float64
    fdev::Float64
    fhost::Float64
    img::Float64
    cpu::Bool
end

function MemoryModel(cfg::Config, cpu::Bool; pair::Bool=cfg.input.interpolation.mode > 0)
    nc, na = field_columns(cfg)
    indep = uses_absorption(cfg)
    angular = cfg.camera.projection in ("dome", "panorama")
    raw = 4.0 * (3 + 1 + nc + 1 + na)                        # SpeciesRaw: position, size, colour, intensity, absorption
    cols = 4.0 * (4 + 1 + nc + na) + 1                       # raw device fields: x, y, z, r, field matrix, species
    pdev = 1.05 * (cols + 12 + (indep ? 16 : 0))             # PrepBuffers (5 % headroom): raw fields and render input
    pdev += 44 + (angular ? 13 : 0) + (indep ? 12 : 0) + 5   # projection scratch, dome flags, pair list
    if pair
        m = cfg.input.interpolation.mode
        pdev += 4.0 * (m == 1 ? 6 : 12) + 8.0 * (2 + nc + na) + 2       # trajectory coefficients, field end values
        raw = 2 * (raw + 8 + (m > 1 ? 12 : 0)) + 8                       # both snapshots with IDs (velocities), match
    end
    phost = (cfg.parallel.prefetch ? 2 : 1) * raw + 24 + (cpu ? pdev : cols)
    o = cfg.output
    px = Float64(o.xres) * yres(o)
    fdev = 15 * px
    if angular
        dome = cfg.camera.projection == "dome"
        fres = max(16, round(Int, cfg.camera.cubemap_face_factor * (dome ? o.xres / 2 : o.xres / 4)))
        fdev += 12.0 * fres^2 * (dome ? 5 : 6) + 21 * px
    end
    fhost = px * (9 + (o.raw ? 24 : 0))
    return MemoryModel(pdev, phost, fdev, fhost, 12 * px, cpu)
end

"""Particles that fit into the budgets `dev`, `host` (bytes) without accumulated images."""
function resident_capacity(m::MemoryModel, dev::Real, host::Real)
    h = (host - m.fhost - (m.cpu ? m.fdev : 0.0)) / m.phost
    d = m.cpu ? Inf : (dev - m.fdev) / m.pdev
    return floor(Int, clamp(min(h, d), 0.0, 1.0e18))
end

"""
Chunked rendering of one process: `chunked` (its share is read in chunks), `share` (header
particle count of its share), `chunk` (most particles per chunk after filters), `piece` (most
particles per read before filters, ⌊chunk/4⌋ so that read buffers stay small and four full pieces
fill a chunk), `batch` (frames
whose images are accumulated per pass over the share), `capacity` (particles that fit without
chunking) and the `budgets` (device, host) in bytes.
"""
struct ChunkPlan
    chunked::Bool
    share::Int
    chunk::Int
    piece::Int
    batch::Int
    capacity::Int
    budgets::Tuple{Float64,Float64}
end

piece_size(chunk::Integer) = clamp(chunk ÷ 4, 1, 1 << 24)

"""
    plan_chunks(m, share, nframes, dev, host; force=false, chunk_particles=0, batch_frames=0,
                host_reserve=0) -> ChunkPlan

Plan the chunks of a share of `share` particles rendered into `nframes` frames with budgets
`dev`, `host` (bytes; `host_reserve` bytes of the host budget are kept free). Chunking is used if
`force` or the share exceeds the resident capacity. The host budget left after the frame buffers
(and, on GPUs, a host copy of the device image) holds the raw chunk and the accumulated images.
If the whole share fits into it next to one image (and, on GPUs, into the device budget), it is
one chunk, read once and kept for all batches, and the rest holds as many images as fit.
Otherwise every batch reads the share again: the chunk gets what the images of all frames leave,
but at least half of the budget, and the rest holds as many images as fit. `chunk_particles` and
`batch_frames` (> 0) replace the derived sizes.
"""
function plan_chunks(m::MemoryModel, share::Integer, nframes::Integer, dev::Real, host::Real; force::Bool=false,
                     chunk_particles::Integer=0, batch_frames::Integer=0, host_reserve::Real=0)
    cap = resident_capacity(m, dev, host)
    nframes = max(nframes, 1)
    if !(force || share > cap)
        return ChunkPlan(false, share, max(share, 1), piece_size(max(share, 1)), nframes, cap, (Float64(dev), Float64(host)))
    end
    hfree = host - host_reserve - m.fhost - (m.cpu ? m.fdev : m.img)
    dmax = m.cpu ? Float64(share) : floor((dev - m.fdev) / m.pdev)
    budget_msg = @sprintf("device %.3g GiB, host %.3g GiB", dev / GiB, host / GiB)
    if chunk_particles > 0
        chunk = Int(chunk_particles)
    else
        dmax >= 1 || throw(ArgumentError("the device memory budget ($budget_msg per process) does not hold the frame " *
                                         @sprintf("buffers (%.3g GiB); raise parallel.device_memory_fraction or lower the resolution", m.fdev / GiB)))
        want = min(Float64(max(share, 1)), dmax)
        pall = want * m.phost
        acc = nframes * m.img
        part = if want >= share && pall + m.img <= hfree
            pall                                    # one chunk: the share is read once and stays loaded
        else
            pall + acc <= hfree ? pall : min(pall, max(hfree - acc, hfree / 2))
        end
        # the whole (device-limited) share as one chunk: its count itself, not part/phost rounded down
        chunk = part == pall ? round(Int, want) : floor(Int, part / m.phost)
        chunk >= 1 || throw(ArgumentError("the host memory budget ($budget_msg per process) does not hold the frame " *
                                          @sprintf("buffers (%.3g GiB); raise parallel.memory or parallel.host_memory_fraction", (host - hfree) / GiB)))
    end
    if batch_frames > 0
        batch = Int(batch_frames)
    else
        batch = floor(Int, (hfree - chunk * m.phost) / m.img)
        batch >= 1 || throw(ArgumentError("the host memory budget ($budget_msg per process) does not hold a chunk and " *
                                          @sprintf("one accumulated image (%.3g GiB); raise parallel.memory or parallel.host_memory_fraction, ", m.img / GiB) *
                                          "lower the resolution or set parallel.chunk_particles"))
    end
    return ChunkPlan(true, share, chunk, piece_size(chunk), clamp(batch, 1, nframes), cap, (Float64(dev), Float64(host)))
end

"""Whether any field of `cfg` must read whole sub-files (`whole_file` user functions)."""
whole_file_fields(cfg::Config) =
    any(s -> any(f -> !isnothing(f) && f.whole_file, (s.size, s.color, s.intensity, s.absorption)), cfg.species)

"""Base name and number of the (first) snapshot a frame reads."""
function snapshot_of(cfg::Config)
    s1, _, _ = snapshot_numbers(cfg.input)
    return snapshot_name(cfg.input.snapshot, s1), s1
end

"""Particles of the configured species in the snapshot of `cfg` (header counts, before filters)."""
frame_particles(cfg::Config; files=snapshot_files(first(snapshot_of(cfg)))) =
    sum(Int(f.header.npart[s.ptype+1]) for f in files for s in cfg.species; init=0)

"""
Why the frames of `cfg` cannot be rendered in chunks (`nothing` if they can): chunks are read from
Gadget snapshots, summed in additive mode, and cannot be matched by ID for time interpolation.
"""
function chunk_support(cfg::Config)
    cfg.input.format == "gadget" || return "input.format = \"$(cfg.input.format)\" (only Gadget snapshots are read in chunks)"
    cfg.render.a_eq_e || return "render.a_eq_e = false (compositing depends on the order of all particles)"
    interpolated(cfg) && return "time interpolation (particles are matched by ID over whole snapshots)"
    return nothing
end

"""Whether all normalisation ranges of `cfg` are fixed by `min` and `max` (no pass over the data needed)."""
ranges_fixed(cfg::Config) =
    all(s -> !isnothing(s.color.min) && !isnothing(s.color.max) &&
             (!s.intensity.normalize || (!isnothing(s.intensity.min) && !isnothing(s.intensity.max))), cfg.species)

"""Why the frames cannot be rendered in chunks: the reason of the first frame that cannot (`nothing` if all can)."""
function chunk_support(frames::Vector{Frame})
    for f in frames
        why = chunk_support(f.cfg)
        isnothing(why) || return "$why (frame $(f.number))"
    end
    return nothing
end

"""
Whether a single-process render of `frames` reads its particles in chunks: with
`parallel.chunking = "always"`, or with `"auto"` when the particles of the first frame (header
counts) do not fit into this process's memory budget and the frames can be chunked.
"""
function local_chunking(frames::Vector{Frame}, backend, io)
    isempty(frames) && return false
    cfg = frames[1].cfg
    p = cfg.parallel
    p.chunking == "never" && return false
    if p.chunking == "always"
        why = chunk_support(frames)
        isnothing(why) || throw(ArgumentError("parallel.chunking = \"always\" is not possible with $why"))
        return true
    end
    cfg.input.format == "gadget" || return false
    n = frame_particles(cfg)
    m = MemoryModel(cfg, backend isa KernelAbstractions.CPU)
    dev, host = memory_budgets(p, backend, 1)
    cap = resident_capacity(m, dev, host)
    n <= cap && return false
    why = chunk_support(frames)
    if !isnothing(why)
        @warn "the $n particles of a frame exceed the memory budget of this process ($cap particles, device " *
              "$(fmt_gib(dev)), host $(fmt_gib(host))), but cannot be rendered in chunks: $why"
        return false
    end
    isnothing(io) || println(io, "splotch: the $n particles of a frame exceed the memory budget of this process ($cap particles; ",
                             "device $(fmt_gib(dev)), host $(fmt_gib(host))): rendering in chunks")
    return true
end
