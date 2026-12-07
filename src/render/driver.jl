# Frame rendering on a KernelAbstractions backend: device residency of particle data, binning
# (counting sort for additive mode, pair-key sort for compositing), pair budgeting and
# post-processing.

"""Backend for `render.backend`; GPU backends are provided by package extensions."""
function get_backend(name::AbstractString)
    name == "cpu" && return KernelAbstractions.CPU()
    b = gpu_backend(Val(Symbol(name)))
    isnothing(b) && throw(ArgumentError("render.backend = \"$name\" needs its package loaded " *
                                        "(e.g. `using oneAPI` / `using CUDA` / `using AMDGPU` / `using Metal`)"))
    return b
end
gpu_backend(::Val) = nothing

"""Device name for logging (extensions add methods)."""
device_name(::KernelAbstractions.CPU) = "CPU ($(Threads.nthreads()) threads)"
device_name(b) = string(typeof(b))

"""Number of devices of a GPU backend visible to this process (extensions add methods)."""
device_count(::Val) = 1

"""Select device `i` (0-based) of a GPU backend (extensions add methods)."""
select_device!(::Val, i::Integer) = nothing

"""Memory of the current device in bytes (`typemax(Int)` when unknown, e.g. on the CPU)."""
device_memory(b) = typemax(Int)

const BACKEND_PACKAGES = Dict("cuda" => :CUDA, "rocm" => :AMDGPU, "oneapi" => :oneAPI, "metal" => :Metal)

"""Load the package of a GPU backend into `Main` (it must be installed in the active environment)."""
function load_backend_package(name::AbstractString)
    name == "cpu" && return
    pkg = BACKEND_PACKAGES[name]
    isdefined(Main, pkg) && return
    if name == "oneapi"
        keep_julia_segv_handler() do
            Core.eval(Main, :(using $pkg))
            Base.invokelatest(warm_up_backend, Val(:oneapi))
        end
    else
        Core.eval(Main, :(using $pkg))
    end
    return
end

"""Initialise a GPU driver by allocating and running a trivial kernel (extensions add methods)."""
warm_up_backend(::Val) = nothing

"""
    keep_julia_segv_handler(f)

Run `f` and restore Julia's SIGSEGV handler afterwards if `f` replaced it. The Intel compute
runtime installs its own SIGSEGV handler (for shared-memory page faults) when the driver starts;
with several Julia threads it intercepts Julia's GC safepoint signals and crashes. splotch uses
device memory only, so Julia's handler is put back in front.
"""
function keep_julia_segv_handler(f)
    Sys.islinux() || return f()
    SIGSEGV = Cint(11)
    old = zeros(UInt8, 512); cur = zeros(UInt8, 512)
    ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}), SIGSEGV, C_NULL, old)
    isempty(JULIA_SEGV_ACTION[]) && (JULIA_SEGV_ACTION[] = copy(old))     # Julia's action, before the first GPU driver
    r = f()
    ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}), SIGSEGV, C_NULL, cur)
    if cur != old
        ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}), SIGSEGV, old, C_NULL)
        SEGV_RESTORED[] = true
    end
    return r
end
const SEGV_RESTORED = Ref(false)
const JULIA_SEGV_ACTION = Ref(UInt8[])

"""
    ensure_julia_segv_handler!(where)

Put Julia's SIGSEGV handler (saved by `keep_julia_segv_handler`) back in front if the GPU runtime
has installed its own again since (e.g. for a newly used device), and warn once per `where`. A
no-op in processes that never loaded a GPU driver through splotch.
"""
function ensure_julia_segv_handler!(where::AbstractString)
    saved = JULIA_SEGV_ACTION[]
    (isempty(saved) || !Sys.islinux()) && return false
    cur = zeros(UInt8, 512)
    ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}), Cint(11), C_NULL, cur)
    cur == saved && return false
    ccall(:sigaction, Cint, (Cint, Ptr{Cvoid}, Ptr{Cvoid}), Cint(11), saved, C_NULL)
    warn_once("the GPU runtime had replaced Julia's SIGSEGV handler again (noticed at: $where, worker $(Distributed.myid())); restored")
    return true
end

"""Device copy of `ParticleData` (view-independent), kept resident across frames."""
struct DeviceParticles{V<:AbstractVector{Float32}}
    n::Int
    x::V; y::V; z::V; r::V
    er::V; eg::V; eb::V
    ar::V; ag::V; ab::V; abias::V
    indep::Bool
end

function to_device(backend, v::Vector{Float32})
    d = KernelAbstractions.allocate(backend, Float32, length(v))
    copyto!(d, v)
    return d
end

function DeviceParticles(backend, p::ParticleData)
    dummy = KernelAbstractions.zeros(backend, Float32, 1)
    dv(v) = isnothing(v) ? dummy : to_device(backend, v)
    return DeviceParticles(length(p), dv(p.x), dv(p.y), dv(p.z), dv(p.r), dv(p.er), dv(p.eg), dv(p.eb),
                           dv(p.ar), dv(p.ag), dv(p.ab), dv(p.abias), has_absorption(p))
end

"""Per-frame scratch arrays, grown as needed and reused across frames."""
mutable struct RenderScratch
    backend::Any
    n::Int
    px::Any; py::Any; rad::Any; er::Any; eg::Any; eb::Any; ar::Any; ag::Any; ab::Any
    key::Any; ntile::Any; order::Any; pairoff::Any; ca::Any; ux::Any; uy::Any
    ntiles::Int
    tilecount::Any; tilestart::Any; cursor::Any
    npairs::Int
    list::Any; keys::Any
    img::Any; img8::Any; bar::Any
    cubemap_key::Any; cubemap_map::Any
    cpubins::Any
    skip::Any                   # UInt8 per particle: drawn directly on the dome master, not on the cube faces
    direct::Any                 # per-particle arrays of the direct dome pass (see `DirectArrays`)
    cubebuf::Any                # cube faces and resampled image of dome and panorama frames, reused across frames
end
RenderScratch(backend) = RenderScratch(backend, 0, ntuple(_ -> nothing, 16)..., 0, nothing, nothing, nothing,
                                       0, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing,
                                       nothing, nothing, nothing)

function ensure_particles!(s::RenderScratch, n::Int, indep::Bool, aniso::Bool=false)
    b = s.backend
    if s.n < n
        alloc() = KernelAbstractions.allocate(b, Float32, n)
        s.px = alloc(); s.py = alloc(); s.rad = alloc(); s.er = alloc(); s.eg = alloc(); s.eb = alloc()
        s.key = alloc()
        s.ntile = KernelAbstractions.allocate(b, Int32, n)
        s.order = KernelAbstractions.allocate(b, Int32, n)
        s.pairoff = KernelAbstractions.allocate(b, Int64, n + 1)
        s.ca = nothing
        s.ar = nothing
        s.n = n
    end
    if aniso && (isnothing(s.ca) || length(s.ca) < n)
        s.ca = KernelAbstractions.allocate(b, Float32, n); s.ux = similar(s.ca); s.uy = similar(s.ca)
    elseif !aniso && isnothing(s.ca)
        s.ca = KernelAbstractions.ones(b, Float32, 1); s.ux = s.ca; s.uy = s.ca
    end
    if indep && (isnothing(s.ar) || length(s.ar) < n)
        s.ar = KernelAbstractions.allocate(b, Float32, n); s.ag = similar(s.ar); s.ab = similar(s.ar)
    elseif !indep && isnothing(s.ar)
        s.ar = KernelAbstractions.zeros(b, Float32, 1); s.ag = s.ar; s.ab = s.ar
    end
    return s
end

function ensure_tiles!(s::RenderScratch, ntiles::Int)
    if s.ntiles < ntiles
        b = s.backend
        s.tilecount = KernelAbstractions.allocate(b, Int32, ntiles)
        s.tilestart = KernelAbstractions.allocate(b, Int32, ntiles + 1)
        s.cursor = KernelAbstractions.allocate(b, Int32, ntiles)
        s.ntiles = ntiles
    end
    return s
end

function ensure_pairs!(s::RenderScratch, npairs::Int, compositing::Bool)
    npairs = max(npairs, 1)
    if s.npairs < npairs
        b = s.backend
        cap = max(npairs, ceil(Int, 1.25 * s.npairs))
        s.list = KernelAbstractions.allocate(b, Int32, cap)
        s.keys = nothing
        s.npairs = cap
    end
    if compositing && (isnothing(s.keys) || length(s.keys) < s.npairs)
        s.keys = KernelAbstractions.allocate(s.backend, UInt64, s.npairs)
    end
    return s
end

function ensure_image!(s::RenderScratch, xres::Int, yres::Int, nbars::Int)
    b = s.backend
    if isnothing(s.img) || size(s.img) != (xres, yres, 3)
        s.img = KernelAbstractions.allocate(b, Float32, xres, yres, 3)
        s.img8 = KernelAbstractions.allocate(b, UInt8, xres, yres, 3)
    end
    if isnothing(s.bar) || size(s.bar, 1) != xres || size(s.bar, 2) != max(nbars, 1)
        s.bar = KernelAbstractions.zeros(b, Float32, xres, max(nbars, 1), 3)
    end
    return s
end

"""Read one element of a device vector."""
scalar(v, i) = Array(view(v, i:i))[1]

"""
    project!(s, d, g, rcfg) -> number of covered (particle, tile) pairs

Run the projection kernel on all particles of `d`.
"""
function project!(s::RenderScratch, d::DeviceParticles, g::FrameGeom, rcfg::RenderSpec)
    b = s.backend
    ensure_particles!(s, d.n, d.indep, g.aniso)
    sortmode = Int32(SORT_MODES[rcfg.sort])
    skip = g.skipflag ? s.skip : s.ca                   # unused without skip flags
    project_kernel!(b, 256)(s.px, s.py, s.rad, s.er, s.eg, s.eb, s.ar, s.ag, s.ab, s.key, s.ntile, s.ca, s.ux, s.uy,
                            d.x, d.y, d.z, d.r, d.er, d.eg, d.eb, d.ar, d.ag, d.ab, d.abias, skip,
                            g, sortmode, d.indep, Float32(rcfg.gray_absorption); ndrange=d.n)
    return nothing
end

"""
Split `1:n` into contiguous ranges whose pair counts (prefix sums `cum`, length n+1, `cum[1] = 0`)
stay below `maxp` (a single item may exceed it).
"""
function pair_batches(cum, n::Int, maxp::Int)
    total = Int(scalar(cum, n + 1))
    total <= maxp && return [(1, n)], total
    batches = Tuple{Int,Int}[]
    lo = 1
    while lo <= n
        start = Int(scalar(cum, lo))
        # largest hi with cum[hi+1] - start <= maxp
        a, z = lo, n
        while a < z
            m = (a + z + 1) ÷ 2
            Int(scalar(cum, m + 1)) - start <= maxp ? (a = m) : (z = m - 1)
        end
        push!(batches, (lo, a))
        lo = a + 1
    end
    return batches, total
end

"""
    render_image!(s, d, g, rcfg; timer) -> device image (xres × yres × 3, Float32)

Render all particles of `d` into the float image of `s` (zeroed first). Additive mode
accumulates `Σ att·e` (the optical depth); compositing modes give the final linear colour.
"""
function render_image!(s::RenderScratch, d::DeviceParticles, g::FrameGeom, rcfg::RenderSpec;
                       timer::TimerOutput=TimerOutput())
    b = s.backend
    b isa KernelAbstractions.CPU && rcfg.cpu_renderer == "threads" && return render_image_cpu!(s, d, g, rcfg; timer)
    xres, yres = Int(g.xres), Int(g.yres)
    ensure_image!(s, xres, yres, isnothing(s.bar) ? 0 : size(s.bar, 2))
    fill!(s.img, 0.0f0)
    d.n == 0 && return s.img
    compositing = !rcfg.a_eq_e
    mode = Int32(compositing ? (d.indep ? 2 : 1) : 0)
    T = Int(g.tile)
    ntiles = Int(g.ntx) * Int(g.nty)
    ensure_tiles!(s, ntiles)
    @timeit timer "project" begin
        project!(s, d, g, rcfg)
        KernelAbstractions.synchronize(b)
    end
    n = d.n
    B = rcfg.batch_size
    if !compositing
        @timeit timer "bin" begin
            pv = view(s.pairoff, 1:n+1)
            fill!(view(s.pairoff, 1:1), 0)
            AcceleratedKernels.accumulate!(+, view(s.pairoff, 2:n+1), view(s.ntile, 1:n); init=Int64(0))
            batches, total = pair_batches(pv, n, rcfg.max_pairs)
        end
        for (lo, hi) in batches
            m = hi - lo + 1
            @timeit timer "bin" begin
                fill!(view(s.tilecount, 1:ntiles), Int32(0))
                count_tiles_kernel!(b, 256)(s.tilecount, s.ntile, s.px, s.py, s.rad, s.ca, g, Int32(lo); ndrange=m)
                fill!(view(s.tilestart, 1:1), Int32(0))
                AcceleratedKernels.accumulate!(+, view(s.tilestart, 2:ntiles+1), view(s.tilecount, 1:ntiles);
                                               init=Int32(0))
                np = Int(scalar(s.tilestart, ntiles + 1))
                ensure_pairs!(s, np, false)
                fill!(view(s.cursor, 1:ntiles), Int32(0))
                scatter_tiles_kernel!(b, 256)(s.list, s.cursor, s.tilestart, s.ntile, s.px, s.py, s.rad, s.ca, g,
                                              Int32(lo); ndrange=m)
                KernelAbstractions.synchronize(b)
            end
            @timeit timer "render" begin
                render_tiles_kernel!(b, (T, T))(s.img, s.list, s.tilestart, s.px, s.py, s.rad, s.er, s.eg, s.eb,
                                                s.ar, s.ag, s.ab, s.ca, s.ux, s.uy, g.aniso, g.xres, g.yres, g.ntx, mode,
                                                Float32(rcfg.gray_absorption), Float32(rcfg.absorption_taylor_limit), Val(B);
                                                ndrange=(Int(g.ntx) * T, Int(g.nty) * T))
                KernelAbstractions.synchronize(b)
            end
        end
    else
        @timeit timer "sort" begin
            ov = view(s.order, 1:n)
            if rcfg.sort == "none"
                iota_kernel!(b, 256)(ov; ndrange=n)
            else
                AcceleratedKernels.sortperm!(ov, view(s.key, 1:n))
            end
            KernelAbstractions.synchronize(b)
        end
        @timeit timer "bin" begin
            # pair counts in rank order
            gather_kernel!(b, 256)(s.pairoff, s.ntile, s.order; ndrange=n)
            fill!(view(s.pairoff, 1:1), 0)
            AcceleratedKernels.accumulate!(+, view(s.pairoff, 2:n+1))
            batches, total = pair_batches(view(s.pairoff, 1:n+1), n, rcfg.max_pairs)
        end
        for (klo, khi) in batches
            m = khi - klo + 1
            @timeit timer "bin" begin
                p0 = Int(scalar(s.pairoff, klo))
                np = Int(scalar(s.pairoff, khi + 1)) - p0
                ensure_pairs!(s, np, true)
                fill!(view(s.tilecount, 1:ntiles), Int32(0))
                emit_pairs_kernel!(b, 256)(s.keys, s.tilecount, s.pairoff, s.order, s.ntile, s.px, s.py, s.rad, s.ca, g,
                                           Int32(klo), Int64(p0); ndrange=m)
                KernelAbstractions.synchronize(b)
                kv = view(s.keys, 1:np)
                AcceleratedKernels.sort!(kv)
                decode_pairs_kernel!(b, 256)(s.list, kv, s.order; ndrange=np)
                fill!(view(s.tilestart, 1:1), Int32(0))
                AcceleratedKernels.accumulate!(+, view(s.tilestart, 2:ntiles+1), view(s.tilecount, 1:ntiles);
                                               init=Int32(0))
                KernelAbstractions.synchronize(b)
            end
            @timeit timer "render" begin
                render_tiles_kernel!(b, (T, T))(s.img, s.list, s.tilestart, s.px, s.py, s.rad, s.er, s.eg, s.eb,
                                                s.ar, s.ag, s.ab, s.ca, s.ux, s.uy, g.aniso, g.xres, g.yres, g.ntx, mode,
                                                Float32(rcfg.gray_absorption), Float32(rcfg.absorption_taylor_limit), Val(B);
                                                ndrange=(Int(g.ntx) * T, Int(g.nty) * T))
                KernelAbstractions.synchronize(b)
            end
        end
    end
    return s.img
end
