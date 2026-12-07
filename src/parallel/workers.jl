# Worker processes: launch, device binding, and the frame / data / hybrid parallel modes.

"""State of a worker process (lives in `WORKER_STATE[]` on every worker)."""
mutable struct WorkerState
    rs::RenderState
    backend_name::String
    pending::Any            # snapshot metadata and fraction between reading and the ID exchange
    key::Any                # (data key, rank, nparts) of the resident data
    outbox::Any             # buckets for the ID exchange
    himg::Any               # host float image of the last frame
    stop_mtime::Float64
    chunk::Any              # `ChunkState` of chunked rendering
end

const WORKER_STATE = Ref{Any}(nothing)

"""Local rank of this process from the launcher environment (PALS, Slurm, Open MPI), or `nothing`."""
function launcher_local_rank()
    for k in ("PALS_LOCAL_RANKID", "SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID")
        haskey(ENV, k) && return parse(Int, ENV[k])
    end
    return nothing
end

"""
    worker_init!(backend, local_index, user_functions, threads_hint) -> (host, device)

Prepare this worker: load the backend package, select the device (`local_index` modulo the
number of visible devices; with a launcher-set affinity mask one device is visible), load user
functions, create the worker state.
"""
function worker_init!(backend::String, local_index::Int, user_functions::String, stop_mtime::Float64)
    load_backend_package(backend)
    return Base.invokelatest(_worker_init!, backend, local_index, user_functions, stop_mtime)
end

function _worker_init!(backend, local_index, user_functions, stop_mtime)
    # a worker reused for another render frees the buffers of the previous one first
    if !isnothing(WORKER_STATE[])
        WORKER_STATE[] = nothing
        GC.gc(true)
    end
    if backend != "cpu"
        nd = device_count(Val(Symbol(backend)))
        lr = something(launcher_local_rank(), local_index)
        # the driver may install its SIGSEGV handler again for the selected device: warm it up and restore
        keep_julia_segv_handler() do
            select_device!(Val(Symbol(backend)), mod(lr, nd))
            warm_up_backend(Val(Symbol(backend)))
        end
        ensure_julia_segv_handler!("device selection")
    end
    load_user_functions(user_functions)
    b = get_backend(backend)
    WORKER_STATE[] = WorkerState(RenderState(b; io=nothing), backend, nothing, nothing, nothing, nothing, stop_mtime, ChunkState())
    return (gethostname(), device_name(b))
end

stop_requested(st::WorkerState) = (f = joinpath(pwd(), "stop"); isfile(f) && mtime(f) > st.stop_mtime)

# ---------------------------------------------------------------- frame mode (whole frames per worker)

"""Render and write `frames` on this worker (stops early if the stop file appears)."""
function worker_render_frames(frames::Vector{Frame}, frozen::Dict)
    st = WORKER_STATE[]
    merge!(st.rs.ranges.frozen, frozen)
    out = String[]
    for f in frames
        stop_requested(st) && break
        push!(out, render_frame!(st.rs, f))
    end
    wait_writes!(st.rs)
    return out
end

"""Data ranges of a frame's particles (for freezing `first_frame` ranges before a parallel run)."""
function worker_data_ranges(cfg::Config)
    slices, _ = load_raw(cfg)
    return transform_species!(slices, cfg)
end

# ---------------------------------------------------------------- data mode (particles split over a group)

"""Phase 1 of a data-parallel load: read this rank's share onto the device; returns local ranges, `:exchange` or `:cached`."""
function worker_load_phase1(rank::Int, cfg::Config, nparts::Int, pids::Vector{Int})
    st = WORKER_STATE[]
    rs = st.rs
    key = (data_key(cfg), rank, nparts)
    st.key == key && return :cached
    rs.dev = nothing; rs.data_key = nothing; st.key = nothing
    t = rs.timer
    if interpolated(cfg)
        s1, s2, frac = snapshot_numbers(cfg.input)
        pk = (input_key(cfg), rank, nparts)
        if !isnothing(rs.pair) && rs.pair.key == pk         # pair already exchanged: interpolate only
            @timeit t "interpolate" interpolate_raw!(rs, cfg, frac)
            return @timeit t "normalize" raw_ranges(rs, cfg)
        end
        rs.pair = nothing
        S1, S2, m1, m2 = @timeit t "read" read_interp_inputs(cfg, s1, s2; part=rank, nparts)
        n = length(pids)
        b1 = bucket_species(S1, n); b2 = bucket_species(S2, n)
        st.outbox = [(b1[r], b2[r]) for r in 1:n]
        st.pending = (m1=m1, m2=m2, frac=frac, pk=pk)
        return :exchange
    end
    slices, meta = @timeit t "read" load_raw(cfg; part=rank, nparts)
    @timeit t "upload" upload_raw!(rs, cfg, slices, meta)
    return @timeit t "normalize" raw_ranges(rs, cfg)
end

"""Phase 1b (interpolation only): exchange particles by ID owner, upload the pair, interpolate."""
function worker_exchange_phase(rank::Int, cfg::Config, pids::Vector{Int})
    st = WORKER_STATE[]
    rs = st.rs
    t = rs.timer
    got = @timeit t "exchange" [p == myid() ? st.outbox[rank] : remotecall_fetch(take_bucket, p, rank)
                                for p in pids]
    nt = length(cfg.species)
    vel = cfg.input.interpolation.mode > 1
    S1 = [concat_species_or_empty([g[1][k] for g in got if length(g[1][k]) > 0], cfg.species[k], vel) for k in 1:nt]
    S2 = [concat_species_or_empty([g[2][k] for g in got if length(g[2][k]) > 0], cfg.species[k], vel) for k in 1:nt]
    nbytes = sum(sizeof(s.pos) + sizeof(s.r) + sizeof(s.color) + sizeof(s.intensity) + sizeof(something(s.id, UInt64[])) +
                 sizeof(something(s.vel, Float32[])) for g in got for s in vcat(g[1], g[2]); init=0)
    p = st.pending
    st.pending = nothing                 # the outbox is cleared in phase 2, when all workers have fetched
    inp = @timeit t "match" match_pair(S1, S2, p.m1, p.m2)
    @timeit t "upload" build_pair!(rs, cfg, inp, p.pk)
    @timeit t "interpolate" interpolate_raw!(rs, cfg, p.frac)
    return (@timeit t "normalize" raw_ranges(rs, cfg)), nbytes
end

"""Phase 2: clamp with the global ranges and colourise on the device."""
function worker_load_phase2(rank::Int, cfg::Config, nparts::Int, data::Vector{SpeciesRanges})
    st = WORKER_STATE[]
    rs = st.rs
    t = rs.timer
    st.outbox = nothing
    final = final_ranges(data, cfg, rs.ranges)
    @timeit t "normalize" colorize_raw!(rs, cfg, final)
    rs.final = final
    KernelAbstractions.synchronize(rs.backend)
    rs.data_key = data_key(cfg)
    st.key = (data_key(cfg), rank, nparts)
    return rs.npart
end

"""Render this rank's particles into the float image and keep a host copy."""
function worker_render_part(rank::Int, cfg::Config)
    st = WORKER_STATE[]
    img = render_float!(st.rs, cfg)
    st.himg = Array(img)
    return nothing
end

worker_host_image() = WORKER_STATE[].himg
function pull_add_image!(p::Int)
    other = remotecall_fetch(worker_host_image, p)
    WORKER_STATE[].himg .+= other
    return nothing
end

"""Post-process the summed image held by this (leader) worker and write the frame."""
function worker_write_summed(f::Frame, nparticles::Int)
    st = WORKER_STATE[]
    cfg = f.cfg
    s = st.rs.scratch
    copyto!(s.img, st.himg)
    img8 = postprocess(st.rs, cfg, s.img)
    return write_frame_files(f, img8, cfg.output.raw ? st.himg : nothing, st.rs.meta, nparticles, st.rs.final)
end

"""Render `frames` data-parallel on the group `c`; returns written files and timing info."""
function render_group_frames(c::DistributedComm, frames::Vector{Frame}, io)
    out = String[]
    n = nranks(c)
    nparticles = 0
    for f in frames
        cfg = f.cfg
        cfg.render.a_eq_e || throw(ArgumentError("render.a_eq_e = false (compositing) cannot be split over workers; use parallel.mode = \"frame\""))
        r = run_all(c, worker_load_phase1, cfg, n, c.pids)
        if all(==(:cached), r)
        else
            if any(==(:exchange), r)
                t = @elapsed (rx = run_all(c, worker_exchange_phase, cfg, c.pids))
                r = first.(rx)
                isnothing(io) || println(io, "  ID exchange: $(round(sum(last.(rx)) / 1e6; digits=1)) MB in $(round(t; digits=2)) s")
            end
            any(==(:cached), r) && throw(ErrorException("inconsistent data cache across group $(c.pids)"))
            data = allreduce_minmax(r)
            nparticles = sum(run_all(c, worker_load_phase2, cfg, n, data))
        end
        run_all(c, worker_render_part, cfg)
        tr = @elapsed sum_images!(c)
        p = remotecall_fetch(worker_write_summed, c.pids[1], f, nparticles)
        isnothing(io) || println(io, "  frame $(f.number) -> $p (image reduction $(round(tr; digits=2)) s)")
        push!(out, p)
    end
    return out
end

# ---------------------------------------------------------------- orchestration

"""
Key of the snapshot data a frame reads: the data key, with the snapshot pair instead of `fidx` for
interpolated frames (frames between the same two snapshots share their reads).
"""
function source_key(c::Config)
    c.input.interpolation.mode == 0 && return data_key(c)
    s1, s2, _ = snapshot_numbers(c.input)
    inp = to_dict(c.input); delete!(inp, "fidx")
    return (inp, s1, s2, species_key.(c.species), uses_absorption(c), c.render.absorption_fallback)
end

"""Chunks of consecutive frames sharing snapshot data, each split into at most `nunits` pieces."""
function frame_chunks(frames::Vector{Frame}, nunits::Int)
    runs = Vector{Vector{Frame}}()
    for f in frames
        if !isempty(runs) && source_key(runs[end][1].cfg) == source_key(f.cfg)
            push!(runs[end], f)
        else
            push!(runs, [f])
        end
    end
    chunks = Vector{Vector{Frame}}()
    for r in runs
        sz = cld(length(r), min(nunits, length(r)))
        for i in 1:sz:length(r)
            push!(chunks, r[i:min(i + sz - 1, end)])
        end
    end
    return chunks
end

"""
    parallel_layout(cfg, frames, pids, hosts, backend_name; io) -> (mode, groups, chunked, nlocal)

Groups of workers and their loading strategy. `nlocal[i]` is the number of workers on the host
of `pids[i]`. The particles of the first frame (header counts) and the smallest resident
capacity of the workers (`resident_capacity` of their memory budgets) give the number of workers
`g` that hold a frame together. `parallel.mode = "auto"` chooses frame mode for `g = 1`, hybrid
mode with ⌊P/g⌋ equal groups (sizes differ by at most one) for `g ≤ P` workers, and data mode
otherwise. A group renders in chunks (`chunked[k]`) if `parallel.chunking = "always"`, or
`"auto"` and its members' shares exceed their capacity.
"""
function parallel_layout(cfg::Config, frames::Vector{Frame}, pids::Vector{Int}, hosts::Vector{String}, backend_name::String;
                         io=stdout)
    p = cfg.parallel
    P = length(pids)
    nlocal = [count(==(h), hosts) for h in hosts]
    fcfg = frames[1].cfg
    n, cap = 0, typemax(Int)
    if fcfg.input.format == "gadget"
        n = frame_particles(fcfg)
        m = MemoryModel(fcfg, backend_name == "cpu")
        budgets = asyncmap((q, nl) -> remotecall_fetch(worker_budgets, q, p, nl), pids, nlocal)
        cap = minimum(resident_capacity(m, b...) for b in budgets)
    end
    need = cap > 0 ? cld(n, cap) : P + 1
    mode = p.mode
    groups = if mode == "auto"
        g = max(need, 1)
        if g <= 1
            mode = "frame"
        elseif g <= P
            mode = "hybrid"
        else
            mode = "data"
        end
        ng = mode == "frame" ? P : mode == "data" ? 1 : P ÷ g
        [pids[1+((k-1)*P)÷ng:(k*P)÷ng] for k in 1:ng]
    else
        g = mode == "frame" ? 1 : mode == "data" ? P : p.group_size
        [pids[i:min(i + g - 1, end)] for i in 1:g:P]
    end
    why = chunk_support(frames)
    chunked = map(groups) do grp
        p.chunking == "always" && return true
        (p.chunking == "never" || !isnothing(why)) && return false
        return cld(n, length(grp)) > cap
    end
    if p.chunking == "always" && !isnothing(why)
        throw(ArgumentError("parallel.chunking = \"always\" is not possible with $why"))
    end
    if p.chunking == "auto" && !isnothing(why) && any(grp -> cld(n, length(grp)) > cap, groups)
        @warn "the $n particles of a frame exceed the memory budgets of the worker groups ($cap particles per worker), " *
              "but cannot be rendered in chunks: $why"
    end
    if !isnothing(io)
        sizes = unique(length.(groups))
        println(io, "splotch: $n particles per frame (headers), ≤ $(cap == typemax(Int) ? "∞" : cap) per worker without chunking; ",
                p.mode == "auto" ? "parallel.mode = auto -> $mode, " : "$mode mode, ",
                "$(length(groups)) group(s) of $(join(sizes, "/")) worker(s)",
                any(chunked) ? ", chunked rendering in $(count(chunked)) group(s)" : "")
    end
    return mode, groups, chunked, nlocal
end

"""Hosts of the workers and each worker's index among the workers on its host."""
function local_indices(pids)
    hosts = [remotecall_fetch(gethostname, p) for p in pids]
    idx = zeros(Int, length(pids))
    for h in unique(hosts)
        for (k, i) in enumerate(findall(==(h), hosts))
            idx[i] = k - 1
        end
    end
    return hosts, idx
end

function hsn_address()
    for name in ("hsn0", "ib0", "eth0")
        try
            out = read(pipeline(`ip -4 -br addr show $name`; stderr=devnull), String)
            parts = split(out)
            length(parts) >= 3 && return split(parts[3], "/")[1]
        catch
        end
    end
    return string(Sockets.getipaddr())
end

"""
    launch_workers(p::ParallelSpec) -> Vector{Int}

Start workers: `local` → `addprocs(workers)` on this host; `ssh` → `workers_per_node` workers on
every host of `\$PBS_NODEFILE`; `elastic` → an `ElasticManager` on the high-speed interface and
`parallel.launcher` (default: `mpiexec -n <workers> --ppn <workers_per_node>`) starting workers
that connect back.
"""
function launch_workers(p::ParallelSpec; io=stdout)
    project = dirname(Base.active_project())
    exe = joinpath(Sys.BINDIR, Base.julia_exename())
    flags = `--startup-file=no --project=$project -t $(p.threads)`
    t0 = time()
    new = if p.manager == "local"
        addprocs(p.workers; exeflags=flags)
    elseif p.manager == "ssh"
        hosts = unique(readlines(ENV["PBS_NODEFILE"]))
        addprocs([(h, p.workers_per_node) for h in hosts]; exename=exe, exeflags=flags, tunnel=false, dir=pwd())
    elseif p.manager == "elastic"
        ip = hsn_address()
        cookie = "spl" * string(rand(UInt32), base=16, pad=8)
        before = Set(workers())
        em = ElasticClusterManager.ElasticManager(addr=Sockets.IPv4(ip), port=p.port, cookie=cookie, topology=:all_to_all)
        expr = "using splotch; splotch.elastic_worker_hsn(\"$cookie\", \"$ip\", $(p.port))"
        cmd = isempty(p.launcher) ?
              `mpiexec -n $(p.workers) --ppn $(p.workers_per_node) --cpu-bind depth -d $(p.threads) $exe $flags -e $expr` :
              Cmd(vcat(Base.shell_split(p.launcher), [exe], collect(flags.exec), ["-e", expr]))
        LAUNCHED[] = run(pipeline(cmd; stdout=stdout, stderr=stderr); wait=false)
        while length(setdiff(Set(workers()), before)) < p.workers
            time() - t0 > p.connect_timeout && throw(ErrorException("only $(length(setdiff(Set(workers()), before))) of $(p.workers) workers connected after $(p.connect_timeout) s"))
            process_exited(LAUNCHED[]) && throw(ErrorException("worker launcher exited: $cmd"))
            sleep(0.5)
        end
        sort(collect(setdiff(Set(workers()), before)))
    else
        Int[]
    end
    isnothing(io) || println(io, "splotch: $(length(new)) workers started ($(p.manager)) in $(round(time() - t0; digits=1)) s")
    return new
end

const LAUNCHED = Ref{Any}(nothing)

"""
Start an elastic worker whose Distributed listening socket is bound to this node's high-speed
interface (by default Distributed binds to the first IPv4 address, on Aurora the slow management
network), so worker-to-worker transfers use the fast network.
"""
function elastic_worker_hsn(cookie::AbstractString, ip::AbstractString, port::Integer)
    Distributed.init_multi()
    Distributed.LPROC.bind_addr = hsn_address()
    ElasticClusterManager.elastic_worker(cookie, ip, port)
end

"""
    render_distributed(cfg, raw; io=stdout) -> Vector{String}

Render all frames with worker processes in frame, data or hybrid mode (see `ParallelSpec`).
Worker errors are reported with worker id and host; workers started here are removed.
"""
function render_distributed(cfg::Config, raw::AbstractDict; io=stdout)
    p = cfg.parallel
    started = p.manager in ("local", "ssh", "elastic") ? launch_workers(p; io) : Int[]
    pids = isempty(started) ? workers() : started
    pids == [1] && throw(ArgumentError("parallel rendering needs workers (parallel.manager or addprocs)"))
    try
        return _render_distributed(cfg, raw, pids; io)
    catch e
        if e isa RemoteException
            host = try remotecall_fetch(gethostname, e.pid) catch; "?" end
            isnothing(io) || println(io, "splotch: error on worker $(e.pid) ($host):")
        end
        rethrow()
    finally
        isempty(started) || rmprocs(started)
    end
end

function _render_distributed(cfg::Config, raw::AbstractDict, pids::Vector{Int}; io=stdout)
    t0 = time()
    tl = @elapsed Distributed.remotecall_eval(Main, pids, :(using Distributed, splotch))
    stopfile = joinpath(pwd(), "stop")
    stop_mtime = isfile(stopfile) ? mtime(stopfile) : -Inf
    hosts, lidx = local_indices(pids)
    uf = cfg.input.user_functions
    info = asyncmap((pid, li) -> remotecall_fetch(worker_init!, pid, cfg.render.backend, li, uf, stop_mtime), pids, lidx)
    isnothing(io) || println(io, "splotch: workers ready in $(round(time() - t0; digits=1)) s (package load $(round(tl; digits=1)) s); ",
                             "devices: ", join(unique(last.(info)), ", "))
    frames = plan_frames(cfg, raw)
    mode, groups, chunked, nlocal = parallel_layout(cfg, frames, pids, hosts, cfg.render.backend; io)
    # frozen first-frame ranges, computed once from the first frame on one worker (chunked groups
    # freeze them in their range pass)
    frozen = Dict{Tuple{Int,Symbol},FieldRange}()
    if any(s -> any(f -> !isnothing(f) && f.range == "first_frame", (s.color, s.intensity, s.absorption)), cfg.species)
        if all(==(1), length.(groups)) && !any(chunked)
            data = remotecall_fetch(worker_data_ranges, pids[1], frames[1].cfg)
            st = RangeState(); final_ranges(data, frames[1].cfg, st); frozen = st.frozen
        end
    end
    chunks = frame_chunks(frames, length(groups))
    queue = Channel{Vector{Frame}}(length(chunks))
    foreach(c -> put!(queue, c), chunks); close(queue)
    written = String[]
    lk = ReentrantLock()
    stopped() = isfile(stopfile) && mtime(stopfile) > stop_mtime
    @sync for (k, grp) in enumerate(groups)
        Threads.@spawn for chunk in queue
            out = if chunked[k]
                stopped() ? String[] :
                render_chunked(DistributedComm(grp), chunk, io; nlocal=[nlocal[findfirst(==(q), pids)] for q in grp], stop=stopped)
            elseif length(grp) == 1
                remotecall_fetch(worker_render_frames, grp[1], chunk, frozen)
            else
                render_group_frames(DistributedComm(grp), chunk, io)
            end
            lock(lk) do
                append!(written, out)
                isnothing(io) || foreach(x -> println(io, "  -> ", x), length(grp) == 1 && !chunked[k] ? out : String[])
            end
        end
    end
    isnothing(io) || println(io, "splotch: $(length(written)) frames in $(round(time() - t0; digits=1)) s with $(length(pids)) workers ($mode mode)")
    return sort(written)
end
