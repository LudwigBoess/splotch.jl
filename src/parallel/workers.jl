# Worker processes: launch, device binding, and the frame / data / hybrid parallel modes.

"""State of a worker process (lives in `WORKER_STATE[]` on every worker)."""
mutable struct WorkerState
    rs::RenderState
    backend_name::String
    pending::Any            # raw slices between the two load phases
    meta::Any
    key::Any                # (data key, rank, nparts) of the resident data
    outbox::Any             # buckets for the ID exchange
    himg::Any               # host float image of the last frame
    stop_mtime::Float64
    pair::Any               # exchanged snapshot pair of data-parallel interpolation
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
    if backend != "cpu"
        nd = device_count(Val(Symbol(backend)))
        lr = something(launcher_local_rank(), local_index)
        select_device!(Val(Symbol(backend)), mod(lr, nd))
    end
    load_user_functions(user_functions)
    b = get_backend(backend)
    WORKER_STATE[] = WorkerState(RenderState(b; io=nothing), backend, nothing, nothing, nothing, nothing, nothing,
                                 stop_mtime, nothing)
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
        t0 = time()
        push!(out, render_frame!(st.rs, f))
    end
    return out
end

"""Data ranges of a frame's particles (for freezing `first_frame` ranges before a parallel run)."""
function worker_data_ranges(cfg::Config)
    slices, _ = load_raw(cfg)
    return transform_species!(slices, cfg)
end

# ---------------------------------------------------------------- data mode (particles split over a group)

"""Phase 1 of a data-parallel load: read this rank's share and transform; returns local ranges or `:cached`."""
function worker_load_phase1(rank::Int, cfg::Config, nparts::Int, pids::Vector{Int})
    st = WORKER_STATE[]
    key = (data_key(cfg), rank, nparts)
    st.key == key && return :cached
    st.rs.data = nothing; st.rs.dev = nothing; st.rs.data_key = nothing; st.key = nothing
    t = st.rs.timer
    if cfg.input.format == "gadget" && cfg.input.interpolation.mode > 0
        s1, s2, frac = snapshot_numbers(cfg.input)
        pk = (source_key(cfg), rank, nparts)
        if !isnothing(st.pair) && st.pair[1] == pk
            _, S1, S2, m1, m2 = st.pair                    # pair already exchanged: interpolate only
            slices, meta = @timeit t "interpolate" interpolate_inputs(cfg, S1, S2, m1, m2, frac)
            st.pending = slices; st.meta = meta
            return @timeit t "normalize" transform_species!(slices, cfg)
        end
        S1, S2, m1, m2 = @timeit t "read" read_interp_inputs(cfg, s1, s2; part=rank, nparts)
        n = length(pids)
        b1 = bucket_species(S1, n); b2 = bucket_species(S2, n)
        st.outbox = [(b1[r], b2[r]) for r in 1:n]
        st.pending = (S1=nothing, S2=nothing, m1=m1, m2=m2, frac=frac, pk=pk)
        return :exchange
    end
    slices, meta = @timeit t "read" load_raw(cfg; part=rank, nparts)
    st.pending = slices; st.meta = meta
    return @timeit t "normalize" transform_species!(slices, cfg)
end

"""Phase 1b (interpolation only): exchange particles by ID owner, interpolate, transform."""
function worker_exchange_phase(rank::Int, cfg::Config, pids::Vector{Int})
    st = WORKER_STATE[]
    t = st.rs.timer
    got = @timeit t "exchange" [p == myid() ? st.outbox[rank] : remotecall_fetch(take_bucket, p, rank)
                                for p in pids]
    nt = length(cfg.species)
    vel = cfg.input.interpolation.mode > 1
    S1 = [concat_species_or_empty([g[1][k] for g in got if length(g[1][k]) > 0], cfg.species[k], vel) for k in 1:nt]
    S2 = [concat_species_or_empty([g[2][k] for g in got if length(g[2][k]) > 0], cfg.species[k], vel) for k in 1:nt]
    nbytes = sum(sizeof(s.pos) + sizeof(s.r) + sizeof(s.color) + sizeof(s.intensity) + sizeof(something(s.id, UInt64[])) +
                 sizeof(something(s.vel, Float32[])) for g in got for s in vcat(g[1], g[2]); init=0)
    p = st.pending
    st.pair = (p.pk, S1, S2, p.m1, p.m2)
    slices, meta = @timeit t "interpolate" interpolate_inputs(cfg, S1, S2, p.m1, p.m2, p.frac)
    st.outbox = nothing
    st.pending = slices; st.meta = meta
    return (@timeit t "normalize" transform_species!(slices, cfg)), nbytes
end

"""Phase 2: clamp with the global ranges, colourise, upload."""
function worker_load_phase2(rank::Int, cfg::Config, nparts::Int, data::Vector{SpeciesRanges})
    st = WORKER_STATE[]
    t = st.rs.timer
    final = final_ranges(data, cfg, st.rs.ranges)
    clamp_species!(st.pending, final, cfg)
    d = @timeit t "normalize" colorize(st.pending, cfg, st.meta)
    st.pending = nothing
    st.rs.data = d
    @timeit t "upload" st.rs.dev = DeviceParticles(st.rs.backend, d)
    KernelAbstractions.synchronize(st.rs.backend)
    st.rs.data_key = data_key(cfg)
    st.key = (data_key(cfg), rank, nparts)
    return length(d)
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
    isempty(cfg.output.dir) || mkpath(cfg.output.dir)
    p = write_image(f.name, img8, cfg.output.format; flip_y=cfg.output.flip_y)
    cfg.output.raw && write_raw(f.name * ".f32", st.himg)
    if cfg.output.write_config
        m = st.meta
        write_resolved_config(f.name * ".toml", cfg; extra=Dict{String,Any}("frame" => f.number, "time" => m.time,
                                                                             "redshift" => m.redshift,
                                                                             "particles" => nparticles))
    end
    return p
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
    return (inp, s1, s2, [to_dict(s) for s in c.species], uses_absorption(c), c.render.absorption_fallback)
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

"""Estimated device memory (bytes) of one frame's data: particles plus a pair budget."""
function estimate_device_bytes(cfg::Config)
    cfg.input.format == "gadget" || return 0
    s1, _, _ = snapshot_numbers(cfg.input)
    files = snapshot_files(snapshot_name(cfg.input.snapshot, s1))
    n = sum(Int(f.header.npart[s.ptype+1]) for f in files for s in cfg.species; init=0)
    nsnap = cfg.input.interpolation.mode > 0 ? 2 : 1
    return n * (72 + 24 * nsnap) + 8 * min(cfg.render.max_pairs, 8n)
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
    # mode and groups
    mode = cfg.parallel.mode
    if mode == "auto"
        need = estimate_device_bytes(cfg)
        mem = minimum(remotecall_fetch(() -> device_memory(WORKER_STATE[].rs.backend), q) for q in pids)
        mode = need <= cfg.parallel.device_memory_fraction * mem ? "frame" : "data"
        isnothing(io) || println(io, "splotch: parallel.mode = auto -> $mode (estimated $(round(need / 2^30; digits=2)) GiB per device)")
    end
    g = mode == "frame" ? 1 : mode == "data" ? length(pids) : cfg.parallel.group_size
    groups = [pids[i:min(i + g - 1, end)] for i in 1:g:length(pids)]
    # frozen first-frame ranges, computed once from the first frame on one worker
    frozen = Dict{Tuple{Int,Symbol},FieldRange}()
    if any(s -> any(f -> !isnothing(f) && f.range == "first_frame", (s.color, s.intensity, s.absorption)), cfg.species)
        if g == 1
            data = remotecall_fetch(worker_data_ranges, pids[1], frames[1].cfg)
            st = RangeState(); final_ranges(data, frames[1].cfg, st); frozen = st.frozen
        end
    end
    chunks = frame_chunks(frames, length(groups))
    queue = Channel{Vector{Frame}}(length(chunks))
    foreach(c -> put!(queue, c), chunks); close(queue)
    written = String[]
    lk = ReentrantLock()
    @sync for grp in groups
        Threads.@spawn for chunk in queue
            out = if length(grp) == 1
                remotecall_fetch(worker_render_frames, grp[1], chunk, frozen)
            else
                render_group_frames(DistributedComm(grp), chunk, io)
            end
            lock(lk) do
                append!(written, out)
                isnothing(io) || foreach(x -> println(io, "  -> ", x), length(grp) == 1 ? out : String[])
            end
        end
    end
    isnothing(io) || println(io, "splotch: $(length(written)) frames in $(round(time() - t0; digits=1)) s with $(length(pids)) workers ($mode mode)")
    return sort(written)
end
