# Chunked rendering (additive mode). A process reads its share of a frame's particles in chunks
# that fit into its memory budget (`plan_chunks`); each chunk is normalised with the global ranges,
# rendered into every frame of a batch and added to the frame's accumulated float image in host
# memory. After the last chunk the images of the batch are summed over the processes of the group,
# post-processed and written; the next batch reads the share again. A share that was read as a
# single chunk stays loaded for the following batches.

"""Chunk plan, accumulated images of the current batch and the loaded share of one process."""
mutable struct ChunkState
    plan::Union{Nothing,ChunkPlan}
    acc::Vector{Array{Float32,3}}
    host::Any                       # host copy of a device image (GPU backends)
    resident::Any                   # (data key, rank, nparts) of a share loaded as one chunk
    lock::ReentrantLock
end
ChunkState() = ChunkState(nothing, Array{Float32,3}[], nothing, nothing, ReentrantLock())

"""The calling process as a group of one (chunked rendering without worker processes)."""
struct LocalGroup <: Comm
    st::WorkerState
end
nranks(::LocalGroup) = 1

"""Call `f(state, rank, args...)` with the worker state of every member; results in rank order."""
group_call(g::LocalGroup, f, args...) = [f(g.st, 1, args...)]
group_call(c::DistributedComm, f, args...) = run_all(c, on_worker, f, args...)
on_worker(rank::Int, f, args...) = f(WORKER_STATE[], rank, args...)

"""Worker state of the calling process around `rs` (for `LocalGroup`)."""
local_worker_state(rs::RenderState, backend_name::String, stop_mtime::Float64) =
    WorkerState(rs, backend_name, nothing, nothing, nothing, nothing, stop_mtime, ChunkState())

"""Memory budgets (device, host) in bytes of the calling worker (`nlocal` splotch processes on its host)."""
worker_budgets(p::ParallelSpec, nlocal::Int) = memory_budgets(p, WORKER_STATE[].rs.backend, nlocal)

# ---------------------------------------------------------------------------------- images

"""`acc .+= img` for `xres × yres × 3` images, threaded over rows."""
function add_image!(acc::Array{Float32,3}, img::AbstractArray{Float32,3})
    size(acc) == size(img) || throw(DimensionMismatch("image sizes $(size(acc)) and $(size(img))"))
    Threads.@threads for j in axes(acc, 2)
        @inbounds for c in 1:3
            @simd for i in axes(acc, 1)
                acc[i, j, c] += img[i, j, c]
            end
        end
    end
    return acc
end

"""`n` zeroed accumulated images of the frame size of `cfg` (arrays of the right size are reused)."""
function zero_accumulators!(cs::ChunkState, n::Int, cfg::Config)
    sz = (cfg.output.xres, yres(cfg.output), 3)
    length(cs.acc) > n && resize!(cs.acc, n)
    for k in 1:n
        if k > length(cs.acc)
            push!(cs.acc, zeros(Float32, sz))
        elseif size(cs.acc[k]) != sz
            cs.acc[k] = zeros(Float32, sz)
        else
            a = cs.acc[k]
            Threads.@threads for j in axes(a, 2)
                @inbounds for c in 1:3
                    fill!(view(a, :, j, c), 0.0f0)
                end
            end
        end
    end
    return cs.acc
end

"""Add the device image `img` to the accumulated image `k` (through a host copy on GPUs)."""
function accumulate_image!(cs::ChunkState, k::Int, img, backend)
    src = img
    if !(backend isa KernelAbstractions.CPU)
        (isnothing(cs.host) || size(cs.host) != size(img)) && (cs.host = Array{Float32}(undef, size(img)))
        copyto!(cs.host, img)
        src = cs.host
    end
    add_image!(cs.acc[k], src)
    return nothing
end

# ---------------------------------------------------------------------------------- reading

"""Read slices split into pieces of at most `maxn` particles."""
split_slices(slices::Vector{ReadSlice}, maxn::Int) =
    ReadSlice[ReadSlice(s.file, s.species, s.ptype, s.offset + o, min(maxn, s.n - o)) for s in slices for o in 0:maxn:s.n-1]

"""
    foreach_chunk(f, cfg, rank, nparts, plan) -> (number of chunks, meta, read seconds)

Read process `rank`'s share (of `nparts`) of the snapshot of `cfg` in pieces of at most
`plan.piece` particles and call `f(slices, meta)` for chunks of at most `plan.chunk` particles
after filters (`slices`: `species => SpeciesRaw` in read order; with `whole_file` fields a chunk
holds whole sub-files and may be larger). With `parallel.prefetch` and several threads the next
chunk is read on another thread while `f` runs.
"""
function foreach_chunk(f, cfg::Config, rank::Int, nparts::Int, plan::ChunkPlan)
    base, snapnum = snapshot_of(cfg)
    files = snapshot_files(base)
    meta = snapshot_meta(files[1].header, cfg.input.boxsize)
    whole = whole_file_fields(cfg)
    share = plan_slices(files, cfg.species, nparts; whole_file=whole)[rank]
    pieces = whole ? share : split_slices(share, plan.piece)
    tread = Ref(0.0)
    function produce(put)
        cur = Pair{Int,SpeciesRaw}[]
        m = 0
        for sl in pieces
            t0 = time()
            s = read_slice(files, sl, cfg, base, snapnum)
            tread[] += time() - t0
            if m > 0 && m + length(s) > plan.chunk
                put(cur)
                cur = Pair{Int,SpeciesRaw}[]
                m = 0
            end
            push!(cur, sl.species => s)
            m += length(s)
        end
        m > 0 && put(cur)
        return nothing
    end
    nchunks = 0
    if cfg.parallel.prefetch && Threads.nthreads() > 1
        ch = Channel{Vector{Pair{Int,SpeciesRaw}}}(0)
        task = Threads.@spawn produce(c -> put!(ch, c))
        bind(ch, task)
        try
            for c in ch
                nchunks += 1
                ensure_julia_segv_handler!("chunk")
                f(c, meta)
            end
        catch
            close(ch)                   # stops the reader (its put! fails)
            rethrow()
        end
        wait(task)                      # rethrows a failed read
    else
        produce(c -> (nchunks += 1; ensure_julia_segv_handler!("chunk"); f(c, meta)))
    end
    return nchunks, meta, tread[]
end

# ---------------------------------------------------------------------------------- per-process steps

"""
Device buffers (raw fields, render input, projection scratch, dome flags) for a chunk of `n`
particles: a chunk of more than half the planned size gets buffers for the planned size, so that
the chunks of a pass reuse them. Buffers that have to grow are freed (full garbage collection)
before the new ones are allocated, so that old and new buffers never coexist.
"""
function chunk_buffers!(rs::RenderState, cfg::Config, n::Int, plan::ChunkPlan)
    cap = n > plan.chunk ÷ 2 ? max(n, min(plan.chunk, max(plan.share, n))) : n
    s = rs.scratch
    nc, na = field_columns(cfg)
    indep = uses_absorption(cfg)
    B = rs.buf
    grow_buf = isnothing(B) || B.cap < n || B.ncols != 1 + nc + na || (indep && !B.indep)
    grow_scratch = s.n < n || (!isnothing(s.skip) && length(s.skip) < n)
    if grow_buf || grow_scratch
        rs.dev = nothing
        grow_buf && (rs.buf = nothing)
        if grow_scratch
            s.px = s.py = s.rad = s.er = s.eg = s.eb = s.key = s.ntile = s.order = s.pairoff = nothing
            s.ca = s.ux = s.uy = nothing; s.ar = s.ag = s.ab = nothing; s.skip = nothing
            s.n = 0
        end
        GC.gc(true)
        grow_buf && ensure_buffers!(rs, cap, 1 + nc + na, indep)
        if grow_scratch
            ensure_particles!(s, cap, indep, cfg.camera.projection in ("dome", "panorama"))
            cfg.camera.projection == "dome" && (s.skip = KernelAbstractions.allocate(rs.backend, UInt8, max(cap, 1)))
        end
    end
    return nothing
end

"""Plan the chunks of this process's share for `nframes` frames (stored in its chunk state)."""
function chunk_plan!(st::WorkerState, rank::Int, cfg::Config, nparts::Int, nframes::Int, nlocal::Vector{Int})
    base, _ = snapshot_of(cfg)
    files = snapshot_files(base)
    whole = whole_file_fields(cfg)
    share = sum(s -> s.n, plan_slices(files, cfg.species, nparts; whole_file=whole)[rank]; init=0)
    b = st.rs.backend
    m = MemoryModel(cfg, b isa KernelAbstractions.CPU; pair=false)
    dev, host = memory_budgets(cfg.parallel, b, nlocal[rank])
    p = cfg.parallel
    # transfer buffers of the image reduction: pieces of ≤ 64 MiB sent and received for up to 4 frames
    reserve = nparts > 1 ? 8 * min(2.0^26, m.img) : 0.0
    plan = plan_chunks(m, share, nframes, dev, host; force=true, chunk_particles=p.chunk_particles,
                       batch_frames=p.batch_frames, host_reserve=reserve)
    st.chunk.plan = plan
    return plan
end

"""
Data ranges of this process's share of the particles of `cfg` (as `raw_ranges` of a resident
load), read chunk by chunk; a share read as one chunk stays loaded.
"""
function chunk_ranges!(st::WorkerState, rank::Int, cfg::Config, nparts::Int)
    rs = st.rs
    cs = st.chunk
    t = rs.timer
    cs.resident = nothing; rs.data_key = nothing; rs.dev = nothing
    ranges = [SpeciesRanges() for _ in cfg.species]
    nch, _, tread = foreach_chunk(cfg, rank, nparts, cs.plan) do slices, meta
        chunk_buffers!(rs, cfg, sum(p -> length(last(p)), slices; init=0), cs.plan)
        @timeit t "upload" upload_raw!(rs, cfg, slices, meta)
        r = @timeit t "normalize" raw_ranges(rs, cfg)
        ranges = merge.(ranges, r)
    end
    nch == 1 && (cs.resident = (data_key(cfg), rank, nparts))
    return (ranges=ranges, chunks=nch, read=tread)
end

"""Render the loaded chunk into every frame of `frames` and add the images to the accumulated ones."""
function render_chunk_frames!(rs::RenderState, cs::ChunkState, frames::Vector{Frame})
    t = rs.timer
    for (k, f) in enumerate(frames)
        img = render_loaded!(rs, f.cfg, rs.npart)
        @timeit t "accumulate" accumulate_image!(cs, k, img, rs.backend)
    end
    return nothing
end

"""
Render this process's share of the particles of `cfg` into the accumulated images of `frames`
(zeroed first), chunk by chunk with the final ranges from the global data ranges `data`; returns
the number of particles (after filters), chunks and read seconds.
"""
function chunk_render!(st::WorkerState, rank::Int, cfg::Config, nparts::Int, frames::Vector{Frame},
                       data::Vector{SpeciesRanges})
    rs = st.rs
    cs = st.chunk
    t = rs.timer
    final = final_ranges(data, cfg, rs.ranges)
    rs.final = final
    @timeit t "accumulate" zero_accumulators!(cs, length(frames), cfg)
    key = (data_key(cfg), rank, nparts)
    if cs.resident == key && !isnothing(rs.buf)
        @timeit t "normalize" (colorize_raw!(rs, cfg, final); KernelAbstractions.synchronize(rs.backend))
        rs.npart > 0 && render_chunk_frames!(rs, cs, frames)
        return (npart=rs.npart, chunks=1, read=0.0)
    end
    cs.resident = nothing; rs.data_key = nothing; rs.dev = nothing
    npart = 0
    nch, meta, tread = foreach_chunk(cfg, rank, nparts, cs.plan) do slices, meta
        chunk_buffers!(rs, cfg, sum(p -> length(last(p)), slices; init=0), cs.plan)
        n = @timeit t "upload" upload_raw!(rs, cfg, slices, meta)
        @timeit t "normalize" (colorize_raw!(rs, cfg, final); KernelAbstractions.synchronize(rs.backend))
        npart += n
        n > 0 && render_chunk_frames!(rs, cs, frames)
    end
    rs.meta = meta                       # also on processes without particles (they may write frames)
    nch == 1 && (cs.resident = key)
    return (npart=npart, chunks=nch, read=tread)
end

"""Post-process the accumulated image `k` (the frame's full image) and write frame `f`."""
function chunk_write!(st::WorkerState, rank::Int, f::Frame, k::Int, npart::Int)
    rs = st.rs
    cs = st.chunk
    lock(cs.lock) do
        cfg = f.cfg
        acc = cs.acc[k]
        s = rs.scratch
        ensure_image!(s, size(acc, 1), size(acc, 2), isnothing(s.bar) ? 0 : size(s.bar, 2))
        copyto!(s.img, acc)
        img8 = @timeit rs.timer "postprocess" postprocess(rs, cfg, s.img)
        rawimg = cfg.output.raw ? copy(acc) : nothing
        meta, ranges = rs.meta, rs.final
        if Threads.nthreads() > 1 && cfg.output.format != "tga"
            @timeit rs.timer "write (waiting)" wait_writes!(rs, 1)
            push!(rs.writes, Threads.@spawn write_frame_files(f, img8, rawimg, meta, npart, ranges))
            return f.name * "." * cfg.output.format
        end
        return @timeit rs.timer "write" write_frame_files(f, img8, rawimg, meta, npart, ranges)
    end
end

"""Wait for pending image writes and free the accumulated images and the loaded share."""
function chunk_release!(st::WorkerState, rank::Int)
    wait_writes!(st.rs)
    cs = st.chunk
    empty!(cs.acc)
    cs.host = nothing; cs.plan = nothing; cs.resident = nothing
    st.rs.dev = nothing; st.rs.data_key = nothing
    return nothing
end

# ---------------------------------------------------------------------------------- image reduction

"""Columns `js` of the accumulated image `k` of this worker (one piece of a transfer)."""
worker_chunk_acc(k::Int, js::UnitRange{Int}) = WORKER_STATE[].chunk.acc[k][:, js, :]

"""Add the accumulated image `k` of worker `p` to this worker's, in pieces of ≤ 64 MiB."""
function pull_add_acc!(p::Int, k::Int)
    acc = WORKER_STATE[].chunk.acc[k]
    step = max(1, (1 << 26) ÷ (12 * size(acc, 1)))
    for j0 in 1:step:size(acc, 2)
        js = j0:min(j0 + step - 1, size(acc, 2))
        part = remotecall_fetch(worker_chunk_acc, p, k, js)
        v = view(acc, :, js, :)
        Threads.@threads for j in axes(part, 2)
            @inbounds for c in 1:3
                @simd for i in axes(part, 1)
                    v[i, j, c] += part[i, j, c]
                end
            end
        end
    end
    return nothing
end

"""Write the frames of a batch from the accumulated images of the calling process."""
write_batch!(g::LocalGroup, batch::Vector{Frame}, npart::Int) =
    [chunk_write!(g.st, 1, f, k, npart) for (k, f) in enumerate(batch)]

"""
Sum the accumulated images of a batch over the group (binary tree per frame; frame k is summed
onto member k mod n, which writes it, so post-processing and writing are spread over the group;
at most 4 frames at a time) and write the frames.
"""
function write_batch!(c::DistributedComm, batch::Vector{Frame}, npart::Int)
    n = length(c.pids)
    out = Vector{String}(undef, length(batch))
    sem = Base.Semaphore(min(n, 4))
    @sync for (k, f) in enumerate(batch)
        @async begin
            Base.acquire(sem)
            try
                order = circshift(c.pids, -(k - 1))
                step = 1
                while step < n
                    @sync for i in 1:2step:n
                        j = i + step
                        j <= n && @async remotecall_fetch(pull_add_acc!, order[i], order[j], k)
                    end
                    step *= 2
                end
                out[k] = remotecall_fetch(on_worker, order[1], 0, chunk_write!, f, k, npart)
            finally
                Base.release(sem)
            end
        end
    end
    return out
end

# ---------------------------------------------------------------------------------- orchestration

"""Runs of consecutive frames with identical particle data (data key)."""
function data_runs(frames::Vector{Frame})
    keys = [data_key(f.cfg) for f in frames]
    runs = Vector{Vector{Frame}}()
    for (i, f) in enumerate(frames)
        i > 1 && keys[i] == keys[i-1] ? push!(runs[end], f) : push!(runs, [f])
    end
    return runs
end

fmt_gib(x) = @sprintf("%.3g GiB", x / GiB)

function report_chunk_plan(io, run::Vector{Frame}, plans::Vector{ChunkPlan}, nb::Int)
    isnothing(io) && return
    m = MemoryModel(run[1].cfg, false)
    p = plans[argmax([q.share for q in plans])]
    nchunks = maximum(cld(q.share, q.chunk) for q in plans)
    println(io, "splotch: chunked rendering of frames $(run[1].number)-$(run[end].number) on $(length(plans)) process(es): ",
            "≤ $(p.share) particles per process (headers), ≤ $(p.chunk) per chunk (≥ $nchunks chunk(s) per pass), ",
            "$nb frame(s) per pass ($(cld(length(run), nb)) pass(es)); accumulated images $(fmt_gib(nb * m.img)), ",
            "budgets device $(fmt_gib(p.budgets[1])), host $(fmt_gib(p.budgets[2])) per process")
    return
end

"""
    render_chunked(c, frames, io; nlocal, stop) -> written files

Render `frames` in chunks on the group `c` (`LocalGroup` or `DistributedComm`). For each run of
frames with identical particle data: plan the chunks of every process (`nlocal`: splotch
processes on each member's host), compute the global data ranges with a pass over the data unless
all ranges are fixed, then render the run in batches of frames, each pass reading every share
once, and write the frames of a batch after it. `stop()` is checked after every batch.
"""
function render_chunked(c, frames::Vector{Frame}, io; nlocal::Vector{Int}=ones(Int, nranks(c)), stop=() -> false)
    out = String[]
    n = nranks(c)
    done = false
    try
        for run in data_runs(frames)
            cfg = run[1].cfg
            why = chunk_support(cfg)
            isnothing(why) || throw(ArgumentError("frames $(run[1].number)-$(run[end].number) cannot be rendered in chunks: $why; " *
                                                  "set parallel.chunking = \"never\" and give the processes more memory"))
            plans = group_call(c, chunk_plan!, cfg, n, length(run), nlocal)
            nb = minimum(p.batch for p in plans)
            report_chunk_plan(io, run, plans, nb)
            data = [SpeciesRanges() for _ in cfg.species]
            if !ranges_fixed(cfg)
                t = @elapsed (rr = group_call(c, chunk_ranges!, cfg, n))
                data = allreduce_minmax([r.ranges for r in rr])
                isnothing(io) || println(io, @sprintf("  range pass: %d chunk(s) per process (max), read %.1f s, total %.1f s ",
                                                      maximum(r.chunks for r in rr), maximum(r.read for r in rr), t),
                                         "(set min and max of every colour and intensity field to skip it)")
            end
            isnothing(io) || report_ranges(io, data, final_ranges(data, cfg, RangeState()), cfg)
            for b in Iterators.partition(run, nb)
                batch = collect(b)
                t0 = time()
                res = group_call(c, chunk_render!, cfg, n, batch, data)
                t1 = time()
                files = write_batch!(c, batch, sum(r.npart for r in res))
                append!(out, files)
                isnothing(io) || println(io, @sprintf("  frames %d-%d: %d particle(s), %d chunk(s) per process (max), read %.1f s, ",
                                                      batch[1].number, batch[end].number, sum(r.npart for r in res),
                                                      maximum(r.chunks for r in res), maximum(r.read for r in res)),
                                         @sprintf("render %.1f s, sum and write %.1f s", t1 - t0, time() - t1))
                if stop()
                    isnothing(io) || println(io, "stop file found, stopping")
                    done = true
                    return out
                end
            end
        end
        done = true
    finally
        if done
            group_call(c, chunk_release!)
        else
            # after an error (e.g. a lost worker) the release must not replace the original exception
            try
                group_call(c, chunk_release!)
            catch
            end
        end
    end
    return out
end
