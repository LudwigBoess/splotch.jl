# Gadget snapshots through GadgetIO: sub-file discovery, read planning and species assembly.
# Every sub-file is read with its own INFO block (OpenGadget3 marks particle types present per
# sub-file).

"""One sub-file of a snapshot with its header and INFO block (empty if the file has none)."""
struct SubFile
    path::String
    index::Int
    header::SnapshotHeader
    info::Vector{InfoLine}
end

function safe_read_info(path)
    try
        return read_info(path)
    catch
        return InfoLine[]
    end
end

"""Sub-files of snapshot `base` (the file itself, or `base.0` … `base.(n-1)`); ≤ 8 concurrent header reads."""
function snapshot_files(base::AbstractString)
    if isfile(base)
        return [SubFile(base, 0, read_header(base), safe_read_info(base))]
    end
    isfile(base * ".0") || throw(ArgumentError("snapshot $base not found (neither $base nor $base.0 exists)"))
    n = Int(read_header(base * ".0").num_files)
    return asyncmap(0:n-1; ntasks=8) do k
        p = "$base.$k"
        SubFile(p, k, read_header(p), safe_read_info(p))
    end
end

snapshot_meta(h::SnapshotHeader, boxsize_override=0.0) =
    SnapshotMeta(h.time, h.z, boxsize_override > 0 ? boxsize_override : h.boxsize, h.omega_0, h.omega_l, h.h0)

"""Contiguous run of `n` particles of species `species` (Gadget type `ptype`) in sub-file `file`."""
struct ReadSlice
    file::Int
    species::Int
    ptype::Int
    offset::Int
    n::Int
end

"""
    plan_slices(files, species, nparts; whole_file=false) -> Vector{Vector{ReadSlice}}

Split the particles of all species over `nparts` processes in file order (species order within a
file, as C++ Splotch reads them), ≈ equal counts per process. Files are split between processes
only when needed, never if `whole_file` is set.
"""
function plan_slices(files::Vector{SubFile}, species::Vector{SpeciesSpec}, nparts::Int; whole_file::Bool=false)
    all = ReadSlice[]
    for (fi, f) in enumerate(files), (t, s) in enumerate(species)
        n = Int(f.header.npart[s.ptype+1])
        n > 0 && push!(all, ReadSlice(fi, t, s.ptype, 0, n))
    end
    total = sum(s -> s.n, all; init=0)
    parts = [ReadSlice[] for _ in 1:nparts]
    nparts == 1 && (parts[1] = all; return parts)
    if whole_file
        # assign whole files greedily
        load = zeros(Int, nparts)
        for fi in unique(s.file for s in all)
            k = argmin(load)
            for s in all
                s.file == fi && (push!(parts[k], s); load[k] += s.n)
            end
        end
        return parts
    end
    target = [((k * total) ÷ nparts) - (((k - 1) * total) ÷ nparts) for k in 1:nparts]
    k = 1
    room = target[1]
    for s in all
        off, left = s.offset, s.n
        while left > 0
            while room == 0 && k < nparts
                k += 1
                room = target[k]
            end
            take = k == nparts ? left : min(left, room)
            push!(parts[k], ReadSlice(s.file, s.species, s.ptype, off, take))
            off += take; left -= take; room -= take
        end
    end
    return parts
end

"""INFO line of block `name` in sub-file `f`; for files without INFO, a line built from `present`."""
function block_info(f::SubFile, name::AbstractString, ptype::Int, present, dim::Int)
    if !isempty(f.info)
        i = findfirst(l -> l.block_name == name, f.info)
        return isnothing(i) ? nothing : f.info[i]
    end
    T = f.header.flag_doubleprecision == 1 ? Float64 : Float32
    name == "ID" && (T = UInt32)
    types = name in ("POS", "VEL", "ID") ? [t for t in 0:5 if f.header.npart[t+1] > 0] :
            isnothing(present) ? [ptype] : present
    flags = Int32[t in types ? 1 : 0 for t in 0:5]
    return InfoLine(name, T, Int32(dim), flags)
end

const WARNED = Set{String}()
const WARN_LOCK = ReentrantLock()
"""Warn once per message and process (at most 200 distinct warnings)."""
function warn_once(msg)
    lock(WARN_LOCK) do
        msg in WARNED && return
        push!(WARNED, msg)
        length(WARNED) <= 200 && @warn msg
    end
    return nothing
end

"""Read block `name` for slice `sl` of sub-file `f`, or `nothing` if the block is absent for the type."""
function read_slice_block(f::SubFile, sl::ReadSlice, name::AbstractString; present=nothing, dim::Int=1)
    il = block_info(f, name, sl.ptype, present, dim)
    (isnothing(il) || il.is_present[sl.ptype+1] == 0) && return nothing
    try
        return GadgetIO.read_block(f.path, name; parttype=sl.ptype, offset=sl.offset, n_to_read=sl.n,
                                   h=f.header, info=il)
    catch e
        isempty(f.info) && return nothing          # no INFO: a missing block falls back
        rethrow()
    end
end

"""Read one field (size, color, intensity or absorption) of a slice as a `ncomp × n` Float32 matrix."""
function read_field(f::SubFile, sl::ReadSlice, spec::FieldSpec, field::Symbol, ctx::QuantityContext, sname)
    ncomp = spec.vector ? 3 : 1
    where = "species $(sl.species) ($sname).$field"
    if !isempty(spec.var"function")
        m = call_quantity(spec.var"function", with_args(ctx, spec.args), spec.vector, spec, where)
        spec.fac == 1 || (m .*= Float32(spec.fac))
        return m
    end
    fix = Float32(fixvalue(spec, field))
    if spec.block == "XXXX"
        return fill(fix, ncomp, sl.n)
    end
    data = read_slice_block(f, sl, spec.block; present=spec.present, dim=ncomp)
    if isnothing(data)
        warn_once("block $(spec.block) not present for particle type $(sl.ptype) in $(f.path): $where uses fix = $fix")
        return fill(fix, ncomp, sl.n)
    end
    if spec.vector
        size(data, 1) == 3 || throw(ArgumentError("$where: block $(spec.block) has $(size(data, 1)) components, vector = true needs 3"))
        return Float32.(data) .* Float32(spec.fac)
    else
        ndims(data) == 1 || throw(ArgumentError("$where: block $(spec.block) has $(size(data, 1)) components; set vector = true or use a user function"))
        return reshape(Float32.(data) .* Float32(spec.fac), 1, :)
    end
end

"""Units of a snapshot for user functions."""
units_for(h::SnapshotHeader, u::UnitsSpec) =
    GadgetUnits.GadgetPhysical(u.l_unit, u.m_unit, u.v_unit; a_scale=h.time, hpar=h.h0)

"""
    read_slice(files, sl, cfg, base, snapnum; ids=false, vel=false) -> SpeciesRaw

Read all fields of species `sl.species` for one slice, apply its filter and return the raw data.
"""
function read_slice(files::Vector{SubFile}, sl::ReadSlice, cfg::Config, base::AbstractString, snapnum::Int;
                    ids::Bool=false, vel::Bool=false)
    f = files[sl.file]
    spec = cfg.species[sl.species]
    ctx = QuantityContext(f.path, base, snapnum, f.index, sl.ptype, (index=sl.species, name=spec.name, spec=spec),
                          sl.offset, sl.n, f.header, f.info, units_for(f.header, cfg.input.units),
                          Dict{String,Any}(), Dict{String,Any}())
    pos = read_slice_block(f, sl, "POS"; dim=3)
    isnothing(pos) && throw(ArgumentError("POS block missing for particle type $(sl.ptype) in $(f.path)"))
    pos = Matrix{Float32}(pos)
    r = vec(read_field(f, sl, spec.size, :size, ctx, spec.name))
    col = read_field(f, sl, spec.color, :color, ctx, spec.name)
    int = vec(read_field(f, sl, spec.intensity, :intensity, ctx, spec.name))
    absb = isnothing(spec.absorption) ? nothing : read_field(f, sl, spec.absorption, :absorption, ctx, spec.name)
    idv = nothing
    if ids
        d = read_slice_block(f, sl, "ID")
        isnothing(d) && throw(ArgumentError("ID block missing for particle type $(sl.ptype) in $(f.path)"))
        idv = UInt64.(d)
    end
    velm = nothing
    if vel
        d = read_slice_block(f, sl, "VEL"; dim=3)
        isnothing(d) && throw(ArgumentError("VEL block missing for particle type $(sl.ptype) in $(f.path)"))
        velm = Matrix{Float32}(d)
    end
    s = SpeciesRaw(pos, r, col, int, absb, idv, velm)
    if !isnothing(spec.filter)
        keep = call_filter(spec.filter, ctx, "species $(sl.species) ($(spec.name)) filter")
        s = select(s, keep)
    end
    return s
end

"""Subset of a species by mask or index vector."""
function select(s::SpeciesRaw, keep)
    opt2(x) = isnothing(x) ? nothing : x[:, keep]
    opt1(x) = isnothing(x) ? nothing : x[keep]
    return SpeciesRaw(s.pos[:, keep], s.r[keep], s.color[:, keep], s.intensity[keep], opt2(s.absorption),
                      opt1(s.id), opt2(s.vel))
end

"""
    read_snapshot_species(cfg, snapnum; part=1, nparts=1, ids=false, vel=false)
        -> (slices::Vector{Pair{Int,SpeciesRaw}}, SnapshotMeta)

Read this process's share (`part` of `nparts`) of snapshot `snapnum`: one `species => SpeciesRaw`
per read slice, in file order (species order within a file).
"""
function read_snapshot_species(cfg::Config, snapnum::Int; part::Int=1, nparts::Int=1, ids::Bool=false,
                               vel::Bool=false, files=nothing)
    base = snapshot_name(cfg.input.snapshot, snapnum)
    files = something(files, snapshot_files(base))
    whole = any(s -> any(f -> !isnothing(f) && f.whole_file, (s.size, s.color, s.intensity, s.absorption)), cfg.species)
    slices = plan_slices(files, cfg.species, nparts; whole_file=whole)[part]
    out = Pair{Int,SpeciesRaw}[sl.species => read_slice(files, sl, cfg, base, snapnum; ids, vel) for sl in slices]
    return out, snapshot_meta(files[1].header, cfg.input.boxsize)
end
