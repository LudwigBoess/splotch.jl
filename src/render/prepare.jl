# Particle preparation on the device: raw fields are uploaded once per snapshot, or interpolated
# per frame from a snapshot pair kept on the device; normalisation ranges, clamping and
# colourisation then produce the render input (`DeviceParticles`).
#
# Raw layout (`PrepBuffers`): positions `x, y, z`, size `r` and a field matrix `F` (`n × ncols`)
# with column 1 the intensity, columns `2 : 1+nc` the colour channels (`nc` = 1, or 3 if any
# species has a vector colour) and columns `2+nc : 1+nc+na` the absorption channels.

# ---------------------------------------------------------------------------------- buffers

"""Device buffers of the raw fields and of the render input, grown as needed."""
mutable struct PrepBuffers
    cap::Int
    ncols::Int
    indep::Bool
    x::Any; y::Any; z::Any; r::Any
    F::Any
    spc::Any
    er::Any; eg::Any; eb::Any
    ar::Any; ag::Any; ab::Any; abias::Any
end

function ensure_buffers!(state, n::Int, ncols::Int, indep::Bool)
    B = state.buf
    if isnothing(B) || B.cap < n || B.ncols != ncols || (indep && !B.indep)
        cap = isnothing(B) || B.cap < n ? max(ceil(Int, 1.05 * n), 1) : B.cap
        b = state.backend
        v() = KernelAbstractions.allocate(b, Float32, cap)
        dummy = KernelAbstractions.zeros(b, Float32, 1)
        B = PrepBuffers(cap, ncols, indep, v(), v(), v(), v(), KernelAbstractions.allocate(b, Float32, cap, ncols),
                        KernelAbstractions.allocate(b, UInt8, cap), v(), v(), v(),
                        indep ? v() : dummy, indep ? v() : dummy, indep ? v() : dummy, indep ? v() : dummy)
        state.buf = B
    end
    return B
end

"""Colour (1 or 3) and absorption (0, 1 or 3) columns of the raw field matrix for `cfg`."""
function field_columns(cfg::Config)
    nc = any(s -> s.color.vector, cfg.species) ? 3 : 1
    na = maximum((isnothing(s.absorption) ? 0 : (s.absorption.vector ? 3 : 1) for s in cfg.species); init=0)
    return nc, na
end

"""Device copy of a host array (the array itself on the CPU backend; a placeholder if empty)."""
function on_device(b, A::AbstractArray{T}) where {T}
    isempty(A) && return KernelAbstractions.zeros(b, T, ntuple(d -> d == ndims(A) ? 1 : size(A, d), ndims(A))...)
    b isa KernelAbstractions.CPU && return A
    d = KernelAbstractions.allocate(b, T, size(A)...)
    copyto!(d, A)
    return d
end

# ---------------------------------------------------------------------------------- colour maps

"""
Colour maps of a configuration as one device table of RGB control points (flattened `3 × N`);
`cm[t]` and `am[t]` are `(offset, length)` of the colour map and the absorption colour map of
species `t` (`(0, 0)` when unused).
"""
function colormap_table(b, cfg::Config)
    cols = Float32[]
    function add!(cs)
        off = Int32(length(cols) ÷ 3)
        for c in cs.colors
            rgb = RGB{Float64}(c)
            push!(cols, Float32(red(rgb)), Float32(green(rgb)), Float32(blue(rgb)))
        end
        return (off, Int32(length(cs.colors)))
    end
    indep = uses_absorption(cfg)
    none = (Int32(0), Int32(0))
    cm = [s.color.vector ? none : add!(get_colormap(s.colormap; reverse=s.colormap_reverse)) for s in cfg.species]
    am = [isnothing(s.absorption) || s.absorption.vector || !indep ? none : add!(get_colormap(s.absorption_colormap))
          for s in cfg.species]
    isempty(cols) && append!(cols, (0.0f0, 0.0f0, 0.0f0))
    tab = KernelAbstractions.allocate(b, Float32, length(cols))
    copyto!(tab, cols)
    return (tab=tab, cm=cm, am=am)
end

colormap_key(cfg::Config) =
    (uses_absorption(cfg), [(s.colormap, s.colormap_reverse, s.color.vector, s.absorption_colormap,
                             isnothing(s.absorption) ? nothing : s.absorption.vector) for s in cfg.species])

function ensure_colormaps!(state, cfg::Config)
    k = colormap_key(cfg)
    (isnothing(state.cmaps) || state.cmaps[1] != k) && (state.cmaps = (k, colormap_table(state.backend, cfg)))
    return state.cmaps[2]
end

"""Colour of a colour map at `x` (clamped to [0, 1], linear between evenly spaced control points)."""
@inline function cmap_rgb(tab, off::Int32, len::Int32, x::Float32)
    xc = ifelse(x == x, clamp(x, 0.0f0, 1.0f0), 0.0f0)
    bfp = xc * Float32(len - Int32(1)) + 1.0f0
    lo = min(unsafe_trunc(Int32, bfp), len)
    hi = min(lo + Int32(1), len)
    w = 1.0f0 - (bfp - Float32(lo))
    il = 3 * (off + lo - Int32(1)); ih = 3 * (off + hi - Int32(1))
    @inbounds return (w * tab[il+1] + (1.0f0 - w) * tab[ih+1], w * tab[il+2] + (1.0f0 - w) * tab[ih+2],
                      w * tab[il+3] + (1.0f0 - w) * tab[ih+3])
end

# ---------------------------------------------------------------------------------- normalisation

"""Transform of a field value (C++ normalisation): `log10` (non-positive → -38) or `asinh`."""
@inline function tfield(x::Float32, log::Bool, asinh::Bool)
    log && return (x > 0.0f0 && isfinite(x)) ? log10(x) : -38.0f0
    asinh && return Base.asinh(x)
    return x
end

"""Map into [0, 1] with `(lo, hi, 1/(hi − lo))`; a single-valued range gives 1 (C++ `normAndClamp`)."""
@inline function nclamp(v::Float32, r::NTuple{3,Float32})
    lo, hi, inv = r
    hi == lo && return 1.0f0
    return (max(lo, min(hi, v)) - lo) * inv
end

clamp_params(r::FieldRange) = (r.min, r.max, r.max == r.min ? 0.0f0 : 1.0f0 / (r.max - r.min))

"""Per-species colourisation parameters (final ranges, transforms, colour-map locations)."""
struct SpeciesParams
    col_vector::Bool
    col_log::Bool
    col_asinh::Bool
    col::NTuple{3,Float32}
    int_log::Bool
    int_norm::Bool
    int::NTuple{3,Float32}
    abs_mode::Int32            # 0: no absorption field, 1: scalar through a colour map, 2: vector
    abs_log::Bool
    abs_asinh::Bool
    abs::NTuple{3,Float32}
    bright::Float32
    afac::Float32
    cm_off::Int32
    cm_len::Int32
    am_off::Int32
    am_len::Int32
end

function species_params(sp::SpeciesSpec, r::SpeciesRanges, cm, am)
    a = sp.absorption
    return SpeciesParams(sp.color.vector, sp.color.log, sp.color.asinh, clamp_params(r.color),
                         sp.intensity.log, sp.intensity.normalize, clamp_params(r.intensity),
                         Int32(isnothing(a) ? 0 : (a.vector ? 2 : 1)), !isnothing(a) && a.log, !isnothing(a) && a.asinh,
                         clamp_params(r.absorption), Float32(sp.brightness), Float32(sp.absorption_factor),
                         cm[1], cm[2], am[1], am[2])
end

"""Transformed value for a range reduction; values excluded by `log` give `neutral`."""
struct RangeMap
    log::Bool
    asinh::Bool
    neutral::Float32
end
@inline function (m::RangeMap)(x::Float32)
    m.log && return (x > 0.0f0 && isfinite(x)) ? log10(x) : m.neutral
    return m.asinh ? Base.asinh(x) : x
end

"""`RangeMap` restricted to species `k` (other particles give `neutral`)."""
struct SpeciesRangeMap
    m::RangeMap
    k::UInt8
end
@inline (m::SpeciesRangeMap)(x::Float32, s::UInt8) = s == m.k ? m.m(x) : m.m.neutral

"""Range of the transformed values of column `src` over the rows of species `k`."""
function field_range(src, spc, rows::Vector{UnitRange{Int}}, n::Int, k::Int, log::Bool, asinh::Bool)
    isempty(rows) && return FieldRange()
    mlo = RangeMap(log, asinh, 1.0f37); mhi = RangeMap(log, asinh, -1.0f37)
    if length(rows) == 1
        v = view(src, rows[1])
        lo = AcceleratedKernels.mapreduce(mlo, min, v; init=1.0f37, neutral=1.0f37)
        hi = AcceleratedKernels.mapreduce(mhi, max, v; init=-1.0f37, neutral=-1.0f37)
    else
        v = view(src, 1:n); s = view(spc, 1:n)
        lo = AcceleratedKernels.mapreduce(SpeciesRangeMap(mlo, UInt8(k)), min, v, s; init=1.0f37, neutral=1.0f37)
        hi = AcceleratedKernels.mapreduce(SpeciesRangeMap(mhi, UInt8(k)), max, v, s; init=-1.0f37, neutral=-1.0f37)
    end
    return FieldRange(lo, hi)
end

"""
    raw_ranges(state, cfg) -> Vector{SpeciesRanges}

Data ranges per species of the raw fields on the device (transformed colour, intensity and
absorption; plain size), as the host `transform_species!` computes them.
"""
function raw_ranges(state, cfg::Config)
    state.backend isa KernelAbstractions.CPU && return raw_ranges_cpu(state, cfg)
    B = state.buf
    n = state.npart
    spc, segs = state.layout
    nc, _ = field_columns(cfg)
    return map(enumerate(cfg.species)) do (t, sp)
        rows = segs[t]
        isempty(rows) && return SpeciesRanges()
        col(j) = view(B.F, :, j)
        rc = reduce(merge, (field_range(col(1 + c), spc, rows, n, t, sp.color.log, sp.color.asinh)
                            for c in 1:(sp.color.vector ? 3 : 1)))
        ri = field_range(col(1), spc, rows, n, t, sp.intensity.log, false)
        rs = field_range(B.r, spc, rows, n, t, false, false)
        a = sp.absorption
        ra = isnothing(a) ? FieldRange() :
             reduce(merge, (field_range(col(1 + nc + c), spc, rows, n, t, a.log, a.asinh) for c in 1:(a.vector ? 3 : 1)))
        SpeciesRanges(rc, ri, rs, ra)
    end
end

"""Columns and transforms of the normalised fields of one species (for `raw_ranges_cpu`)."""
struct RangeSpec
    ncol::Int32            # colour channels (columns 2 : 1+ncol)
    col_log::Bool
    col_asinh::Bool
    int_log::Bool
    abs_first::Int32       # first absorption column (0: no absorption field)
    nabs::Int32
    abs_log::Bool
    abs_asinh::Bool
end

@inline function range_update(lo::Float32, hi::Float32, x::Float32, log::Bool, asinh::Bool)
    if log
        (x > 0.0f0 && isfinite(x)) || return lo, hi
        x = log10(x)
    elseif asinh
        x = Base.asinh(x)
    end
    return min(lo, x), max(hi, x)
end

function ranges_chunk!(out, rows, F, r, spc, specs)
    nt = length(specs)
    loc = Matrix{Float32}(undef, 8, nt)        # (lo, hi) of colour, intensity, size, absorption
    for t in 1:nt, f in 1:4
        loc[2*f-1, t] = 1.0f37; loc[2*f, t] = -1.0f37
    end
    @inbounds for i in rows
        t = Int(spc[i])
        q = specs[t]
        lo, hi = loc[1, t], loc[2, t]
        for c in 1:Int(q.ncol)
            lo, hi = range_update(lo, hi, F[i, 1+c], q.col_log, q.col_asinh)
        end
        loc[1, t] = lo; loc[2, t] = hi
        loc[3, t], loc[4, t] = range_update(loc[3, t], loc[4, t], F[i, 1], q.int_log, false)
        loc[5, t], loc[6, t] = range_update(loc[5, t], loc[6, t], r[i], false, false)
        if q.abs_first > 0
            lo, hi = loc[7, t], loc[8, t]
            for c in 0:Int(q.nabs)-1
                lo, hi = range_update(lo, hi, F[i, Int(q.abs_first)+c], q.abs_log, q.abs_asinh)
            end
            loc[7, t] = lo; loc[8, t] = hi
        end
    end
    out[] = loc
    return nothing
end

"""`raw_ranges` for the CPU backend: one threaded pass over all particles and fields."""
function raw_ranges_cpu(state, cfg::Config)
    B = state.buf
    n = state.npart
    spc, _ = state.layout
    nc, _ = field_columns(cfg)
    specs = Tuple(RangeSpec(sp.color.vector ? 3 : 1, sp.color.log, sp.color.asinh, sp.intensity.log,
                            isnothing(sp.absorption) ? 0 : 2 + nc, isnothing(sp.absorption) ? 0 : (sp.absorption.vector ? 3 : 1),
                            !isnothing(sp.absorption) && sp.absorption.log, !isnothing(sp.absorption) && sp.absorption.asinh)
                  for sp in cfg.species)
    nch = max(1, min(Threads.nthreads(), n ÷ 16384))
    parts = [Ref{Matrix{Float32}}() for _ in 1:nch]
    Threads.@threads :dynamic for c in 1:nch
        lo = 1 + div((c - 1) * n, nch); hi = div(c * n, nch)
        ranges_chunk!(parts[c], lo:hi, B.F, B.r, spc, specs)
    end
    return map(enumerate(cfg.species)) do (t, sp)
        fr(f) = FieldRange(minimum(p[][2*f-1, t] for p in parts), maximum(p[][2*f, t] for p in parts))
        SpeciesRanges(fr(1), fr(2), fr(3), isnothing(sp.absorption) ? FieldRange() : fr(4))
    end
end

# ---------------------------------------------------------------------------------- colourisation

@kernel function colorize_kernel!(r, er, eg, eb, ar, ag, ab, abias, @Const(F), @Const(spc), @Const(tab), params,
                                  nc::Int32, indep::Bool, fb::Float32)
    i = @index(Global)
    @inbounds begin
        p = params[Int(spc[i])]
        rw = r[i]
        ok = rw > 0.0f0 && isfinite(rw)
        r[i] = ok ? rw : 0.0f0
        fview = ok ? 0.5f0 * BFAK / rw : 0.0f0
        I = tfield(F[i, 1], p.int_log, false)
        p.int_norm && (I = nclamp(I, p.int))
        if p.col_vector
            c1 = nclamp(tfield(F[i, 2], p.col_log, p.col_asinh), p.col)
            c2 = nclamp(tfield(F[i, 3], p.col_log, p.col_asinh), p.col)
            c3 = nclamp(tfield(F[i, 4], p.col_log, p.col_asinh), p.col)
        else
            c1, c2, c3 = cmap_rgb(tab, p.cm_off, p.cm_len, nclamp(tfield(F[i, 2], p.col_log, p.col_asinh), p.col))
        end
        w = I * p.bright * fview
        e1 = c1 * w; e2 = c2 * w; e3 = c3 * w
        er[i] = e1; eg[i] = e2; eb[i] = e3
        if indep
            if p.abs_mode == Int32(0)
                ar[i] = e1; ag[i] = e2; ab[i] = e3; abias[i] = fb
            else
                ja = 2 + Int(nc)
                if p.abs_mode == Int32(2)
                    a1 = nclamp(tfield(F[i, ja], p.abs_log, p.abs_asinh), p.abs)
                    a2 = nclamp(tfield(F[i, ja+1], p.abs_log, p.abs_asinh), p.abs)
                    a3 = nclamp(tfield(F[i, ja+2], p.abs_log, p.abs_asinh), p.abs)
                else
                    a1, a2, a3 = cmap_rgb(tab, p.am_off, p.am_len, nclamp(tfield(F[i, ja], p.abs_log, p.abs_asinh), p.abs))
                end
                wa = I * p.afac * fview
                ar[i] = a1 * wa; ag[i] = a2 * wa; ab[i] = a3 * wa; abias[i] = 0.0f0
            end
        end
    end
end

"""
    colorize_raw!(state, cfg, final)

Clamp the raw fields with the final ranges and colourise them into the render input
(`state.dev`): emission `palette(colour) · I · brightness · 0.5·bfak/r` per channel and, with
independent absorption, the absorption and its additive term. Particles with non-positive or
non-finite size get zero emission and size.
"""
function colorize_raw!(state, cfg::Config, final::Vector{SpeciesRanges})
    B = state.buf
    n = state.npart
    b = state.backend
    indep = uses_absorption(cfg)
    cmt = ensure_colormaps!(state, cfg)
    params = Tuple(species_params(sp, final[t], cmt.cm[t], cmt.am[t]) for (t, sp) in enumerate(cfg.species))
    nc, _ = field_columns(cfg)
    spc, _ = state.layout
    if n > 0
        colorize_kernel!(b, 256)(B.r, B.er, B.eg, B.eb, B.ar, B.ag, B.ab, B.abias, B.F, spc, cmt.tab, params,
                                 Int32(nc), indep, Float32(cfg.render.absorption_fallback); ndrange=n)
    end
    state.dev = DeviceParticles(n, B.x, B.y, B.z, B.r, B.er, B.eg, B.eb, B.ar, B.ag, B.ab, B.abias, indep)
    return state.dev
end

# ---------------------------------------------------------------------------------- raw upload

function fill_slice!(hx, hy, hz, hr, hF, hs, s::SpeciesRaw, off::Int, t::Int, nc::Int, absorb::Bool)
    m = length(s)
    ncol = size(s.color, 1)
    nabs = absorb && !isnothing(s.absorption) ? size(s.absorption, 1) : 0
    Threads.@threads for j in 1:m
        i = off + j
        @inbounds begin
            hx[i] = s.pos[1, j]; hy[i] = s.pos[2, j]; hz[i] = s.pos[3, j]
            hr[i] = s.r[j]
            hF[i, 1] = s.intensity[j]
            for c in 1:ncol
                hF[i, 1+c] = s.color[c, j]
            end
            for c in 1:nabs
                hF[i, 1+nc+c] = s.absorption[c, j]
            end
            hs[i] = UInt8(t)
        end
    end
    return nothing
end

"""Append `rows` to the row segments of a species, merging adjacent ranges."""
function push_rows!(segs::Vector{UnitRange{Int}}, rows::UnitRange{Int})
    isempty(rows) && return segs
    if !isempty(segs) && last(segs[end]) + 1 == first(rows)
        segs[end] = first(segs[end]):last(rows)
    else
        push!(segs, rows)
    end
    return segs
end

"""
    upload_raw!(state, cfg, slices, meta)

Copy raw slices (`species index => SpeciesRaw`, in read order) into the device buffers.
"""
function upload_raw!(state, cfg::Config, slices::AbstractVector, meta::SnapshotMeta)
    ensure_julia_segv_handler!("upload")
    n = sum(p -> length(last(p)), slices; init=0)
    nc, na = field_columns(cfg)
    ncols = 1 + nc + na
    B = ensure_buffers!(state, n, ncols, uses_absorption(cfg))
    cpu = state.backend isa KernelAbstractions.CPU
    # on the CPU backend the buffers are host arrays and are filled directly
    hx = cpu ? B.x : Vector{Float32}(undef, n); hy = cpu ? B.y : similar(hx); hz = cpu ? B.z : similar(hx)
    hr = cpu ? B.r : similar(hx)
    hF = cpu ? B.F : Matrix{Float32}(undef, n, ncols)
    hs = cpu ? B.spc : Vector{UInt8}(undef, n)
    segs = [UnitRange{Int}[] for _ in cfg.species]
    off = 0
    for (t, s) in slices
        fill_slice!(hx, hy, hz, hr, hF, hs, s, off, t, nc, !isnothing(cfg.species[t].absorption))
        push_rows!(segs[t], off+1:off+length(s))
        off += length(s)
    end
    if !cpu && n > 0
        copyto!(B.x, 1, hx, 1, n); copyto!(B.y, 1, hy, 1, n); copyto!(B.z, 1, hz, 1, n); copyto!(B.r, 1, hr, 1, n)
        for j in 1:ncols
            copyto!(B.F, (j - 1) * B.cap + 1, hF, (j - 1) * n + 1, n)
        end
        copyto!(B.spc, 1, hs, 1, n)
    end
    state.npart = n
    state.meta = meta
    state.layout = (B.spc, segs)
    return n
end

# ---------------------------------------------------------------------------------- snapshot pairs

"""Host inputs of an interpolated snapshot pair: both snapshots per species and the ID match."""
struct PairInputs
    S1::Vector{SpeciesRaw}
    S2::Vector{SpeciesRaw}
    m1::SnapshotMeta
    m2::SnapshotMeta
    i1::Vector{Vector{Int32}}      # per output particle: index in snapshot 1 (0 if absent)
    i2::Vector{Vector{Int32}}      # index in snapshot 2 (0 if absent)
    stats::Vector{Any}
end

"""Match both snapshots by ID per species; output order per species: pairs, only in 1, only in 2."""
function match_pair(S1::Vector{SpeciesRaw}, S2::Vector{SpeciesRaw}, m1::SnapshotMeta, m2::SnapshotMeta)
    nt = length(S1)
    i1 = Vector{Vector{Int32}}(undef, nt); i2 = similar(i1); stats = Vector{Any}(undef, nt)
    for k in 1:nt
        pairs, o1, o2 = match_ids(S1[k].id, S2[k].id)
        np, n1, n2 = length(pairs), length(o1), length(o2)
        a = zeros(Int32, np + n1 + n2); b = zeros(Int32, np + n1 + n2)
        for (j, (p, q)) in enumerate(pairs)
            a[j] = p; b[j] = q
        end
        a[np+1:np+n1] .= o1
        b[np+n1+1:end] .= o2
        i1[k] = a; i2[k] = b
        stats[k] = (pairs=np, only1=n1, only2=n2)
    end
    return PairInputs(S1, S2, m1, m2, i1, i2, stats)
end

"""Read this process's share of the snapshot pair of `cfg` (cached) and match it by ID."""
function pair_inputs(cfg::Config; part::Int=1, nparts::Int=1)
    s1, s2, _ = snapshot_numbers(cfg.input)
    S1, S2, m1, m2 = read_interp_inputs(cfg, s1, s2; part, nparts)
    return match_pair(S1, S2, m1, m2)
end

"""Snapshot pair on the device: per-coordinate trajectory coefficients and field end values."""
struct DevicePair
    key::Any
    n::Int
    mode::Int
    coef::Any            # n × 6 (mode 1: x1, Δx per coordinate) or n × 12 (four per coordinate)
    flags::Any           # mode 3: bit c-1 set if coordinate c is orbital (else cubic)
    f1::Any              # n × (1 + ncols): size, then the raw field columns, at snapshot 1
    f2::Any              # ... at snapshot 2
    spc::Any
    segments::Vector{Vector{UnitRange{Int}}}
    ncols::Int
    m1::SnapshotMeta
    m2::SnapshotMeta
    vfac::Tuple{Float64,Float64}
    stats::Vector{Any}
end

@inline function unwrap32(x2::Float32, x1::Float32, box::Float32, half::Float32)
    d = x2 - x1
    if box > 0.0f0 && abs(d) > half
        x2 += d > 0.0f0 ? -box : box
    end
    return x2
end

"""
Root of `A/tan(A/2) = d` in (0, 2π) for `d < 2` (the function decreases from 2 to -∞) by 40
bisection steps in Float32.
"""
@inline function orbital_root32(d::Float32)
    lo = 0.0f0; hi = 6.283185f0                 # largest Float32 below 2π
    for _ in 1:40
        m = 0.5f0 * (lo + hi)
        h = 0.5f0 * m
        if m * cos(h) / sin(h) - d > 0.0f0
            lo = m
        else
            hi = m
        end
    end
    return 0.5f0 * (lo + hi)
end

"""
Orbital coefficients `(ok, a1, a2, A)` of `x(f) = x1 + a1 (cos(A f) − 1) + a2 sin(A f)` through
`x1`, `x2` with end slopes `w1`, `w2` (`A/tan(A/2) = (w1 + w2)/(x2 − x1)`, clamped to ≤ 1.99);
`ok = false` when `x2 ≈ x1` (relative 1e-6) or the slope ratio is not finite.
"""
@inline function orbital_coefs32(x1::Float32, x2::Float32, w1::Float32, w2::Float32)
    dx = x2 - x1
    d = (w1 + w2) / dx
    (abs(dx) > 1.0f-6 * max(abs(x1), abs(x2), 1.0f0) && isfinite(d)) || return (false, 0.0f0, 0.0f0, 0.0f0)
    A = orbital_root32(min(d, 1.99f0))
    sA = sin(A); cA = cos(A)
    a2 = w1 / A
    # end-slope condition, or near A = π (where it is 0/0) the equivalent end-point condition
    a1 = abs(sA) < 0.05f0 && cA < 0.0f0 ? (a2 * sA - dx) / (1.0f0 - cA) : (w1 * cA - w2) / (A * sA)
    return (true, a1, a2, A)
end

@kernel function pair_setup_kernel!(coef, flags, f1, f2, spc, @Const(P1), @Const(V1), @Const(R1), @Const(I1), @Const(C1),
                                    @Const(A1), @Const(P2), @Const(V2), @Const(R2), @Const(I2), @Const(C2), @Const(A2),
                                    @Const(i1s), @Const(i2s), off::Int, k::UInt8, mode::Int32, ncol::Int32,
                                    nabs::Int32, nc::Int32, na::Int32, box::Float32, half::Float32, u1::Float32,
                                    u2::Float32)
    j = @index(Global)
    @inbounds begin
        i1 = Int(i1s[j]); i2 = Int(i2s[j])
        o = off + j
        kind = i1 == 0 ? 2 : (i2 == 0 ? 1 : 0)        # 0 pair, 1 only in snapshot 1, 2 only in 2
        uh = 0.5f0 * (u1 + u2)
        fl = 0x00
        for c in 1:3
            if kind == 0
                x1 = P1[c, i1]; x2 = unwrap32(P2[c, i2], x1, box, half)
            elseif kind == 1
                x1 = P1[c, i1]; x2 = x1
            else
                x2 = P2[c, i2]; x1 = x2
            end
            if mode == Int32(1)
                coef[o, 2c-1] = x1
                coef[o, 2c] = x2 - x1
            else
                v1 = kind == 2 ? V2[c, i2] : V1[c, i1]
                v2 = kind == 1 ? V1[c, i1] : V2[c, i2]
                kind == 2 && (x1 = x2 - v1 * uh)
                kind == 1 && (x2 = x1 + v1 * uh)
                w1 = v1 * u1; w2 = v2 * u2
                ok, a1, a2, A = mode == Int32(3) ? orbital_coefs32(x1, x2, w1, w2) : (false, 0.0f0, 0.0f0, 0.0f0)
                coef[o, 4c-3] = x1
                if ok
                    coef[o, 4c-2] = a1
                    coef[o, 4c-1] = a2
                    coef[o, 4c] = A
                    fl |= 0x01 << (c - 1)
                else
                    dx = x2 - x1
                    coef[o, 4c-2] = w1
                    coef[o, 4c-1] = 3.0f0 * dx - 2.0f0 * w1 - w2
                    coef[o, 4c] = -2.0f0 * dx + w1 + w2
                end
            end
        end
        mode == Int32(3) && (flags[o] = fl)
        spc[o] = k
        # field end values; particles present in one snapshot keep their values and fade in or out
        if kind == 0
            f1[o, 1] = R1[i1]; f2[o, 1] = R2[i2]; f1[o, 2] = I1[i1]; f2[o, 2] = I2[i2]
        elseif kind == 1
            f1[o, 1] = R1[i1]; f2[o, 1] = R1[i1]; f1[o, 2] = I1[i1]; f2[o, 2] = 0.0f0
        else
            f1[o, 1] = R2[i2]; f2[o, 1] = R2[i2]; f1[o, 2] = 0.0f0; f2[o, 2] = I2[i2]
        end
        for c in 1:Int(nc)
            a = 0.0f0; b = 0.0f0
            if c <= ncol
                a = kind == 2 ? C2[c, i2] : C1[c, i1]
                b = kind == 1 ? C1[c, i1] : C2[c, i2]
            end
            f1[o, 2+c] = a; f2[o, 2+c] = b
        end
        for c in 1:Int(na)
            a = 0.0f0; b = 0.0f0
            if c <= nabs
                a = kind == 2 ? A2[c, i2] : A1[c, i1]
                b = kind == 1 ? A1[c, i1] : A2[c, i2]
            end
            f1[o, 2+nc+c] = a; f2[o, 2+nc+c] = b
        end
    end
end

"""
    build_pair!(state, cfg, inp::PairInputs, key)

Upload a matched snapshot pair and compute the per-particle trajectory coefficients on the
device (mode 1 linear, 2 cubic Hermite, 3 orbital with Hermite fallback); missing partners in
modes 2 and 3 are extrapolated with `x ± v·vfac`.
"""
function build_pair!(state, cfg::Config, inp::PairInputs, key)
    b = state.backend
    mode = cfg.input.interpolation.mode
    ns = length.(inp.i1)
    n = sum(ns; init=0)
    nc, na = field_columns(cfg)
    ncols = 1 + nc + na
    vfac = mode > 1 ? velocity_factors(inp.m1, inp.m2, cfg.input.units) : (0.0, 0.0)
    box = cfg.input.boxsize > 0 ? cfg.input.boxsize : inp.m1.boxsize
    box = cfg.input.periodic ? box : 0.0
    rows = max(n, 1)
    coef = KernelAbstractions.allocate(b, Float32, rows, mode == 1 ? 6 : 12)
    flags = mode == 3 ? KernelAbstractions.allocate(b, UInt8, rows) : KernelAbstractions.zeros(b, UInt8, 1)
    f1 = KernelAbstractions.allocate(b, Float32, rows, 1 + ncols)
    f2 = KernelAbstractions.allocate(b, Float32, rows, 1 + ncols)
    spc = KernelAbstractions.allocate(b, UInt8, rows)
    segs = [UnitRange{Int}[] for _ in cfg.species]
    off = 0
    for (k, sp) in enumerate(cfg.species)
        m = ns[k]
        push_rows!(segs[k], off+1:off+m)
        if m > 0
            s1, s2 = inp.S1[k], inp.S2[k]
            vel = mode > 1
            absorb = !isnothing(sp.absorption)
            dv(A) = on_device(b, A)
            dvo(A) = isnothing(A) ? KernelAbstractions.zeros(b, Float32, 3, 1) : dv(A)
            nabs = absorb && !isnothing(s1.absorption) ? size(s1.absorption, 1) : 0
            pair_setup_kernel!(b, 256)(coef, flags, f1, f2, spc,
                                       dv(s1.pos), vel ? dvo(s1.vel) : dvo(nothing), dv(s1.r), dv(s1.intensity),
                                       dv(s1.color), nabs > 0 ? dv(s1.absorption) : dvo(nothing),
                                       dv(s2.pos), vel ? dvo(s2.vel) : dvo(nothing), dv(s2.r), dv(s2.intensity),
                                       dv(s2.color), nabs > 0 ? dv(s2.absorption) : dvo(nothing),
                                       dv(inp.i1[k]), dv(inp.i2[k]), off, UInt8(k), Int32(mode),
                                       Int32(size(s1.color, 1)), Int32(nabs), Int32(nc), Int32(na), Float32(box),
                                       Float32(box / 2), Float32(vfac[1]), Float32(vfac[2]); ndrange=m)
            KernelAbstractions.synchronize(b)          # the uploaded inputs may be freed afterwards
        end
        off += m
    end
    state.pair = DevicePair(key, n, mode, coef, flags, f1, f2, spc, segs, ncols, inp.m1, inp.m2, vfac, inp.stats)
    return state.pair
end

@inline function eval_coord(coef, i::Int, o::Int, orbital::Bool, f::Float32)
    @inbounds c0 = coef[i, o+1]; c1 = coef[i, o+2]; c2 = coef[i, o+3]; c3 = coef[i, o+4]
    if orbital
        θ = c3 * f
        s = sin(0.5f0 * θ)
        return c0 - 2.0f0 * c1 * s * s + c2 * sin(θ)      # cos θ − 1 = −2 sin²(θ/2)
    end
    return c0 + f * (c1 + f * (c2 + f * c3))
end

@kernel function interp_kernel!(x, y, z, r, F, @Const(coef), @Const(flags), @Const(f1), @Const(f2), f::Float32,
                                mode::Int32, ncols::Int32)
    i = @index(Global)
    @inbounds begin
        if mode == Int32(1)
            x[i] = coef[i, 1] + f * coef[i, 2]
            y[i] = coef[i, 3] + f * coef[i, 4]
            z[i] = coef[i, 5] + f * coef[i, 6]
        else
            fl = mode == Int32(3) ? flags[i] : 0x00
            x[i] = eval_coord(coef, i, 0, (fl & 0x01) != 0x00, f)
            y[i] = eval_coord(coef, i, 4, (fl & 0x02) != 0x00, f)
            z[i] = eval_coord(coef, i, 8, (fl & 0x04) != 0x00, f)
        end
        a = f1[i, 1]
        r[i] = a + f * (f2[i, 1] - a)
        F[i, 1] = (1.0f0 - f) * f1[i, 2] + f * f2[i, 2]
        for j in 2:Int(ncols)
            a = f1[i, j+1]
            F[i, j] = a + f * (f2[i, j+1] - a)
        end
    end
end

"""
    interpolate_raw!(state, cfg, frac)

Interpolate the resident snapshot pair to `frac` into the raw device buffers: positions by
trajectory, size, colour and absorption linearly, intensity linearly (fading for particles
present in one snapshot only).
"""
function interpolate_raw!(state, cfg::Config, frac::Float64)
    p = state.pair
    B = ensure_buffers!(state, p.n, p.ncols, uses_absorption(cfg))
    if p.n > 0
        interp_kernel!(state.backend, 256)(B.x, B.y, B.z, B.r, B.F, p.coef, p.flags, p.f1, p.f2, Float32(frac),
                                           Int32(p.mode), Int32(p.ncols); ndrange=p.n)
    end
    t = (1 - frac) * p.m1.time + frac * p.m2.time
    m1 = p.m1
    state.meta = SnapshotMeta(t, 1 / t - 1, m1.boxsize, m1.omega_m, m1.omega_l, m1.h0)
    state.npart = p.n
    state.layout = (p.spc, p.segments)
    LAST_INTERPOLATION[] = (; frac, vfac=p.vfac, stats=p.stats)
    return p.n
end

"""Whether a frame interpolates between two snapshots (at fraction 0 only the first is read)."""
function interpolated(cfg::Config)
    cfg.input.format == "gadget" && cfg.input.interpolation.mode > 0 || return false
    _, _, frac = snapshot_numbers(cfg.input)
    return frac != 0
end
