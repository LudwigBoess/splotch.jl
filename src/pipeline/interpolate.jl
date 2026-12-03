# Time interpolation between two snapshots (C++ `particle_interpolate`), matching particles by ID
# within each species.

"""Cosmology of a snapshot header (flat or curved ΛCDM without radiation, as Gadget's background)."""
snapshot_cosmology(m::SnapshotMeta) = Cosmology.cosmology(h=m.h0, OmegaM=m.omega_m, OmegaK=1 - m.omega_m - m.omega_l, OmegaR=0)

"""
    cosmic_dt(meta1, meta2) -> seconds

Cosmic time between the scale factors of two snapshots for the header cosmology, from Cosmology.jl.
"""
function cosmic_dt(m1::SnapshotMeta, m2::SnapshotMeta)
    c = snapshot_cosmology(m1)
    age(a) = Cosmology.Unitful.ustrip(Cosmology.age(Cosmology.s, c, 1 / a - 1))
    return age(m2.time) - age(m1.time)
end

"""
Velocity factors `(vfac1, vfac2)`: comoving displacement per unit interpolation fraction for a
Gadget velocity at snapshot 1 and 2, `v_unit/l_unit · Δt·h / sqrt(a_i)` (positions in length
units per h).
"""
function velocity_factors(m1::SnapshotMeta, m2::SnapshotMeta, u::UnitsSpec)
    dt = cosmic_dt(m1, m2) * m1.h0
    return u.v_unit / u.l_unit * dt / sqrt(m1.time), u.v_unit / u.l_unit * dt / sqrt(m2.time)
end

"""
    match_ids(id1, id2) -> (pairs, only1, only2)

Match particles by ID. Duplicated IDs are paired in order of appearance: an ID occurring `k1`
times in snapshot 1 and `k2` times in snapshot 2 forms `min(k1, k2)` pairs; the remaining
occurrences count as disappearing (`only1`) or appearing (`only2`).
"""
function match_ids(id1::AbstractVector{UInt64}, id2::AbstractVector{UInt64})
    p1 = sortperm(id1; alg=Base.Sort.DEFAULT_STABLE)
    p2 = sortperm(id2; alg=Base.Sort.DEFAULT_STABLE)
    pairs = Tuple{Int,Int}[]; only1 = Int[]; only2 = Int[]
    i, j = 1, 1
    n1, n2 = length(p1), length(p2)
    while i <= n1 || j <= n2
        if i > n1
            push!(only2, p2[j]); j += 1
        elseif j > n2
            push!(only1, p1[i]); i += 1
        else
            a, b = id1[p1[i]], id2[p2[j]]
            if a == b
                push!(pairs, (p1[i], p2[j])); i += 1; j += 1
            elseif a < b
                push!(only1, p1[i]); i += 1
            else
                push!(only2, p2[j]); j += 1
            end
        end
    end
    return pairs, only1, only2
end

@inline function unwrap(x2, x1, box, half)
    d = x2 - x1
    box > 0 && abs(d) > half && (x2 += d > 0 ? -box : box)
    return x2
end

hermite(x1, x2, w1, w2, f) = x1 + (x2 - x1) * (3f^2 - 2f^3) + w1 * f - (2w1 + w2) * f^2 + (w1 + w2) * f^3

"""Root of `A/tan(A/2) = dvdx` in (0, 2π) for `dvdx < 2` (unique; the function decreases from 2 to −∞)."""
orbital_root(dvdx) = Roots.find_zero(A -> A / tan(A / 2) - dvdx, (1e-9, 2π - 1e-9), Roots.Bisection())

"""
Orbital interpolation of one coordinate: `x(f) = a0 + a1 cos(A f) + a2 sin(A f)` through `x1`,
`x2` with end slopes `w1`, `w2`, where `A/tan(A/2) = (w1 + w2)/(x2 − x1)` (clamped to ≤ 1.99) is
solved on (0, 2π). Returns `nothing` when `x2 ≈ x1`.
"""
function orbital(x1, x2, w1, w2, f)
    dx = x2 - x1
    abs(dx) <= 1e-12 * max(abs(x1), abs(x2), 1.0) && return nothing
    A = orbital_root(min((w1 + w2) / dx, 1.99))
    a2 = w1 / A
    a1 = abs(sin(A)) < 1e-6 ? (x1 - x2 + a2 * sin(A)) / (1 - cos(A)) : (w1 * cos(A) - w2) / (A * sin(A))
    a0 = x1 - a1
    return a0 + a1 * cos(A * f) + a2 * sin(A * f)
end

"""
    interpolate_species(s1, s2, frac, mode, vfac, box) -> (SpeciesRaw, stats)

Interpolate one species: matched particles linearly in size, colour, intensity and absorption
and in position by `mode` (1 linear, 2 cubic Hermite, 3 orbital); particles only in snapshot 1
keep their values with intensity × (1 − frac), particles only in snapshot 2 with intensity × frac.
Modes > 1 extrapolate missing partners with the available velocity.
"""
function interpolate_species(s1::SpeciesRaw, s2::SpeciesRaw, frac::Float64, mode::Int, vfac::Tuple{Float64,Float64},
                             box::Float64)
    pairs, only1, only2 = match_ids(s1.id, s2.id)
    n = length(pairs) + length(only1) + length(only2)
    ncol = size(s1.color, 1)
    nabs = isnothing(s1.absorption) ? 0 : size(s1.absorption, 1)
    out = SpeciesRaw(zeros(Float32, 3, n), zeros(Float32, n), zeros(Float32, ncol, n), zeros(Float32, n),
                     nabs == 0 ? nothing : zeros(Float32, nabs, n), nothing, nothing)
    half = box / 2
    u1, u2 = vfac
    fallbacks = Threads.Atomic{Int}(0)
    # list of (index in 1, index in 2, kind): kind 0 pair, 1 only in 1, 2 only in 2
    work = vcat([(a, b, 0) for (a, b) in pairs], [(a, 0, 1) for a in only1], [(0, b, 2) for b in only2])
    Threads.@threads for k in 1:n
        i1, i2, kind = work[k]
        for c in 1:3
            if kind == 0
                x1 = Float64(s1.pos[c, i1]); x2 = unwrap(Float64(s2.pos[c, i2]), x1, box, half)
            elseif kind == 1
                x1 = Float64(s1.pos[c, i1]); x2 = x1
            else
                x2 = Float64(s2.pos[c, i2]); x1 = x2
            end
            if mode == 1
                x = x1 * (1 - frac) + x2 * frac
            else
                v1 = kind == 2 ? Float64(s2.vel[c, i2]) : Float64(s1.vel[c, i1])
                v2 = kind == 1 ? Float64(s1.vel[c, i1]) : Float64(s2.vel[c, i2])
                kind == 2 && (x1 = x2 - v1 * 0.5 * (u1 + u2))
                kind == 1 && (x2 = x1 + v1 * 0.5 * (u1 + u2))
                w1 = v1 * u1; w2 = v2 * u2
                x = if mode == 2
                    hermite(x1, x2, w1, w2, frac)
                else
                    o = orbital(x1, x2, w1, w2, frac)
                    isnothing(o) && Threads.atomic_add!(fallbacks, 1)
                    something(o, hermite(x1, x2, w1, w2, frac))
                end
            end
            out.pos[c, k] = Float32(x)
        end
        if kind == 0
            out.r[k] = (1 - frac) * s1.r[i1] + frac * s2.r[i2]
            out.intensity[k] = (1 - frac) * s1.intensity[i1] + frac * s2.intensity[i2]
            for c in 1:ncol
                out.color[c, k] = (1 - frac) * s1.color[c, i1] + frac * s2.color[c, i2]
            end
            for c in 1:nabs
                out.absorption[c, k] = (1 - frac) * s1.absorption[c, i1] + frac * s2.absorption[c, i2]
            end
        else
            s, i, w = kind == 1 ? (s1, i1, 1 - frac) : (s2, i2, frac)
            out.r[k] = s.r[i]
            out.intensity[k] = w * s.intensity[i]
            for c in 1:ncol
                out.color[c, k] = s.color[c, i]
            end
            for c in 1:nabs
                out.absorption[c, k] = s.absorption[c, i]
            end
        end
    end
    return out, (pairs=length(pairs), only1=length(only1), only2=length(only2), fallbacks=fallbacks[])
end

"""Owner process of a particle ID in data-parallel interpolation (fixed multiplicative hash)."""
@inline owner(id::UInt64, n::Int) = Int(((id * 0x9e3779b97f4a7c15) >> 32) % UInt64(n)) + 1

# Snapshots read for interpolation, kept per process: a movie between two snapshots reads them once
# (at most SNAP_CACHE_SIZE snapshots are kept; the oldest is dropped).
const SNAP_CACHE = Pair{Any,Any}[]
const SNAP_CACHE_SIZE = 3
const SNAP_CACHE_LOCK = ReentrantLock()

"""One snapshot (this process's share) per species with IDs (and velocities), cached."""
function cached_interp_snapshot(cfg::Config, snap::Int, part::Int, nparts::Int, vel::Bool)
    key = (cfg.input.snapshot, snap, part, nparts, vel, species_key.(cfg.species), to_dict(cfg.input.units))
    hit = lock(SNAP_CACHE_LOCK) do
        i = findfirst(p -> first(p) == key, SNAP_CACHE)
        isnothing(i) ? nothing : last(SNAP_CACHE[i])
    end
    isnothing(hit) || return hit
    a, m = read_snapshot_species(cfg, snap; part, nparts, ids=true, vel)       # read outside the lock
    S = [concat_species_or_empty([s for (t, s) in a if t == k], cfg.species[k], vel) for k in eachindex(cfg.species)]
    lock(SNAP_CACHE_LOCK) do
        any(p -> first(p) == key, SNAP_CACHE) || push!(SNAP_CACHE, key => (S, m))
        length(SNAP_CACHE) > SNAP_CACHE_SIZE && popfirst!(SNAP_CACHE)
    end
    return (S, m)
end

"""Read this process's share of snapshots `s1` and `s2` with IDs (and velocities), per species."""
function read_interp_inputs(cfg::Config, s1::Int, s2::Int; part::Int=1, nparts::Int=1)
    vel = cfg.input.interpolation.mode > 1
    S1, m1 = cached_interp_snapshot(cfg, s1, part, nparts, vel)
    S2, m2 = cached_interp_snapshot(cfg, s2, part, nparts, vel)
    return S1, S2, m1, m2
end

"""Split per-species data into `n` buckets by ID owner (`owner(id, n)`)."""
function bucket_species(S::Vector{SpeciesRaw}, n::Int)
    out = [Vector{SpeciesRaw}(undef, length(S)) for _ in 1:n]
    for (k, s) in enumerate(S)
        own = [owner(id, n) for id in s.id]
        for r in 1:n
            out[r][k] = select(s, findall(==(r), own))
        end
    end
    return out
end

"""Interpolate per-species data of both snapshots to `frac`; returns `(slices, meta)`."""
function interpolate_inputs(cfg::Config, S1, S2, m1::SnapshotMeta, m2::SnapshotMeta, frac::Float64)
    mode = cfg.input.interpolation.mode
    vfac = mode > 1 ? velocity_factors(m1, m2, cfg.input.units) : (0.0, 0.0)
    box = cfg.input.boxsize > 0 ? cfg.input.boxsize : m1.boxsize
    box = cfg.input.periodic ? box : 0.0
    out = Pair{Int,SpeciesRaw}[]
    stats = []
    for k in eachindex(S1)
        s, st = interpolate_species(S1[k], S2[k], frac, mode, vfac, box)
        push!(stats, st)
        length(s) > 0 && push!(out, k => s)
    end
    t = (1 - frac) * m1.time + frac * m2.time
    meta = SnapshotMeta(t, 1 / t - 1, m1.boxsize, m1.omega_m, m1.omega_l, m1.h0)
    LAST_INTERPOLATION[] = (; frac, vfac, stats)
    return out, meta
end

"""
    interpolate_snapshots(cfg, s1, s2, frac; part=1, nparts=1) -> (slices, meta)

Read snapshots `s1` and `s2` (this process's share) and interpolate to `frac`. Data-parallel
rendering exchanges particles by ID owner between reading and interpolating (`parallel/workers.jl`).
"""
function interpolate_snapshots(cfg::Config, s1::Int, s2::Int, frac::Float64; part::Int=1, nparts::Int=1, comm=nothing)
    if frac == 0
        # exactly at snapshot s1: particles only in s2 would be invisible, so s2 is not needed
        # (the last frame of a sequence may name a snapshot that does not exist)
        return read_snapshot_species(cfg, s1; part, nparts)
    end
    S1, S2, m1, m2 = read_interp_inputs(cfg, s1, s2; part, nparts)
    return interpolate_inputs(cfg, S1, S2, m1, m2, frac)
end

const LAST_INTERPOLATION = Ref{Any}(nothing)

function concat_species_or_empty(parts, spec::SpeciesSpec, vel::Bool)
    isempty(parts) && return empty_species(ncol=spec.color.vector ? 3 : 1,
                                           nabs=isnothing(spec.absorption) ? 0 : (spec.absorption.vector ? 3 : 1),
                                           ids=true, vel=vel)
    return concat_species(parts)
end
