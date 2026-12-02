# Particle containers.

"""
    SpeciesRaw

Raw particle fields of one species on this process, before normalisation. `color` and
`absorption` are `1 × n` (scalar) or `3 × n` (vector). `id` and `vel` are read for
interpolation only.
"""
mutable struct SpeciesRaw
    pos::Matrix{Float32}
    r::Vector{Float32}
    color::Matrix{Float32}
    intensity::Vector{Float32}
    absorption::Union{Nothing,Matrix{Float32}}
    id::Union{Nothing,Vector{UInt64}}
    vel::Union{Nothing,Matrix{Float32}}
end

Base.length(s::SpeciesRaw) = length(s.r)

function empty_species(; ncol=1, nabs=0, ids=false, vel=false)
    return SpeciesRaw(zeros(Float32, 3, 0), Float32[], zeros(Float32, ncol, 0), Float32[],
                      nabs == 0 ? nothing : zeros(Float32, nabs, 0), ids ? UInt64[] : nothing,
                      vel ? zeros(Float32, 3, 0) : nothing)
end

"""Concatenate species slices (in order)."""
function concat_species(parts::AbstractVector{SpeciesRaw})
    isempty(parts) && return empty_species()
    cat2(f) = reduce(hcat, [getfield(p, f) for p in parts])
    cat1(f) = reduce(vcat, [getfield(p, f) for p in parts])
    opt2(f) = isnothing(getfield(parts[1], f)) ? nothing : cat2(f)
    opt1(f) = isnothing(getfield(parts[1], f)) ? nothing : cat1(f)
    return SpeciesRaw(cat2(:pos), cat1(:r), cat2(:color), cat1(:intensity), opt2(:absorption),
                      opt1(:id), opt2(:vel))
end

"""Snapshot metadata needed by the pipeline."""
struct SnapshotMeta
    time::Float64
    redshift::Float64
    boxsize::Float64
    omega_m::Float64
    omega_l::Float64
    h0::Float64
end

"""Normalisation range of one field (C++ `Normalizer`: empty range is (1e37, -1e37))."""
struct FieldRange
    min::Float32
    max::Float32
end
FieldRange() = FieldRange(1.0f37, -1.0f37)
Base.merge(a::FieldRange, b::FieldRange) = FieldRange(min(a.min, b.min), max(a.max, b.max))

"""Ranges of all normalised fields of one species."""
struct SpeciesRanges
    color::FieldRange
    intensity::FieldRange
    size::FieldRange
    absorption::FieldRange
end
SpeciesRanges() = SpeciesRanges(FieldRange(), FieldRange(), FieldRange(), FieldRange())
Base.merge(a::SpeciesRanges, b::SpeciesRanges) =
    SpeciesRanges(merge(a.color, b.color), merge(a.intensity, b.intensity), merge(a.size, b.size),
                  merge(a.absorption, b.absorption))

"""
    ParticleData

View-independent render input of one snapshot (or interpolated time) on this process, all
species concatenated. `e*` is the emission `palette(colour) · I · brightness · 0.5·bfak / r` per
channel; the renderer only applies the view-dependent minimum-radius factor. With independent
absorption, `a*` holds the absorption with the same scaling and `abias` the unscaled additive
term (`render.absorption_fallback` for species without an absorption field).
"""
struct ParticleData
    x::Vector{Float32}
    y::Vector{Float32}
    z::Vector{Float32}
    r::Vector{Float32}
    er::Vector{Float32}
    eg::Vector{Float32}
    eb::Vector{Float32}
    ar::Union{Nothing,Vector{Float32}}
    ag::Union{Nothing,Vector{Float32}}
    ab::Union{Nothing,Vector{Float32}}
    abias::Union{Nothing,Vector{Float32}}
    species::Vector{UInt8}
    meta::SnapshotMeta
end

Base.length(p::ParticleData) = length(p.x)
has_absorption(p::ParticleData) = !isnothing(p.ar)
