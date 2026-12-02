# Normalisation of particle fields (C++ `particle_normalize`) and host-side colourisation.

const H2SIGMA = Float32(0.5 * π^(-1 / 6))     # Gaussian σ per splat radius
const BFAK = Float32(0.5 * π^(-5 / 6))        # intensity normalisation of the classic splat
const RFAC = 0.75f0                           # footprint radius per splat radius

"""
    transform!(v, log, asinh) -> FieldRange

Transform values in place and return their range. With `log`, positive values become `log10`
and enter the range; values ≤ 0 (and non-finite values) become -38 and are excluded. With
`asinh` (and no `log`), values become `asinh(v)`.
"""
function transform!(v::AbstractArray{Float32}, log::Bool, asinh::Bool)
    lo, hi = 1.0f37, -1.0f37
    @inbounds for i in eachindex(v)
        x = v[i]
        if log
            if x > 0 && isfinite(x)
                x = log10(x)
                v[i] = x
                lo = min(lo, x); hi = max(hi, x)
            else
                v[i] = -38.0f0
            end
        else
            asinh && (x = Base.asinh(x); v[i] = x)
            lo = min(lo, x); hi = max(hi, x)
        end
    end
    return FieldRange(lo, hi)
end

"""Plain range of values (used for the size field, which is not normalised)."""
function value_range(v::AbstractArray{Float32})
    isempty(v) && return FieldRange()
    return FieldRange(minimum(v), maximum(v))
end

"""Map values into [0, 1] with range `r` (C++ `normAndClamp`: an empty or single-valued range gives 1)."""
function normclamp!(v::AbstractArray{Float32}, r::FieldRange)
    if r.max == r.min
        fill!(v, 1.0f0)
        return v
    end
    inv = 1.0f0 / (r.max - r.min)
    @inbounds for i in eachindex(v)
        v[i] = (max(r.min, min(r.max, v[i])) - r.min) * inv
    end
    return v
end

"""
    transform_species!(slices, cfg) -> Vector{SpeciesRanges}

Transform (log/asinh) all fields of all slices in place; returns the local data ranges per species.
`slices` is a vector of `species index => SpeciesRaw`.
"""
function transform_species!(slices::AbstractVector, cfg::Config)
    nt = length(cfg.species)
    ranges = [SpeciesRanges() for _ in 1:nt]
    for (t, s) in slices
        sp = cfg.species[t]
        rc = transform!(s.color, sp.color.log, sp.color.asinh)
        ri = transform!(s.intensity, sp.intensity.log, false)
        rs = value_range(s.r)
        ra = isnothing(s.absorption) || isnothing(sp.absorption) ? FieldRange() :
             transform!(s.absorption, sp.absorption.log, sp.absorption.asinh)
        ranges[t] = merge(ranges[t], SpeciesRanges(rc, ri, rs, ra))
    end
    return ranges
end

"""
    RangeState

Frozen ranges for `range = "first_frame"` fields, filled at the first data load.
"""
mutable struct RangeState
    frozen::Dict{Tuple{Int,Symbol},FieldRange}
end
RangeState() = RangeState(Dict{Tuple{Int,Symbol},FieldRange}())

function apply_overrides(r::FieldRange, f::FieldSpec, t::Int, fld::Symbol, state::RangeState)
    if f.range == "first_frame"
        r = get!(state.frozen, (t, fld), r)
    end
    lo = isnothing(f.min) ? r.min : Float32(f.min)
    hi = isnothing(f.max) ? r.max : Float32(f.max)
    return FieldRange(lo, hi)
end

"""
    final_ranges(data_ranges, cfg, state) -> Vector{SpeciesRanges}

Global data ranges with `first_frame` freezing and user `min`/`max` applied (in transformed space).
"""
function final_ranges(data::Vector{SpeciesRanges}, cfg::Config, state::RangeState)
    return map(enumerate(cfg.species)) do (t, sp)
        d = data[t]
        SpeciesRanges(apply_overrides(d.color, sp.color, t, :color, state),
                      apply_overrides(d.intensity, sp.intensity, t, :intensity, state),
                      d.size,
                      isnothing(sp.absorption) ? d.absorption :
                      apply_overrides(d.absorption, sp.absorption, t, :absorption, state))
    end
end

"""Print data and restricted ranges per species (C++ format)."""
function report_ranges(io::IO, data::Vector{SpeciesRanges}, final::Vector{SpeciesRanges}, cfg::Config)
    for (t, sp) in enumerate(cfg.species)
        d, f = data[t], final[t]
        println(io, " For particles of type $(t-1) ($(sp.name)):")
        println(io, " From data: ")
        println(io, " Color Range:     $(d.color.min) (min) , $(d.color.max) (max) ")
        println(io, " Intensity Range: $(d.intensity.min) (min) , $(d.intensity.max) (max) ")
        println(io, " Size Range: $(d.size.min) (min) , $(d.size.max) (max) ")
        isnothing(sp.absorption) || println(io, " Absorption Range: $(d.absorption.min) (min) , $(d.absorption.max) (max) ")
        println(io, " Restricted to: ")
        println(io, " Color Range:     $(f.color.min) (min) , $(f.color.max) (max) ")
        println(io, " Intensity Range: $(f.intensity.min) (min) , $(f.intensity.max) (max) ")
        isnothing(sp.absorption) || println(io, " Absorption Range: $(f.absorption.min) (min) , $(f.absorption.max) (max) ")
    end
end

"""Clamp all fields of all slices into [0, 1] with the final ranges."""
function clamp_species!(slices::AbstractVector, ranges::Vector{SpeciesRanges}, cfg::Config)
    for (t, s) in slices
        sp = cfg.species[t]
        normclamp!(s.color, ranges[t].color)
        sp.intensity.normalize && normclamp!(s.intensity, ranges[t].intensity)
        if !isnothing(s.absorption) && !isnothing(sp.absorption)
            normclamp!(s.absorption, ranges[t].absorption)
        end
    end
    return slices
end

"""Whether the render uses independent absorption (compositing with an absorption field)."""
uses_absorption(cfg::Config) = !cfg.render.a_eq_e && any(s -> !isnothing(s.absorption), cfg.species)

"""
    colorize(slices, cfg, meta) -> ParticleData

Combine normalised slices (in read order) into render input: emission
`palette(colour) · I · brightness · 0.5·bfak/r` per channel, and independent absorption where
configured. Particles with non-positive or non-finite size get zero emission and size.
"""
function colorize(slices::AbstractVector, cfg::Config, meta::SnapshotMeta)
    n = sum(p -> length(last(p)), slices; init=0)
    x = Vector{Float32}(undef, n); y = similar(x); z = similar(x); r = similar(x)
    er = similar(x); eg = similar(x); eb = similar(x)
    indep = uses_absorption(cfg)
    ar = indep ? similar(x) : nothing; ag = indep ? similar(x) : nothing
    ab = indep ? similar(x) : nothing; abias = indep ? similar(x) : nothing
    spc = Vector{UInt8}(undef, n)
    cmaps = [s.color.vector ? nothing : get_colormap(s.colormap; reverse=s.colormap_reverse) for s in cfg.species]
    amaps = [isnothing(s.absorption) || s.absorption.vector || !indep ? nothing :
             get_colormap(s.absorption_colormap) for s in cfg.species]
    fb = Float32(cfg.render.absorption_fallback)
    off = 0
    for (t, s) in slices
        sp = cfg.species[t]
        bright = Float32(sp.brightness)
        afac = Float32(sp.absorption_factor)
        cm = cmaps[t]; am = amaps[t]
        m = length(s)
        Threads.@threads for j in 1:m
            i = off + j
            @inbounds begin
                x[i] = s.pos[1, j]; y[i] = s.pos[2, j]; z[i] = s.pos[3, j]
                rw = s.r[j]
                ok = rw > 0 && isfinite(rw)
                r[i] = ok ? rw : 0.0f0
                fview = ok ? 0.5f0 * BFAK / rw : 0.0f0
                I = s.intensity[j]
                c = isnothing(cm) ? (s.color[1, j], s.color[2, j], s.color[3, j]) : colormap_rgb(cm, s.color[1, j])
                w = I * bright * fview
                er[i] = c[1] * w; eg[i] = c[2] * w; eb[i] = c[3] * w
                spc[i] = UInt8(t)
                if indep
                    if isnothing(sp.absorption)
                        ar[i] = er[i]; ag[i] = eg[i]; ab[i] = eb[i]; abias[i] = fb
                    else
                        a = isnothing(am) ? (s.absorption[1, j], s.absorption[2, j], s.absorption[3, j]) :
                            colormap_rgb(am, s.absorption[1, j])
                        wa = I * afac * fview
                        ar[i] = a[1] * wa; ag[i] = a[2] * wa; ab[i] = a[3] * wa; abias[i] = 0.0f0
                    end
                end
            end
        end
        off += m
    end
    return ParticleData(x, y, z, r, er, eg, eb, ar, ag, ab, abias, spc, meta)
end

"""
    prepare_particles(slices, cfg, meta, state; comm=nothing, io=stdout) -> (ParticleData, ranges)

Normalise and colourise raw slices: transform, reduce ranges (over workers if `comm` is given),
apply overrides, clamp, colourise.
"""
function prepare_particles(slices::AbstractVector, cfg::Config, meta::SnapshotMeta, state::RangeState;
                           reduce_ranges=identity, io::Union{Nothing,IO}=stdout)
    data = reduce_ranges(transform_species!(slices, cfg))
    final = final_ranges(data, cfg, state)
    isnothing(io) || report_ranges(io, data, final, cfg)
    clamp_species!(slices, final, cfg)
    return colorize(slices, cfg, meta), (data=data, final=final)
end
