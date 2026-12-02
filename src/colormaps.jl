# Colour maps: ColorSchemes.jl names or Splotch `.pal` files, both as `ColorScheme`s.

"""
    load_pal(path) -> ColorScheme

Read a Splotch palette file: a name, a format token, the number of colours `n`, then `n` RGB
triples in 0–255. The colours are evenly spaced on [0, 1], as in C++ Splotch.
"""
function load_pal(path::AbstractString)
    toks = split(read(path, String))
    length(toks) >= 3 || throw(ArgumentError("$path: not a Splotch palette file"))
    n = parse(Int, toks[3])
    length(toks) >= 3 + 3n || throw(ArgumentError("$path: expected $n colours"))
    vals = parse.(Float64, toks[4:3+3n])
    cols = [RGB{Float64}(vals[3i-2] / 255, vals[3i-1] / 255, vals[3i] / 255) for i in 1:n]
    return ColorScheme(cols, "splotch", String(toks[1]))
end

"""Splotch palettes shipped with the package (`palettes/*.pal`, `palettes/absorption_palettes/*.pal`)."""
const PALETTE_DIR = joinpath(dirname(@__DIR__), "palettes")

"""
    get_colormap(spec; reverse=false) -> ColorScheme

`spec` is a path to a `.pal` file, the name of a ColorSchemes.jl scheme (e.g. `"inferno"`), or the
name of a palette shipped with the package (e.g. `"OldSplotch"`, `"WhiteWhite"`).
"""
function get_colormap(spec::AbstractString; reverse::Bool=false)
    bundled = [joinpath(PALETTE_DIR, spec * ".pal"), joinpath(PALETTE_DIR, "absorption_palettes", spec * ".pal")]
    cs = if isfile(spec)
        load_pal(spec)
    elseif haskey(ColorSchemes.colorschemes, Symbol(spec))
        ColorSchemes.colorschemes[Symbol(spec)]
    elseif any(isfile, bundled)
        load_pal(first(filter(isfile, bundled)))
    else
        throw(ArgumentError("colour map '$spec' is neither a file, a ColorSchemes.jl name nor a bundled palette"))
    end
    return reverse ? Base.reverse(cs) : cs
end

"""Colour of `cs` at `x` (clamped to [0, 1], linear interpolation) as a Float32 triple."""
@inline function colormap_rgb(cs::ColorScheme, x::Real)
    c = get(cs, clamp(Float64(x), 0.0, 1.0))
    return (Float32(red(c)), Float32(green(c)), Float32(blue(c)))
end
