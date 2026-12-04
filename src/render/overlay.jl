# In-frame annotations drawn into the host 8-bit image after post-processing: a horizontal colour
# bar with LaTeX tick labels and legend, and a time stamp. MathTeXEngine lays out the LaTeX (New
# Computer Modern), FreeType rasterises the glyphs, and bar, frame and ticks are drawn with exact
# area coverage. Every annotation is a premultiplied RGBA sprite in written-image coordinates
# (row 1 at the top of the written file), cached across frames and composited with an exact
# integer "over". On dome masters the sprites are laid out in a flat panel and wrapped onto the dome.

const RGB32 = NTuple{3,Float32}

# ------------------------------------------------------------------------------------ canvas

"""Premultiplied Float32 RGBA canvas `pm[x, y, c]` (`c = 4`: alpha); pixel (i, j) covers [i−1, i] × [j−1, j], y down."""
struct Canvas
    pm::Array{Float32,3}
end
Canvas(w::Integer, h::Integer) = Canvas(zeros(Float32, max(w, 0), max(h, 0), 4))

"""Premultiplied "over" of colour `col` with coverage `a` onto pixel (i, j) (ignored outside the canvas)."""
@inline function blend!(cv::Canvas, i::Int, j::Int, col::RGB32, a::Float32)
    p = cv.pm
    (1 <= i <= size(p, 1) && 1 <= j <= size(p, 2)) || return nothing
    k = 1.0f0 - a
    @inbounds begin
        p[i, j, 1] = col[1] * a + k * p[i, j, 1]
        p[i, j, 2] = col[2] * a + k * p[i, j, 2]
        p[i, j, 3] = col[3] * a + k * p[i, j, 3]
        p[i, j, 4] = a + k * p[i, j, 4]
    end
    return nothing
end

"""Fill the rectangle [u0, u1] × [v0, v1] (pixel-corner coordinates) with exact area coverage at its edges."""
function fill_rect!(cv::Canvas, u0::Real, v0::Real, u1::Real, v1::Real, col::RGB32)
    w, h = size(cv.pm, 1), size(cv.pm, 2)
    i0, i1 = max(1, floor(Int, u0) + 1), min(w, ceil(Int, u1))
    j0, j1 = max(1, floor(Int, v0) + 1), min(h, ceil(Int, v1))
    for j in j0:j1, i in i0:i1
        cx = clamp(min(u1, i) - max(u0, i - 1), 0, 1)
        cy = clamp(min(v1, j) - max(v0, j - 1), 0, 1)
        cov = Float32(cx * cy)
        cov > 0 && blend!(cv, i, j, col, cov)
    end
    return cv
end

# -------------------------------------------------------------------------------------- text

"""
Rasterised text: coverage `cov[x, y]` in [0, 1], the pen origin (start of the baseline) at pixel
corner `origin` of `cov`, the ink box `(x0, y0, x1, y1)` and the font-metric box (pen start to
advance end, ascender to descender of every glyph at its size and position) relative to the
origin (y down). Text is aligned on the metric box, which does not depend on the glyphs' ink.
"""
struct TextSprite
    cov::Matrix{Float32}
    origin::NTuple{2,Int}
    ink::NTuple{4,Int}
    mbox::NTuple{4,Float64}
end

const EMPTY_TEXT = TextSprite(zeros(Float32, 0, 0), (0, 0), (0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0))

const GLYPH_CACHE = Dict{Tuple{String,UInt32,Int32,Int8},Tuple{Matrix{UInt8},Int,Int}}()
const TEXT_CACHE = Dict{Tuple{String,Float64},TextSprite}()
const TEXT_LOCK = ReentrantLock()
const TEXT_CACHE_MAX = 4096

"""LaTeX string of an overlay text: math mode unless the text has its own `\$` delimiters."""
tex_string(s::AbstractString) = occursin('$', s) ? String(s) : "\$" * s * "\$"

"""
Bitmap, left and top bearing of glyph `gid` of `font` at `size_px` pixels with the pen shifted
right by `q/4` pixels (light hinting).
"""
function glyph_bitmap(font, gid, size_px::Real, q::Integer)
    key = (getfield(font, :fontname), UInt32(gid), Int32(round(64size_px)), Int8(q))
    return lock(TEXT_LOCK) do
        haskey(GLYPH_CACHE, key) && return GLYPH_CACHE[key]
        GLYPH_CACHE[key] = @lock font.lock begin
            FreeType.FT_Set_Char_Size(font, 0, round(Clong, 64size_px), 72, 72)
            FreeType.FT_Set_Transform(font, C_NULL, Ref(FreeType.FT_Vector(Clong(16q), 0)))
            err = FreeType.FT_Load_Glyph(font, gid, FreeType.FT_LOAD_RENDER | FreeType.FT_LOAD_TARGET_LIGHT)
            FreeType.FT_Set_Transform(font, C_NULL, C_NULL)
            err == 0 || error("FreeType error $err for glyph $gid of $(getfield(font, :fontname))")
            slot = unsafe_load(unsafe_load(getfield(font, :ft_ptr)).glyph)
            bmp = slot.bitmap.width == 0 || slot.bitmap.rows == 0 ? zeros(UInt8, 0, 0) :
                  FreeTypeAbstraction.glyphbitmap(slot.bitmap)
            (bmp, Int(slot.bitmap_left), Int(slot.bitmap_top))
        end
    end
end

"""
    render_latex(str, fs) -> TextSprite

Lay out the LaTeX string `str` (`\$…\$` for math) with MathTeXEngine at a font size of `fs`
pixels and rasterise it (glyph pen positions to 1/4 pixel horizontally, whole pixels vertically).
"""
function render_latex(str::AbstractString, fs::Real)
    key = (String(str), Float64(fs))
    @lock TEXT_LOCK begin
        haskey(TEXT_CACHE, key) && return TEXT_CACHE[key]
        isempty(str) && return EMPTY_TEXT
        glyphs = Tuple{Matrix{UInt8},Int,Int}[]       # bitmap and its top-left pixel corner relative to the origin
        rects = NTuple{4,Float64}[]                   # rules (u0, v0, u1, v1) relative to the origin
        mx0, my0, mx1, my1 = Inf, Inf, -Inf, -Inf
        for (el, pos, scale) in MathTeXEngine.generate_tex_elements(str)
            px, py = fs * pos[1], -fs * pos[2]          # pen position, y down
            if el isa MathTeXEngine.TeXChar
                ix = floor(Int, px)
                q = round(Int, 4 * (px - ix))
                q == 4 && (ix += 1; q = 0)
                bmp, left, top = glyph_bitmap(el.font, el.glyph_id, scale * fs, q)
                isempty(bmp) || push!(glyphs, (bmp, ix + left, round(Int, py) - top))
                f = scale * fs
                adv = FreeTypeAbstraction.get_extent(el.font, el.glyph_id).advance[1]
                mx0 = min(mx0, px); mx1 = max(mx1, px + f * adv)
                my0 = min(my0, py - f * FreeTypeAbstraction.ascender(el.font))
                my1 = max(my1, py - f * FreeTypeAbstraction.descender(el.font))
            elseif el isa MathTeXEngine.HLine
                t = scale * fs * el.thickness
                push!(rects, (px, py - t / 2, px + scale * fs * el.width, py + t / 2))
            elseif el isa MathTeXEngine.VLine
                t = scale * fs * el.thickness
                push!(rects, (px - t / 2, py - scale * fs * el.height, px + t / 2, py))
            end
        end
        if isempty(glyphs) && isempty(rects)
            s = EMPTY_TEXT
        else
            x0 = minimum((g[2] for g in glyphs); init=typemax(Int)); y0 = minimum((g[3] for g in glyphs); init=typemax(Int))
            x1 = maximum((g[2] + size(g[1], 1) for g in glyphs); init=typemin(Int))
            y1 = maximum((g[3] + size(g[1], 2) for g in glyphs); init=typemin(Int))
            for r in rects
                x0 = min(x0, floor(Int, r[1])); y0 = min(y0, floor(Int, r[2]))
                x1 = max(x1, ceil(Int, r[3])); y1 = max(y1, ceil(Int, r[4]))
            end
            cv = Canvas(x1 - x0, y1 - y0)
            white = (1.0f0, 1.0f0, 1.0f0)
            for (bmp, gx, gy) in glyphs, j in axes(bmp, 2), i in axes(bmp, 1)
                a = bmp[i, j] / 255.0f0
                a > 0 && blend!(cv, gx - x0 + i, gy - y0 + j, white, a)
            end
            for r in rects
                fill_rect!(cv, r[1] - x0, r[2] - y0, r[3] - x0, r[4] - y0, white)
                mx0 = min(mx0, r[1]); my0 = min(my0, r[2]); mx1 = max(mx1, r[3]); my1 = max(my1, r[4])
            end
            s = TextSprite(cv.pm[:, :, 4], (-x0, -y0), (x0, y0, x1, y1), (mx0, my0, mx1, my1))
        end
        length(TEXT_CACHE) >= TEXT_CACHE_MAX && empty!(TEXT_CACHE)
        TEXT_CACHE[key] = s
        return s
    end
end

"""Ink box `(x0, y0, x1, y1)` of a text sprite drawn with its pen origin at pixel corner `(ox, oy)`."""
ink_box(s::TextSprite, ox::Integer, oy::Integer) = (ox + s.ink[1], oy + s.ink[2], ox + s.ink[3], oy + s.ink[4])

"""
Pen origin (whole pixels) that puts the box `box` of `s` (default: the metric box; `s.ink` for
static text that should sit a fixed distance from its ink) at anchor `(u, v)`: `halign` ∈ (:left,
:center, :right), `valign` ∈ (:top, :center, :bottom, :baseline).
"""
function text_origin(s::TextSprite, u::Real, v::Real, halign::Symbol, valign::Symbol; box=s.mbox)
    m = box
    ax = halign === :left ? m[1] : halign === :right ? m[3] : (m[1] + m[3]) / 2
    ay = valign === :top ? m[2] : valign === :bottom ? m[4] : valign === :center ? (m[2] + m[4]) / 2 : 0.0
    return round(Int, u - ax), round(Int, v - ay)
end

"""Text sprite rotated by 90° counter-clockwise (reading from bottom to top)."""
function rotate_ccw(s::TextSprite)
    w = size(s.cov, 1)
    rb(b) = (b[2], -b[3], b[4], -b[1])
    return TextSprite(reverse(permutedims(s.cov), dims=2), (s.origin[2], w - s.origin[1]), rb(s.ink), rb(s.mbox))
end

"""Draw a text sprite in colour `col` with its pen origin at pixel corner `(ox, oy)` of the canvas."""
function draw_text!(cv::Canvas, s::TextSprite, ox::Integer, oy::Integer, col::RGB32)
    dx = ox - s.origin[1]; dy = oy - s.origin[2]
    for j in axes(s.cov, 2), i in axes(s.cov, 1)
        a = s.cov[i, j]
        a > 0 && blend!(cv, dx + i, dy + j, col, a)
    end
    return cv
end

# ------------------------------------------------------------------------------------- ticks

const TICK_TOL = 1e-9

"""LaTeX of `m × 10ⁿ` (`10^{n}` for `m = 1`)."""
mantissa_latex(m::Integer, n::Integer) = m == 1 ? "10^{$n}" : "$m \\times 10^{$n}"

"""
LaTeX of a tick value `v` of a set with spacing `step`: plain decimals with the digits of the
step for 10⁻³ ≤ |v| < 10⁵, otherwise `m × 10ⁿ`.
"""
function number_latex(v::Real, step::Real)
    es = floor(Int, log10(abs(step)) + TICK_TOL)
    abs(v) <= 1e-9 * abs(step) && return Printf.format(Printf.Format("%.$(max(0, -es))f"), 0.0)
    e = floor(Int, log10(abs(v)) + TICK_TOL)
    if -3 <= e <= 4
        return Printf.format(Printf.Format("%.$(max(0, -es))f"), v)
    end
    m = Printf.format(Printf.Format("%.$(max(0, e - es))f"), v / exp10(e))
    return m == "1" ? "10^{$e}" : m == "-1" ? "-10^{$e}" : "$m \\times 10^{$e}"
end

"""LaTeX of a tick value of a log bar: `m × 10ⁿ` with up to three significant digits in `m` (`10^{n}` for m = 1)."""
function log_value_latex(v::Real)
    e = floor(Int, log10(v) + TICK_TOL)
    m = v / exp10(e)
    abs(m - round(m)) <= 1e-6 * m && return mantissa_latex(round(Int, m), e)
    ms = rstrip(rstrip(Printf.format(Printf.Format("%.2f"), m), '0'), '.')
    return "$ms \\times 10^{$e}"
end

"""Nice tick spacing (1, 2 or 5 × 10ᵏ) for about `target` intervals on `span`."""
function nice_step(span::Real, target::Real)
    raw = span / target
    p = exp10(floor(log10(raw)))
    m = raw / p
    return (m <= 1 + TICK_TOL ? 1 : m <= 2 + TICK_TOL ? 2 : m <= 5 + TICK_TOL ? 5 : 10) * p
end

"""Linear ticks on [lo, hi]: values, labels and minor values (at most `max_labels` labelled ticks)."""
function linear_ticks(lo::Real, hi::Real, max_labels::Integer; minor::Bool=true)
    hi > lo || return Float64[], String[], Float64[]
    step = nice_step(hi - lo, clamp(max_labels - 1, 1, 5))
    count(s) = floor(Int, hi / s + TICK_TOL) - ceil(Int, lo / s - TICK_TOL) + 1
    while count(step) > max(max_labels, 1)
        step = nice_step(step * 1.5, 1)
    end
    ks = ceil(Int, lo / step - TICK_TOL):floor(Int, hi / step + TICK_TOL)
    vals = [abs(k * step) <= 1e-9 * step ? 0.0 : k * step for k in ks]
    labels = [number_latex(v, step) for v in vals]
    mnr = Float64[]
    if minor
        mant = round(Int, step / exp10(floor(log10(step) + TICK_TOL)))
        sub = step / (mant == 2 ? 4 : 5)
        for k in ceil(Int, lo / sub - TICK_TOL):floor(Int, hi / sub + TICK_TOL)
            v = k * sub
            all(abs(v - M) > 1e-6 * step for M in vals) && push!(mnr, v)
        end
    end
    return vals, labels, mnr
end

"""Logarithmic ticks on the log10 range [lo, hi]: positions (log10 units), labels and minor positions."""
function log_ticks(lo::Real, hi::Real, max_labels::Integer; minor::Bool=true)
    inr(v) = lo - TICK_TOL <= v <= hi + TICK_TOL
    exps = floor(Int, lo):ceil(Int, hi)
    dec = [n for n in exps if inr(n)]
    if length(dec) >= 2
        step = cld(length(dec), max_labels)
        major = Float64[n for n in dec if mod(n, step) == 0]
        labels = [mantissa_latex(1, round(Int, n)) for n in major]
        mnr = step == 1 ? Float64[n + log10(m) for n in exps for m in 2:9 if inr(n + log10(m))] :
              Float64[n for n in dec if mod(n, step) != 0]
    else
        cand = sort([(n + log10(m), m, n) for n in exps for m in (1, 2, 5) if inr(n + log10(m))])
        if length(cand) >= 2
            major = Float64[c[1] for c in cand]
            labels = [mantissa_latex(c[2], c[3]) for c in cand]
            mnr = Float64[n + log10(m) for n in exps for m in (3, 4, 6, 7, 8, 9) if inr(n + log10(m))]
        else                                            # less than a factor 2.5: linear values
            v, labels, mv = linear_ticks(exp10(lo), exp10(hi), max_labels; minor)
            major = log10.(v)
            mnr = log10.(filter(>(0), mv))
        end
    end
    return major, labels, minor ? mnr : Float64[]
end

"""
    colorbar_ticks(lo, hi, scale, ticks; max_labels=8, minor=true) -> (major, labels, minor)

Ticks of a colour bar over the transformed range [lo, hi] of a colour field with `scale` `:log`
(log10 units), `:asinh` or `:linear`: positions in transformed units, LaTeX labels of the major
ticks, minor positions. `ticks` is `"auto"` or tick values in data units.
"""
function colorbar_ticks(lo::Real, hi::Real, scale::Symbol, ticks; max_labels::Integer=8, minor::Bool=true)
    (isfinite(lo) && isfinite(hi) && hi > lo) || return Float64[], String[], Float64[]
    fwd(v) = scale === :log ? log10(v) : scale === :asinh ? asinh(v) : Float64(v)
    if ticks isa AbstractVector
        vals = sort([Float64(v) for v in ticks if (scale !== :log || v > 0) && lo - TICK_TOL <= fwd(v) <= hi + TICK_TOL])
        # resolution of the given values: the largest power of ten dividing all of them (≥ 10⁻⁶)
        vmax = maximum(abs, vals; init=0.0)
        ks = (vmax > 0 ? floor(Int, log10(vmax) + TICK_TOL) : 0):-1:-6
        k = something(findfirst(k -> all(v -> abs(v / exp10(k) - round(v / exp10(k))) <= 1e-6 * max(1, abs(v / exp10(k))), vals), ks),
                      length(ks))
        res = exp10(ks[k])
        labels = scale === :log ? [log_value_latex(v) for v in vals] : [number_latex(v, res) for v in vals]
        mnr = scale === :log && minor ? last(log_ticks(lo, hi, typemax(Int); minor=true)) : Float64[]
        mnr = filter(m -> all(abs(m - fwd(v)) > 1e-6 for v in vals), mnr)
        return fwd.(vals), labels, mnr
    end
    scale === :log && return log_ticks(lo, hi, max_labels; minor)
    if scale === :asinh
        v, labels, mv = linear_ticks(sinh(lo), sinh(hi), max_labels; minor)
        return asinh.(v), labels, asinh.(mv)
    end
    return linear_ticks(lo, hi, max_labels; minor)
end

# ----------------------------------------------------------------------------------- sprites

"""
Premultiplied RGBA overlay `rgba[x, y, c]` (`c = 4`: alpha) whose pixel (1, 1) lies at written-image
pixel `(1, 1) .+ at`; `spans[y]` are the columns with non-zero alpha in row `y`.
"""
struct Sprite
    rgba::Array{UInt8,3}
    spans::Vector{UnitRange{Int}}
    at::NTuple{2,Int}
end

function Sprite(cv::Canvas, at::NTuple{2,Int})
    pm = cv.pm
    w, h = size(pm, 1), size(pm, 2)
    rgba = Array{UInt8}(undef, w, h, 4)
    @inbounds for c in 1:4, y in 1:h, x in 1:w
        rgba[x, y, c] = round(UInt8, 255 * clamp(pm[x, y, c], 0.0f0, 1.0f0))
    end
    spans = Vector{UnitRange{Int}}(undef, h)
    @inbounds for y in 1:h
        a = view(rgba, :, y, 4)
        x0 = findfirst(!iszero, a)
        spans[y] = isnothing(x0) ? (1:0) : (x0:findlast(!iszero, a))
    end
    return Sprite(rgba, spans, at)
end

"""
    composite!(img8, sprite; flip_y=false)

Premultiplied "over" of `sprite` onto the `xres × yres × 3` image: `out = o + round((255 − α)·f / 255)`
per channel in integer arithmetic (exact: 255 is odd, so there are no ties). Sprite rows are
written-image rows; with `flip_y` (the image is flipped when written) they go to the mirrored
rows of `img8`.
"""
function composite!(img8::AbstractArray{UInt8,3}, s::Sprite; flip_y::Bool=false)
    xres, yres = size(img8, 1), size(img8, 2)
    o = s.rgba
    dx, dy = s.at
    @inbounds for j in axes(o, 2)
        yw = dy + j
        1 <= yw <= yres || continue
        y = flip_y ? yres - yw + 1 : yw
        sp = s.spans[j]
        x0 = max(first(sp), 1 - dx); x1 = min(last(sp), xres - dx)
        for c in 1:3, x in x0:x1
            a = UInt32(o[x, j, 4])
            f = UInt32(img8[x+dx, y, c])
            img8[x+dx, y, c] = min(UInt32(255), UInt32(o[x, j, c]) + (f * (UInt32(255) - a) + UInt32(127)) ÷ UInt32(255)) % UInt8
        end
    end
    return img8
end

"""Whether pixel-corner point (u, v) lies inside the dome circle (the ellipse inscribed in the frame)."""
in_dome(u, v, xres, yres) = ((u - xres / 2) / (xres / 2))^2 + ((v - yres / 2) / (yres / 2))^2 <= 1

box_in_dome(b, xres, yres) = all(in_dome(u, v, xres, yres) for u in (b[1], b[3]), v in (b[2], b[4]))

boxes_overlap(a, b, gap) = !(a[3] + gap <= b[1] || b[3] + gap <= a[1] || a[4] + gap <= b[2] || b[4] + gap <= a[2])

const CORNERS = ("top_left", "top_right", "bottom_left", "bottom_right")

"""
Tick positions along a bar `bar = (bx0, by0, bx1, by1)` (pixels; `lo` at the left or bottom end),
pen origins and ink boxes of the tick labels on the `edge` side (`:top`, `:bottom`, `:left`,
`:right`, aligned on their metric boxes) and the pen origin of the legend on the other side
(aligned on its ink, 0.3 font sizes from the bar). With `frame = (xres, yres)` tick
labels are kept inside the frame.
"""
function bar_elements(bar::NTuple{4,Int}, vertical::Bool, edge::Symbol, lo::Real, span::Real, major, tsp, leg::TextSprite,
                      fs::Real, frame::Union{Nothing,NTuple{2,Int}})
    bx0, by0, bx1, by1 = bar
    L = vertical ? by1 - by0 : bx1 - bx0
    tpos = Float64[vertical ? by1 - (p - lo) / span * L : bx0 + (p - lo) / span * L for p in major]
    lab = Vector{Tuple{Int,Int,NTuple{4,Int}}}(undef, length(major))
    for k in eachindex(major, tsp)
        s = tsp[k]
        ox, oy = edge === :top ? text_origin(s, tpos[k], by0 - 0.25fs, :center, :bottom) :
                 edge === :bottom ? text_origin(s, tpos[k], by1 + 0.25fs, :center, :top) :
                 edge === :right ? text_origin(s, bx1 + 0.25fs, tpos[k], :left, :center) :
                 text_origin(s, bx0 - 0.25fs, tpos[k], :right, :center)
        if !isnothing(frame)
            ox = clamp(ox, -s.ink[1], frame[1] - s.ink[3])
            oy = clamp(oy, -s.ink[2], frame[2] - s.ink[4])
        end
        lab[k] = (ox, oy, ink_box(s, ox, oy))
    end
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    lego = edge === :top ? text_origin(leg, cx, by1 + 0.3fs, :center, :top; box=leg.ink) :
           edge === :bottom ? text_origin(leg, cx, by0 - 0.3fs, :center, :bottom; box=leg.ink) :
           edge === :right ? text_origin(leg, bx0 - 0.3fs, cy, :right, :center; box=leg.ink) :
           text_origin(leg, bx1 + 0.3fs, cy, :left, :center; box=leg.ink)
    return tpos, lab, lego
end

"""Element boxes of a colour bar: the bar with its frame (line width `lw`), tick labels, legend."""
function bar_boxes(bar, lw, lab, leg::TextSprite, lego)
    boxes = NTuple{4,Float64}[(bar[1] - lw, bar[2] - lw, bar[3] + lw, bar[4] + lw)]
    foreach(l -> push!(boxes, Float64.(l[3])), lab)
    isempty(leg.cov) || push!(boxes, Float64.(ink_box(leg, lego...)))
    return boxes
end

union_box(boxes) = (minimum(b[1] for b in boxes), minimum(b[2] for b in boxes), maximum(b[3] for b in boxes), maximum(b[4] for b in boxes))

"""
Bar rectangle `(bx0, by0, bx1, by1)` of length `L` and thickness `T` at `position`, `m` pixels
from the frame edges: horizontal bars have their tick-label band (1.45 font sizes) at `m` from
the top or bottom edge, vertical bars and the corner positions have their outermost element at
`m` from the edges; edge positions centre the bar along the edge. `inset` moves the bar towards
the frame centre.
"""
function place_bar(L::Int, T::Int, inset::Int, vertical::Bool, edge::Symbol, position::AbstractString, m::Real, fs::Real,
                   lw::Real, lo::Real, span::Real, major, tsp, leg::TextSprite, xres::Int, yres::Int)
    corner = position in CORNERS
    if vertical
        b = (0, 0, T, L)
        _, lab, lego = bar_elements(b, true, edge, lo, span, major, tsp, leg, fs, nothing)
        bb = union_box(bar_boxes(b, lw, lab, leg, lego))
        bx0 = edge === :right ? floor(Int, xres - m - bb[3]) : ceil(Int, m - bb[1])
        by0 = !corner ? (yres - L) ÷ 2 : startswith(position, "top") ? ceil(Int, m - bb[2]) : floor(Int, yres - m - bb[4])
        bar = (bx0, by0, bx0 + T, by0 + L)
    else
        by0 = edge === :top ? round(Int, m + 1.45fs) : yres - round(Int, m + 1.45fs) - T
        bx0 = (xres - L) ÷ 2
        if corner
            b = (0, by0, L, by0 + T)
            _, lab, lego = bar_elements(b, false, edge, lo, span, major, tsp, leg, fs, nothing)
            bb = union_box(bar_boxes(b, lw, lab, leg, lego))
            bx0 = endswith(position, "left") ? ceil(Int, m - bb[1]) : floor(Int, xres - m - bb[3])
        end
        bar = (bx0, by0, bx0 + L, by0 + T)
    end
    sx = endswith(position, "left") ? inset : endswith(position, "right") ? -inset : 0
    sy = startswith(position, "top") ? inset : startswith(position, "bottom") ? -inset : 0
    return (bar[1] + sx, bar[2] + sy, bar[3] + sx, bar[4] + sy)
end

"""
    colorbar_sprite(xres, yres, fs, col, cb, sp, lo, hi; dome=false) -> (sprite, box)

Colour bar of species `sp` (`SpeciesSpec`) over its transformed colour range [lo, hi], laid out by
`cb` (`ColorbarOverlaySpec`) for an `xres × yres` frame with font size `fs` pixels and colour
`col`: gradient of the species' colour map, frame, ticks, LaTeX tick labels on the side facing
the nearest frame edge and the legend on the other side (rotated for vertical bars). On dome
masters the bar is shortened (edge positions) or moved inwards (corners) until it lies inside
the circle. `box` is the written-image pixel-corner box covered by the sprite.
"""
function colorbar_sprite(xres::Int, yres::Int, fs::Real, col::RGB32, cb::ColorbarOverlaySpec, sp::SpeciesSpec,
                         lo::Real, hi::Real; dome::Bool=false)
    scale = sp.color.log || sp.colorbar.scale == "log10" ? :log : sp.color.asinh ? :asinh : :linear
    major, labels, minor = colorbar_ticks(lo, hi, scale, sp.colorbar.ticks; max_labels=cb.max_labels, minor=cb.minor_ticks)
    tsp = [render_latex(tex_string(l), fs) for l in labels]
    vertical = cb.orientation == "vertical"
    leg = render_latex(isempty(sp.colorbar.label) ? "" : tex_string(sp.colorbar.label), fs)
    vertical && (leg = rotate_ccw(leg))
    pos = cb.position
    edge = vertical ? (endswith(pos, "left") ? :left : :right) : (startswith(pos, "top") ? :top : :bottom)
    lw = max(1.0, fs / 18)
    T = max(1, round(Int, cb.thickness * fs))
    m = cb.margin * fs
    span = hi > lo ? hi - lo : 1.0
    Lreq = round(Int, cb.length * (vertical ? yres : xres))
    bar = place_bar(Lreq, T, 0, vertical, edge, pos, m, fs, lw, lo, span, major, tsp, leg, xres, yres)
    if dome
        insets = pos in CORNERS ? (0:max(1, round(Int, fs / 4)):(min(xres, yres) ÷ 2)) : (0:0)
        found = false
        for k in 0:200
            L = floor(Int, Lreq * 0.97^k)
            L < 4fs && break
            for inset in insets
                bar = place_bar(L, T, inset, vertical, edge, pos, m, fs, lw, lo, span, major, tsp, leg, xres, yres)
                _, lab, lego = bar_elements(bar, vertical, edge, lo, span, major, tsp, leg, fs, (xres, yres))
                found = all(b -> box_in_dome(b, xres, yres), bar_boxes(bar, lw, lab, leg, lego))
                found && break
            end
            found && break
        end
    end
    bx0, by0, bx1, by1 = bar
    L = vertical ? by1 - by0 : bx1 - bx0
    _, lab, lego = bar_elements(bar, vertical, edge, lo, span, major, tsp, leg, fs, (xres, yres))
    # labels that would collide with a kept label are dropped (decades and earlier ticks first)
    order = sortperm(collect(eachindex(labels)); by=i -> (occursin("\\times", labels[i]) ? 1 : 0, i))
    keep = falses(length(labels))
    for i in order
        ok = true
        for k in eachindex(lab)
            keep[k] && boxes_overlap(lab[i][3], lab[k][3], 0.4fs) && (ok = false)
        end
        keep[i] = ok
    end
    bb = union_box(bar_boxes(bar, lw, lab, leg, lego))
    cx0 = clamp(floor(Int, bb[1]) - 1, 0, xres); cy0 = clamp(floor(Int, bb[2]) - 1, 0, yres)
    cx1 = clamp(ceil(Int, bb[3]) + 1, 0, xres); cy1 = clamp(ceil(Int, bb[4]) + 1, 0, yres)
    cv = Canvas(cx1 - cx0, cy1 - cy0)
    cm = get_colormap(sp.colormap; reverse=sp.colormap_reverse)
    if vertical                                                 # gradient, linear in the transformed value
        for j in by0+1:by1
            fill_rect!(cv, bx0 - cx0, j - 1 - cy0, bx1 - cx0, j - cy0, colormap_rgb(cm, (by1 - j + 0.5) / L))
        end
    else
        for i in bx0+1:bx1
            fill_rect!(cv, i - 1 - cx0, by0 - cy0, i - cx0, by1 - cy0, colormap_rgb(cm, (i - 0.5 - bx0) / L))
        end
    end
    for (ps, len, w) in ((minor, 0.25fs, 0.8lw), (major, 0.45fs, lw)), p in ps   # ticks from the label side
        t = (p - lo) / span * L
        if vertical
            yp = by1 - t
            xa, xb = edge === :right ? (bx1 - len, bx1) : (bx0, bx0 + len)
            fill_rect!(cv, xa - cx0, yp - w / 2 - cy0, xb - cx0, yp + w / 2 - cy0, col)
        else
            xp = bx0 + t
            ya, yb = edge === :top ? (by0, by0 + len) : (by1 - len, by1)
            fill_rect!(cv, xp - w / 2 - cx0, ya - cy0, xp + w / 2 - cx0, yb - cy0, col)
        end
    end
    for (u0, w0, u1, w1) in ((bx0, by0, bx1, by0), (bx0, by1, bx1, by1), (bx0, by0, bx0, by1), (bx1, by0, bx1, by1))
        fill_rect!(cv, u0 - lw / 2 - cx0, w0 - lw / 2 - cy0, u1 + lw / 2 - cx0, w1 + lw / 2 - cy0, col)   # frame centred on the bar edges
    end
    for i in eachindex(tsp)
        keep[i] && draw_text!(cv, tsp[i], lab[i][1] - cx0, lab[i][2] - cy0, col)
    end
    isempty(leg.cov) || draw_text!(cv, leg, lego[1] - cx0, lego[2] - cy0, col)
    return Sprite(cv, (cx0, cy0)), (cx0, cy0, cx1, cy1)
end

"""
    stamp_sprite(text, xres, yres, fs, col, position; dome=false, avoid=nothing) -> Sprite

Text `text` (LaTeX) at `position` of the frame with its metric box 0.6 font sizes from the
edges. A stamp that would overlap the box `avoid` (a colour bar) moves vertically past it. On
dome masters the text is moved inwards into the circle.
"""
function stamp_sprite(text::AbstractString, xres::Int, yres::Int, fs::Real, col::RGB32, position::AbstractString;
                      dome::Bool=false, avoid::Union{Nothing,NTuple{4,Int}}=nothing)
    s = render_latex(tex_string(text), fs)
    m = 0.6fs
    bottom = startswith(position, "bottom")
    h = endswith(position, "left") ? :left : endswith(position, "right") ? :right : :center
    u = h === :left ? m : h === :right ? xres - m : xres / 2
    ox, oy = text_origin(s, u, bottom ? yres - m : m, h, bottom ? :bottom : :top)
    if !isnothing(avoid) && boxes_overlap(ink_box(s, ox, oy), avoid, 0.3fs)
        oy = bottom ? text_origin(s, u, avoid[2] - m, h, :bottom)[2] : text_origin(s, u, avoid[4] + m, h, :top)[2]
    end
    if dome
        b = ink_box(s, ox, oy)
        if h !== :center
            # horizontal chord of the circle at the box row farthest from the centre
            vf = bottom ? b[4] : b[2]
            hc = sqrt(max(0.0, 1 - ((vf - yres / 2) / (yres / 2))^2)) * xres / 2
            ox = h === :left ? max(ox, ceil(Int, xres / 2 - hc + m) - s.ink[1]) : min(ox, floor(Int, xres / 2 + hc - m) - s.ink[3])
        end
        while !box_in_dome(ink_box(s, ox, oy), xres, yres) && 0 < oy < yres
            oy += bottom ? -1 : 1
        end
    end
    b = ink_box(s, ox, oy)
    cv = Canvas(b[3] - b[1], b[4] - b[2])
    draw_text!(cv, s, ox - b[1], oy - b[2], col)
    return Sprite(cv, (b[1], b[2]))
end

# ------------------------------------------------------------------------ curved dome overlay
# Dome masters are azimuthal-equidistant (zenith angle θ = ρ·π/2 at radius ρ of the inscribed
# circle). The overlay is laid out in a flat panel with one panel pixel per radial master pixel,
# and each sprite is wrapped onto the dome around its centre with δ radians per pixel along and
# across its centre row: path "great_circle" puts the centre row on the great circle through the
# sprite centre along the circle of constant θ, the other rows on circles parallel to it; path
# "elevation" puts the rows on circles of constant θ and the columns on meridians.

"""
Overlay panel of a dome master: master radius `R` and radians per radial pixel `δ`, panel size
`w × h` and font size `fs` in pixels, elevation of the panel's bottom edge above the rim and
azimuth of its centre (radians), and whether sprites follow great circles.
"""
struct DomePanel
    R::Float64
    δ::Float64
    w::Int
    h::Int
    fs::Float64
    elev::Float64
    φ0::Float64
    great_circle::Bool
end

function DomePanel(o::OverlaySpec, res::Int)
    d = o.dome
    R = res / 2
    δ = (π / 2) / R
    fs = d.font_size > 0 ? max(1.0, round(deg2rad(d.font_size) / δ)) : overlay_font_px(o, res)
    return DomePanel(R, δ, round(Int, deg2rad(d.width) / δ), round(Int, deg2rad(d.height) / δ), fs,
                     deg2rad(d.elevation), deg2rad(d.azimuth), d.path == "great_circle")
end

"""
Zenith angle (radians, π/2 on the rim) and azimuth (radians from the bottom of the master,
positive towards its right) of pixel-corner point (u, v) of a dome master of radius `R` pixels.
"""
function dome_angles(u, v, R)
    dx, dy = u - R, v - R
    return hypot(dx, dy) / R * (π / 2), atan(dx, dy)
end

"""Pixel-corner point (u, v) of a dome master of radius `R` pixels at zenith angle θ and azimuth φ."""
function dome_point(θ, φ, R)
    r = θ / (π / 2) * R
    s, c = sincos(φ)
    return R + r * s, R + r * c
end

"""
    wrap_sprite(s, θc, φc, δ, R; great_circle=false) -> Sprite

Flat sprite `s` wrapped onto a dome master of radius `R` pixels with its centre at zenith angle
`θc` and azimuth `φc` and `δ` radians on the dome per sprite pixel along and across its centre row
(row index growing towards the rim, column index with the azimuth). By default the rows lie on
circles of constant zenith angle and the columns on meridians. With `great_circle` the centre row
lies on the great circle through the centre that touches the circle of constant zenith angle there,
the other rows on circles parallel to it, the columns on great circles crossing it at right angles.
Premultiplied bilinear sampling; pixels whose centres lie outside the circle stay empty.
"""
function wrap_sprite(s::Sprite, θc::Real, φc::Real, δ::Real, R::Real; great_circle::Bool=false)
    src = s.rgba
    w, h = size(src, 1), size(src, 2)
    st, ct = sincos(θc); sp, cp = sincos(φc)
    # unit vectors along (master right, master bottom, zenith): centre, along the row, towards the rim
    C = (st * sp, st * cp, ct)
    E = (cp, -sp, 0.0)
    S = (ct * sp, ct * cp, -st)
    dot3(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    function to_dome(a, b)                                      # sprite pixel-corner point → (θ, φ)
        great_circle || return θc + (b - h / 2) * δ, φc + (a - w / 2) * δ / st
        sσ, cσ = sincos((a - w / 2) * δ); sτ, cτ = sincos((b - h / 2) * δ)
        D = cτ .* (cσ .* C .+ sσ .* E) .+ sτ .* S
        return acos(clamp(D[3], -1.0, 1.0)), atan(D[1], D[2])
    end
    function to_sprite(θ, φ)                                    # (θ, φ) → sprite pixel-corner point
        great_circle || return w / 2 + rem2pi(φ - φc, RoundNearest) * st / δ, h / 2 + (θ - θc) / δ
        sθ, cθ = sincos(θ); sφ, cφ = sincos(φ)
        D = (sθ * sφ, sθ * cφ, cθ)
        return w / 2 + atan(dot3(D, E), dot3(D, C)) / δ, h / 2 + asin(clamp(dot3(D, S), -1.0, 1.0)) / δ
    end
    edge = vcat([dome_point(to_dome(a, b)..., R) for a in range(0, w; length=513) for b in (0, h)],
                [dome_point(to_dome(a, b)..., R) for a in (0, w) for b in range(0, h; length=65)])
    n = round(Int, 2R)
    i0 = clamp(floor(Int, minimum(first, edge)) - 2, 0, n); i1 = clamp(ceil(Int, maximum(first, edge)) + 2, 0, n)
    j0 = clamp(floor(Int, minimum(last, edge)) - 2, 0, n); j1 = clamp(ceil(Int, maximum(last, edge)) + 2, 0, n)
    cv = Canvas(i1 - i0, j1 - j0)
    pm = cv.pm
    tap(c, k, l) = (1 <= k <= w && 1 <= l <= h) ? Float32(src[k, l, c]) : 0.0f0
    @inbounds for j in axes(pm, 2), i in axes(pm, 1)
        t, f = dome_angles(i0 + i - 0.5, j0 + j - 0.5, R)
        t <= π / 2 || continue
        x, y = to_sprite(t, f) .+ 0.5                           # sprite index coordinates (pixel k centred at k)
        (0 < x < w + 1 && 0 < y < h + 1) || continue
        k, l = floor(Int, x), floor(Int, y)
        wx, wy = Float32(x - k), Float32(y - l)
        for c in 1:4
            pm[i, j, c] = ((1 - wx) * (1 - wy) * tap(c, k, l) + wx * (1 - wy) * tap(c, k + 1, l) +
                           (1 - wx) * wy * tap(c, k, l + 1) + wx * wy * tap(c, k + 1, l + 1)) / 255.0f0
        end
    end
    return Sprite(cv, (i0, j0))
end

"""Sprite `s` of the flat panel `g` wrapped onto the dome master at its place in the panel."""
function place_on_dome(s::Sprite, g::DomePanel)
    w, h = size(s.rgba, 1), size(s.rgba, 2)
    θc = π / 2 - g.elev - (g.h - (s.at[2] + h / 2)) * g.δ        # panel row of the sprite centre
    θc - h / 2 * g.δ > 0 ||
        throw(ArgumentError("overlay element reaches beyond the zenith of the dome: reduce the font size or output.overlay.dome.elevation"))
    φc = g.φ0 + (s.at[1] + w / 2 - g.w / 2) * g.δ / sin(θc)      # arc length along the circle through it
    w * g.δ / sin(θc) <= 2π ||
        throw(ArgumentError("overlay element of $(round(rad2deg(w * g.δ); digits=1))° is longer than its circle on the dome " *
                            "($(round(rad2deg(2π * sin(θc)); digits=1))°): reduce output.overlay.colorbar.length or the font size"))
    return wrap_sprite(s, θc, φc, g.δ, g.R; g.great_circle)
end

# --------------------------------------------------------------------------------- time stamp

"""Whether a snapshot header is cosmological: Ω_m, h > 0 and time = 1/(1+z) ≤ 1."""
is_cosmological(m::SnapshotMeta) = m.omega_m > 0 && m.h0 > 0 && 0 < m.time <= 1 + 1e-6 && abs(m.time * (1 + m.redshift) - 1) <= 1e-4

"""Value of the time stamp of a frame (in `tm.unit`, offset added)."""
function stamp_value(tm::TimeOverlaySpec, meta::SnapshotMeta, units::UnitsSpec)
    q = tm.quantity
    v = if q == "redshift"
        meta.redshift
    elseif q == "scale_factor"
        meta.time
    elseif q == "age"
        is_cosmological(meta) ||
            throw(ArgumentError("output.overlay.time.quantity = \"age\" needs a cosmological snapshot (time = 1/(1+z)); " *
                                "use quantity = \"time\" (time $(meta.time), redshift $(meta.redshift))"))
        age = Cosmology.Unitful.ustrip(Cosmology.age(Cosmology.s, snapshot_cosmology(meta), meta.redshift))
        age / TIME_UNITS[isempty(tm.unit) ? "Gyr" : tm.unit]
    else
        isempty(tm.unit) ? meta.time : meta.time * units.l_unit / units.v_unit / TIME_UNITS[tm.unit]
    end
    return v + tm.offset
end

"""LaTeX of the time stamp of a frame: prefix, formatted value and upright unit."""
function stamp_text(tm::TimeOverlaySpec, meta::SnapshotMeta, units::UnitsSpec)
    num = Printf.format(Printf.Format(tm.format), stamp_value(tm, meta, units))
    q = tm.quantity
    unit = q == "age" && isempty(tm.unit) ? "Gyr" : tm.unit
    u = isempty(unit) ? "" : "\\;\\mathrm{$unit}"
    pre = something(tm.prefix, q in ("age", "time") ? "t = " : q == "redshift" ? "z = " : "a = ")
    return occursin('$', pre) ? pre * "\$" * num * u * "\$" : "\$" * pre * num * u * "\$"
end

# ------------------------------------------------------------------------------------ frames

"""Overlay sprites of earlier frames (colour bars by geometry and range, stamps by text)."""
mutable struct OverlayCache
    bars::Dict{Any,Any}
    stamps::Dict{Any,Sprite}
    built::Int                      # sprites rasterised so far
end
OverlayCache() = OverlayCache(Dict{Any,Any}(), Dict{Any,Sprite}(), 0)

"""Font size in pixels: `font_size` × frame height, or `font_size` pixels if ≥ 1."""
overlay_font_px(o::OverlaySpec, yres::Integer) = o.font_size >= 1 ? round(o.font_size) : max(1.0, round(o.font_size * yres))

function overlay_rgb(o::OverlaySpec)
    c = RGB{Float64}(Colors.color(parse(Colorant, o.color)))
    return (Float32(red(c)), Float32(green(c)), Float32(blue(c)))
end

"""
    draw_overlay!(img8, cache, cfg, ranges, meta) -> img8

Draw the overlay of `cfg.output.overlay` into the post-processed frame `img8` (`xres × yres × 3`):
the colour bar over the species' final colour range (`ranges`, transformed units) and the time
stamp of the frame's snapshot header `meta`. On dome masters with `output.overlay.dome.curved`
both are laid out in the dome panel and wrapped onto the dome. Box (cube-face) frames are left
unchanged.
"""
function draw_overlay!(img8::AbstractArray{UInt8,3}, cache::OverlayCache, cfg::Config,
                       ranges::Union{Nothing,Vector{SpeciesRanges}}, meta::Union{Nothing,SnapshotMeta})
    o = cfg.output.overlay
    (isnothing(o) || cfg.camera.box) && return img8
    curved = cfg.camera.projection == "dome" && o.dome.curved
    curved && return draw_dome_overlay!(img8, cache, cfg, ranges, meta)
    xres, yres = size(img8, 1), size(img8, 2)
    fs = overlay_font_px(o, yres)
    col = overlay_rgb(o)
    dome = cfg.camera.projection == "dome"
    flip = cfg.output.flip_y
    bar_box = nothing
    cb = o.colorbar
    if !isnothing(cb) && !isnothing(ranges)
        t = colorbar_species(cfg)
        sp = cfg.species[t]
        r = ranges[t].color
        lo, hi = Float64(r.min), Float64(r.max)
        if isfinite(lo) && isfinite(hi) && hi >= lo
            key = (xres, yres, fs, col, dome, cb.orientation, cb.position, cb.length, cb.thickness, cb.margin, cb.max_labels,
                   cb.minor_ticks, sp.colorbar.label, sp.colorbar.scale, sp.colorbar.ticks isa String ? sp.colorbar.ticks : Tuple(sp.colorbar.ticks),
                   sp.colormap, sp.colormap_reverse, sp.color.log, sp.color.asinh, round(lo; digits=4), round(hi; digits=4))
            bar, bar_box = get!(cache.bars, key) do
                length(cache.bars) >= 32 && empty!(cache.bars)
                cache.built += 1
                colorbar_sprite(xres, yres, fs, col, cb, sp, lo, hi; dome)
            end
            composite!(img8, bar; flip_y=flip)
        end
    end
    tm = o.time
    if !isnothing(tm) && !isnothing(meta)
        text = stamp_text(tm, meta, cfg.input.units)
        key = (text, xres, yres, fs, col, tm.position, dome, bar_box)
        st = get!(cache.stamps, key) do
            length(cache.stamps) >= 512 && empty!(cache.stamps)
            cache.built += 1
            stamp_sprite(text, xres, yres, fs, col, tm.position; dome, avoid=bar_box)
        end
        composite!(img8, st; flip_y=flip)
    end
    return img8
end

"""
    draw_dome_overlay!(img8, cache, cfg, ranges, meta) -> img8

Curved overlay of a dome master (see `draw_overlay!`): colour bar and time stamp laid out in the
flat panel of `output.overlay.dome` and wrapped onto the dome. Fewer sprites are cached than for
flat frames: a wrapped sprite of a large master holds megabytes.
"""
function draw_dome_overlay!(img8::AbstractArray{UInt8,3}, cache::OverlayCache, cfg::Config,
                            ranges::Union{Nothing,Vector{SpeciesRanges}}, meta::Union{Nothing,SnapshotMeta})
    o = cfg.output.overlay
    xres, yres = size(img8, 1), size(img8, 2)
    xres == yres || throw(ArgumentError("the dome overlay needs a square master, got $xres × $yres"))
    g = DomePanel(o, xres)
    col = overlay_rgb(o)
    flip = cfg.output.flip_y
    bar_box = nothing                                       # panel box of the colour bar
    cb = o.colorbar
    if !isnothing(cb) && !isnothing(ranges)
        t = colorbar_species(cfg)
        sp = cfg.species[t]
        r = ranges[t].color
        lo, hi = Float64(r.min), Float64(r.max)
        if isfinite(lo) && isfinite(hi) && hi >= lo
            key = (:dome, g, col, cb.orientation, cb.position, cb.length, cb.thickness, cb.margin, cb.max_labels,
                   cb.minor_ticks, sp.colorbar.label, sp.colorbar.scale, sp.colorbar.ticks isa String ? sp.colorbar.ticks : Tuple(sp.colorbar.ticks),
                   sp.colormap, sp.colormap_reverse, sp.color.log, sp.color.asinh, round(lo; digits=4), round(hi; digits=4))
            bar, bar_box = get!(cache.bars, key) do
                length(cache.bars) >= 8 && empty!(cache.bars)
                cache.built += 1
                s, box = colorbar_sprite(g.w, g.h, g.fs, col, cb, sp, lo, hi)
                (place_on_dome(s, g), box)
            end
            composite!(img8, bar; flip_y=flip)
        end
    end
    tm = o.time
    if !isnothing(tm) && !isnothing(meta)
        text = stamp_text(tm, meta, cfg.input.units)
        key = (:dome, text, g, col, tm.position, bar_box)
        st = get!(cache.stamps, key) do
            length(cache.stamps) >= 16 && empty!(cache.stamps)
            cache.built += 1
            place_on_dome(stamp_sprite(text, g.w, g.h, g.fs, col, tm.position; avoid=bar_box), g)
        end
        composite!(img8, st; flip_y=flip)
    end
    return img8
end

# Compile the overlay path into the package image (the first overlay of a session would otherwise
# spend seconds compiling MathTeXEngine's layout); caches filled here are emptied again.
@setup_workload begin
    raw = Dict{String,Any}(
        "input" => Dict{String,Any}("format" => "none"),
        "species" => [Dict{String,Any}("colormap" => "OldSplotch", "color" => Dict{String,Any}("log" => true),
                                       "colorbar" => Dict{String,Any}("label" => "T\\;[\\mathrm{K}]"))],
        "camera" => Dict{String,Any}("lookat" => [0.0, 0.0, 0.0], "position" => [0.0, -1.0, 0.0]),
        "output" => Dict{String,Any}("file" => "x", "xres" => 320, "yres" => 180,
                                     "overlay" => Dict{String,Any}("colorbar" => Dict{String,Any}(),
                                                                   "time" => Dict{String,Any}("unit" => "Myr", "format" => "%.1f"))))
    @compile_workload begin
        img = zeros(UInt8, 320, 180, 3)
        meta = SnapshotMeta(0.5, 1.0, 1.0, 0.3, 0.7, 0.7)
        cfg = config_from_dict(raw)
        for (lo, hi) in ((1.7f0, 7.5f0), (2.5f0, 3.4f0))
            r = [SpeciesRanges(FieldRange(lo, hi), FieldRange(), FieldRange(), FieldRange())]
            draw_overlay!(img, OverlayCache(), cfg, r, meta)
        end
        spl = SpeciesSpec(colormap="viridis", color=FieldSpec(), colorbar=ColorbarLabelSpec(label="\\mathcal{M}"))
        cbv = ColorbarOverlaySpec(orientation="vertical", position="bottom_right")
        bar, box = colorbar_sprite(320, 180, 12.0, (1.0f0, 1.0f0, 1.0f0), cbv, spl, 0.0, 3.0)
        composite!(img, bar; flip_y=true)
        composite!(img, stamp_sprite("\$z = 1.0\$", 320, 180, 12.0, (1.0f0, 1.0f0, 1.0f0), "top_right"; avoid=box))
        g = DomePanel(OverlaySpec(), 256)
        dimg = zeros(UInt8, 256, 256, 3)
        composite!(dimg, place_on_dome(stamp_sprite("\$z = 1.0\$", g.w, g.h, 12.0, (1.0f0, 1.0f0, 1.0f0), "bottom"), g))
        empty!(GLYPH_CACHE); empty!(TEXT_CACHE)
    end
end
