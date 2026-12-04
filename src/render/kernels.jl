# KernelAbstractions kernels of the tile-binned splat renderer. All arithmetic is Float32.
# Pixel (x, y) has its centre at integer coordinates x = 0 … xres-1, y = 0 … yres-1; images are
# `xres × yres × 3` arrays.

"""View-dependent constants of one frame (see `frame_geometry`)."""
struct FrameGeom
    xres::Int32
    yres::Int32
    perspective::Bool
    r11::Float32; r12::Float32; r13::Float32
    r21::Float32; r22::Float32; r23::Float32
    r31::Float32; r32::Float32; r33::Float32
    lx_hi::Float32; ly_hi::Float32; lz_hi::Float32      # lookat, split into hi + lo parts
    lx_lo::Float32; ly_lo::Float32; lz_lo::Float32
    cx::Float32; cy::Float32; cz::Float32               # camera position - lookat
    periodic::Bool
    box::Float32
    res2::Float32
    ycorr::Float32
    xshift::Float32
    yshift::Float32
    xfac::Float32
    fovfct::Float32
    zmin::Float32
    zmax::Float32
    minrad::Float32
    tile::Int32
    ntx::Int32
    nty::Int32
    rcorr_power::Int32          # emission × (r/r_min-corrected)^power: 1 classic, 2 angular renderers
    aniso::Bool                 # elliptical splats (radial semi-axis r/cos α) for cube-map faces
    skipflag::Bool              # particles with a non-zero skip flag are not drawn (drawn directly on dome masters)
end

@inline function split32(v::Float64)
    hi = Float32(v)
    return hi, Float32(v - Float64(hi))
end

"""
    frame_geometry(campos, lookat, sky, center; xres, yres, fov, perspective, zmin, zmax,
                   minrad, periodic, boxsize, tile) -> FrameGeom

Camera frame of C++ Splotch: `ẑ = normalize(center − lookat)`, `x̂ = normalize(sky × ẑ)`,
`ŷ = ẑ × x̂`; camera coordinates `[x̂; ŷ; ẑ] · (v − campos)`; horizontal field of view `fov`.
"""
function frame_geometry(campos, lookat, sky, center; xres::Integer, yres::Integer, fov::Real,
                        perspective::Bool=true, zmin::Real=0.0, zmax::Real=1e23, minrad::Real=1.0,
                        periodic::Bool=true, boxsize::Real=0.0, tile::Integer=16, rcorr_power::Integer=1,
                        aniso::Bool=false, skipflag::Bool=false)
    campos = SVector{3,Float64}(campos); lookat = SVector{3,Float64}(lookat)
    sky = SVector{3,Float64}(sky); center = SVector{3,Float64}(center)
    zax = normalize(center - lookat)
    xc = cross(sky, zax)
    norm(xc) > 0 || throw(ArgumentError("sky vector is parallel to the view direction"))
    xax = normalize(xc)
    yax = cross(zax, xax)
    R = vcat(xax', yax', zax')
    tcpos = R * (center - campos)
    res2 = 0.5 * xres
    fovfct = tan(deg2rad(fov) / 2)
    dist = norm(center - lookat)
    xfac = res2 / (fovfct * dist)
    lh = split32.(lookat)
    cl = campos - lookat
    ntx = cld(xres, tile); nty = cld(yres, tile)
    return FrameGeom(Int32(xres), Int32(yres), perspective,
                     R[1, 1], R[1, 2], R[1, 3], R[2, 1], R[2, 2], R[2, 3], R[3, 1], R[3, 2], R[3, 3],
                     lh[1][1], lh[2][1], lh[3][1], lh[1][2], lh[2][2], lh[3][2],
                     cl[1], cl[2], cl[3], periodic && boxsize > 0, boxsize, res2, 0.5 * (yres - xres),
                     -xfac * tcpos[1], -xfac * tcpos[2], xfac, fovfct, max(0.0, zmin), zmax, minrad,
                     Int32(tile), Int32(ntx), Int32(nty), Int32(rcorr_power), aniso, skipflag)
end

@inline function wrap1(d::Float32, box::Float32, half::Float32)
    d > half && (d -= box)
    d < -half && (d += box)
    return d
end

"""
Project particles: periodic wrap around `lookat`, camera transform, z cuts (and the skip flags
with `g.skipflag`), perspective or orthographic mapping, minimum radius correction and view factor
on emission/absorption. Writes
pixel position, splat radius, view-scaled colours, the sort key and the number of covered tiles
(0 for particles that are cut or miss the image).
"""
@kernel function project_kernel!(px, py, rad, oer, oeg, oeb, oar, oag, oab, key, ntile, ca, ux, uy,
                                 @Const(x), @Const(y), @Const(z), @Const(r),
                                 @Const(er), @Const(eg), @Const(eb),
                                 @Const(ar), @Const(ag), @Const(ab), @Const(abias), @Const(skip),
                                 g::FrameGeom, sortmode::Int32, indep::Bool, gray::Float32)
    i = @index(Global)
    @inbounds begin
        half = 0.5f0 * g.box
        dx = (x[i] - g.lx_hi) - g.lx_lo
        dy = (y[i] - g.ly_hi) - g.ly_lo
        dz = (z[i] - g.lz_hi) - g.lz_lo
        if g.periodic
            dx = wrap1(dx, g.box, half); dy = wrap1(dy, g.box, half); dz = wrap1(dz, g.box, half)
        end
        vx = dx - g.cx; vy = dy - g.cy; vz = dz - g.cz
        xc = g.r11 * vx + g.r12 * vy + g.r13 * vz
        yc = g.r21 * vx + g.r22 * vy + g.r23 * vz
        zc = g.r31 * vx + g.r32 * vy + g.r33 * vz
        rw = r[i]
        active = (-zc > g.zmin) & (-zc < g.zmax) & (rw > 0.0f0)
        g.skipflag && (active &= skip[i] == 0x00)
        xfac2 = g.perspective ? -g.res2 / (g.fovfct * zc) : g.xfac
        ppx = g.perspective ? g.res2 + g.xshift + xc * xfac2 : g.res2 + xc * xfac2
        ppy = g.perspective ? g.res2 + g.yshift + g.ycorr + yc * xfac2 : g.res2 + g.ycorr + yc * xfac2
        rp = 2.0f0 * rw * xfac2
        rnew = sqrt(rp * rp + g.minrad * g.minrad)
        f = rnew > 0.0f0 ? rp / rnew : 0.0f0
        g.rcorr_power == Int32(2) && (f *= f)
        active &= isfinite(ppx) & isfinite(ppy) & isfinite(rnew) & (rnew > 0.0f0)
        R = RFAC * rnew
        if g.aniso
            # perspective projection of a sphere: radial semi-axis r/cos α (α: angle to the view axis)
            dd = sqrt(xc * xc + yc * yc + zc * zc)
            # directions resampled from a cube face lie within 55° of its axis; particles farther off
            # only reach the face with their wings, so the stretch is capped at 2
            c = dd > 0.0f0 ? -zc / dd : 1.0f0
            c = max(c, 0.5f0)
            rr = sqrt(xc * xc + yc * yc)
            ca[i] = c
            ux[i] = rr > 0.0f0 ? xc / rr : 1.0f0
            uy[i] = rr > 0.0f0 ? yc / rr : 0.0f0
            R /= c
        end
        # pixel range covered (pixel centres at integers), clipped to the image
        xlo = max(0.0f0, ceil(clamp(ppx - R, -1.0f0, Float32(g.xres) + 1.0f0)))
        xhi = min(Float32(g.xres - 1), floor(clamp(ppx + R, -1.0f0, Float32(g.xres) + 1.0f0)))
        ylo = max(0.0f0, ceil(clamp(ppy - R, -1.0f0, Float32(g.yres) + 1.0f0)))
        yhi = min(Float32(g.yres - 1), floor(clamp(ppy + R, -1.0f0, Float32(g.yres) + 1.0f0)))
        active &= (xlo <= xhi) & (ylo <= yhi)
        nt = Int32(0)
        if active
            T = Float32(g.tile)
            tx0 = unsafe_trunc(Int32, xlo) ÷ g.tile; tx1 = unsafe_trunc(Int32, xhi) ÷ g.tile
            ty0 = unsafe_trunc(Int32, ylo) ÷ g.tile; ty1 = unsafe_trunc(Int32, yhi) ÷ g.tile
            R2 = R * R
            for ty in ty0:ty1, tx in tx0:tx1
                nt += tile_hit(ppx, ppy, R2, tx, ty, T) ? Int32(1) : Int32(0)
            end
        end
        ntile[i] = nt
        px[i] = ppx; py[i] = ppy; rad[i] = rnew
        e1 = er[i] * f; e2 = eg[i] * f; e3 = eb[i] * f
        oer[i] = e1; oeg[i] = e2; oeb[i] = e3
        if indep
            b = abias[i]
            oar[i] = ar[i] * f + b; oag[i] = ag[i] * f + b; oab[i] = ab[i] * f + b
        end
        key[i] = sortmode == Int32(1) ? zc :
                 sortmode == Int32(2) ? -e1 :
                 sortmode == Int32(3) ? e1 :
                 sortmode == Int32(4) ? -rnew : Float32(i)
    end
end

"""Whether the circle (`px`, `py`, radius² `R2`) reaches the tile rectangle `(tx, ty)`."""
@inline function tile_hit(px::Float32, py::Float32, R2::Float32, tx::Int32, ty::Int32, T::Float32)
    x0 = Float32(tx) * T; y0 = Float32(ty) * T
    cx = clamp(px, x0, x0 + T - 1.0f0)
    cy = clamp(py, y0, y0 + T - 1.0f0)
    return (cx - px)^2 + (cy - py)^2 < R2
end

@inline function tile_bounds(px::Float32, py::Float32, R::Float32, g::FrameGeom)
    xlo = max(0.0f0, ceil(clamp(px - R, -1.0f0, Float32(g.xres) + 1.0f0)))
    xhi = min(Float32(g.xres - 1), floor(clamp(px + R, -1.0f0, Float32(g.xres) + 1.0f0)))
    ylo = max(0.0f0, ceil(clamp(py - R, -1.0f0, Float32(g.yres) + 1.0f0)))
    yhi = min(Float32(g.yres - 1), floor(clamp(py + R, -1.0f0, Float32(g.yres) + 1.0f0)))
    return (unsafe_trunc(Int32, xlo) ÷ g.tile, unsafe_trunc(Int32, xhi) ÷ g.tile,
            unsafe_trunc(Int32, ylo) ÷ g.tile, unsafe_trunc(Int32, yhi) ÷ g.tile)
end

"""Count the particles of the index range `lo:hi` per tile (integer atomics)."""
@kernel function count_tiles_kernel!(tilecount, @Const(ntile), @Const(px), @Const(py), @Const(rad), @Const(ca),
                                     g::FrameGeom, lo::Int32)
    j = @index(Global)
    @inbounds begin
        i = lo + Int32(j) - Int32(1)
        if ntile[i] > 0
            R = RFAC * rad[i]
            g.aniso && (R /= ca[i])
            tx0, tx1, ty0, ty1 = tile_bounds(px[i], py[i], R, g)
            T = Float32(g.tile); R2 = R * R
            for ty in ty0:ty1, tx in tx0:tx1
                if tile_hit(px[i], py[i], R2, tx, ty, T)
                    Atomix.@atomic tilecount[ty*g.ntx+tx+1] += Int32(1)
                end
            end
        end
    end
end

"""Scatter the particle indices of `lo:hi` into their tiles' slots (order within a tile is arbitrary)."""
@kernel function scatter_tiles_kernel!(list, cursor, @Const(tilestart), @Const(ntile), @Const(px),
                                       @Const(py), @Const(rad), @Const(ca), g::FrameGeom, lo::Int32)
    j = @index(Global)
    @inbounds begin
        i = lo + Int32(j) - Int32(1)
        if ntile[i] > 0
            R = RFAC * rad[i]
            g.aniso && (R /= ca[i])
            tx0, tx1, ty0, ty1 = tile_bounds(px[i], py[i], R, g)
            T = Float32(g.tile); R2 = R * R
            for ty in ty0:ty1, tx in tx0:tx1
                if tile_hit(px[i], py[i], R2, tx, ty, T)
                    t = ty * g.ntx + tx + 1
                    slot = Atomix.@atomic cursor[t] += Int32(1)
                    list[tilestart[t]+slot] = i       # slot is the value before the increment
                end
            end
        end
    end
end

"""
Emit `(tile << 32) | rank` keys for the particles of ranks `klo:khi` in compositing order
(`order[k]` is the particle of rank k) and count the pairs per tile.
"""
@kernel function emit_pairs_kernel!(keys, tilecount, @Const(pairoff), @Const(order), @Const(ntile),
                                    @Const(px), @Const(py), @Const(rad), @Const(ca), g::FrameGeom, klo::Int32, p0::Int64)
    j = @index(Global)
    @inbounds begin
        k = klo + Int32(j) - Int32(1)
        i = order[k]
        if ntile[i] > 0
            R = RFAC * rad[i]
            g.aniso && (R /= ca[i])
            tx0, tx1, ty0, ty1 = tile_bounds(px[i], py[i], R, g)
            T = Float32(g.tile); R2 = R * R
            p = pairoff[k] - p0
            for ty in ty0:ty1, tx in tx0:tx1
                if tile_hit(px[i], py[i], R2, tx, ty, T)
                    t = ty * g.ntx + tx
                    p += 1
                    keys[p] = (UInt64(t) << 32) | UInt64(k)
                    Atomix.@atomic tilecount[t+1] += Int32(1)
                end
            end
        end
    end
end

"""Pair counts in rank order: `pairoff[k+1] = ntile[order[k]]`."""
@kernel function gather_kernel!(pairoff, @Const(ntile), @Const(order))
    k = @index(Global)
    @inbounds pairoff[k+1] = ntile[order[k]]
end

"""`v[i] = i` (identity order)."""
@kernel function iota_kernel!(v)
    i = @index(Global)
    @inbounds v[i] = Int32(i)
end

"""Decode sorted pair keys into particle indices."""
@kernel function decode_pairs_kernel!(list, @Const(keys), @Const(order))
    p = @index(Global)
    @inbounds list[p] = order[Int32(keys[p] & 0xffffffff)]
end

"""
Render one tile per work-group, one pixel per work-item. Particles of the tile are staged in
local memory in batches of `B`. `mode` 0: additive (`acc += att·e`); 1: grey compositing; 2:
independent absorption. Compositing uses `pic ← pic·e^{−x} + att·s·(1 − e^{−x})/x` with
`x = att·a` per channel (`a = e, s = e²/(e+g)` grey; `s = e` independent).
"""
@kernel function render_tiles_kernel!(img, @Const(list), @Const(tilestart), @Const(px), @Const(py),
                                      @Const(rad), @Const(er), @Const(eg), @Const(eb),
                                      @Const(ar), @Const(ag), @Const(ab), @Const(ca), @Const(ux), @Const(uy), aniso::Bool,
                                      xres::Int32, yres::Int32, ntx::Int32, mode::Int32, gray::Float32,
                                      taylor::Float32, ::Val{B}) where {B}
    lx, ly = @index(Local, NTuple)
    gtx, gty = @index(Group, NTuple)
    T = @uniform @groupsize()[1]
    NT = @uniform T * @groupsize()[2]
    lid = lx + (ly - 1) * T
    x = (gtx - 1) * T + lx - 1
    y = (gty - 1) * T + ly - 1
    tile = (gty - 1) * ntx + gtx
    s0 = @inbounds tilestart[tile]
    s1 = @inbounds tilestart[tile+1]
    inside = (x < xres) & (y < yres)
    xi = min(x, xres - Int32(1)) + 1
    yi = min(y, yres - Int32(1)) + 1
    acc1 = @inbounds img[xi, yi, 1]
    acc2 = @inbounds img[xi, yi, 2]
    acc3 = @inbounds img[xi, yi, 3]
    xf = Float32(x); yf = Float32(y)
    lpx = @localmem Float32 (B,)
    lpy = @localmem Float32 (B,)
    lr2 = @localmem Float32 (B,)
    lis = @localmem Float32 (B,)
    l1 = @localmem Float32 (B,)
    l2 = @localmem Float32 (B,)
    l3 = @localmem Float32 (B,)
    l4 = @localmem Float32 (B,)
    l5 = @localmem Float32 (B,)
    l6 = @localmem Float32 (B,)
    lca = @localmem Float32 (B,)
    lux = @localmem Float32 (B,)
    luy = @localmem Float32 (B,)
    base = s0
    while base < s1
        n = min(Int32(B), s1 - base)
        k = lid
        while k <= n
            @inbounds begin
                p = list[base+k]
                q = px[p]; lpx[k] = q
                lpy[k] = py[p]
                rr = rad[p]
                R = RFAC * rr
                lr2[k] = R * R
                sg = H2SIGMA * rr
                lis[k] = 1.0f0 / (sg * sg)
                if aniso
                    lca[k] = ca[p]; lux[k] = ux[p]; luy[k] = uy[p]
                end
                e1 = er[p]; e2 = eg[p]; e3 = eb[p]
                if mode == Int32(0)
                    l1[k] = e1; l2[k] = e2; l3[k] = e3
                elseif mode == Int32(1)
                    l1[k] = e1; l2[k] = e2; l3[k] = e3
                    l4[k] = e1 * e1 / (e1 + gray); l5[k] = e2 * e2 / (e2 + gray); l6[k] = e3 * e3 / (e3 + gray)
                else
                    a1 = ar[p]; a2 = ag[p]; a3 = ab[p]
                    if min(a1, a2, a3) < taylor             # C++ pure-emission shortcut (opt-in)
                        a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0
                    end
                    l1[k] = a1; l2[k] = a2; l3[k] = a3
                    l4[k] = e1; l5[k] = e2; l6[k] = e3
                end
            end
            k += NT
        end
        @synchronize
        for k in 1:n
            @inbounds begin
                ddx = xf - lpx[k]; ddy = yf - lpy[k]
                d2 = ddx * ddx + ddy * ddy
                if aniso
                    dr = ddx * lux[k] + ddy * luy[k]
                    d2 = d2 - dr * dr * (1.0f0 - lca[k] * lca[k])
                end
                if d2 < lr2[k]
                    att = exp(-d2 * lis[k])
                    if mode == Int32(0)
                        acc1 += att * l1[k]; acc2 += att * l2[k]; acc3 += att * l3[k]
                    else
                        acc1 = composite(acc1, att, l1[k], l4[k])
                        acc2 = composite(acc2, att, l2[k], l5[k])
                        acc3 = composite(acc3, att, l3[k], l6[k])
                    end
                end
            end
        end
        @synchronize
        base += n
    end
    if inside
        @inbounds img[xi, yi, 1] = acc1
        @inbounds img[xi, yi, 2] = acc2
        @inbounds img[xi, yi, 3] = acc3
    end
end

"""
Compositing update of one channel: `pic·e^{−x} + att·s·φ(x)` with `x = att·a` and
`φ(x) = (1 − e^{−x})/x` (`1 − x/2` for small x).
"""
@inline function composite(pic::T, att::T, a::T, s::T) where {T<:AbstractFloat}
    xx = att * a
    ex = exp(-xx)
    phi = xx < T(1e-4) ? one(T) - T(0.5) * xx : (one(T) - ex) / xx
    return pic * ex + att * s * phi
end

"""
Post-processing per pixel: tone map `1 − e^{−τ}` (additive mode), colour bar rows,
`contrast · c^gamma + brightness`, 8-bit quantisation (`clamp(trunc(256 c), 0, 255)`).
"""
@kernel function postprocess_kernel!(img8, @Const(img), @Const(bar), nbars::Int32, tonemap::Bool,
                                     enhance::Bool, gamma::Float32, contrast::Float32, bright::Float32)
    x, y = @index(Global, NTuple)
    postprocess_pixel!(img8, img, bar, nbars, tonemap, enhance, gamma, contrast, bright, x, y)
end

@inline function postprocess_pixel!(img8, img, bar, nbars::Int32, tonemap::Bool, enhance::Bool, gamma::Float32,
                                    contrast::Float32, bright::Float32, x::Int, y::Int)
    yres = size(img, 2)
    @inbounds for c in 1:3
        v = img[x, y, c]
        tonemap && (v = -expm1(-v))
        row = yres - y                           # 0 for the bottom row
        if nbars > 0 && row < 10 * nbars
            v = bar[x, row ÷ 10 + 1, c]
        end
        enhance && (v = contrast * max(v, 0.0f0)^gamma + bright)
        img8[x, y, c] = unsafe_trunc(UInt8, clamp(256.0f0 * v, 0.0f0, 255.0f0))
    end
    return nothing
end

"""Post-processing on the CPU backend: the per-pixel body of `postprocess_kernel!` in a threaded loop."""
function postprocess_cpu!(img8, img, bar, nbars::Int32, tonemap::Bool, enhance::Bool, gamma::Float32,
                          contrast::Float32, bright::Float32)
    xres, yres = size(img, 1), size(img, 2)
    Threads.@threads :dynamic for y in 1:yres
        for x in 1:xres
            postprocess_pixel!(img8, img, bar, nbars, tonemap, enhance, gamma, contrast, bright, x, y)
        end
    end
    return img8
end
