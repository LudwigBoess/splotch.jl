# Direct pass of dome masters. Particles whose splats are large on the sky (angular radius
# ρ = 2r/d above camera.dome_exact_radius; r: splat radius, d: distance to the camera) are not drawn
# on the cube faces but onto the master itself: the splat profile exp(−b²/σ²), cut at b < RFAC·R,
# is evaluated at the impact parameter b of each pixel's ray (b = d·sin ψ for ψ ≤ 90°, b = d
# beyond; ψ: angle between the ray and the particle direction), with R = d·√(ρ² + ρ_min²),
# σ = H2SIGMA·R and the emission scaled by (ρ/√(ρ² + ρ_min²))², the angular form of the face
# splats in their small-splat limit (ρ_min: angular minimum radius minrad_pix · π/(2·res)). A
# pixel's value then depends on its direction only, so these splats are continuous across the cube
# faces' seams. Particles are binned into tiles of the master with a disc that bounds their
# footprint; additive mode only, like the cube-map renderer.

"""View constants of the direct dome pass: camera position (hi + lo parts), camera basis (x, y, zenith), sizes."""
struct DomeDirectGeom
    cxh::Float32; cyh::Float32; czh::Float32
    cxl::Float32; cyl::Float32; czl::Float32
    x1::Float32; x2::Float32; x3::Float32
    y1::Float32; y2::Float32; y3::Float32
    z1::Float32; z2::Float32; z3::Float32
    periodic::Bool
    box::Float32
    res::Int32
    rho_big::Float32            # angular radius (radians) above which particles are drawn directly
    rho_min::Float32            # angular minimum splat radius (radians)
end

function DomeDirectGeom(pos, x, y, zen, res::Integer, rho_big::Real, minrad_pix::Real, periodic::Bool, boxsize::Real)
    ch = split32.(pos)
    return DomeDirectGeom(ch[1][1], ch[2][1], ch[3][1], ch[1][2], ch[2][2], ch[3][2],
                          x[1], x[2], x[3], y[1], y[2], y[3], zen[1], zen[2], zen[3],
                          periodic && boxsize > 0, boxsize, Int32(res), rho_big, minrad_pix * π / (2 * res))
end

"""
Camera-basis direction `(nx, ny, nz)`, squared distance `d2`, `1/σ²`, squared cut `cut2` (impact
parameter, length units), emission factor `f`, cut `cut` and distance `d` of particle `(x, y, z, r)`.
"""
@inline function direct_params(x::Float32, y::Float32, z::Float32, r::Float32, G::DomeDirectGeom)
    dx = (x - G.cxh) - G.cxl; dy = (y - G.cyh) - G.cyl; dz = (z - G.czh) - G.czl
    if G.periodic
        half = 0.5f0 * G.box
        dx = wrap1(dx, G.box, half); dy = wrap1(dy, G.box, half); dz = wrap1(dz, G.box, half)
    end
    a = G.x1 * dx + G.x2 * dy + G.x3 * dz
    b = G.y1 * dx + G.y2 * dy + G.y3 * dz
    c = G.z1 * dx + G.z2 * dy + G.z3 * dz
    d2 = a * a + b * b + c * c
    d = sqrt(d2)
    Rl = 2.0f0 * r
    if d > 0.0f0
        nx = a / d; ny = b / d; nz = c / d
        rho = Rl / d
        rn2 = rho * rho + G.rho_min * G.rho_min
        f = rho * rho / rn2
        R = d * sqrt(rn2)
    else                                            # camera at the particle centre: b = 0 for every ray
        nx = 0.0f0; ny = 0.0f0; nz = 1.0f0
        f = 1.0f0
        R = Rl
    end
    sg = H2SIGMA * R
    cut = RFAC * R
    return nx, ny, nz, d2, 1.0f0 / (sg * sg), cut * cut, f, cut, d
end

"""Whether particle `(x, y, z, r)` is drawn by the direct pass (angular radius 2r/d above `G.rho_big`)."""
@inline function is_direct(x::Float32, y::Float32, z::Float32, r::Float32, G::DomeDirectGeom)
    dx = (x - G.cxh) - G.cxl; dy = (y - G.cyh) - G.cyl; dz = (z - G.czh) - G.czl
    if G.periodic
        half = 0.5f0 * G.box
        dx = wrap1(dx, G.box, half); dy = wrap1(dy, G.box, half); dz = wrap1(dz, G.box, half)
    end
    return (r > 0.0f0) & (2.0f0 * r > G.rho_big * sqrt(dx * dx + dy * dy + dz * dz))
end

"""Camera-basis direction of the centre of master pixel `(xp, yp)` (0-based) and whether it lies inside the dome."""
@inline function direct_pixel_dir(xp::Int, yp::Int, res::Int32)
    p = (2.0f0 * xp + 1.0f0) / res - 1.0f0
    q = (2.0f0 * yp + 1.0f0) / res - 1.0f0
    rho = sqrt(p * p + q * q)
    t = 0.5f0 * Float32(π) * rho
    st, ct = sincos(t)
    sr = rho > 0.0f0 ? st / rho : 0.5f0 * Float32(π)
    return sr * p, sr * q, ct, rho <= 1.0f0
end

"""Weight of the splat (direction n, squared distance d2, 1/σ² is2, squared cut cut2) for the ray of direction e."""
@inline function direct_weight(ex::Float32, ey::Float32, ez::Float32, nx::Float32, ny::Float32, nz::Float32,
                               d2::Float32, is2::Float32, cut2::Float32)
    c = ex * nx + ey * ny + ez * nz
    # sin²ψ from the cross product (no cancellation for small ψ)
    sx = ey * nz - ez * ny; sy = ez * nx - ex * nz; sz = ex * ny - ey * nx
    b2 = ifelse(c > 0.0f0, d2 * (sx * sx + sy * sy + sz * sz), d2)
    return ifelse(b2 < cut2, exp_nonpos(-b2 * is2), 0.0f0)
end

"""Skip flags of the cube faces: 1 for the particles of the direct pass."""
@kernel function direct_flag_kernel!(skip, @Const(x), @Const(y), @Const(z), @Const(r), G::DomeDirectGeom)
    i = @index(Global)
    @inbounds skip[i] = is_direct(x[i], y[i], z[i], r[i], G) ? 0x01 : 0x00
end

"""
Bounding disc of the footprint of each direct particle on the master (centre `px`, `py`, radius
RFAC·`rad`, master pixels; `ca = 1`) and the number of tiles it covers (`ntile`, 0 for the others).
The equidistant master stretches a geodesic of length ψ by at most (res/π)·θ/sin θ (θ: largest
zenith angle on it, ≤ 90° inside the dome).
"""
@kernel function direct_project_kernel!(px, py, rad, ca, ntile, @Const(x), @Const(y), @Const(z), @Const(r), @Const(skip),
                                        G::DomeDirectGeom, gb::FrameGeom)
    i = @index(Global)
    @inbounds begin
        nt = Int32(0)
        if skip[i] != 0x00
            nx, ny, nz, d2, is2, cut2, f, cut, d = direct_params(x[i], y[i], z[i], r[i], G)
            hpi = 0.5f0 * Float32(π)
            psi = cut >= d ? Float32(π) : asin(cut / d)          # largest angle from the particle direction
            theta = acos(clamp(nz, -1.0f0, 1.0f0))
            hab = sqrt(nx * nx + ny * ny)
            ua = hab > 0.0f0 ? nx / hab : 1.0f0
            ub = hab > 0.0f0 ? ny / hab : 0.0f0
            res = Float32(G.res)
            reach = true
            if psi >= 0.999f0 * Float32(π)
                rc = 0.0f0; Rpx = 2.0f0 * res                      # every pixel
            elseif theta <= hpi
                rc = theta / hpi
                tmax = min(theta + psi, hpi)
                stretch = tmax > 1.0f-4 ? (res / Float32(π)) * tmax / sin(tmax) : res / Float32(π)
                Rpx = psi * stretch + 2.0f0
            else                                                   # centre below the rim: disc around the rim point
                delta = theta - hpi
                reach = delta < psi
                rc = 1.0f0
                Rpx = (psi + delta) * 0.5f0 * res + 2.0f0
            end
            ppx = (rc * ua + 1.0f0) * 0.5f0 * res - 0.5f0
            ppy = (rc * ub + 1.0f0) * 0.5f0 * res - 0.5f0
            px[i] = ppx; py[i] = ppy; rad[i] = Rpx / RFAC; ca[i] = 1.0f0
            if reach
                tx0, tx1, ty0, ty1 = tile_bounds(ppx, ppy, Rpx, gb)
                T = Float32(gb.tile); R2 = Rpx * Rpx
                for ty in ty0:ty1, tx in tx0:tx1
                    nt += tile_hit(ppx, ppy, R2, tx, ty, T) ? Int32(1) : Int32(0)
                end
            end
        end
        ntile[i] = nt
    end
end

"""Add the direct particles listed per tile to `img` (KernelAbstractions; one tile per work-group, one pixel per work-item)."""
@kernel function direct_render_kernel!(img, @Const(list), @Const(tilestart), @Const(x), @Const(y), @Const(z), @Const(r),
                                       @Const(er), @Const(eg), @Const(eb), G::DomeDirectGeom, ntx::Int32)
    lx, ly = @index(Local, NTuple)
    gtx, gty = @index(Group, NTuple)
    T = @uniform @groupsize()[1]
    xp = (gtx - 1) * T + lx - 1
    yp = (gty - 1) * T + ly - 1
    tile = (gty - 1) * ntx + gtx
    if (xp < G.res) & (yp < G.res)
        ex, ey, ez, inside = direct_pixel_dir(xp, yp, G.res)
        if inside
            @inbounds begin
                a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0
                for k in tilestart[tile]+1:tilestart[tile+1]
                    p = list[k]
                    nx, ny, nz, d2, is2, cut2, f, _, _ = direct_params(x[p], y[p], z[p], r[p], G)
                    att = direct_weight(ex, ey, ez, nx, ny, nz, d2, is2, cut2) * f
                    a1 += att * er[p]; a2 += att * eg[p]; a3 += att * eb[p]
                end
                img[xp+1, yp+1, 1] += a1; img[xp+1, yp+1, 2] += a2; img[xp+1, yp+1, 3] += a3
            end
        end
    end
end

"""Add the direct particles listed for one tile to `img` (threaded CPU renderer; ray directions computed once per tile)."""
function direct_render_tile_cpu!(buf::Array{Float32,3}, dirs::Array{Float32,3}, img, tile::Int, list, tilestart, px, py, rad,
                                 x, y, z, r, er, eg, eb, G::DomeDirectGeom, gb::FrameGeom)
    T = Int(gb.tile)
    tx = (tile - 1) % Int(gb.ntx); ty = (tile - 1) ÷ Int(gb.ntx)
    x0 = tx * T; y0 = ty * T
    w = min(T, Int(gb.xres) - x0); h = min(T, Int(gb.yres) - y0)
    @inbounds begin
        for j in 1:h, i in 1:w
            ex, ey, ez, inside = direct_pixel_dir(x0 + i - 1, y0 + j - 1, G.res)
            dirs[i, j, 1] = ex; dirs[i, j, 2] = ey; dirs[i, j, 3] = ez
            dirs[i, j, 4] = inside ? 1.0f0 : 0.0f0
            for c in 1:3
                buf[i, j, c] = img[x0+i, y0+j, c]
            end
        end
        for k in tilestart[tile]+1:tilestart[tile+1]
            p = Int(list[k])
            nx, ny, nz, d2, is2, cut2, f, _, _ = direct_params(x[p], y[p], z[p], r[p], G)
            e1 = er[p] * f; e2 = eg[p] * f; e3 = eb[p] * f
            # bounding disc of the footprint, clipped to the tile
            Rb = RFAC * rad[p]; ppx = px[p]; ppy = py[p]
            xa = unsafe_trunc(Int, clamp(ceil(ppx - Rb), Float32(x0), Float32(x0 + w))) - x0 + 1
            xb = unsafe_trunc(Int, clamp(floor(ppx + Rb), Float32(x0 - 1), Float32(x0 + w - 1))) - x0 + 1
            ya = unsafe_trunc(Int, clamp(ceil(ppy - Rb), Float32(y0), Float32(y0 + h))) - y0 + 1
            yb = unsafe_trunc(Int, clamp(floor(ppy + Rb), Float32(y0 - 1), Float32(y0 + h - 1))) - y0 + 1
            for j in ya:yb
                @simd for i in xa:xb
                    att = dirs[i, j, 4] * direct_weight(dirs[i, j, 1], dirs[i, j, 2], dirs[i, j, 3], nx, ny, nz, d2, is2, cut2)
                    buf[i, j, 1] += att * e1; buf[i, j, 2] += att * e2; buf[i, j, 3] += att * e3
                end
            end
        end
        for c in 1:3, j in 1:h, i in 1:w
            img[x0+i, y0+j, c] = buf[i, j, c]
        end
    end
    return nothing
end

function direct_render_cpu!(img, s::RenderScratch, d::DeviceParticles, G::DomeDirectGeom, gb::FrameGeom)
    ntiles = Int(gb.ntx) * Int(gb.nty)
    T = Int(gb.tile)
    ord = sortperm([s.tilestart[t+1] - s.tilestart[t] for t in 1:ntiles]; rev=true)
    nonempty = count(t -> s.tilestart[t+1] > s.tilestart[t], 1:ntiles)
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn begin
            buf = Array{Float32}(undef, T, T, 3)
            dirs = Array{Float32}(undef, T, T, 4)
            while true
                k = Threads.atomic_add!(next, 1)
                k > nonempty && break
                direct_render_tile_cpu!(buf, dirs, img, ord[k], s.list, s.tilestart, s.px, s.py, s.rad,
                                        d.x, d.y, d.z, d.r, d.er, d.eg, d.eb, G, gb)
            end
        end
    end
    return img
end

"""Flag the particles of the direct pass in `s.skip` (before the cube faces are rendered)."""
function direct_flags!(s::RenderScratch, d::DeviceParticles, G::DomeDirectGeom)
    b = s.backend
    (isnothing(s.skip) || length(s.skip) < d.n) && (s.skip = KernelAbstractions.allocate(b, UInt8, max(d.n, 1)))
    direct_flag_kernel!(b, 256)(s.skip, d.x, d.y, d.z, d.r, G; ndrange=d.n)
    KernelAbstractions.synchronize(b)
    return s.skip
end

"""
    render_direct!(img, s, d, G, rcfg; timer)

Add the particles flagged in `s.skip` to the master `img` (`res × res × 3`, the resampled cube
faces) with the exact angular splat profile. Runs after the cube faces (it reuses their scratch).
"""
function render_direct!(img, s::RenderScratch, d::DeviceParticles, G::DomeDirectGeom, rcfg::RenderSpec;
                        timer::TimerOutput=TimerOutput())
    b = s.backend
    res = Int(G.res)
    T = tile_size(rcfg, res, res)
    gb = frame_geometry(zeros(3), [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], zeros(3); xres=res, yres=res, fov=90.0, tile=T)
    ntiles = Int(gb.ntx) * Int(gb.nty)
    n = d.n
    ensure_particles!(s, n, d.indep, true)
    ensure_tiles!(s, ntiles)
    @timeit timer "direct project" begin
        direct_project_kernel!(b, 256)(s.px, s.py, s.rad, s.ca, s.ntile, d.x, d.y, d.z, d.r, s.skip, G, gb; ndrange=n)
        KernelAbstractions.synchronize(b)
        pv = view(s.pairoff, 1:n+1)
        fill!(view(s.pairoff, 1:1), 0)
        AcceleratedKernels.accumulate!(+, view(s.pairoff, 2:n+1), view(s.ntile, 1:n); init=Int64(0))
        batches, total = pair_batches(pv, n, rcfg.max_pairs)
    end
    total == 0 && return img
    cpu = b isa KernelAbstractions.CPU && rcfg.cpu_renderer == "threads"
    for (lo, hi) in batches
        if cpu
            @timeit timer "direct bin" bin_cpu!(s, cpu_binning!(s), nothing, lo, hi, gb)
            @timeit timer "direct render" direct_render_cpu!(img, s, d, G, gb)
        else
            @timeit timer "direct bin" begin
                m = hi - lo + 1
                fill!(view(s.tilecount, 1:ntiles), Int32(0))
                count_tiles_kernel!(b, 256)(s.tilecount, s.ntile, s.px, s.py, s.rad, s.ca, gb, Int32(lo); ndrange=m)
                fill!(view(s.tilestart, 1:1), Int32(0))
                AcceleratedKernels.accumulate!(+, view(s.tilestart, 2:ntiles+1), view(s.tilecount, 1:ntiles); init=Int32(0))
                ensure_pairs!(s, Int(scalar(s.tilestart, ntiles + 1)), false)
                fill!(view(s.cursor, 1:ntiles), Int32(0))
                scatter_tiles_kernel!(b, 256)(s.list, s.cursor, s.tilestart, s.ntile, s.px, s.py, s.rad, s.ca, gb,
                                              Int32(lo); ndrange=m)
                KernelAbstractions.synchronize(b)
            end
            @timeit timer "direct render" begin
                direct_render_kernel!(b, (T, T))(img, s.list, s.tilestart, d.x, d.y, d.z, d.r, d.er, d.eg, d.eb, G, gb.ntx;
                                                 ndrange=(Int(gb.ntx) * T, Int(gb.nty) * T))
                KernelAbstractions.synchronize(b)
            end
        end
    end
    return img
end
