# Threaded CPU renderer, used for the KernelAbstractions CPU backend: the projection kernel of the
# GPU renderer, then binning without atomics that keeps the particle order within each tile, and
# a per-tile loop over each splat's pixel footprint (instead of testing every pixel of the tile).
# Same splat model, compositing update and per-pixel particle order as `render_tiles_kernel!`.

"""Per-task tile counts of the CPU binning (`ntiles × nchunks`), kept across frames."""
mutable struct CPUBinning
    cnt::Matrix{Int32}
end
CPUBinning() = CPUBinning(zeros(Int32, 0, 0))

cpu_binning!(s::RenderScratch) = (isnothing(s.cpubins) && (s.cpubins = CPUBinning()); s.cpubins)

"""Contiguous chunk `c` of `nch` chunks of `lo:hi`."""
@inline function chunk_range(lo::Int, hi::Int, c::Int, nch::Int)
    n = hi - lo + 1
    a = lo + div((c - 1) * n, nch)
    b = lo + div(c * n, nch) - 1
    return a:b
end

"""
    bin_cpu!(s, bins, order, klo, khi, g) -> number of (particle, tile) pairs

Bin the particles of ranks `klo:khi` (`order[k]` is the particle of rank k, or `nothing` for the
identity) into `s.list`/`s.tilestart`; within a tile the particles keep their rank order.
"""
function bin_cpu!(s::RenderScratch, bins::CPUBinning, order, klo::Int, khi::Int, g::FrameGeom)
    ntiles = Int(g.ntx) * Int(g.nty)
    nch = max(1, min(Threads.nthreads(), khi - klo + 1))
    (size(bins.cnt, 1) < ntiles || size(bins.cnt, 2) < nch) && (bins.cnt = zeros(Int32, ntiles, nch))
    count_tiles_cpu!(bins.cnt, order, klo, khi, nch, s.px, s.py, s.rad, s.ca, s.ntile, g)
    run = tile_offsets_cpu!(s.tilestart, bins.cnt, ntiles, nch)
    ensure_pairs!(s, run, false)
    scatter_tiles_cpu!(s.list, bins.cnt, order, klo, khi, nch, s.px, s.py, s.rad, s.ca, s.ntile, g)
    return run
end

function count_tiles_cpu!(cnt, order, klo, khi, nch, px, py, rad, ca, ntile, g::FrameGeom)
    ntiles = Int(g.ntx) * Int(g.nty)
    T = Float32(g.tile)
    Threads.@threads :dynamic for c in 1:nch
        @inbounds begin
            for t in 1:ntiles
                cnt[t, c] = 0
            end
            for k in chunk_range(klo, khi, c, nch)
                i = isnothing(order) ? k : Int(order[k])
                ntile[i] > 0 || continue
                R = RFAC * rad[i]
                g.aniso && (R /= ca[i])
                tx0, tx1, ty0, ty1 = tile_bounds(px[i], py[i], R, g)
                R2 = R * R
                for ty in ty0:ty1, tx in tx0:tx1
                    tile_hit(px[i], py[i], R2, tx, ty, T) && (cnt[ty*g.ntx+tx+1, c] += Int32(1))
                end
            end
        end
    end
    return nothing
end

"""Tile starts (exclusive prefix over tiles) and per-chunk write offsets within each tile."""
function tile_offsets_cpu!(ts, cnt, ntiles, nch)
    run = 0
    @inbounds for t in 1:ntiles
        ts[t] = run
        for c in 1:nch
            v = cnt[t, c]
            cnt[t, c] = run
            run += v
        end
    end
    ts[ntiles+1] = run
    return run
end

function scatter_tiles_cpu!(list, cnt, order, klo, khi, nch, px, py, rad, ca, ntile, g::FrameGeom)
    T = Float32(g.tile)
    Threads.@threads :dynamic for c in 1:nch
        @inbounds for k in chunk_range(klo, khi, c, nch)
            i = isnothing(order) ? k : Int(order[k])
            ntile[i] > 0 || continue
            R = RFAC * rad[i]
            g.aniso && (R /= ca[i])
            tx0, tx1, ty0, ty1 = tile_bounds(px[i], py[i], R, g)
            R2 = R * R
            for ty in ty0:ty1, tx in tx0:tx1
                if tile_hit(px[i], py[i], R2, tx, ty, T)
                    t = ty * g.ntx + tx + 1
                    pos = cnt[t, c] + Int32(1)
                    cnt[t, c] = pos
                    list[pos] = i
                end
            end
        end
    end
    return nothing
end

"""
`exp(x)` for `x ≤ 0` without branches or tables, so that loops using it vectorise: Cody–Waite
reduction by ln 2, degree-7 Taylor polynomial, scaling through the exponent bits; error ≤ 1 ulp on
[-87, 0]. Arguments below -87 give exp(-87) ≈ 1.6e-38 instead of a subnormal or 0.
"""
@inline function exp_nonpos(x::Float32)
    x = max(x, -87.0f0)
    n = round(x * 1.442695f0)
    r = muladd(n, -0.6931457519f0, x)
    r = muladd(n, -1.4286068203f-6, r)
    p = muladd(r, 1.0f0 / 5040, 1.0f0 / 720)
    p = muladd(r, p, 1.0f0 / 120)
    p = muladd(r, p, 1.0f0 / 24)
    p = muladd(r, p, 1.0f0 / 6)
    p = muladd(r, p, 0.5f0)
    p = muladd(r, p, 1.0f0)
    p = muladd(r, p, 1.0f0)
    return p * reinterpret(Float32, (unsafe_trunc(Int32, n) + Int32(127)) << 23)
end

"""`composite` without branches (both cases of φ evaluated, then selected), for SIMD loops."""
@inline function composite_select(pic::Float32, att::Float32, a::Float32, s::Float32)
    xx = att * a
    ex = exp_nonpos(-xx)
    phi = ifelse(xx < 1.0f-4, 1.0f0 - 0.5f0 * xx, (1.0f0 - ex) / xx)
    return pic * ex + att * s * phi
end

"""Render the particles listed for one tile into `buf` (`T × T × 3`) and add them to `img`."""
function render_tile_cpu!(buf::Array{Float32,3}, ex::Vector{Float32}, dx2::Vector{Float32}, img, tile::Int, list, tilestart, px, py, rad, er, eg, eb, ar, ag, ab,
                          ca, ux, uy, g::FrameGeom, mode::Int32, gray::Float32, taylor::Float32)
    T = Int(g.tile)
    tx = (tile - 1) % Int(g.ntx); ty = (tile - 1) ÷ Int(g.ntx)
    x0 = tx * T; y0 = ty * T
    w = min(T, Int(g.xres) - x0); h = min(T, Int(g.yres) - y0)
    aniso = g.aniso
    @inbounds begin
        for c in 1:3, j in 1:h, i in 1:w
            buf[i, j, c] = img[x0+i, y0+j, c]
        end
        for k in tilestart[tile]+1:tilestart[tile+1]
            p = Int(list[k])
            ppx = px[p]; ppy = py[p]; rr = rad[p]
            R = RFAC * rr
            R2 = R * R
            sg = H2SIGMA * rr
            is = 1.0f0 / (sg * sg)
            lca = 1.0f0; lux = 1.0f0; luy = 0.0f0
            Rb = R
            if aniso
                lca = ca[p]; lux = ux[p]; luy = uy[p]
                Rb = R / lca
            end
            e1 = er[p]; e2 = eg[p]; e3 = eb[p]
            l1 = e1; l2 = e2; l3 = e3; l4 = 0.0f0; l5 = 0.0f0; l6 = 0.0f0
            if mode == Int32(1)
                l4 = e1 * e1 / (e1 + gray); l5 = e2 * e2 / (e2 + gray); l6 = e3 * e3 / (e3 + gray)
            elseif mode == Int32(2)
                a1 = ar[p]; a2 = ag[p]; a3 = ab[p]
                if min(a1, a2, a3) < taylor
                    a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0
                end
                l1 = a1; l2 = a2; l3 = a3; l4 = e1; l5 = e2; l6 = e3
            end
            # footprint rows and columns inside the tile (pixel centres at integer coordinates)
            xa = unsafe_trunc(Int, clamp(ceil(ppx - Rb), Float32(x0), Float32(x0 + w))) - x0 + 1
            xb = unsafe_trunc(Int, clamp(floor(ppx + Rb), Float32(x0 - 1), Float32(x0 + w - 1))) - x0 + 1
            ya = unsafe_trunc(Int, clamp(ceil(ppy - Rb), Float32(y0), Float32(y0 + h))) - y0 + 1
            yb = unsafe_trunc(Int, clamp(floor(ppy + Rb), Float32(y0 - 1), Float32(y0 + h - 1))) - y0 + 1
            if !aniso
                # separable Gaussian: one exp per column and per row, the circle test per pixel
                for i in xa:xb
                    ddx = Float32(x0 + i - 1) - ppx
                    ex[i] = exp(-(ddx * ddx) * is)
                    dx2[i] = ddx * ddx
                end
                for j in ya:yb
                    ddy = Float32(y0 + j - 1) - ppy
                    ddy2 = ddy * ddy
                    ddy2 < R2 || continue
                    ey = exp(-ddy2 * is)
                    # chord of the circle in this row, widened slightly; the exact test decides
                    hw = sqrt(R2 - ddy2) * 1.0001f0 + 0.01f0
                    ia = max(xa, unsafe_trunc(Int, clamp(ceil(ppx - hw), Float32(x0), Float32(x0 + w))) - x0 + 1)
                    ib = min(xb, unsafe_trunc(Int, clamp(floor(ppx + hw), Float32(x0 - 1), Float32(x0 + w - 1))) - x0 + 1)
                    if mode == Int32(0)
                        @simd for i in ia:ib
                            att = ifelse(dx2[i] + ddy2 < R2, ex[i] * ey, 0.0f0)
                            buf[i, j, 1] += att * l1; buf[i, j, 2] += att * l2; buf[i, j, 3] += att * l3
                        end
                    else
                        # att = 0 outside the circle leaves a pixel unchanged
                        @simd for i in ia:ib
                            att = ifelse(dx2[i] + ddy2 < R2, ex[i] * ey, 0.0f0)
                            buf[i, j, 1] = composite_select(buf[i, j, 1], att, l1, l4)
                            buf[i, j, 2] = composite_select(buf[i, j, 2], att, l2, l5)
                            buf[i, j, 3] = composite_select(buf[i, j, 3], att, l3, l6)
                        end
                    end
                end
                continue
            end
            for j in ya:yb
                ddy = Float32(y0 + j - 1) - ppy
                for i in xa:xb
                    ddx = Float32(x0 + i - 1) - ppx
                    d2 = ddx * ddx + ddy * ddy
                    if aniso
                        dr = ddx * lux + ddy * luy
                        d2 = d2 - dr * dr * (1.0f0 - lca * lca)
                    end
                    if d2 < R2
                        att = exp(-d2 * is)
                        if mode == Int32(0)
                            buf[i, j, 1] += att * l1; buf[i, j, 2] += att * l2; buf[i, j, 3] += att * l3
                        else
                            buf[i, j, 1] = composite(buf[i, j, 1], att, l1, l4)
                            buf[i, j, 2] = composite(buf[i, j, 2], att, l2, l5)
                            buf[i, j, 3] = composite(buf[i, j, 3], att, l3, l6)
                        end
                    end
                end
            end
        end
        for c in 1:3, j in 1:h, i in 1:w
            img[x0+i, y0+j, c] = buf[i, j, c]
        end
    end
    return nothing
end

"""Render all non-empty tiles, one task per thread pulling tiles from a shared counter."""
render_tiles_cpu!(img, s::RenderScratch, g::FrameGeom, mode::Int32, gray::Float32, taylor::Float32) =
    render_tiles_cpu!(img, s.list, s.tilestart, s.px, s.py, s.rad, s.er, s.eg, s.eb, s.ar, s.ag, s.ab, s.ca, s.ux, s.uy,
                      g, mode, gray, taylor)

function render_tiles_cpu!(img, list, tilestart, px, py, rad, er, eg, eb, ar, ag, ab, ca, ux, uy, g::FrameGeom,
                           mode::Int32, gray::Float32, taylor::Float32)
    ntiles = Int(g.ntx) * Int(g.nty)
    T = Int(g.tile)
    # tiles with the most splats first, so that the last tiles to finish are short ones
    ord = sortperm([tilestart[t+1] - tilestart[t] for t in 1:ntiles]; rev=true)
    nonempty = count(t -> tilestart[t+1] > tilestart[t], 1:ntiles)
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn begin
            buf = Array{Float32}(undef, T, T, 3)
            ex = Vector{Float32}(undef, T); dx2 = Vector{Float32}(undef, T)
            while true
                k = Threads.atomic_add!(next, 1)
                k > nonempty && break
                tile = ord[k]
                render_tile_cpu!(buf, ex, dx2, img, tile, list, tilestart, px, py, rad, er, eg, eb, ar, ag, ab, ca, ux, uy, g, mode,
                                 gray, taylor)
            end
        end
    end
    return img
end

"""
    render_image_cpu!(s, d, g, rcfg; timer) -> image

CPU version of `render_image!` (same arguments and result) for the KA CPU backend.
"""
function render_image_cpu!(s::RenderScratch, d::DeviceParticles, g::FrameGeom, rcfg::RenderSpec;
                           timer::TimerOutput=TimerOutput())
    b = s.backend
    xres, yres = Int(g.xres), Int(g.yres)
    ensure_image!(s, xres, yres, isnothing(s.bar) ? 0 : size(s.bar, 2))
    fill!(s.img, 0.0f0)
    d.n == 0 && return s.img
    compositing = !rcfg.a_eq_e
    mode = Int32(compositing ? (d.indep ? 2 : 1) : 0)
    ntiles = Int(g.ntx) * Int(g.nty)
    ensure_tiles!(s, ntiles)
    @timeit timer "project" begin
        project!(s, d, g, rcfg)
        KernelAbstractions.synchronize(b)
    end
    n = d.n
    order = nothing
    if compositing && rcfg.sort != "none"
        @timeit timer "sort" begin
            ov = view(s.order, 1:n)
            AcceleratedKernels.sortperm!(ov, view(s.key, 1:n))
            order = ov
        end
    end
    @timeit timer "bin" begin
        pv = view(s.pairoff, 1:n+1)
        pv[1] = 0
        if isnothing(order)
            AcceleratedKernels.accumulate!(+, view(s.pairoff, 2:n+1), view(s.ntile, 1:n); init=Int64(0))
        else
            gather_kernel!(b, 256)(s.pairoff, s.ntile, s.order; ndrange=n)
            KernelAbstractions.synchronize(b)
            AcceleratedKernels.accumulate!(+, view(s.pairoff, 2:n+1))
        end
        batches, _ = pair_batches(pv, n, rcfg.max_pairs)
    end
    bins = cpu_binning!(s)
    for (lo, hi) in batches
        @timeit timer "bin" bin_cpu!(s, bins, order, lo, hi, g)
        @timeit timer "render" render_tiles_cpu!(s.img, s, g, mode, Float32(rcfg.gray_absorption),
                                                 Float32(rcfg.absorption_taylor_limit))
    end
    return s.img
end
