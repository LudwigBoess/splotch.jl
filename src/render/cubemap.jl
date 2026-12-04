# Dome (fisheye) and panorama (equirectangular) projections: the scene is rendered into the faces
# of a cube map with the perspective renderer, then resampled to the output projection.
#
# Geometry of C++ Splotch's `new_renderer`: zenith = normalize(lookat − camera), y = normalize(zenith
# × sky), x = y × zenith. Dome pixel (i, j) of a res × res image: p = 2(i+½)/res − 1, q likewise,
# ρ = √(p²+q²), θ = ρ·π/2, direction x·sinθ·p/ρ + y·sinθ·q/ρ + zenith·cosθ (black for ρ > 1).
# Panorama pixel (i, j): φ = 2π(i+½)/xres, θ = π/2 − π(j+½)/yres, direction
# (x cosφ + y sinφ) cosθ + zenith sinθ. Minimum radius and intensity follow the angular renderer
# (radius ≥ minrad_pix · π/(2·res), emission × (r/r_corrected)²). Face splats are ellipses (the
# perspective image of a sphere), so splat sizes are continuous across face seams.

"""Camera basis (x, y, zenith) of the angular projections."""
function angular_basis(cfg::Config)
    pos, look, sky, _ = camera_vectors(cfg.camera)
    zen = normalize(look - pos)
    yc = cross(zen, sky)
    norm(yc) > 0 || throw(ArgumentError("sky vector parallel to the view direction"))
    y = normalize(yc)
    x = normalize(cross(y, zen))
    return x, y, zen
end

"""
Sampling map of an angular projection: for every output pixel the cube face (0 = outside the
dome) and the face pixel coordinates. Directions are expressed in the camera basis (x, y, zenith),
so the map depends only on the projection and the resolutions; it is computed once in Float64.
"""
function sampling_map(dome::Bool, xres::Int, yres::Int, fres::Int, fovfct::Float64, R::Vector{SMatrix{3,3,Float64,9}})
    face = zeros(UInt8, xres, yres); fx = zeros(Float32, xres, yres); fy = zeros(Float32, xres, yres)
    res2 = 0.5 * fres
    Threads.@threads for j in 1:yres
        for i in 1:xres
            if dome
                p = 2 * (i - 0.5) / xres - 1; q = 2 * (j - 0.5) / yres - 1
                ρ = hypot(p, q)
                ρ > 1 && continue
                θ = 0.5π * ρ
                sr = ρ > 0 ? sin(θ) / ρ : 0.5π
                d = SVector(sr * p, sr * q, cos(θ))
            else
                φ = 2π * (i - 0.5) / xres
                θ = 0.5π - π * (j - 0.5) / yres
                d = SVector(cos(φ) * cos(θ), sin(φ) * cos(θ), sin(θ))
            end
            k = argmax([-(Rk[3, :]' * d) for Rk in R])
            c = R[k] * d
            f2 = -res2 / (fovfct * c[3])
            face[i, j] = UInt8(k)
            fx[i, j] = clamp(res2 + c[1] * f2, 0, fres - 1)
            fy[i, j] = clamp(res2 + c[2] * f2, 0, fres - 1)
        end
    end
    return face, fx, fy
end

@kernel function resample_cubemap_kernel!(out, @Const(faces), @Const(face), @Const(fx), @Const(fy), fres::Int32)
    i, j = @index(Global, NTuple)
    @inbounds begin
        k = Int32(face[i, j])
        if k == Int32(0)
            for c in 1:3
                out[i, j, c] = 0.0f0
            end
        else
            px = fx[i, j]; py = fy[i, j]
            x0 = unsafe_trunc(Int32, floor(px)); y0 = unsafe_trunc(Int32, floor(py))
            x1 = min(x0 + Int32(1), fres - Int32(1)); y1 = min(y0 + Int32(1), fres - Int32(1))
            wx = px - Float32(x0); wy = py - Float32(y0)
            for c in 1:3
                out[i, j, c] = (1.0f0 - wx) * (1.0f0 - wy) * faces[x0+1, y0+1, c, k] + wx * (1.0f0 - wy) * faces[x1+1, y0+1, c, k] +
                               (1.0f0 - wx) * wy * faces[x0+1, y1+1, c, k] + wx * wy * faces[x1+1, y1+1, c, k]
            end
        end
    end
end

"""
    render_cubemap!(state, cfg) -> device float image

Render a dome or panorama frame (additive mode only): cube faces of resolution
`face_factor · (output width per 90°)` with one pixel of margin, resampled bilinearly. On dome
masters the particles above `camera.dome_exact_radius` are drawn directly onto the master instead
(`render_direct!`).
"""
function render_cubemap!(state, cfg::Config)
    cfg.render.a_eq_e || throw(ArgumentError("dome and panorama projections need render.a_eq_e = true"))
    b = state.backend
    dome = cfg.camera.projection == "dome"
    xres = cfg.output.xres; yres_ = yres(cfg.output)
    dome && xres != yres_ && throw(ArgumentError("dome projection needs a square image (output.yres = output.xres)"))
    x, y, zen = angular_basis(cfg)
    pos = SVector{3,Float64}(cfg.camera.position)
    per90 = dome ? xres / 2 : xres / 4                  # output pixels per 90°
    fres = max(16, round(Int, cfg.camera.cubemap_face_factor * per90))
    fovfct = 1 + 2 / fres                               # one pixel of margin around 90°
    fov = 2 * atand(fovfct)
    # C++ angular minimum radius minrad_pix · π/(2·res) in face pixels (≈ 2·tan(fov/2)/fres rad per pixel)
    minrad_face = cfg.render.minrad_pix * (π / (2 * xres)) * fres / (2 * fovfct)
    dirs = dome ? [zen, x, -x, y, -y] : [zen, -zen, x, -x, y, -y]
    skies = [d == zen || d == -zen ? y : zen for d in dirs]
    # cube faces (every face is overwritten below) and the resampled image, reused across frames
    cb = state.scratch.cubebuf
    if isnothing(cb) || size(cb[1]) != (fres, fres, 3, length(dirs)) || size(cb[2]) != (xres, yres_, 3)
        state.scratch.cubebuf = nothing
        cb = (KernelAbstractions.allocate(b, Float32, fres, fres, 3, length(dirs)), KernelAbstractions.allocate(b, Float32, xres, yres_, 3))
        state.scratch.cubebuf = cb
    end
    faces, out = cb
    rc = cfg.render
    direct = dome && cfg.camera.dome_exact_radius > 0 && !isnothing(state.dev) && state.dev.n > 0
    G = direct ? DomeDirectGeom(pos, x, y, zen, xres, deg2rad(cfg.camera.dome_exact_radius), rc.minrad_pix,
                                cfg.input.periodic, state.meta.boxsize) : nothing
    direct && @timeit state.timer "direct flags" direct_flags!(state.scratch, state.dev, G)
    for (k, (d, s)) in enumerate(zip(dirs, skies))
        g = frame_geometry(pos, pos + d, s, pos; xres=fres, yres=fres, fov=fov, perspective=true, zmin=cfg.camera.zmin,
                           zmax=cfg.camera.zmax, minrad=minrad_face, periodic=cfg.input.periodic,
                           boxsize=state.meta.boxsize, tile=tile_size(rc, fres, fres), rcorr_power=2, aniso=true,
                           skipflag=direct)
        img = render_image!(state.scratch, state.dev, g, rc; timer=state.timer)
        copyto!(view(faces, :, :, :, k), img)
    end
    # sampling map in the canonical camera basis (cached per projection and resolution)
    key = (dome, xres, yres_, fres)
    if state.scratch.cubemap_key != key
        ex, ey, ez = SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0), SVector(0.0, 0.0, 1.0)
        cdirs = dome ? [ez, ex, -ex, ey, -ey] : [ez, -ez, ex, -ex, ey, -ey]
        cskies = [d == ez || d == -ez ? ey : ez for d in cdirs]
        Rc = map(zip(cdirs, cskies)) do (d, sk)
            g = frame_geometry(zeros(3), d, sk, zeros(3); xres=fres, yres=fres, fov=fov)
            SMatrix{3,3,Float64,9}(g.r11, g.r21, g.r31, g.r12, g.r22, g.r32, g.r13, g.r23, g.r33)
        end
        face, fx, fy = sampling_map(dome, xres, yres_, fres, fovfct, Rc)
        state.scratch.cubemap_map = (to_device_any(b, face), to_device_any(b, fx), to_device_any(b, fy))
        state.scratch.cubemap_key = key
    end
    s = state.scratch
    ensure_image!(s, xres, yres_, isnothing(s.bar) ? 0 : size(s.bar, 2))
    @timeit state.timer "resample" begin
        dface, dfx, dfy = s.cubemap_map
        resample_cubemap_kernel!(b, (16, 16))(out, faces, dface, dfx, dfy, Int32(fres); ndrange=(xres, yres_))
        KernelAbstractions.synchronize(b)
    end
    direct && render_direct!(out, s, state.dev, G, rc; timer=state.timer)
    copyto!(s.img, out)
    return s.img
end

function to_device_any(b, a::Array)
    d = KernelAbstractions.allocate(b, eltype(a), size(a)...)
    copyto!(d, a)
    return d
end
