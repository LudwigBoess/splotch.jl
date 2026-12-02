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

"""Face geometry for the cube map: rotation rows of each face camera, face resolution, fovfct."""
struct CubeFaces
    R::Vector{SMatrix{3,3,Float64,9}}
    res::Int
    fovfct::Float64
end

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

@kernel function resample_cubemap_kernel!(out, @Const(faces), @Const(rot), nfaces::Int32, fres::Int32, fovfct::Float32,
                                          bx::SVector{3,Float32}, by::SVector{3,Float32}, bz::SVector{3,Float32},
                                          dome::Bool)
    i, j = @index(Global, NTuple)
    xres = size(out, 1); yres = size(out, 2)
    @inbounds begin
        visible = true
        if dome
            p = 2.0f0 * (Float32(i) - 0.5f0) / Float32(xres) - 1.0f0
            q = 2.0f0 * (Float32(j) - 0.5f0) / Float32(yres) - 1.0f0
            rho = sqrt(p * p + q * q)
            visible = rho <= 1.0f0
            th = 0.5f0 * Float32(π) * rho
            s = rho > 0.0f0 ? sin(th) / rho : 0.5f0 * Float32(π)
            d = bx * (s * p) + by * (s * q) + bz * cos(th)
        else
            phi = 2.0f0 * Float32(π) * (Float32(i) - 0.5f0) / Float32(xres)
            th = 0.5f0 * Float32(π) - Float32(π) * (Float32(j) - 0.5f0) / Float32(yres)
            a = bx * cos(phi) + by * sin(phi)
            d = a * cos(th) + bz * sin(th)
        end
        # face whose view direction (−z of its camera) is closest to d
        best = Int32(1); bestz = -Inf32
        for k in Int32(1):nfaces
            cz = rot[k, 7] * d[1] + rot[k, 8] * d[2] + rot[k, 9] * d[3]
            if -cz > bestz
                bestz = -cz; best = k
            end
        end
        k = best
        cx = rot[k, 1] * d[1] + rot[k, 2] * d[2] + rot[k, 3] * d[3]
        cy = rot[k, 4] * d[1] + rot[k, 5] * d[2] + rot[k, 6] * d[3]
        cz = rot[k, 7] * d[1] + rot[k, 8] * d[2] + rot[k, 9] * d[3]
        res2 = 0.5f0 * Float32(fres)
        f2 = -res2 / (fovfct * cz)
        px = clamp(res2 + cx * f2, 0.0f0, Float32(fres - 1))
        py = clamp(res2 + cy * f2, 0.0f0, Float32(fres - 1))
        x0 = unsafe_trunc(Int32, floor(px)); y0 = unsafe_trunc(Int32, floor(py))
        x1 = min(x0 + Int32(1), fres - Int32(1)); y1 = min(y0 + Int32(1), fres - Int32(1))
        fx = px - Float32(x0); fy = py - Float32(y0)
        for c in 1:3
            v = (1.0f0 - fx) * (1.0f0 - fy) * faces[x0+1, y0+1, c, k] + fx * (1.0f0 - fy) * faces[x1+1, y0+1, c, k] +
                (1.0f0 - fx) * fy * faces[x0+1, y1+1, c, k] + fx * fy * faces[x1+1, y1+1, c, k]
            out[i, j, c] = visible ? v : 0.0f0
        end
    end
end

"""
    render_cubemap!(state, cfg) -> device float image

Render a dome or panorama frame (additive mode only): cube faces of resolution
`face_factor · (output width per 90°)` with one pixel of margin, resampled bilinearly.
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
    data = state.data
    faces = KernelAbstractions.zeros(b, Float32, fres, fres, 3, length(dirs))
    rot = zeros(Float32, length(dirs), 9)
    rc = cfg.render
    for (k, (d, s)) in enumerate(zip(dirs, skies))
        g = frame_geometry(pos, pos + d, s, pos; xres=fres, yres=fres, fov=fov, perspective=true, zmin=cfg.camera.zmin,
                           zmax=cfg.camera.zmax, minrad=minrad_face, periodic=cfg.input.periodic,
                           boxsize=data.meta.boxsize, tile=rc.tile_size, rcorr_power=2, aniso=true)
        img = render_image!(state.scratch, state.dev, g, rc; timer=state.timer)
        copyto!(view(faces, :, :, :, k), img)
        rot[k, :] .= (g.r11, g.r12, g.r13, g.r21, g.r22, g.r23, g.r31, g.r32, g.r33)
    end
    drot = KernelAbstractions.allocate(b, Float32, size(rot)...)
    copyto!(drot, rot)
    s = state.scratch
    ensure_image!(s, xres, yres_, isnothing(s.bar) ? 0 : size(s.bar, 2))
    out = KernelAbstractions.allocate(b, Float32, xres, yres_, 3)
    @timeit state.timer "resample" begin
        resample_cubemap_kernel!(b, (16, 16))(out, faces, drot, Int32(length(dirs)), Int32(fres), Float32(fovfct),
                                              SVector{3,Float32}(x), SVector{3,Float32}(y), SVector{3,Float32}(zen), dome;
                                              ndrange=(xres, yres_))
        KernelAbstractions.synchronize(b)
    end
    copyto!(s.img, out)
    return s.img
end
