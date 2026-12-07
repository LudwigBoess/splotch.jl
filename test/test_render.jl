# Renderer on the KA CPU backend: single-particle geometry and flux, compositing formula, binning
# invariants, orientation.

"""Float image (Σ att·e in additive mode) and render state for a configuration."""
function float_image(cfg)
    st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
    img = Array(splotch.render_float!(st, cfg))
    return img, st
end

function single_config(snap; pos=(500, 500, 1500), lookat=(500, 500, 500), fov=30, xres=200, yres=200,
                       minrad=1.0, projection="perspective", extra="")
    t = """
    [input]
    snapshot = "$snap"
    [[species]]
    ptype = 0
    size = { block = "HSML", fac = 0.5 }
    colormap = "WhiteWhite"
    [camera]
    position = [$(join(pos, ", "))]
    lookat = [$(join(lookat, ", "))]
    sky = [0, 1, 0]
    fov = $fov
    projection = "$projection"
    [render]
    minrad_pix = $minrad
    $extra
    [output]
    file = "t"
    xres = $xres
    yres = $yres
    """
    return splotch.config_from_dict(TOML.parse(t)), TOML.parse(t)
end

@testset "renderer" begin
    @testset "single particle: centroid and flux" begin
        for (snap, ppos) in ((SNAPS.s1, (500.0, 500.0, 500.0)), (S1OFF, (560.0, 530.0, 500.0))),
            proj in ("perspective", "orthographic"), (xres, yres) in ((200, 200), (240, 160))
            cfg, _ = single_config(snap; projection=proj, xres, yres)
            img, st = float_image(cfg)
            # analytic projection (C++ particle_project)
            res2 = xres / 2; ycorr = (yres - xres) / 2; fovfct = tan(deg2rad(30) / 2)
            dist = 1000.0; xfac = res2 / (fovfct * dist)
            xc, yc, zc = ppos[1] - 500, ppos[2] - 500, ppos[3] - 1500   # camera axes = world axes here
            xfac2 = proj == "perspective" ? -res2 / (fovfct * zc) : xfac
            pxa = res2 + xc * xfac2; pya = res2 + ycorr + yc * xfac2
            rp = 2 * 5.0 * xfac2; rpix = sqrt(rp^2 + 1)
            τ = img[:, :, 1]
            xs = (0:xres-1); ys = (0:yres-1)'
            cx = sum(τ .* xs) / sum(τ); cy = sum(τ .* ys) / sum(τ)
            @test abs(cx - pxa) <= 0.05
            @test abs(cy - pya) <= 0.05
            @test Array(st.scratch.rad)[1] ≈ rpix rtol = 1e-5
            e = Array(st.scratch.er)[1]
            σ = splotch.H2SIGMA * rpix; R = splotch.RFAC * rpix
            @test sum(τ) ≈ e * π * σ^2 * (1 - exp(-R^2 / σ^2)) rtol = 0.01
        end
    end

    @testset "render.minrad_flux keeps the flux of enlarged splats" begin
        flux(minrad, keep) = begin
            cfg, _ = single_config(SNAPS.s1; minrad, extra="minrad_flux = $keep")
            img, st = float_image(cfg)
            sum(img[:, :, 1]), Array(st.scratch.rad)[1]
        end
        rp = 2 * 5.0 * 100 / (tan(deg2rad(15)) * 1000)                # projected splat radius: 3.73 pixels
        (fa, ra), (fb, rb) = flux(6.0, true), flux(12.0, true)
        @test ra ≈ sqrt(rp^2 + 36) rtol = 1e-5
        @test fa ≈ fb rtol = 0.01                                       # flux independent of the minimum radius
        (ca, _), (cb, _) = flux(6.0, false), flux(12.0, false)
        @test cb / ca ≈ rb / ra rtol = 0.01                             # C++: flux grows with the enlarged radius
        @test ca / fa ≈ ra / rp rtol = 0.01
        f0, _ = flux(0.0, true)                                         # no enlargement: both modes alike
        @test f0 ≈ first(flux(0.0, false)) rtol = 1e-6
    end

    @testset "orientation (C++: +sky maps to larger y)" begin
        cfg, _ = single_config(S1OFF)
        img, _ = float_image(cfg)
        τ = img[:, :, 1]
        i = argmax(τ)
        @test i[1] > 100 && i[2] > 100
    end

    @testset "compositing update equals the C++ formulas" begin
        rng = StableRNG(11)
        worst_g = 0.0; worst_i = 0.0
        for _ in 1:1_000_000
            pic = rand(rng) * 2; att = rand(rng); e = exp(randn(rng) * 3); a = exp(randn(rng) * 3); g = exp(randn(rng) * 3)
            # grey: C++ pic += expm1(-att e)(pic - e/(e+g))
            ref = pic + expm1(-att * e) * (pic - e / (e + g))
            uni = splotch.composite(pic, att, e, e^2 / (e + g))
            worst_g = max(worst_g, abs(uni - ref) / max(abs(ref), 1e-300))
            # independent: C++ pic += expm1(-att a)(pic - e/a)
            ref = pic + expm1(-att * a) * (pic - e / a)
            uni = splotch.composite(pic, att, a, e)
            worst_i = max(worst_i, abs(uni - ref) / max(abs(ref), 1e-300))
        end
        @test worst_g <= 1e-6
        @test worst_i <= 1e-6
        @test splotch.composite(0.3, 0.5, 0.0, 2.0) ≈ 0.3 + 0.5 * 2.0     # a → 0: pure emission
    end

    @testset "absorption factor → 0 equals pure emission" begin
        cfg, raw = s2_config(SNAPS.s2)
        # pure emission: the additive accumulation Σ att·e without the tone map
        τ, _ = float_image(cfg)
        pure8 = splotch.quantize8.(τ)
        rc = splotch.deep_merge(raw, Dict("render" => Dict("a_eq_e" => false),
            "species" => [Dict("absorption" => Dict("block" => "RHO", "log" => true), "absorption_colormap" => "WhiteWhite",
                               "absorption_factor" => 1e-9),
                          Dict("absorption" => Dict(), "absorption_colormap" => "WhiteWhite", "absorption_factor" => 1e-9)]))
        c, _ = float_image(splotch.config_from_dict(rc))
        comp8 = splotch.quantize8.(c)
        @test assess_ssim(splotch.to_rgb_matrix(comp8), splotch.to_rgb_matrix(pure8)) >= 0.999
        @test maximum(abs.(c .- τ)) <= 1e-4 * maximum(τ)
    end

    @testset "pair batching does not change the image" begin
        for aeq in (true, false), sort in ("z", "size")
            cfg, raw = s2_config(SNAPS.s2)
            raw2 = splotch.deep_merge(raw, Dict("render" => Dict("a_eq_e" => aeq, "sort" => sort, "gray_absorption" => 0.01)))
            a, _ = float_image(splotch.config_from_dict(raw2))
            raw3 = splotch.deep_merge(raw2, Dict("render" => Dict("max_pairs" => 997)))
            b, _ = float_image(splotch.config_from_dict(raw3))
            @test maximum(abs.(a .- b)) <= 1e-5 * maximum(abs.(a))
            @test maximum(a) > 0
        end
    end

    @testset "tile size does not change the image" begin
        cfg, raw = s2_config(SNAPS.s2)
        a, _ = float_image(cfg)
        for ts in (8, 32)
            b, _ = float_image(splotch.config_from_dict(splotch.deep_merge(raw, Dict("render" => Dict("tile_size" => ts)))))
            @test maximum(abs.(a .- b)) <= 1e-5 * maximum(abs.(a))
        end
    end

    @testset "dome: flux of a particle independent of its position" begin
        # azimuthal-equidistant pixels cover solid angle ∝ sin θ / θ; Σ τ · sinθ/θ must not depend
        # on where the particle appears (elliptical cube-face splats)
        fl = Float64[]
        for look in ((500, 500, 500), (673.2, 500, 500), (500, 586.6, 500))
            cfg, raw = single_config(SNAPS.s1; pos=(500, 500, 600), lookat=look, xres=256, yres=256,
                                     projection="dome", minrad=0.0)
            img, _ = float_image(cfg)
            τ = img[:, :, 1]
            w = [begin
                     p = 2 * (i - 0.5) / 256 - 1; q = 2 * (j - 0.5) / 256 - 1; ρ = hypot(p, q); θ = ρ * π / 2
                     ρ > 0 ? sin(θ) / θ : 1.0
                 end for i in 1:256, j in 1:256]
            push!(fl, sum(τ .* w))
        end
        @test fl[2] ≈ fl[1] rtol = 0.02
        @test fl[3] ≈ fl[1] rtol = 0.02
    end

    @testset "dome: large splats drawn directly onto the master (camera.dome_exact_radius)" begin
        parts = Ref{Any}(nothing)
        splotch.register_functions!(Dict("dome_direct_reader" => ctx -> parts[]))
        # camera at the origin, zenith +y, sky +z: camera basis x = +z, y = +x
        world(θ, φ) = (sind(θ) * sind(φ), cosd(θ), sind(θ) * cosd(φ))
        function dome_lum(pos, hsml, radius; res=512, renderer="threads")
            parts[] = (pos=Float32.(pos), hsml=Float32.(hsml), color=ones(Float32, length(hsml)), intensity=ones(Float32, length(hsml)))
            raw = Dict{String,Any}(
                "input" => Dict("format" => "custom", "reader" => "dome_direct_reader", "files" => ["p"], "boxsize" => 1.0e6),
                "species" => [Dict("colormap" => "WhiteWhite", "color" => Dict("min" => 0.0, "max" => 1.0),
                                   "intensity" => Dict("min" => 0.0, "max" => 1.0))],
                "camera" => Dict("position" => [0.0, 0.0, 0.0], "lookat" => [0.0, 1.0, 0.0], "sky" => [0.0, 0.0, 1.0],
                                 "projection" => "dome", "dome_exact_radius" => radius),
                "render" => Dict("cpu_renderer" => renderer),
                "output" => Dict("file" => "t", "xres" => res, "yres" => res))
            cfg = splotch.config_from_dict(raw)
            img, st = float_image(cfg)
            return img[:, :, 1], st
        end
        single(θ, φ, ρ) = (reshape(collect(500.0 .* world(θ, φ)), 3, 1), [500.0 * deg2rad(ρ) / 2])
        # solid-angle flux Σ L sin θ/θ (equidistant master) and centroid
        function oflux(L)
            res = size(L, 1)
            f = 0.0
            for j in 1:res, i in 1:res
                θ = hypot(i - 0.5 - res / 2, j - 0.5 - res / 2) / (res / 2) * π / 2
                θ <= π / 2 && (f += L[i, j] * (θ > 0 ? sin(θ) / θ : 1.0))
            end
            return f
        end
        centroid(L) = (sum(L[i, j] * i for i in axes(L, 1), j in axes(L, 2)), sum(L[i, j] * j for i in axes(L, 1), j in axes(L, 2))) ./ sum(L)
        # the direct pass gives a particle of fixed angular size the same flux in every direction,
        # also on the face diagonals (where the cube faces give a few per cent more)
        ρ = 3.0
        F0 = oflux(first(dome_lum(single(0.0, 0.0, ρ)..., 1.0)))
        for (θ, φ) in ((60.0, 45.0), (60.0, 0.0), (80.0, 135.0))
            @test oflux(first(dome_lum(single(θ, φ, ρ)..., 1.0))) ≈ F0 rtol = 0.01
        end
        # continuous with the cube faces away from their seams: flux and centroid
        for (θ, φ) in ((30.0, 20.0), (60.0, 0.0))
            Lf, Ld = first(dome_lum(single(θ, φ, ρ)..., 10.0)), first(dome_lum(single(θ, φ, ρ)..., 1.0))
            @test oflux(Ld) ≈ oflux(Lf) rtol = 0.01
            @test all(abs.(centroid(Ld) .- centroid(Lf)) .< 0.2)
        end
        # large splats on a sphere around the camera: no brightness step across the face seams
        rng = StableRNG(2)
        n = 60
        pos = zeros(3, n)
        for i in 1:n
            v = randn(rng, 3); pos[:, i] .= 500.0 .* v ./ sqrt(sum(abs2, v))
        end
        L, st = dome_lum(pos, fill(500.0 * sind(20.0), n), 1.0)
        function step(L, ψ)
            res = size(L, 1); R = res / 2; u = (cosd(ψ), sind(ψ)); nr = (-u[2], u[1])
            sp = sm = 0.0
            for r in range(60 / 90 * R, 88 / 90 * R; step=0.5), k in 1:3, sg in (1, -1)
                v = L[clamp(round(Int, R + r * u[1] + sg * k * nr[1] + 0.5), 1, res), clamp(round(Int, R + r * u[2] + sg * k * nr[2] + 0.5), 1, res)]
                sg > 0 ? (sp += v) : (sm += v)
            end
            return abs(2 * (sp - sm) / (sp + sm))
        end
        seams = [step(L, ψ) for ψ in (45, 135, 225, 315)]
        ctrl = [step(L, ψ + δ) for ψ in (45, 135, 225, 315) for δ in (-10, 10)]
        @test sum(seams) / 4 < 2 * sum(ctrl) / 8
        @test !isnothing(st.scratch.skip)
        # threaded CPU renderer and KernelAbstractions renderer agree
        Lk, _ = dome_lum(pos, fill(500.0 * sind(20.0), n), 1.0; renderer="kernels")
        @test maximum(abs.(Lk .- L)) <= 1.0e-5 * maximum(L)
        # dome_exact_radius = 0: every particle through the cube faces
        _, st0 = dome_lum(pos, fill(500.0 * sind(20.0), n), 0.0)
        @test isnothing(st0.scratch.skip)
        @test_throws ArgumentError splotch.config_from_dict(Dict{String,Any}(
            "input" => Dict("format" => "none"), "camera" => Dict("lookat" => [0.0, 1.0, 0.0], "projection" => "dome",
                                                                  "dome_exact_radius" => -1.0),
            "output" => Dict("file" => "t", "xres" => 64, "yres" => 64)))
    end

    @testset "full frame to file" begin
        cfg, raw = s2_config(SNAPS.s2)
        dir = mktempdir()
        raw2 = splotch.deep_merge(raw, Dict("output" => Dict("dir" => dir, "colorbar" => true, "raw" => true)))
        files = splotch.render(splotch.config_from_dict(raw2), raw2; io=nothing)
        @test isfile(only(files))
        @test isfile(joinpath(dir, "t00000.toml")) && isfile(joinpath(dir, "t00000.f32"))
        img = splotch.read_image(only(files))
        @test size(img) == (128, 128, 3)
        @test maximum(img[:, 1:100, :]) > 0.1
        # colour bars: species 1 at the bottom 10 rows, species 2 above
        cm = splotch.get_colormap("OldSplotch")
        c = splotch.colormap_rgb(cm, 64 / 128)
        @test img[65, 128, 1] ≈ floor(256 * c[1]) / 255 atol = 1 / 255
        c2 = splotch.colormap_rgb(splotch.get_colormap("Stars"), 64 / 128)
        @test img[65, 115, 2] ≈ min(floor(256 * c2[2]), 255) / 255 atol = 1 / 255
    end
end
