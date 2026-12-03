# Time interpolation on S4: analytic cubic trajectories, IDs shuffled across sub-files.

function s4_config(mode)
    t = """
    [input]
    snapshot = "$(SNAPS.s4)_%03d"
    fidx = 0.4
    interpolation = { mode = $mode }
    [[species]]
    ptype = 0
    size = { block = "HSML" }
    intensity = { block = "RHO" }
    colormap = "OldSplotch"
    [[species]]
    ptype = 4
    size = { block = "HSML" }
    intensity = { block = "RHO" }
    colormap = "Stars"
    [camera]
    position = [500, 500, 2000]
    lookat = [500, 500, 500]
    sky = [0, 1, 0]
    [output]
    file = "t"
    xres = 64
    """
    return splotch.config_from_dict(TOML.parse(t))
end

periodic_diff(a, b) = (d = mod(a - b + SYN_BOX / 2, SYN_BOX) - SYN_BOX / 2; d)

@testset "time interpolation" begin
    tr = S4TRUTH
    m1 = splotch.SnapshotMeta(tr.a1, 1 / tr.a1 - 1, SYN_BOX, 0.3, 0.7, 0.7)
    m2 = splotch.SnapshotMeta(tr.a2, 1 / tr.a2 - 1, SYN_BOX, 0.3, 0.7, 0.7)
    vf = splotch.velocity_factors(m1, m2, splotch.UnitsSpec())
    @test vf[1] ≈ tr.vf1 rtol = 1e-6
    @test vf[2] ≈ tr.vf2 rtol = 1e-6

    @testset "ID matching with duplicates" begin
        p, o1, o2 = splotch.match_ids(UInt64[5, 3, 3, 9, 3], UInt64[3, 7, 3, 5])
        @test sort(p) == sort([(2, 1), (3, 3), (1, 4)])
        @test sort(o1) == [4, 5]
        @test o2 == [2]
    end

    # exactly at snapshot 000 only that snapshot is read
    s0, _ = splotch.interpolate_snapshots(s4_config(2), 0, 1, 0.0)
    @test sum(length(last(p)) for p in s0) == tr.ngas - 100 + tr.nstar

    for mode in (1, 2, 3), frac in (0.2, 0.4, 1.0)
        cfg = s4_config(mode)
        slices, meta = splotch.interpolate_snapshots(cfg, 0, 1, frac)
        st = splotch.LAST_INTERPOLATION[].stats
        @test st[1].pairs == tr.ngas - 200 && st[1].only1 == 100 && st[1].only2 == 100
        @test st[2].pairs == tr.nstar
        gas = only(s for (t, s) in slices if t == 1)
        # truth: linear between the end points (mode 1) or the cubic trajectory (modes 2, 3 at ends)
        n = tr.ngas - 200
        xof(f) = tr.c0 .+ tr.c1 .* f .+ tr.c2 .* f^2 .+ tr.c3 .* f^3
        # matched particles come first, in ID order of snapshot 1 (= index order here)
        ids = (collect(1:tr.ngas+tr.nstar) .* 7 .+ 3)
        matched = setdiff(1:tr.ngas, vcat(collect(tr.only1), collect(tr.only2)))
        x0 = xof(0.0)[:, matched]; x1 = xof(1.0)[:, matched]
        truth = mode == 1 ? x0 .* (1 - frac) .+ x1 .* frac : xof(frac)[:, matched]
        # relative to the magnitude of the stored (wrapped) coordinate; orbital interpolation
        # (mode 3) is exact only at f = 0 for general cubic trajectories
        if mode < 3
            err = maximum(abs.(periodic_diff.(Float64.(gas.pos[:, 1:n]), truth)) ./ max.(mod.(truth, SYN_BOX), 1.0))
            @test err <= 1e-5
        end
        # intensity: linear for pairs, faded for appearing/disappearing particles
        @test gas.intensity[1:n] ≈ Float32.((1 - frac) .* tr.rho1[matched] .+ frac .* tr.rho2[matched]) rtol = 1e-6
        @test gas.intensity[n+1:n+100] ≈ Float32.((1 - frac) .* tr.rho1[collect(tr.only1)]) rtol = 1e-6
        @test gas.intensity[n+101:end] ≈ Float32.(frac .* tr.rho2[collect(tr.only2)]) rtol = 1e-6
        @test meta.time ≈ (1 - frac) * tr.a1 + frac * tr.a2
    end

    @testset "orbital root equals the C++ Newton root" begin
        # C++ Newton iteration on dvdx(1 − cos a) − a sin a, stopped at |dvdx − a/tan(a/2)| ≤ 1e-6
        function cpp_root(dvdx)
            xx = 6.25; yy = abs(xx / tan(0.5xx)); sc = (dvdx + yy) / (yy + 2) * xx
            g = (sc / tan(0.5sc) + yy) / (yy + 2) * xx
            corr = -0.0063529879 * exp(0.062027583 * g^1.8925764) * g^0.42990545 *
                   (g - 3.2518792) * abs(g - 3.2518792)^-0.015337119 *
                   (g - 5.8155169) * abs(g - 5.8155169)^-0.017165266 * (g - 6.25) * abs(g - 6.25)^0.16812639
            a = g + corr; it = 0
            while abs(dvdx - a / tan(0.5a)) > 1e-6 && it < 10
                da = -(dvdx * (1 - cos(a)) - a * sin(a)) / ((dvdx - 1) * sin(a) - a * cos(a))
                a = a + da < 0 ? 0.95a : a + da
                it += 1
            end
            return it >= 10 ? nothing : a
        end
        rng = StableRNG(5)
        nsame = 0; nother = 0; nfail = 0; worst_res = 0.0; worst = 0.0
        for _ in 1:20_000
            dvdx = min(1.99, randn(rng) * 10)
            a = splotch.orbital_root(dvdx)
            worst_res = max(worst_res, abs(dvdx - a / tan(a / 2)))
            c = cpp_root(dvdx)
            isnothing(c) && (nfail += 1; continue)
            (0 < c < 2π) || (nother += 1; continue)
            nsame += 1
            # |Δa| allowed by the C++ residual tolerance: 1e-6 / |d(a/tan(a/2))/da|
            slope = abs(1 / tan(a / 2) - a / (2 * sin(a / 2)^2))
            worst = max(worst, abs(a - c) * slope / 1e-6)
        end
        println("orbital roots: $nsame in (0, 2π), $nother on another branch, $nfail C++ failures (of 20000)")
        @test worst_res <= 1e-9
        @test worst <= 1.5
        @test nsame >= 19_900
    end

    @testset "orbital interpolation reproduces end points and slopes" begin
        for (x1, x2, w1, w2) in ((0.0, 1.0, 0.3, 0.5), (2.0, -1.0, -1.0, -4.0), (5.0, 5.5, 0.1, 0.9))
            @test splotch.orbital(x1, x2, w1, w2, 0.0) ≈ x1 atol = 1e-9
            dvdx = (w1 + w2) / (x2 - x1)
            dvdx < 1.99 && @test splotch.orbital(x1, x2, w1, w2, 1.0) ≈ x2 atol = 1e-6
            h = 1e-6
            @test (splotch.orbital(x1, x2, w1, w2, h) - x1) / h ≈ w1 rtol = 1e-4
        end
        @test isnothing(splotch.orbital(1.0, 1.0, 0.1, 0.2, 0.5))
    end

    @testset "interpolated sequence with prefetch, ending exactly on the last snapshot" begin
        cfg = s4_config(2)
        dir = mktempdir()
        raw = splotch.deep_merge(splotch.config_to_dict(cfg),
                                 Dict("output" => Dict("dir" => dir, "raw" => true, "write_config" => false),
                                      "parallel" => Dict("prefetch" => true),
                                      "scenes" => Dict("frame" => [Dict("input" => Dict("fidx" => f)) for f in (0.0, 0.5, 1.0)])))
        files = splotch.render(splotch.config_from_dict(raw), raw; io=nothing)
        @test length(files) == 3
        # fidx = 1.0 equals the plain render of snapshot 001
        r1 = splotch.deep_merge(splotch.config_to_dict(cfg), Dict("input" => Dict("fidx" => 1.0, "interpolation" => Dict("mode" => 0))))
        a = Array(splotch.render_float!(splotch.RenderState(splotch.get_backend("cpu"); io=nothing), splotch.config_from_dict(r1)))
        b = permutedims(reshape(reinterpret(Float32, read(joinpath(dir, "t00002.f32"))), 3, 64, 64), (2, 3, 1))
        @test maximum(abs.(a .- b)) <= 1e-5 * maximum(a)
    end

    @testset "interpolated frame renders" begin
        cfg = s4_config(2)
        st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
        img = Array(splotch.render_float!(st, cfg))
        @test maximum(img) > 0
    end
end
