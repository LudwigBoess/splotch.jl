# Particle preparation on the device (KA CPU backend) against the host reference path
# (`prepare_particles`, `interpolate_snapshots`): data ranges, clamping, colourisation, read order,
# and time interpolation of a resident snapshot pair, including the Float32 orbital solve.

"""Render input of `cfg` prepared on the device, its data ranges and the render state."""
function device_prepare(cfg)
    st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
    splotch.load_device_raw!(st, cfg)
    data = splotch.raw_ranges(st, cfg)
    final = splotch.final_ranges(data, cfg, st.ranges)
    d = splotch.colorize_raw!(st, cfg, final)
    return d, data, st
end

"""Render input of `cfg` prepared on the host and its data ranges."""
function host_prepare(cfg)
    slices, meta = splotch.load_raw(cfg)
    p, r = splotch.prepare_particles(slices, cfg, meta, splotch.RangeState(); io=nothing)
    return p, r.data
end

relerr(a, b) = maximum(abs.(a .- b); init=0.0f0) / max(maximum(abs.(b); init=0.0f0), floatmin(Float32))

ranges_close(a::splotch.FieldRange, b::splotch.FieldRange) =
    isapprox(a.min, b.min; rtol=1e-6) && isapprox(a.max, b.max; rtol=1e-6)

"""S2 configuration with the species tables modified by `f!(raw)`."""
function s2_variant(f!; snap=SNAPS.s2, extra="")
    _, raw = s2_config(snap; extra)
    f!(raw)
    return splotch.config_from_dict(raw)
end

"""C++ Newton iteration for `a/tan(a/2) = dvdx` (scenemaker.cc), `nothing` if it fails."""
function cpp_newton_root(dvdx)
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

"""Float32 orbital position at `f` from the device coefficients (Hermite if no orbital fit)."""
function orbital32(x1, x2, w1, w2, f)
    ok, a1, a2, A = splotch.orbital_coefs32(Float32(x1), Float32(x2), Float32(w1), Float32(w2))
    ok || return nothing
    θ = A * Float32(f)
    return Float32(x1) - 2.0f0 * a1 * sin(0.5f0 * θ)^2 + a2 * sin(θ)
end

@testset "device preparation" begin
    absorb = Dict("block" => "RHO", "log" => true)
    variants = [
        "additive" => s2_variant(identity),
        "multi-file read order" => s2_variant(identity; snap=SNAPS.s3),
        "independent absorption" => s2_variant(r -> (r["species"][1]["absorption"] = absorb;
                                                     r["species"][1]["absorption_colormap"] = "WhiteWhite";
                                                     r["species"][1]["absorption_factor"] = 3.0);
                                               extra="[render]\na_eq_e = false"),
        "vector absorption, multi-file" => s2_variant(r -> (r["species"][1]["absorption"] =
                                                                Dict("block" => "VEL", "vector" => true, "log" => false));
                                                      snap=SNAPS.s3, extra="[render]\na_eq_e = false"),
        "vector colour asinh" => s2_variant(r -> r["species"][1]["color"] =
                                                Dict("block" => "VEL", "vector" => true, "log" => false, "asinh" => true)),
        "overrides, reversed map, no normalisation" =>
            s2_variant(r -> (r["species"][1]["intensity"]["normalize"] = false; r["species"][1]["colormap_reverse"] = true;
                             r["species"][2]["color"]["min"] = 0.5; r["species"][2]["color"]["max"] = 0.9;
                             r["species"][1]["brightness"] = 2.5)),
    ]
    for (name, cfg) in variants
        @testset "$name" begin
            d, data, st = device_prepare(cfg)
            h, hdata = host_prepare(cfg)
            @test d.n == length(h)
            for t in eachindex(cfg.species), f in (:color, :intensity, :size, :absorption)
                @test ranges_close(getfield(data[t], f), getfield(hdata[t], f))
            end
            n = d.n
            for f in (:x, :y, :z, :r)
                @test Array(getfield(d, f))[1:n] == getfield(h, f)
            end
            for f in (:er, :eg, :eb)
                @test relerr(Array(getfield(d, f))[1:n], getfield(h, f)) <= 1e-6
            end
            @test d.indep == splotch.has_absorption(h)
            if d.indep
                for f in (:ar, :ag, :ab, :abias)
                    @test relerr(Array(getfield(d, f))[1:n], getfield(h, f)) <= 1e-6
                end
            end
            # the species of each particle in read order
            @test Array(st.layout[1])[1:n] == h.species
        end
    end

    @testset "rendered image equals the host-prepared render" begin
        cfg = variants[3][2]
        st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
        a = Array(splotch.render_float!(st, cfg))
        h, _ = host_prepare(cfg)
        b = Array(splotch.render_image!(splotch.RenderScratch(splotch.get_backend("cpu")),
                                        splotch.DeviceParticles(splotch.get_backend("cpu"), h),
                                        splotch.frame_geometry(cfg; boxsize=h.meta.boxsize), cfg.render))
        @test relerr(a, b) <= 1e-5
    end

    @testset "interpolation of a resident pair (S4)" begin
        tr = S4TRUTH
        n = tr.ngas - 200
        xof(f) = tr.c0 .+ tr.c1 .* f .+ tr.c2 .* f^2 .+ tr.c3 .* f^3
        matched = setdiff(1:tr.ngas, vcat(collect(tr.only1), collect(tr.only2)))
        for mode in (1, 2, 3)
            cfg = s4_config(mode)
            st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
            inp = splotch.pair_inputs(cfg)
            splotch.build_pair!(st, cfg, inp, :s4)
            for frac in (0.2, 0.4, 1.0)
                splotch.interpolate_raw!(st, cfg, frac)
                B = st.buf
                pos = vcat(B.x[1:n]', B.y[1:n]', B.z[1:n]')
                I = B.F[1:tr.ngas, 1]
                x0 = xof(0.0)[:, matched]; x1 = xof(1.0)[:, matched]
                truth = mode == 1 ? x0 .* (1 - frac) .+ x1 .* frac : xof(frac)[:, matched]
                if mode < 3
                    err = maximum(abs.(periodic_diff.(Float64.(pos), truth)) ./ max.(mod.(truth, SYN_BOX), 1.0))
                    @test err <= 1e-5
                end
                @test I[1:n] ≈ Float32.((1 - frac) .* tr.rho1[matched] .+ frac .* tr.rho2[matched]) rtol = 1e-6
                @test I[n+1:n+100] ≈ Float32.((1 - frac) .* tr.rho1[collect(tr.only1)]) rtol = 1e-6
                @test I[n+101:end] ≈ Float32.(frac .* tr.rho2[collect(tr.only2)]) rtol = 1e-6
                @test st.meta.time ≈ (1 - frac) * tr.a1 + frac * tr.a2
                # device vs host interpolation, all particles of both species
                hs, _ = splotch.interpolate_snapshots(cfg, 0, 1, frac)
                hp = reduce(hcat, [s.pos for (t, s) in hs])
                dp = vcat(B.x[1:st.npart]', B.y[1:st.npart]', B.z[1:st.npart]')
                e = vec(maximum(abs.(dp .- hp) ./ max.(abs.(hp), 1.0f0); dims=1))
                if mode < 3
                    @test maximum(e) <= 1e-5
                else
                    @test count(<=(1e-5), e) >= 0.999 * length(e)
                    @test maximum(e) <= 1e-3
                end
                @test B.r[1:st.npart] ≈ reduce(vcat, [s.r for (t, s) in hs]) rtol = 1e-6
            end
            @test splotch.LAST_INTERPOLATION[].stats[1].pairs == tr.ngas - 200
        end
    end

    @testset "Float32 orbital root vs the C++ Newton root" begin
        # The C++ residual tolerance 1e-6 corresponds to |Δa| = 1e-6/|g'(a)| (g(a) = a/tan(a/2)),
        # which for |dv/dx| ≳ 5 is below the Float32 resolution of a. Bound: C++ tolerance plus the
        # Float32 resolution, i.e. half an ulp of the root plus the Float32 evaluation error of g
        # near the root, 8 eps32 |d| / |g'(a)|.
        rng = StableRNG(5)
        nsame = 0; nok = 0; nres = 0; nres_ok = 0; worst = 0.0
        for _ in 1:20_000
            dvdx = min(1.99, randn(rng) * 10)
            a = Float64(splotch.orbital_root32(Float32(dvdx)))
            c = cpp_newton_root(dvdx)
            (isnothing(c) || !(0 < c < 2π)) && continue
            nsame += 1
            slope = abs(1 / tan(c / 2) - c / (2 * sin(c / 2)^2))
            tol_cpp = 1.5e-6 / slope
            tol = tol_cpp + 0.5 * eps(Float32(c)) + 8 * eps(Float32) * abs(dvdx) / slope
            nok += abs(a - c) <= tol
            if tol_cpp >= eps(Float32(c))
                nres += 1; nres_ok += abs(a - c) <= tol_cpp
            end
            worst = max(worst, (abs(a - c) - tol_cpp) / eps(Float32(c)))
        end
        println("Float32 orbital roots: $nok of $nsame within the C++ tolerance plus the Float32 resolution; " *
                "$nres_ok of $nres within the C++ tolerance where it is at least one Float32 ulp; largest excess over the C++ tolerance " *
                "$(round(worst; digits=2)) ulp")
        @test nok == nsame
        @test nsame >= 19_900
    end

    @testset "Float32 orbital positions vs Float64" begin
        # 99.9 % within 1e-5 and all within 1e-3 of max(|x|, |Δx| + |w1| + |w2|)
        rng = StableRNG(7)
        errs = Float64[]
        for _ in 1:20_000
            x1 = 1e4 * rand(rng); dx = (1 + 99 * rand(rng)) * rand(rng, (-1, 1))
            w1 = 100 * randn(rng); w2 = 100 * randn(rng)
            x2 = x1 + Float64(Float32(x1 + dx) - Float32(x1))     # end point exactly representable
            for f in (0.25, 0.5, 0.75)
                o32 = orbital32(x1, x2, w1, w2, f)
                o64 = splotch.orbital(x1, x2, w1, w2, f)
                (isnothing(o32) || isnothing(o64)) && continue
                push!(errs, abs(o32 - o64) / max(abs(o64), abs(dx) + abs(w1) + abs(w2)))
            end
        end
        @test count(<=(1e-5), errs) >= 0.999 * length(errs)
        @test maximum(errs) <= 1e-3
    end
end
