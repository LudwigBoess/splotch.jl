# Frame overlay: tick layout, time stamps, exact compositing, placement inside the frame and the
# dome circle, the curved dome layout, caching across frames, the colour ranges in the frame TOML,
# and validation.

"""S2 configuration with an overlay (colour bar of the gas, time stamp) merged in."""
function overlay_config(; colorbar=Dict{String,Any}(), time=Dict{String,Any}(), extra=Dict{String,Any}(), dir=mktempdir())
    _, raw = s2_config(SNAPS.s2)
    r = splotch.deep_merge(raw, Dict("output" => Dict("dir" => dir, "xres" => 320, "yres" => 180,
                                                      "overlay" => Dict("colorbar" => colorbar, "time" => time)),
                                     "species" => [Dict("colorbar" => Dict("label" => "T\\;[\\mathrm{K}]"))]))
    r = splotch.deep_merge(r, extra)
    return splotch.config_from_dict(r), r
end

"""Exact `round(o + (255 − α)·f/255)` of a premultiplied sprite over an image, in rational arithmetic."""
function composite_reference(img8, s::splotch.Sprite; flip_y=false)
    out = copy(img8)
    xres, yres = size(img8, 1), size(img8, 2)
    for j in axes(s.rgba, 2), i in axes(s.rgba, 1)
        x = s.at[1] + i; yw = s.at[2] + j
        (1 <= x <= xres && 1 <= yw <= yres) || continue
        y = flip_y ? yres - yw + 1 : yw
        a = Int(s.rgba[i, j, 4])
        for c in 1:3
            out[x, y, c] = floor(Int, Int(s.rgba[i, j, c]) + (255 - a) * Int(img8[x, y, c]) // 255 + 1 // 2)
        end
    end
    return out
end

@testset "overlay" begin
    @testset "ticks" begin
        # several decades: whole decades labelled, m × 10ⁿ minor ticks
        major, labels, minor = splotch.colorbar_ticks(1.7025995, 7.4866023, :log, "auto")
        @test major == 2.0:7.0
        @test labels == ["10^{$n}" for n in 2:7]
        @test all(1.7025995 <= m <= 7.4866023 for m in minor)
        @test all(any(isapprox(m, n + log10(k); atol=1e-12) for n in 1:7, k in 2:9) for m in minor)
        @test length(minor) == 4 + 5 * 8 + 2
        # more than max_labels decades: every k-th decade, the others as minor ticks
        major, labels, minor = splotch.colorbar_ticks(-45.0, -20.0, :log, "auto"; max_labels=8)
        @test major == -44.0:4.0:-20.0 && length(labels) <= 8
        @test sort(minor) == Float64[n for n in -45:-20 if mod(n, 4) != 0]
        # less than two decades: 1, 2, 5 × 10ⁿ
        major, labels, minor = splotch.colorbar_ticks(log10(4e-3), log10(6e-2), :log, "auto")
        @test labels == ["5 \\times 10^{-3}", "10^{-2}", "2 \\times 10^{-2}", "5 \\times 10^{-2}"]
        @test exp10.(major) ≈ [5e-3, 1e-2, 2e-2, 5e-2]
        # less than a factor 2.5: linear values at log positions
        major, labels, _ = splotch.colorbar_ticks(log10(300.0), log10(500.0), :log, "auto")
        @test exp10.(major) ≈ [300, 350, 400, 450, 500]
        @test labels == ["300", "350", "400", "450", "500"]
        # linear fields
        major, labels, minor = splotch.colorbar_ticks(0.0, 3.0, :linear, "auto")
        @test major == [0, 1, 2, 3] && labels == ["0", "1", "2", "3"]
        @test minor ≈ [0.2k for k in 1:14 if k % 5 != 0]
        _, labels, _ = splotch.colorbar_ticks(0.0, 3.0e7, :linear, "auto")
        @test labels == ["0", "10^{7}", "2 \\times 10^{7}", "3 \\times 10^{7}"]
        _, labels, _ = splotch.colorbar_ticks(-0.25, 0.25, :linear, "auto")
        @test labels == ["-0.2", "-0.1", "0.0", "0.1", "0.2"]
        # asinh fields: nice data values at asinh positions
        major, labels, _ = splotch.colorbar_ticks(asinh(-100.0), asinh(100.0), :asinh, "auto")
        @test major ≈ asinh.([-100, -50, 0, 50, 100]) && labels == ["-100", "-50", "0", "50", "100"]
        # explicit ticks (data units), outside the range dropped
        major, labels, _ = splotch.colorbar_ticks(2.0, 7.0, :log, [1e1, 1e3, 3e4, 2.5e6, 1e8])
        @test major ≈ log10.([1e3, 3e4, 2.5e6]) && labels == ["10^{3}", "3 \\times 10^{4}", "2.5 \\times 10^{6}"]
        major, labels, minor = splotch.colorbar_ticks(0.0, 10.0, :linear, [0, 2.5, 5, 7.5, 10])
        @test labels == ["0.0", "2.5", "5.0", "7.5", "10.0"] && isempty(minor)
        _, labels, _ = splotch.colorbar_ticks(0.0, 3.0e5, :linear, [0, 1.5e5, 3e5])
        @test labels == ["0", "1.5 \\times 10^{5}", "3.0 \\times 10^{5}"]
        # empty or degenerate ranges: no ticks
        @test all(isempty, splotch.colorbar_ticks(3.0, 3.0, :log, "auto"))
        @test all(isempty, splotch.colorbar_ticks(1.0f37, -1.0f37, :log, "auto"))
        @test isempty(last(splotch.colorbar_ticks(1.7, 7.5, :log, "auto"; minor=false)))
    end

    @testset "time stamps" begin
        units = splotch.UnitsSpec()
        tm(; kw...) = splotch.TimeOverlaySpec(; kw...)
        meta = splotch.SnapshotMeta(0.5, 1.0, 1.0e5, 0.24, 0.76, 0.72)
        # age against Cosmology.jl and the analytic flat ΛCDM age (no radiation)
        c = splotch.Cosmology.cosmology(h=0.72, OmegaM=0.24, OmegaK=0.0, OmegaR=0)
        ref = splotch.Cosmology.Unitful.ustrip(splotch.Cosmology.age(splotch.Cosmology.Gyr, c, 1.0))
        H0 = 0.72 * 100 / 3.0856775814913673e19                    # s⁻¹
        analytic = 2 / (3H0 * sqrt(0.76)) * asinh(sqrt(0.76 / 0.24) * 0.5^1.5) / 3.15576e16
        @test splotch.stamp_value(tm(), meta, units) ≈ ref rtol = 1e-10
        @test splotch.stamp_value(tm(), meta, units) ≈ analytic rtol = 1e-6
        @test splotch.stamp_text(tm(), meta, units) == "\$t = $(round(analytic; digits=2))\\;\\mathrm{Gyr}\$"
        @test splotch.stamp_value(tm(unit="Myr", offset=-100.0), meta, units) ≈ 1e3analytic - 100 rtol = 1e-6
        @test splotch.stamp_text(tm(quantity="redshift", format="%.3f"), meta, units) == "\$z = 1.000\$"
        @test splotch.stamp_text(tm(quantity="scale_factor", prefix=""), meta, units) == "\$0.50\$"
        @test splotch.stamp_text(tm(prefix="age \$t\$ = ", format="%.1f"), meta, units) ==
              "age \$t\$ = \$$(round(analytic; digits=1))\\;\\mathrm{Gyr}\$"
        # non-cosmological runs: simulation time in physical or internal units; age refused
        m2 = splotch.SnapshotMeta(2.5, 0.0, 1.0e3, 0.0, 0.0, 1.0)
        @test splotch.stamp_value(tm(quantity="time", unit="Myr"), m2, units) ≈ 2.5 * 3.085678e16 / 3.15576e13
        @test splotch.stamp_text(tm(quantity="time", format="%.1f"), m2, units) == "\$t = 2.5\$"
        @test_throws ArgumentError splotch.stamp_value(tm(), m2, units)
    end

    @testset "compositing is exact; flip_y mirrors" begin
        rng = StableRNG(5)
        for trial in 1:20
            w, h = rand(rng, 1:60), rand(rng, 1:40)
            a = rand(rng, Float32, w, h)
            a[rand(rng, w, h) .< 0.3] .= 0
            pm = cat((rand(rng, Float32, w, h) .* a for _ in 1:3)..., a; dims=3)
            s = splotch.Sprite(splotch.Canvas(pm), (rand(rng, -20:90), rand(rng, -20:60)))   # partly outside
            img = rand(rng, UInt8, 97, 61, 3)
            for flip in (false, true)
                @test splotch.composite!(copy(img), s; flip_y=flip) == composite_reference(img, s; flip_y=flip)
            end
            # flip_y = composite on the flipped image, flipped back
            @test splotch.composite!(copy(img), s; flip_y=true) == reverse(splotch.composite!(reverse(img; dims=2), s); dims=2)
        end
        # a written image with flip_y shows the overlay as without it (overlay pixels are opaque)
        cfg, raw = overlay_config(; colorbar=Dict("position" => "bottom"))
        st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
        img = splotch.render_float!(st, cfg)
        a = splotch.to_rgb_matrix(splotch.postprocess(st, cfg, img))
        cf = splotch.config_from_dict(splotch.deep_merge(raw, Dict("output" => Dict("flip_y" => true))))
        b = splotch.to_rgb_matrix(splotch.postprocess(st, cf, img); flip_y=true)
        bar, box = st.overlay.bars[only(keys(st.overlay.bars))]
        opaque = [bar.rgba[i, j, 4] == 255 for i in axes(bar.rgba, 1), j in axes(bar.rgba, 2)]
        @test count(opaque) > 1000
        @test all(a[bar.at[2]+j, bar.at[1]+i] == b[bar.at[2]+j, bar.at[1]+i] for i in axes(opaque, 1), j in axes(opaque, 2) if opaque[i, j])
    end

    @testset "placement: $o $p" for (o, p) in (("horizontal", "top"), ("horizontal", "bottom"), ("horizontal", "top_left"),
                                               ("horizontal", "bottom_right"), ("vertical", "left"), ("vertical", "right"),
                                               ("vertical", "top_right"), ("vertical", "bottom_left"))
        sp = splotch.SpeciesSpec(colormap="OldSplotch", color=splotch.FieldSpec(log=true),
                                 colorbar=splotch.ColorbarLabelSpec(label="T\\;[\\mathrm{K}]"))
        cb = splotch.ColorbarOverlaySpec(orientation=o, position=p)
        fs = 22.0
        s, box = splotch.colorbar_sprite(960, 540, fs, (1.0f0, 1.0f0, 1.0f0), cb, sp, 1.7, 7.5)
        ink = [(s.at[1] + i - 0.5, s.at[2] + j - 0.5) for i in axes(s.rgba, 1), j in axes(s.rgba, 2) if s.rgba[i, j, 4] > 0]
        xs, ys = first.(ink), last.(ink)
        @test 0 < minimum(xs) && maximum(xs) < 960 && 0 < minimum(ys) && maximum(ys) < 540
        # margin 0.5 fs to the edges named by the position (horizontal bars: their tick-label band)
        o == "vertical" && occursin("left", p) && @test minimum(xs) ≈ 0.5fs atol = 2
        o == "vertical" && occursin("right", p) && @test 960 - maximum(xs) ≈ 0.5fs atol = 2
        occursin("_left", p) && @test minimum(xs) ≈ 0.5fs atol = 2
        o == "vertical" && startswith(p, "top") && @test minimum(ys) ≈ 0.5fs atol = 2
        o == "vertical" && startswith(p, "bottom") && @test 540 - maximum(ys) ≈ 0.5fs atol = 2
        p in ("top", "bottom") && @test (minimum(xs) + maximum(xs)) / 2 ≈ 480 atol = 0.03 * 960
        # the colour bar's colours run from lo to hi along the bar (left to right, bottom to top)
        cm = splotch.get_colormap("OldSplotch")
        lo_c = round.(Int, 255 .* splotch.colormap_rgb(cm, 0.01)); hi_c = round.(Int, 255 .* splotch.colormap_rgb(cm, 0.99))
        near(c, t) = all(abs.(Int.(c) .- t) .<= 12)
        pix = [(s.at[1] + i, s.at[2] + j) for i in axes(s.rgba, 1), j in axes(s.rgba, 2)
               if s.rgba[i, j, 4] == 255 && near(s.rgba[i, j, 1:3], lo_c)]
        pixh = [(s.at[1] + i, s.at[2] + j) for i in axes(s.rgba, 1), j in axes(s.rgba, 2)
                if s.rgba[i, j, 4] == 255 && near(s.rgba[i, j, 1:3], hi_c)]
        @test !isempty(pix) && !isempty(pixh)
        o == "horizontal" ? @test(maximum(first.(pix)) < minimum(first.(pixh))) : @test(minimum(last.(pix)) > maximum(last.(pixh)))
        # a time stamp in the same corner clears the bar
        st = splotch.stamp_sprite("\$t = 1.0\$", 960, 540, fs, (1.0f0, 1.0f0, 1.0f0), startswith(p, "top") ? "top_left" : "bottom_left"; avoid=box)
        sb = (st.at[1], st.at[2], st.at[1] + size(st.rgba, 1), st.at[2] + size(st.rgba, 2))
        @test !splotch.boxes_overlap(sb, box, 0)
    end

    @testset "colour values that are already log10" begin
        sp = splotch.SpeciesSpec(colormap="ice", color=splotch.FieldSpec(),
                                 colorbar=splotch.ColorbarLabelSpec(label="j", scale="log10"))
        cb = splotch.ColorbarOverlaySpec()
        a, _ = splotch.colorbar_sprite(960, 540, 22.0, (1.0f0, 1.0f0, 1.0f0), cb, sp, -45.0, -39.5)
        sl = splotch.SpeciesSpec(colormap="ice", color=splotch.FieldSpec(log=true), colorbar=splotch.ColorbarLabelSpec(label="j"))
        b, _ = splotch.colorbar_sprite(960, 540, 22.0, (1.0f0, 1.0f0, 1.0f0), cb, sl, -45.0, -39.5)
        @test a.rgba == b.rgba && a.at == b.at                     # drawn like a log field over the same range
    end

    @testset "dome masters: overlay inside the circle" begin
        sp = splotch.SpeciesSpec(colormap="OldSplotch", color=splotch.FieldSpec(log=true),
                                 colorbar=splotch.ColorbarLabelSpec(label="T\\;[\\mathrm{K}]"))
        for (o, p) in (("horizontal", "top"), ("horizontal", "bottom_left"), ("vertical", "right"), ("vertical", "top_left"))
            s, _ = splotch.colorbar_sprite(512, 512, 20.0, (1.0f0, 1.0f0, 1.0f0), splotch.ColorbarOverlaySpec(orientation=o, position=p),
                                           sp, 1.7, 7.5; dome=true)
            @test all(splotch.in_dome(s.at[1] + i - 0.5, s.at[2] + j - 0.5, 512, 512)
                      for i in axes(s.rgba, 1), j in axes(s.rgba, 2) if s.rgba[i, j, 4] > 0)
        end
        for p in splotch.OVERLAY_POSITIONS
            s = splotch.stamp_sprite("\$t = 13.47\\;\\mathrm{Gyr}\$", 512, 512, 20.0, (1.0f0, 1.0f0, 1.0f0), p; dome=true)
            @test all(splotch.in_dome(s.at[1] + i - 0.5, s.at[2] + j - 0.5, 512, 512)
                      for i in axes(s.rgba, 1), j in axes(s.rgba, 2) if s.rgba[i, j, 4] > 0)
        end
    end

    @testset "dome masters: wrap_sprite geometry" begin
        res = 512
        R, δ = res / 2, π / res                                  # 90° per master radius
        row = splotch.Sprite(splotch.Canvas(cat((Float32[20 <= j <= 22 for i in 1:300, j in 1:41] for _ in 1:4)...; dims=3)), (0, 0))
        for great_circle in (false, true), (θd, φd) in ((80.0, 0.0), (60.0, 135.0), (85.0, -170.0))
            θc, φc = deg2rad(θd), deg2rad(φd)
            s = splotch.wrap_sprite(row, θc, φc, δ, R; great_circle)
            st, ct = sincos(θc); sp, cp = sincos(φc)
            C, E, S = (st * sp, st * cp, ct), (cp, -sp, 0.0), (ct * sp, ct * cp, -st)
            dot3(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
            off, along, w = Float64[], Float64[], Float64[]
            for j in axes(s.rgba, 2), i in axes(s.rgba, 1)
                a = s.rgba[i, j, 4]
                a > 0 || continue
                θ, φ = splotch.dome_angles(s.at[1] + i - 0.5, s.at[2] + j - 0.5, R)
                D = (sin(θ) * sin(φ), sin(θ) * cos(φ), cos(θ))
                # distance from the target curve and position along it, in master pixels
                push!(off, (great_circle ? asin(dot3(D, S)) : θ - θc) / δ)
                push!(along, (great_circle ? atan(dot3(D, E), dot3(D, C)) : rem2pi(φ - φc, RoundNearest) * st) / δ)
                push!(w, a)
            end
            e = range(extrema(along)...; length=21)
            dev = [abs(sum(w[m] .* off[m]) / sum(w[m])) for m in (e[k] .<= along .<= e[k+1] for k in 1:20)]
            @test maximum(dev) < 0.05                                # the row lies on its circle / great circle
            @test 300 <= maximum(along) - minimum(along) <= 302       # length kept (bilinear fringe ≤ 1 px per end)
        end
        # pixels beyond the rim stay empty
        full = splotch.Sprite(splotch.Canvas(ones(Float32, 300, 41, 4)), (0, 0))
        s = splotch.wrap_sprite(full, deg2rad(89.0), 0.0, δ, R)
        @test all((s.at[1] + i - 0.5 - R)^2 + (s.at[2] + j - 0.5 - R)^2 <= R^2
                  for i in axes(s.rgba, 1), j in axes(s.rgba, 2) if s.rgba[i, j, 4] > 0)
        # font size in degrees on the dome; panel in master pixels (δ per pixel)
        g = splotch.DomePanel(splotch.OverlaySpec(dome=splotch.DomeOverlaySpec(font_size=3.0)), res)
        @test g.fs == round(3 * res / 180) && g.w == round(120 * res / 180) && g.h == round(30 * res / 180)
        g0 = splotch.OverlaySpec(dome=splotch.DomeOverlaySpec(font_size=0.0))
        @test splotch.DomePanel(g0, res).fs == splotch.overlay_font_px(g0, res)
    end

    @testset "dome masters: curved overlay" begin
        res = 512
        R = res / 2
        cfgd(d) = first(overlay_config(; colorbar=Dict("position" => "bottom", "length" => 0.4), time=Dict("position" => "bottom_left"),
                                       extra=Dict("camera" => Dict("projection" => "dome"),
                                                  "output" => Dict("xres" => res, "yres" => res, "overlay" => Dict("dome" => d)))))
        ranges = [splotch.SpeciesRanges(splotch.FieldRange(1.7f0, 7.5f0), splotch.FieldRange(), splotch.FieldRange(), splotch.FieldRange())
                  for _ in 1:2]
        meta = splotch.SnapshotMeta(1.0, 0.0, 1.0e3, 0.3, 0.7, 0.7)
        pix(s) = Set((s.at[1] + i, s.at[2] + j) for i in axes(s.rgba, 1), j in axes(s.rgba, 2) if s.rgba[i, j, 4] > 0)
        angles(s) = [splotch.dome_angles(s.at[1] + i - 0.5, s.at[2] + j - 0.5, R) for i in axes(s.rgba, 1), j in axes(s.rgba, 2)
                     if s.rgba[i, j, 4] > 0]
        for d in (Dict{String,Any}(), Dict("path" => "elevation"), Dict("font_size" => 4.0, "azimuth" => 60.0, "elevation" => 10.0),
                  Dict("font_size" => 6.0))                     # the stamp moves above the bar
            cfg = cfgd(d)
            dome = cfg.output.overlay.dome
            cache = splotch.OverlayCache()
            img = splotch.draw_overlay!(zeros(UInt8, res, res, 3), cache, cfg, ranges, meta)
            lit = [(i - 0.5, j - 0.5) for i in 1:res, j in 1:res if any(img[i, j, :] .> 0)]
            @test length(lit) > 1000
            @test all((u - R)^2 + (v - R)^2 <= R^2 for (u, v) in lit)
            bar, stamp = only(values(cache.bars))[1], only(values(cache.stamps))
            @test isempty(intersect(pix(bar), pix(stamp)))
            # both above the panel's bottom edge; the bar centred on the panel azimuth, the stamp to its left
            for s in (bar, stamp)
                @test minimum(90 - rad2deg(first(a)) for a in angles(s)) >= dome.elevation - 0.2
            end
            φb = [rem2pi(last(a) - deg2rad(dome.azimuth), RoundNearest) for a in angles(bar)]
            @test abs(rad2deg(sum(extrema(φb)) / 2)) < 3
            φs = maximum(rem2pi(last(a) - deg2rad(dome.azimuth), RoundNearest) for a in angles(stamp))
            θs = minimum(first(a) for a in angles(bar))                 # top of the bar's legend
            @test φs < minimum(φb) || maximum(first(a) for a in angles(stamp)) < θs
            # sprites are reused for the next frame
            splotch.draw_overlay!(zeros(UInt8, res, res, 3), cache, cfg, ranges, meta)
            @test cache.built == 2
        end
        # curved = false: the flat layout of the master, fitted into the circle
        cfg = cfgd(Dict("curved" => false))
        img = splotch.draw_overlay!(zeros(UInt8, res, res, 3), splotch.OverlayCache(), cfg, ranges, meta)
        o = cfg.output.overlay
        fs = splotch.overlay_font_px(o, res)
        bar, box = splotch.colorbar_sprite(res, res, fs, (1.0f0, 1.0f0, 1.0f0), o.colorbar, cfg.species[1], 1.7f0, 7.5f0; dome=true)
        st = splotch.stamp_sprite(splotch.stamp_text(o.time, meta, cfg.input.units), res, res, fs, (1.0f0, 1.0f0, 1.0f0), "bottom_left";
                                  dome=true, avoid=box)
        ref = splotch.composite!(splotch.composite!(zeros(UInt8, res, res, 3), bar; flip_y=cfg.output.flip_y), st; flip_y=cfg.output.flip_y)
        @test img == ref
    end

    @testset "overlay cached across frames; colour ranges in the frame TOML" begin
        dir = mktempdir()
        frames = [Dict("camera" => Dict("position" => [500.0 + 30k, 500.0, 1600.0])) for k in 0:3]
        cfg, raw = overlay_config(; dir, extra=Dict("scenes" => Dict("frame" => frames)))
        st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
        files = [splotch.render_frame!(st, f) for f in splotch.plan_frames(cfg, raw)]
        splotch.wait_writes!(st)
        @test st.overlay.built == 2                       # one colour bar and one stamp for 4 frames
        @test length(st.overlay.bars) == 1 && length(st.overlay.stamps) == 1
        info = TOML.parsefile(splitext(files[1])[1] * ".toml")["frame_info"]
        @test info["color_range"] ≈ [[st.final[k].color.min, st.final[k].color.max] for k in 1:2]
        @test Float32.(info["color_range"][1]) == Float32[st.final[1].color.min, st.final[1].color.max]
        # each written frame = the frame without overlay with the cached sprites composited on top
        _, r0 = overlay_config(; dir=mktempdir(), extra=Dict("scenes" => Dict("frame" => frames)))
        delete!(r0["output"], "overlay")
        s0 = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
        meta = st.meta
        for (k, f) in enumerate(splotch.plan_frames(splotch.config_from_dict(r0), r0))
            plain = splotch.postprocess(s0, f.cfg, splotch.render_float!(s0, f.cfg))
            bar, box = only(values(st.overlay.bars))
            ref = splotch.composite!(splotch.composite!(plain, bar), only(values(st.overlay.stamps)))
            @test splotch.to_rgb_matrix(ref) == splotch.read_rgb8(files[k])
        end
        # a new range builds a new colour bar; the stamp text follows the snapshot time
        r2 = splotch.deep_merge(raw, Dict("species" => [Dict("color" => Dict("min" => 2.0))]))
        splotch.render_frame!(st, splotch.plan_frames(splotch.config_from_dict(r2), r2)[1])
        splotch.wait_writes!(st)
        @test length(st.overlay.bars) == 2
        @test st.final[1].color.min == 2.0f0
        @test all(k -> occursin("13.47", k[1]), keys(st.overlay.stamps))     # age of the S2 header (z = 0)
    end

    @testset "no overlay on box faces" begin
        cfg, raw = overlay_config(; extra=Dict("camera" => Dict("box" => true)))
        st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
        f = splotch.plan_frames(cfg, raw)[1]
        img = splotch.render_float!(st, f.cfg)
        r0 = splotch.deep_merge(raw, Dict()); delete!(r0["output"], "overlay")
        f0 = splotch.plan_frames(splotch.config_from_dict(r0), r0)[1]
        @test splotch.postprocess(st, f.cfg, img) == splotch.postprocess(st, f0.cfg, img)
        @test st.overlay.built == 0
    end

    @testset "validation" begin
        bad(extra) = @test_throws ArgumentError overlay_config(; extra)
        ov(d) = Dict("output" => Dict("overlay" => d))
        bad(ov(Dict("colorbar" => Dict("position" => "left"))))                                 # horizontal bar at a side
        bad(ov(Dict("colorbar" => Dict("orientation" => "vertical", "position" => "top"))))
        bad(ov(Dict("colorbar" => Dict("orientation" => "diagonal"))))
        bad(ov(Dict("colorbar" => Dict("species" => "dust"))))
        bad(ov(Dict("colorbar" => Dict("length" => 1.5))))
        bad(ov(Dict("colorbar" => Dict("thickness" => 0.0))))
        bad(ov(Dict("colorbar" => Dict("max_labels" => 0))))
        bad(ov(Dict("time" => Dict("quantity" => "lookback"))))
        bad(ov(Dict("time" => Dict("unit" => "fortnight"))))
        bad(ov(Dict("time" => Dict("quantity" => "redshift", "unit" => "Gyr"))))
        bad(ov(Dict("time" => Dict("format" => "Myr"))))
        bad(ov(Dict("time" => Dict("format" => "%.1f %.1f"))))
        bad(ov(Dict("time" => Dict("position" => "middle"))))
        bad(ov(Dict("color" => "not-a-colour")))
        bad(ov(Dict("font_size" => 0.0)))
        bad(ov(Dict("dome" => Dict("path" => "geodesic"))))
        bad(ov(Dict("dome" => Dict("font_size" => -1.0))))
        bad(ov(Dict("dome" => Dict("width" => 0.0))))
        bad(ov(Dict("dome" => Dict("height" => 0.0))))
        bad(ov(Dict("dome" => Dict("elevation" => -1.0))))
        bad(ov(Dict("dome" => Dict("elevation" => 70.0, "height" => 20.0))))                    # beyond the zenith
        bad(ov(Dict("dome" => Dict("tilt" => 10.0))))
        bad(Dict("output" => Dict("unknown_overlay_key" => 1, "overlay" => Dict("size" => 3))))
        bad(Dict("species" => [Dict("colorbar" => Dict("ticks" => "some"))]))
        bad(Dict("species" => [Dict("colorbar" => Dict("ticks" => [-1.0, 10.0]))]))
        bad(Dict("species" => [Dict("colorbar" => Dict("scale" => "log10"))]))                  # the gas colour has log = true
        bad(Dict("species" => [Dict("colorbar" => Dict("scale" => "ln"))]))
        # the C++ colour-bar rows sit at the bottom of the written image (top with flip_y)
        bad(Dict("output" => Dict("colorbar" => true, "overlay" => Dict("colorbar" => Dict("position" => "bottom")))))
        bad(Dict("output" => Dict("colorbar" => true)))                                          # stamp bottom left
        bad(Dict("output" => Dict("colorbar" => true, "flip_y" => true, "overlay" => Dict("time" => Dict("position" => "bottom_left")))))
        cfg, _ = overlay_config(; time=Dict("position" => "top_right"), extra=Dict("output" => Dict("colorbar" => true)))
        @test cfg.output.colorbar
        cfg, _ = overlay_config(; colorbar=Dict("orientation" => "vertical", "position" => "bottom_right", "species" => "stars"),
                                time=Dict("quantity" => "redshift", "format" => "%.3f", "prefix" => ""))
        @test splotch.colorbar_species(cfg) == 2
        @test cfg.species[1].colorbar.label == "T\\;[\\mathrm{K}]"
        # the legend does not belong to the particle data: changing it keeps the data cache
        c1, _ = overlay_config()
        c2, _ = overlay_config(; extra=Dict("species" => [Dict("colorbar" => Dict("label" => "x", "ticks" => [1.0e3]))]))
        @test splotch.data_key(c1) == splotch.data_key(c2)
    end
end
