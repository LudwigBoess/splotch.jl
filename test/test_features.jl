# Custom readers, palette previews, analysis mode, frame planning, stop file, range freezing.

@testset "features" begin
    @testset "custom reader equals the Gadget path" begin
        d = syn_s2_data()
        splotch.register_functions!(Dict("syn_reader" => ctx -> (pos=d.gpos, hsml=d.ghsml, color=d.gu, intensity=d.grho,
                                                                 species=ones(Int, length(d.gu)))))
        cfg, raw = s2_config(SNAPS.s2; ptypes=(0,))
        a = Array(splotch.render_float!(splotch.RenderState(splotch.get_backend("cpu"); io=nothing), cfg))
        rc = splotch.deep_merge(raw, Dict("input" => Dict("format" => "custom", "reader" => "syn_reader",
                                                          "files" => ["dummy"], "snapshot" => "")))
        b = Array(splotch.render_float!(splotch.RenderState(splotch.get_backend("cpu"); io=nothing), splotch.config_from_dict(rc)))
        @test maximum(abs.(a .- b)) <= 1e-5 * maximum(a)
        splotch.register_functions!(Dict("bad_reader" => ctx -> (pos=zeros(3, 2), hsml=[1.0])))
        rb = splotch.deep_merge(rc, Dict("input" => Dict("reader" => "bad_reader")))
        @test_throws ArgumentError splotch.load_raw(splotch.config_from_dict(rb))
    end

    @testset "palette preview (format none)" begin
        dir = mktempdir()
        raw = Dict{String,Any}("input" => Dict("format" => "none"),
                               "species" => [Dict("colormap" => "OldSplotch")],
                               "camera" => Dict("lookat" => [0.0, 0.0, 0.0]),
                               "output" => Dict("file" => "pal", "dir" => dir, "xres" => 64, "yres" => 10, "colorbar" => true))
        f = only(splotch.render(splotch.config_from_dict(raw), raw; io=nothing))
        img = splotch.read_image(f)
        c = splotch.colormap_rgb(splotch.get_colormap("OldSplotch"), 32 / 64)
        @test img[33, 5, 1] ≈ floor(256 * c[1]) / 255 atol = 1 / 255
    end

    @testset "analyze_only prints a starting configuration" begin
        raw = Dict{String,Any}("input" => Dict("snapshot" => SNAPS.s2), "camera" => Dict("lookat" => [0.0, 0.0, 0.0]),
                               "output" => Dict("file" => "x"), "diagnostics" => Dict("analyze_only" => true))
        io = IOBuffer()
        splotch.render(splotch.config_from_dict(raw), raw; io)
        out = String(take!(io))
        @test occursin("Type 0 (gas): $SYN_NGAS", out)
        @test occursin("Type 4 (stars): $SYN_NSTAR", out)
        snippet = TOML.parse(out[findfirst("[camera]", out)[1]:end])
        @test haskey(snippet, "output")
    end

    @testset "stereo and box frame planning" begin
        cfg, raw = s2_config(SNAPS.s2)
        fs = splotch.plan_frames(cfg, splotch.deep_merge(raw, Dict("camera" => Dict("eye_separation" => 2.0))))
        @test [basename(f.name) for f in fs] == ["right_t00000", "left_t00000"]
        @test fs[1].cfg.camera.center == [500.0, 500.0, 1600.0]
        @test fs[1].cfg.camera.position[1] > 500 > fs[2].cfg.camera.position[1]
        fb = splotch.plan_frames(cfg, splotch.deep_merge(raw, Dict("camera" => Dict("box" => true))))
        @test [basename(f.name) for f in fb] == ["box$(j)_t00000" for j in 1:6]
        @test all(f -> f.cfg.camera.fov == 90, fb)
        @test_throws ArgumentError splotch.plan_frames(cfg, splotch.deep_merge(raw, Dict("camera" => Dict("box" => true, "eye_separation" => 1.0))))
    end

    @testset "stop file and first_frame ranges across frames" begin
        dir = mktempdir()
        cfg, raw = s2_config(SNAPS.s2)
        frames = [Dict("camera" => Dict("position" => [500.0, 500.0, 1600.0 + 50k])) for k in 0:3]
        r = splotch.deep_merge(raw, Dict("output" => Dict("dir" => dir, "write_config" => false),
                                         "scenes" => Dict("frame" => frames)))
        cd(dir) do
            files = splotch.render(splotch.config_from_dict(r), r; io=nothing)
            @test length(files) == 4
            # a stop file older than the run start is ignored
            touch("stop")
            sleep(1.1)
            files = splotch.render(splotch.config_from_dict(r), r; io=nothing)
            @test length(files) == 4
            # a stop file touched during the run ends it after the current frame: frames differ in
            # brightness (new data each frame); the colour hook touches "stop" at the second load
            # (prefetch off, so the second load happens during the second frame)
            calls = Ref(0)
            splotch.register_functions!(Dict("touch_stop" => ctx -> begin
                calls[] += 1
                calls[] == 2 && (sleep(1.1); touch("stop"))
                splotch.read_block(ctx, "U")
            end))
            fr = [Dict("species" => [Dict("brightness" => 1.0 + k)]) for k in 0:3]
            rs = splotch.deep_merge(raw, Dict("output" => Dict("dir" => dir, "write_config" => false),
                                              "parallel" => Dict("prefetch" => false),
                                              "species" => [Dict("color" => Dict("block" => "XXXX", "function" => "touch_stop"))],
                                              "scenes" => Dict("frame" => fr)))
            files = splotch.render(splotch.config_from_dict(rs), rs; io=nothing)
            @test length(files) == 2
        end
        # first_frame: the colour range of frame 1 is reused although frame 2 has other data
        r2 = splotch.deep_merge(raw, Dict("species" => [Dict("color" => Dict("range" => "first_frame"))],
                                          "scenes" => Dict("frame" => [Dict("input" => Dict("snapshot" => SNAPS.s2)),
                                                                       Dict("input" => Dict("snapshot" => SNAPS.s3))])))
        st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
        fs = splotch.plan_frames(splotch.config_from_dict(r2), r2)
        splotch.ensure_data!(st, fs[1].cfg)
        fr = copy(st.ranges.frozen)
        splotch.ensure_data!(st, fs[2].cfg)
        @test st.ranges.frozen == fr
        @test haskey(fr, (1, :color))
    end

    @testset "image files written in the background" begin
        dir = mktempdir()
        cfg, raw = s2_config(SNAPS.s2)
        frames = [Dict("camera" => Dict("position" => [500.0, 500.0, 1600.0 + 50k])) for k in 0:2]
        r = splotch.deep_merge(raw, Dict("output" => Dict("dir" => dir, "write_config" => true, "raw" => true),
                                         "scenes" => Dict("frame" => frames)))
        files = splotch.render(splotch.config_from_dict(r), r; io=nothing)
        @test length(files) == 3 && all(isfile, files)
        @test all(f -> isfile(splitext(f)[1] * ".toml") && isfile(splitext(f)[1] * ".f32"), files)
        # a failed write reaches the caller (the output directory is a file)
        bad = joinpath(dir, "not_a_dir")
        touch(bad)
        rb = splotch.deep_merge(r, Dict("output" => Dict("dir" => joinpath(bad, "sub"))))
        @test_throws Exception splotch.render(splotch.config_from_dict(rb), rb; io=nothing)
    end
end
