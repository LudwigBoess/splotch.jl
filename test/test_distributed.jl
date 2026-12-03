# Distributed rendering with local worker processes: frame mode and data mode against the
# single-process result.
using Distributed

read_f32(path, xres, yres) = permutedims(reshape(reinterpret(Float32, read(path)), 3, xres, yres), (2, 3, 1))

function dist_config(snap; frames=1, extra=Dict{String,Any}(), dir=mktempdir())
    cfg, raw = s2_config(snap)
    r = splotch.deep_merge(raw, Dict("output" => Dict("dir" => dir, "raw" => true, "xres" => 96, "yres" => 80)))
    if frames > 1
        r = splotch.deep_merge(r, Dict("scenes" => Dict("frame" => [Dict("camera" => Dict("position" => [500.0 + 40k, 500.0, 1600.0]))
                                                                for k in 0:frames-1])))
    end
    r = splotch.deep_merge(r, extra)
    return splotch.config_from_dict(r), r, dir
end

@testset "distributed" begin
    project = dirname(Base.active_project())
    pids = addprocs(3; exeflags=`--startup-file=no --project=$project`)
    try
        Distributed.remotecall_eval(Main, pids, :(using splotch))
        # single-process references
        cref, rref, dref = dist_config(SNAPS.s3; frames=4)
        rmprocs_tmp = workers()
        ref = splotch.render(splotch.config_from_dict(rref), rref; io=nothing) # workers exist -> distributed
        @test length(ref) == 4
        @testset "frame mode equals the single-process render" begin
            # single process: render each frame with a local state
            st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
            for f in splotch.plan_frames(cref, rref)
                a = Array(splotch.render_float!(st, f.cfg))
                b = read_f32(f.name * ".f32", 96, 80)
                @test maximum(abs.(a .- b)) <= 1e-5 * maximum(abs.(a))
            end
        end
        @testset "data mode with 2 and 3 workers" begin
            st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
            c1, r1, _ = dist_config(SNAPS.s3)
            a = Array(splotch.render_float!(st, c1))
            for np in (2, 3)
                c, r, d = dist_config(SNAPS.s3; extra=Dict("parallel" => Dict("mode" => "data")))
                # restrict to the first np workers
                out = splotch._render_distributed(c, r, pids[1:np]; io=nothing)
                b = read_f32(joinpath(d, "t00000.f32"), 96, 80)
                @test maximum(abs.(a .- b)) <= 1e-5 * maximum(abs.(a))
                n = TOML.parsefile(joinpath(d, "t00000.toml"))["frame_info"]["particles"]
                @test n == SYN_NGAS + SYN_NSTAR
            end
        end
        @testset "data mode draws the overlay with the global ranges" begin
            ov = Dict("output" => Dict("overlay" => Dict("font_size" => 10.0, "colorbar" => Dict(),
                                                         "time" => Dict("quantity" => "redshift", "format" => "%.3f"))),
                      "species" => [Dict("colorbar" => Dict("label" => "T"))])
            c, r, d = dist_config(SNAPS.s3; extra=merge(ov, Dict("parallel" => Dict("mode" => "data"))))
            splotch._render_distributed(c, r, pids[1:2]; io=nothing)
            c1, r1, d1 = dist_config(SNAPS.s3; extra=ov)
            st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
            splotch.render_frame!(st, splotch.plan_frames(c1, r1)[1])
            splotch.wait_writes!(st)
            info(dir) = TOML.parsefile(joinpath(dir, "t00000.toml"))["frame_info"]
            @test info(d)["color_range"] == info(d1)["color_range"]
            A = splotch.read_rgb8(joinpath(d, "t00000.png")); B = splotch.read_rgb8(joinpath(d1, "t00000.png"))
            bar, _ = only(values(st.overlay.bars))
            opaque = [(bar.at[2] + j, bar.at[1] + i) for i in axes(bar.rgba, 1), j in axes(bar.rgba, 2) if bar.rgba[i, j, 4] == 255]
            @test length(opaque) > 100
            @test all(A[y, x] == B[y, x] for (y, x) in opaque)
            @test count(A .!= B) <= 0.01 * length(A)
        end
        @testset "data-mode interpolation with ID exchange" begin
            cs = s4_config(2)
            raws = splotch.deep_merge(splotch.config_to_dict(cs), Dict("output" => Dict("raw" => true, "dir" => mktempdir())))
            st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
            a = Array(splotch.render_float!(st, splotch.config_from_dict(raws)))
            rd = splotch.deep_merge(raws, Dict("parallel" => Dict("mode" => "data")))
            splotch._render_distributed(splotch.config_from_dict(rd), rd, pids; io=nothing)
            b = read_f32(joinpath(rd["output"]["dir"], "t00000.f32"), 64, 64)
            @test maximum(abs.(a .- b)) <= 1e-5 * maximum(abs.(a))
        end
        @testset "errors" begin
            c, r, _ = dist_config(SNAPS.s3; extra=Dict("parallel" => Dict("mode" => "data"), "render" => Dict("a_eq_e" => false)))
            @test_throws Exception splotch._render_distributed(c, r, pids; io=nothing)
            Distributed.remotecall_eval(Main, pids, :(splotch.register_functions!(Dict("boom" => ctx -> error("boom")))))
            c, r, _ = dist_config(SNAPS.s3; extra=Dict("species" => [Dict("intensity" => Dict("block" => "XXXX", "function" => "boom"))]))
            err = try splotch._render_distributed(c, r, pids; io=nothing); nothing catch e; e end
            @test err isa Exception
            @test occursin("boom", sprint(showerror, err))
        end
    finally
        rmprocs(pids)
    end
end
