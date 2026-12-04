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
        @testset "chunked rendering over workers equals the single-process render" begin
            st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
            for (mode, np) in (("data", 2), ("data", 3), ("frame", 2))
                ex = Dict("parallel" => Dict("mode" => mode, "chunking" => "always", "chunk_particles" => 800, "batch_frames" => 3))
                c, r, d = dist_config(SNAPS.s3; frames=4, extra=ex)
                out = splotch._render_distributed(c, r, pids[1:np]; io=nothing)
                @test length(out) == 4
                for f in splotch.plan_frames(c, r)
                    a = Array(splotch.render_float!(st, f.cfg))
                    b = read_f32(f.name * ".f32", 96, 80)
                    @test maximum(abs.(a .- b)) <= 1e-5 * maximum(abs.(a))
                    @test TOML.parsefile(f.name * ".toml")["frame_info"]["particles"] == SYN_NGAS + SYN_NSTAR
                end
            end
        end
        @testset "auto layout from the memory budgets" begin
            c, r, _ = dist_config(SNAPS.s3; frames=4)
            frames = splotch.plan_frames(c, r)
            hosts = [remotecall_fetch(gethostname, p) for p in pids]
            m = splotch.MemoryModel(c, true)
            # parallel.memory (GiB per process) that holds `k` particles without chunking
            mem(k) = (m.fhost + m.fdev + k * m.phost) / (c.parallel.host_memory_fraction * splotch.GiB)
            layout(k) = splotch.parallel_layout(splotch.config_from_dict(splotch.deep_merge(r, Dict("parallel" => Dict("memory" => mem(k))))),
                                                frames, pids, hosts, "cpu"; io=nothing)
            mode, groups, chunked, nlocal = layout(20_000)
            @test mode == "frame" && length(groups) == 3 && !any(chunked) && nlocal == [3, 3, 3]
            mode, groups, chunked, _ = layout(6_000)                  # 10⁴ particles need 2 workers: one group of 3
            @test mode == "hybrid" && groups == [pids] && !any(chunked)
            mode, groups, chunked, _ = layout(2_000)                  # 5 workers needed: all workers, chunked
            @test mode == "data" && groups == [pids] && all(chunked)
            ra = splotch.deep_merge(r, Dict("parallel" => Dict("memory" => mem(2_000), "chunk_particles" => 900, "batch_frames" => 2)))
            io = IOBuffer()
            out = splotch._render_distributed(splotch.config_from_dict(ra), ra, pids; io)
            log = String(take!(io))
            @test length(out) == 4
            @test occursin("parallel.mode = auto -> data", log) && occursin("chunked rendering of frames 0-3 on 3 process(es)", log)
            st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
            for f in splotch.plan_frames(splotch.config_from_dict(ra), ra)
                a = Array(splotch.render_float!(st, f.cfg))
                @test maximum(abs.(a .- read_f32(f.name * ".f32", 96, 80))) <= 1e-5 * maximum(abs.(a))
            end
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
