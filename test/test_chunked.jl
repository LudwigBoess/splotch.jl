# Chunked rendering in one process: memory plan, and frames rendered chunk by chunk against the
# same frames rendered with all particles loaded.

chunk_read_f32(path, xres, yres) = permutedims(reshape(reinterpret(Float32, read(path)), 3, xres, yres), (2, 3, 1))

"""Render `raw` (merged with `extra`) into a new folder; returns the folder and the written files."""
function chunk_render(raw, extra; io=nothing)
    dir = mktempdir()
    r = splotch.deep_merge(raw, splotch.deep_merge(Dict("output" => Dict("dir" => dir, "raw" => true)), extra))
    files = splotch.render(splotch.config_from_dict(r), r; io)
    return dir, files
end

"""Largest float difference relative to the image maximum, largest 8-bit difference, frame infos of two renders."""
function compare_renders(da, db, names, xres, yres)
    out = []
    for n in names
        a = chunk_read_f32(joinpath(da, n * ".f32"), xres, yres)
        b = chunk_read_f32(joinpath(db, n * ".f32"), xres, yres)
        A = splotch.read_rgb8(joinpath(da, n * ".png")); B = splotch.read_rgb8(joinpath(db, n * ".png"))
        d8 = maximum(abs(Int(reinterpret(UInt8, getfield(x, c))) - Int(reinterpret(UInt8, getfield(y, c))))
                     for (x, y) in zip(A, B) for c in (:r, :g, :b))
        ia = TOML.parsefile(joinpath(da, n * ".toml"))["frame_info"]
        ib = TOML.parsefile(joinpath(db, n * ".toml"))["frame_info"]
        push!(out, (rel=maximum(abs.(a .- b)) / max(maximum(abs.(a)), 1.0f-30), d8=d8, ia=ia, ib=ib, amax=maximum(a)))
    end
    return out
end

@testset "chunked rendering" begin
    @testset "memory plan" begin
        m = splotch.MemoryModel(100.0, 150.0, 1.0e6, 1.0e5, 1.0e6, true)      # CPU: everything in host memory
        p = splotch.plan_chunks(m, 1000, 10, Inf, 1.0e6 + 1.0e5 + 1000 * 150.0)
        @test !p.chunked && p.chunk == 1000 && p.batch == 10
        # all particles and all images fit: one chunk, one batch
        p = splotch.plan_chunks(m, 1000, 10, Inf, 1.1e6 + 1000 * 150.0 + 10 * 1.0e6; force=true)
        @test p.chunked && p.chunk == 1000 && p.batch == 10
        # images of all frames do not fit: the chunk gets half of the free memory, the images the rest
        host = 1.1e6 + 2.0e7
        p = splotch.plan_chunks(m, 10^6, 100, Inf, host)
        hfree = host - 1.1e6
        @test p.chunked
        @test p.chunk * 150.0 + p.batch * 1.0e6 <= hfree
        @test p.chunk == floor(Int, hfree / 2 / 150.0)
        @test p.batch == floor(Int, (hfree - p.chunk * 150.0) / 1.0e6)
        @test p.piece == p.chunk ÷ 4
        # a share smaller than half the free memory is one chunk, the rest holds images
        p = splotch.plan_chunks(m, 1000, 100, Inf, host; force=true)
        @test p.chunk == 1000 && p.batch == floor(Int, (hfree - 1000 * 150.0) / 1.0e6)
        # a share larger than half the free memory stays one chunk if one image fits next to it
        hb = 1.1e6 + 10^5 * 150.0 + 3.5e6
        p = splotch.plan_chunks(m, 10^5, 100, Inf, hb; force=true)
        @test p.chunk == 10^5 && p.batch == 3
        p = splotch.plan_chunks(m, 10^5, 100, Inf, hb - 3.0e6; force=true)          # no room for an image: two chunks
        @test p.chunk < 10^5 && p.batch >= 1
        # a whole share is one chunk for any per-particle size (no rounding of share·phost/phost below the share)
        for n in (1_035_266_438, 1_115_000_001, 999_999_937), ph in (172.8, 97.0, 148.8)
            mm = splotch.MemoryModel(100.0, ph, 1.0e9, 1.0e8, 8.0e8, true)
            @test splotch.plan_chunks(mm, n, 2700, Inf, 1.1e9 + n * ph + 3.0e9; force=true).chunk == n
        end
        # GPU: the chunk is limited by the device budget, the host holds the images and a device-image copy
        g = splotch.MemoryModel(100.0, 50.0, 1.0e6, 1.0e5, 1.0e6, false)
        p = splotch.plan_chunks(g, 10^6, 5, 1.0e6 + 1.0e6, 1.0e9)
        @test p.chunked && p.chunk == 10^4 && p.batch == 5
        # overrides and errors
        p = splotch.plan_chunks(m, 10^6, 100, Inf, host; chunk_particles=777, batch_frames=3)
        @test p.chunk == 777 && p.batch == 3 && p.piece == 194
        @test_throws ArgumentError splotch.plan_chunks(m, 10^6, 10, Inf, 1.1e6 + 5.0e5)       # no room for one image
        @test_throws ArgumentError splotch.plan_chunks(g, 10^6, 10, 5.0e5, 1.0e9)             # no room on the device
        # the model counts the cube faces of dome frames and the prefetched raw chunk
        cfg, _ = s2_config(SNAPS.s2)
        a = splotch.MemoryModel(cfg, true)
        cd = splotch.config_from_dict(splotch.deep_merge(splotch.config_to_dict(cfg),
                                                        Dict("camera" => Dict("projection" => "dome"), "parallel" => Dict("prefetch" => false))))
        b = splotch.MemoryModel(cd, true)
        @test b.fdev > a.fdev + 5 * 12 * 80^2 && b.phost < a.phost + 13
        @test splotch.resident_capacity(a, Inf, 1.0e9) == floor(Int, (1.0e9 - a.fhost - a.fdev) / a.phost)
    end

    splotch.register_functions!(Dict("chunk_hot" => ctx -> splotch.read_block(ctx, "U") .> 500,
                                     "chunk_u_whole" => ctx -> splotch.read_block(ctx, "U")))
    cfg3, raw3 = s2_config(SNAPS.s3)
    raw3["output"]["xres"] = 96; raw3["output"]["yres"] = 80
    movie = Dict("scenes" => Dict("frame" => [Dict("camera" => Dict("position" => [500.0 + 50k, 470.0, 1500.0 - 30k])) for k in 0:4]))
    names5 = ["t0000$k" for k in 0:4]
    ref_dir, ref_files = chunk_render(raw3, movie)

    @testset "movie in chunks equals the resident render (range pass, several batches)" begin
        io = IOBuffer()
        d, files = chunk_render(raw3, splotch.deep_merge(movie, Dict("parallel" => Dict("chunking" => "always", "chunk_particles" => 700,
                                                                                         "batch_frames" => 2))); io)
        log = String(take!(io))
        @test occursin("chunked rendering of frames 0-4", log)
        @test occursin("range pass", log)
        @test occursin(r"frames 4-4: 10000 particle\(s\), \d+ chunk", log)
        @test basename.(files) == basename.(ref_files)
        for r in compare_renders(ref_dir, d, names5, 96, 80)
            @test r.amax > 0
            @test r.rel <= 1.0e-5
            @test r.d8 <= 1
            @test r.ia["particles"] == r.ib["particles"] == SYN_NGAS + SYN_NSTAR
            @test r.ia["color_range"] == r.ib["color_range"]
        end
        # one chunk per process: the share stays loaded for the following batches (no second read)
        io = IOBuffer()
        d1, _ = chunk_render(raw3, splotch.deep_merge(movie, Dict("parallel" => Dict("chunking" => "always", "batch_frames" => 2))); io)
        log = String(take!(io))
        @test occursin("range pass: 1 chunk(s)", log)
        @test occursin("frames 0-1: 10000 particle(s), 1 chunk(s) per process (max), read 0.0 s", log)
        @test all(r -> r.rel <= 1.0e-5, compare_renders(ref_dir, d1, names5, 96, 80))
    end

    @testset "fixed ranges skip the range pass; without prefetch" begin
        fixed = Dict("species" => [Dict("color" => Dict("min" => -1.0, "max" => 0.5), "intensity" => Dict("min" => -2.0, "max" => 1.0)),
                                   Dict("color" => Dict("min" => 0.0, "max" => 1.0), "intensity" => Dict("normalize" => false))])
        rf, _ = chunk_render(raw3, splotch.deep_merge(movie, fixed))
        io = IOBuffer()
        d, _ = chunk_render(raw3, splotch.deep_merge(splotch.deep_merge(movie, fixed),
                                                     Dict("parallel" => Dict("chunking" => "always", "chunk_particles" => 1500,
                                                                             "prefetch" => false))); io)
        @test !occursin("range pass", String(take!(io)))
        for r in compare_renders(rf, d, names5, 96, 80)
            @test r.rel <= 1.0e-5 && r.d8 <= 1
            @test r.ia["color_range"] == r.ib["color_range"] == [[-1.0, 0.5], [0.0, 1.0]]
        end
    end

    @testset "filter, whole-file user function and overlay" begin
        ex = Dict("species" => [Dict("filter" => Dict("function" => "chunk_hot"), "colorbar" => Dict("label" => "u"))],
                  "output" => Dict("overlay" => Dict("font_size" => 10.0, "colorbar" => Dict(),
                                                     "time" => Dict("quantity" => "redshift"))))
        rf, _ = chunk_render(raw3, ex)
        d, _ = chunk_render(raw3, splotch.deep_merge(ex, Dict("parallel" => Dict("chunking" => "always", "chunk_particles" => 333))))
        r = only(compare_renders(rf, d, ["t00000"], 96, 80))
        @test r.rel <= 1.0e-5 && r.d8 <= 1
        @test r.ia["particles"] == r.ib["particles"] < SYN_NGAS + SYN_NSTAR
        @test r.ia["color_range"] == r.ib["color_range"]
        wf = Dict("species" => [Dict("color" => Dict("block" => "XXXX", "function" => "chunk_u_whole", "whole_file" => true))])
        rw, _ = chunk_render(raw3, wf)
        dw, _ = chunk_render(raw3, splotch.deep_merge(wf, Dict("parallel" => Dict("chunking" => "always", "chunk_particles" => 100))))
        r = only(compare_renders(rw, dw, ["t00000"], 96, 80))
        @test r.rel <= 1.0e-5 && r.d8 <= 1
    end

    @testset "dome with splats drawn directly onto the master" begin
        _, raw2 = s2_config(SNAPS.s2)
        dome = Dict("camera" => Dict("position" => [500.0, 520.0, 560.0], "lookat" => [500.0, 520.0, 0.0], "projection" => "dome"),
                    "output" => Dict("xres" => 128, "yres" => 128))
        rf, _ = chunk_render(raw2, dome)
        d, _ = chunk_render(raw2, splotch.deep_merge(dome, Dict("parallel" => Dict("chunking" => "always", "chunk_particles" => 900))))
        r = only(compare_renders(rf, d, ["t00000"], 128, 128))
        @test r.amax > 0
        @test r.rel <= 1.0e-5 && r.d8 <= 1
    end

    @testset "auto: chunks when the particles exceed the memory budget" begin
        io = IOBuffer()
        ex = splotch.deep_merge(movie, Dict("parallel" => Dict("memory" => 0.002)))       # ≈ 1.3 MB budget, 10⁴ particles need ≈ 2 MB
        d, _ = chunk_render(raw3, ex; io)
        log = String(take!(io))
        @test occursin("exceed the memory budget of this process", log)
        m = match(r"≤ (\d+) per chunk \(≥ (\d+) chunk\(s\) per pass\), (\d+) frame\(s\) per pass", log)
        @test !isnothing(m)
        @test parse(Int, m[2]) >= 2 && 1 <= parse(Int, m[3]) < 5
        @test all(r -> r.rel <= 1.0e-5 && r.d8 <= 1, compare_renders(ref_dir, d, names5, 96, 80))
        # the same budget with chunking = "never" renders resident
        io = IOBuffer()
        chunk_render(raw3, splotch.deep_merge(ex, Dict("parallel" => Dict("chunking" => "never"))); io)
        @test !occursin("chunk", String(take!(io)))
        @test !splotch.local_chunking(splotch.plan_frames(cfg3, raw3), splotch.get_backend("cpu"), nothing)
    end

    @testset "errors" begin
        @test_throws ArgumentError chunk_render(raw3, Dict("render" => Dict("a_eq_e" => false), "parallel" => Dict("chunking" => "always")))
        r4 = splotch.config_to_dict(s4_config(1))
        @test_throws ArgumentError chunk_render(r4, Dict("parallel" => Dict("chunking" => "always")))
        @test_throws ArgumentError splotch.config_from_dict(splotch.deep_merge(raw3, Dict("parallel" => Dict("chunking" => "sometimes"))))
        @test_throws ArgumentError splotch.config_from_dict(splotch.deep_merge(raw3, Dict("parallel" => Dict("host_memory_fraction" => 0.0))))
    end
end
