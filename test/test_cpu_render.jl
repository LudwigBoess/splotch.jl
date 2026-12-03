# Threaded CPU renderer against the KernelAbstractions renderer on the CPU backend (the GPU code
# path): same particles and geometry, float image rel L∞ ≤ 1e-5 and 8-bit SSIM ≥ 0.999.

"""Float images of `cfg` from the threaded CPU renderer and the KA renderer, and the 8-bit SSIM."""
function cpu_vs_kernels(cfg)
    st = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
    a = copy(Array(splotch.render_float!(st, cfg)))
    raw = splotch.config_to_dict(cfg)
    # the kernel renderer has no 64-pixel tiles: compare with 32-pixel tiles then
    ck = splotch.config_from_dict(splotch.deep_merge(raw, Dict("render" => Dict("cpu_renderer" => "kernels",
                                                                                 "tile_size" => min(cfg.render.tile_size, 32)))))
    sk = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
    b = copy(Array(splotch.render_float!(sk, ck)))
    ssim = assess_ssim(splotch.to_rgb_matrix(splotch.postprocess(st, cfg, a)), splotch.to_rgb_matrix(splotch.postprocess(sk, ck, b)))
    return a, b, ssim
end

@testset "threaded CPU renderer vs kernel renderer" begin
    absorb = Dict("block" => "RHO", "log" => true)
    cases = [
        "additive" => s2_variant(identity),
        "additive, tiles 8" => s2_variant(identity; extra="[render]\ntile_size = 8"),
        "additive, tiles 64" => s2_variant(identity; extra="[render]\ntile_size = 64"),
        "additive, small pair batches" => s2_variant(identity; extra="[render]\nmax_pairs = 2000"),
        "compositing z" => s2_variant(identity; extra="[render]\na_eq_e = false\ngray_absorption = 0.01"),
        "compositing unsorted" => s2_variant(identity; extra="[render]\na_eq_e = false\ngray_absorption = 0.01\nsort = \"none\""),
        "compositing by size, small batches" =>
            s2_variant(identity; extra="[render]\na_eq_e = false\ngray_absorption = 0.01\nsort = \"size\"\nmax_pairs = 3000"),
        "independent absorption" => s2_variant(r -> (r["species"][1]["absorption"] = absorb;
                                                     r["species"][1]["absorption_colormap"] = "WhiteWhite";
                                                     r["species"][1]["absorption_factor"] = 3.0);
                                               extra="[render]\na_eq_e = false"),
        "orthographic, minimum radius 3" => s2_variant(r -> (r["camera"]["projection"] = "orthographic";
                                                             r["render"] = Dict("minrad_pix" => 3.0))),
        "camera inside the particles" => s2_variant(r -> r["camera"]["position"] = [500.0, 500.0, 520.0]),
        "dome (elliptical face splats)" => s2_variant(r -> (r["camera"]["projection"] = "dome";
                                                            r["camera"]["position"] = [500.0, 500.0, 800.0])),
    ]
    for (name, cfg) in cases
        @testset "$name" begin
            a, b, ssim = cpu_vs_kernels(cfg)
            @test maximum(a) > 0
            @test maximum(abs.(a .- b)) <= 1e-5 * maximum(abs.(b))
            @test ssim >= 0.999
        end
    end
    # threaded post-processing equals the post-processing kernel (tone map, colour bar, enhancement)
    img = rand(StableRNG(3), Float32, 97, 61, 3) .* 3
    bar = rand(StableRNG(4), Float32, 97, 2, 3)
    for (tonemap, enhance) in ((true, false), (false, true), (true, true))
        a = zeros(UInt8, 97, 61, 3); b = zeros(UInt8, 97, 61, 3)
        splotch.postprocess_cpu!(a, img, bar, Int32(2), tonemap, enhance, 0.7f0, 1.3f0, 0.05f0)
        splotch.postprocess_kernel!(splotch.get_backend("cpu"), (16, 16))(b, img, bar, Int32(2), tonemap, enhance, 0.7f0,
                                                                         1.3f0, 0.05f0; ndrange=(97, 61))
        @test a == b
    end
    # branch-free exp of the compositing update: ≤ 1 ulp on [-87, 0]
    worst = maximum(range(-87.0f0, 0.0f0; length=2_000_001)) do x
        abs(splotch.exp_nonpos(x) - exp(Float64(x))) / eps(Float32(exp(Float64(x))))
    end
    @test worst <= 1.0
    @test splotch.exp_nonpos(-1.0f3) <= 1.7f-38
    @test splotch.tile_size(splotch.RenderSpec(), 3840, 2160) == 64
    @test splotch.tile_size(splotch.RenderSpec(; cpu_renderer="kernels"), 3840, 2160) == 16
    @test splotch.tile_size(splotch.RenderSpec(; backend="oneapi"), 3840, 2160) == 32
    @test_throws ArgumentError splotch.config_from_dict(splotch.deep_merge(s2_config(SNAPS.s2)[2],
        Dict("render" => Dict("tile_size" => 64, "cpu_renderer" => "kernels"))))
end
