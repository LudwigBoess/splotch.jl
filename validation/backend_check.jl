# Check a GPU backend against reference images rendered with the KernelAbstractions CPU backend.
#
#   julia validation/backend_check.jl            # backend from the variable below
#   julia validation/backend_check.jl cuda       # or: rocm, oneapi, metal, cpu
#
# Creates a temporary environment with splotch (this checkout), the backend package, StableRNGs and
# ImageQualityIndexes, writes the synthetic snapshot S2, renders the test scenes and prints a
# PASS/FAIL table (8-bit SSIM ≥ 0.999 and mean absolute 8-bit difference ≤ 0.5 counts; the float
# image rel L∞ is printed for information) with render times. No external data are needed. `regenerate = true` (with backend "cpu") rewrites the reference images.

using Pkg, Printf

const PKGDIR = dirname(@__DIR__)
const BACKEND_PKG = Dict("cpu" => nothing, "cuda" => "CUDA", "rocm" => "AMDGPU", "oneapi" => "oneAPI", "metal" => "Metal")

function setup_env(backend)
    Pkg.activate(; temp=true)
    Pkg.develop(PackageSpec(path=PKGDIR))
    pkgs = ["StableRNGs", "ImageQualityIndexes", "GadgetIO", "TOML", "Printf"]
    isnothing(BACKEND_PKG[backend]) || push!(pkgs, BACKEND_PKG[backend])
    Pkg.add(pkgs)
end

"""Test scenes: name => configuration overrides on the S2 base deck."""
function scenes()
    return [
        "additive" => Dict{String,Any}(),
        "compositing_z" => Dict{String,Any}("render" => Dict("a_eq_e" => false, "gray_absorption" => 0.01)),
        "absorption" => Dict{String,Any}("render" => Dict("a_eq_e" => false),
                                         "species" => [Dict("absorption" => Dict("block" => "RHO", "log" => true),
                                                            "absorption_colormap" => "WhiteWhite", "absorption_factor" => 3.0),
                                                       Dict("absorption" => Dict(), "absorption_colormap" => "WhiteWhite",
                                                            "absorption_factor" => 0.0)]),
        "vector_ortho" => Dict{String,Any}("camera" => Dict("projection" => "orthographic"),
                                           "species" => [Dict("color" => Dict("block" => "VEL", "vector" => true,
                                                                              "log" => false, "asinh" => true))]),
        "dome" => Dict{String,Any}("camera" => Dict("projection" => "dome", "position" => [500.0, 500.0, 800.0]))]
end

function base_deck(snap)
    return Dict{String,Any}(
        "input" => Dict("snapshot" => snap),
        "species" => [Dict("name" => "gas", "ptype" => 0, "size" => Dict("block" => "HSML", "fac" => 0.5),
                           "color" => Dict("block" => "U", "log" => true),
                           "intensity" => Dict("block" => "RHO", "log" => true), "colormap" => "OldSplotch",
                           "brightness" => 6.0),
                      Dict("name" => "stars", "ptype" => 4, "size" => Dict("block" => "HSMS"),
                           "color" => Dict("block" => "AGE", "log" => true), "colormap" => "Stars", "brightness" => 3.0)],
        "camera" => Dict("position" => [500.0, 500.0, 1600.0], "lookat" => [500.0, 500.0, 500.0], "sky" => [0.0, 1.0, 0.0],
                         "fov" => 50.0),
        "output" => Dict("file" => "check", "xres" => 96, "yres" => 96))
end

function main(backend; regenerate=false)
    setup_env(backend)
    @eval using splotch, StableRNGs, ImageQualityIndexes, GadgetIO, TOML
    @eval splotch.load_backend_package($backend)
    Base.invokelatest(run_checks, backend, regenerate)
end

function run_checks(backend, regenerate)
    include(joinpath(PKGDIR, "test", "generate_snapshots.jl"))
    dir = mktempdir()
    snap = joinpath(dir, "s2_000")
    @invokelatest write_s2(snap)
    refdir = joinpath(PKGDIR, "test", "reference", "backend_check")
    mkpath(refdir)
    println("backend: $backend")
    @printf("%-16s %12s %9s %9s %10s %s\n", "scene", "rel Linf", "SSIM8", "MAD8", "time (ms)", "result")
    npass = 0
    for (name, ov) in scenes()
        raw = splotch.deep_merge(base_deck(snap), ov)
        cfg = splotch.config_from_dict(splotch.deep_merge(raw, Dict("render" => Dict("backend" => backend))))
        st = splotch.RenderState(splotch.get_backend(backend); io=nothing)
        img = splotch.render_float!(st, cfg)                     # compile and load
        t = minimum(1:3) do _
            @elapsed (img = splotch.render_float!(st, cfg); splotch.KernelAbstractions.synchronize(st.backend))
        end
        fl = Array(img)
        img8 = splotch.postprocess(st, cfg, img)
        ref = joinpath(refdir, "$name.f32")
        if regenerate
            backend == "cpu" || error("reference images are generated with the CPU backend")
            write(ref, fl)
            @printf("%-16s %12s %9s %9s %10.1f written\n", name, "-", "-", "-", 1e3t)
            continue
        end
        r = reshape(reinterpret(Float32, read(ref)), size(fl))
        rel = maximum(abs.(fl .- r)) / maximum(abs.(r))
        # 8-bit reference through the same post-processing on the CPU
        cst = splotch.RenderState(splotch.get_backend("cpu"); io=nothing)
        rimg8 = splotch.postprocess(cst, splotch.config_from_dict(splotch.deep_merge(raw, Dict("render" => Dict("backend" => "cpu")))), r)
        ssim = assess_ssim(splotch.to_rgb_matrix(img8), splotch.to_rgb_matrix(rimg8))
        mad = sum(abs.(Int.(img8) .- Int.(rimg8))) / length(img8)
        ok = ssim >= 0.999 && mad <= 0.5
        npass += ok
        @printf("%-16s %12.2e %9.5f %9.4f %10.1f %s\n", name, rel, ssim, mad, 1e3t, ok ? "PASS" : "FAIL")
    end
    regenerate || println("passed $npass / $(length(scenes())) scenes")
end

backend = length(ARGS) > 0 ? ARGS[1] : "cuda"
regenerate = "--regenerate" in ARGS
main(backend; regenerate)
