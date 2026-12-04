using splotch
using Test
using GadgetIO
using TOML
using ColorSchemes
using StableRNGs
using ImageQualityIndexes

include("generate_snapshots.jl")

const TESTDIR = mktempdir()
const SNAPS = write_all_snapshots(TESTDIR)
const S4TRUTH = write_s4(SNAPS.s4)
const S1OFF = joinpath(TESTDIR, "s1off_000")
write_s1(S1OFF; pos=(560.0, 530.0, 500.0), hsml=10.0)

@testset "splotch.jl" begin
    include("test_snapshots.jl")
    include("test_config.jl")
    include("test_colormaps.jl")
    include("test_reader.jl")
    include("test_render.jl")
    include("test_interpolate.jl")
    include("test_prepare.jl")
    include("test_cpu_render.jl")
    include("test_chunked.jl")
    include("test_merge.jl")
    include("test_overlay.jl")
    include("test_features.jl")
    include("test_distributed.jl")
    get(ENV, "SPLOTCH_TEST_DATA", "0") == "1" && include("test_data.jl")
end
