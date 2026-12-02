# Command-line interface.
#
#   julia --project=<env> bin/splotch.jl params.toml          render all frames
#   julia --project=<env> bin/splotch.jl params.par           render a legacy deck (converted in memory)
#   julia --project=<env> bin/splotch.jl --convert in.par [out.toml] [--force]
#
# The environment must contain splotch and, for GPU rendering, the backend package (oneAPI, CUDA,
# AMDGPU or Metal), which is loaded according to render.backend.
using splotch

function main(args)
    if isempty(args) || args[1] in ("-h", "--help")
        println("usage: splotch.jl params.toml | params.par | --convert in.par [out.toml] [--force]")
        return 0
    end
    if args[1] == "--convert"
        force = "--force" in args
        rest = filter(!=("--force"), args[2:end])
        isempty(rest) && (println(stderr, "--convert needs an input .par file"); return 1)
        out = length(rest) >= 2 ? rest[2] : splitext(rest[1])[1] * ".toml"
        for w in splotch.convert_par(rest[1], out; force)
            println(stderr, "warning: ", w)
        end
        println("wrote ", out)
        return 0
    end
    cfg, raw, _ = splotch.load_config(args[1])
    splotch.load_backend_package(cfg.render.backend)
    Base.invokelatest(splotch.render, cfg, raw)
    return 0
end

exit(main(ARGS))
