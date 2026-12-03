# Command-line interface.
#
#   julia --project=<env> bin/splotch.jl params.toml          render all frames
#   julia --project=<env> bin/splotch.jl params.par           render a legacy deck (converted in memory)
#   julia --project=<env> bin/splotch.jl --convert in.par [out.toml] [--force]
#   julia --project=<env> -t <n> bin/splotch.jl --merge a_%04d.tga b_%04d.tga 0:962 out_%04d.png=1,0.15 … [--alpha]
#                                                             combine two renders frame by frame (see merge_frames)
#
# The environment must contain splotch and, for GPU rendering, the backend package (oneAPI, CUDA,
# AMDGPU or Metal), which is loaded according to render.backend.
using splotch

function main(args)
    if isempty(args) || args[1] in ("-h", "--help")
        println("usage: splotch.jl params.toml | params.par | --convert in.par [out.toml] [--force]\n" *
                "       splotch.jl --merge a_%04d.tga b_%04d.tga first:last out_%04d.png=wa,wb [more outputs] [--alpha]")
        return 0
    end
    if args[1] == "--merge"
        alpha = "--alpha" in args
        rest = filter(!=("--alpha"), args[2:end])
        length(rest) >= 4 || (println(stderr, "--merge needs two input patterns, a frame range and at least one output"); return 1)
        r = parse.(Int, split(rest[3], ":"))
        frames = length(r) == 1 ? (r[1]:r[1]) : length(r) == 2 ? (r[1]:r[2]) : (r[1]:r[2]:r[3])
        outputs = map(rest[4:end]) do o
            i = findlast('=', o)
            isnothing(i) && error("output \"$o\" must be pattern=wa,wb")
            w = parse.(Float64, split(o[i+1:end], ","))
            length(w) == 2 || error("output \"$o\": give two weights wa,wb")
            o[1:i-1] => (w[1], w[2])
        end
        merge_frames(rest[1], rest[2], frames, outputs...; alpha)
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
