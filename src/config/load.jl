# Loading, merging and writing configurations.

"""
    deep_merge(base, over) -> Dict

Recursively merge `over` into a copy of `base`. Tables merge key by key; the `species` array
merges element by element (the n-th override table updates the n-th species); a vector with
`nothing` entries updates only its non-`nothing` components; anything else is replaced.
"""
function deep_merge(base::AbstractDict, over::AbstractDict)
    out = Dict{String,Any}(String(k) => deepcopy(v) for (k, v) in base)
    for (k, v) in over
        k = String(k)
        b = get(out, k, nothing)
        if b isa AbstractDict && v isa AbstractDict
            out[k] = deep_merge(b, v)
        elseif k == "species" && b isa AbstractVector && v isa AbstractVector
            n = max(length(b), length(v))
            out[k] = [i <= length(b) && i <= length(v) ? deep_merge(b[i], v[i]) :
                      i <= length(b) ? deepcopy(b[i]) : deepcopy(v[i]) for i in 1:n]
        elseif v isa AbstractVector && any(isnothing, v)
            b isa AbstractVector && length(b) == length(v) ||
                throw(ArgumentError("partial override of '$k' needs a base value of the same length"))
            out[k] = [isnothing(v[i]) ? b[i] : v[i] for i in eachindex(v)]
        else
            out[k] = deepcopy(v)
        end
    end
    return out
end

isfilepath(s::AbstractString) = !isempty(s) && (endswith(lowercase(s), ".pal") || occursin('/', s) || occursin('\\', s))
resolve(p::AbstractString, basedir::AbstractString) = isempty(p) || isabspath(p) ? p : normpath(joinpath(basedir, p))

"""Resolve input paths of a raw TOML dictionary relative to `basedir` (outputs stay relative to the working directory)."""
function resolve_paths!(d::AbstractDict, basedir::AbstractString)
    if haskey(d, "input")
        inp = d["input"]
        for k in ("snapshot", "user_functions", "glob")
            haskey(inp, k) && (inp[k] = resolve(inp[k], basedir))
        end
        haskey(inp, "files") && (inp["files"] = [resolve(f, basedir) for f in inp["files"]])
    end
    for sp in get(d, "species", [])
        for k in ("colormap", "absorption_colormap")
            haskey(sp, k) && isfilepath(sp[k]) && (sp[k] = resolve(sp[k], basedir))
        end
    end
    haskey(d, "scenes") && haskey(d["scenes"], "file") && (d["scenes"]["file"] = resolve(d["scenes"]["file"], basedir))
    return d
end

"""Nested dictionaries with `String` keys (as TOML produces), for dictionaries built in code."""
stringkeys(d::AbstractDict) = Dict{String,Any}(String(k) => stringkeys(v) for (k, v) in d)
stringkeys(v::AbstractVector) = [stringkeys(x) for x in v]
stringkeys(x) = x

"""Build and validate a `Config` from a raw dictionary."""
function config_from_dict(d::AbstractDict)
    d = stringkeys(d)
    c = try
        from_dict(Config, d)
    catch e
        e isa Configurations.InvalidKeyError && throw(ArgumentError("invalid configuration: " * sprint(showerror, e)))
        rethrow()
    end
    return validate(c)
end

"""
    load_config(path) -> (config::Config, raw::Dict, basedir::String)

Read a TOML parameter file (or a legacy `.par` file, converted in memory). Input paths are
resolved relative to the file's directory.
"""
function load_config(path::AbstractString)
    basedir = dirname(abspath(path))
    if endswith(lowercase(path), ".par")
        params, w1 = parse_par(path)
        raw, w2 = legacy_to_dict(params; basedir)
        for x in vcat(w1, w2)
            @warn x
        end
    else
        raw = TOML.parsefile(path)
    end
    resolve_paths!(raw, basedir)
    return config_from_dict(raw), raw, basedir
end

"""TOML dictionary of a configuration with all defaults (unset optional values omitted)."""
config_to_dict(c::Config) = to_dict(c; include_defaults=true, exclude_nothing=true)

"""Write the resolved configuration of a frame as TOML."""
function write_resolved_config(path::AbstractString, c::Config; extra::AbstractDict=Dict{String,Any}())
    d = config_to_dict(c)
    isempty(extra) || (d["frame_info"] = extra)
    open(path, "w") do io
        TOML.print(io, d; sorted=false)
    end
    return path
end

"""
    snapshot_name(template, n)

Replace every C-style integer format (`%03d`, `%d`, `%5d`) in `template` by `n`.
"""
function snapshot_name(template::AbstractString, n::Integer)
    return replace(template, r"%0?\d*d" => m -> Printf.format(Printf.Format(m), n))
end
