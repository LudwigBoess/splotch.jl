# Legacy Splotch parameter files (`key=value`) and scene tables, converted to the TOML schema.

"""
    parse_par(path) -> (params::Vector{Pair{String,String}}, warnings::Vector{String})

Parse a legacy Splotch parameter file like C++ Splotch: strip carriage returns and everything
after `#`, trim, split at the first `=`. Duplicate keys keep the last value (with a warning).
"""
function parse_par(path::AbstractString)
    params = Pair{String,String}[]
    seen = Dict{String,Int}()
    warnings = String[]
    for (lineno, raw) in enumerate(eachline(path))
        line = first(split(first(split(raw, '\r')), '#'))
        line = strip(line)
        isempty(line) && continue
        eq = findfirst('=', line)
        if isnothing(eq)
            push!(warnings, "$path:$lineno: unrecognized line ignored: $line")
            continue
        end
        key = strip(line[1:prevind(line, eq)])
        val = strip(line[nextind(line, eq):end])
        if isempty(key)
            push!(warnings, "$path:$lineno: empty key ignored")
            continue
        end
        if haskey(seen, key)
            push!(warnings, "$path:$lineno: key '$key' defined more than once, last value used")
            params[seen[key]] = key => val
        else
            push!(params, key => val)
            seen[key] = length(params)
        end
    end
    return params, warnings
end

"""Boolean spellings accepted by C++ Splotch (`t`, `y`, `true`, `.true.`, case-insensitive)."""
function legacy_bool(s::AbstractString)
    l = lowercase(strip(s))
    l in ("f", "n", "false", ".false.") && return false
    l in ("t", "y", "true", ".true.") && return true
    throw(ArgumentError("cannot read '$s' as a boolean"))
end

legacy_int(s::AbstractString) = round(Int, parse(Float64, strip(s)))
legacy_float(s::AbstractString) = parse(Float64, strip(s))

"""Bitmask of particle types (C++ `*_present`) to the list of types."""
present_list(mask::Integer) = [t for t in 0:5 if (mask >> t) & 1 == 1]

const LEGACY_DROPPED = Set(["numfiles", "swap_endian", "readparallel", "hubble", "omega", "lambda",
                            "boost", "quality_factor", "particle_mem_factor", "tasks_per_node",
                            "cores_number", "tile_boundary_width", "tile_x-side", "tile_y-side"])

# per-species legacy key stem => (field, key in FieldSpec, value parser)
const LEGACY_FIELD_KEYS = Dict(
    "size_label" => (:size, "block", identity), "size_fac" => (:size, "fac", legacy_float),
    "size_fix" => (:size, "fix", legacy_float),
    "color_label" => (:color, "block", identity), "color_fac" => (:color, "fac", legacy_float),
    "color_is_vector" => (:color, "vector", legacy_bool), "color_log" => (:color, "log", legacy_bool),
    "color_asinh" => (:color, "asinh", legacy_bool), "color_min" => (:color, "min", legacy_float),
    "color_max" => (:color, "max", legacy_float),
    "intensity_label" => (:intensity, "block", identity),
    "intensity_fac" => (:intensity, "fac", legacy_float),
    "intensity_log" => (:intensity, "log", legacy_bool),
    "intensity_min" => (:intensity, "min", legacy_float),
    "intensity_max" => (:intensity, "max", legacy_float),
    "absorption_label" => (:absorption, "block", identity),
    "absorption_fac" => (:absorption, "fac", legacy_float),
    "a_is_vector" => (:absorption, "vector", legacy_bool), "a_log" => (:absorption, "log", legacy_bool),
    "a_min" => (:absorption, "min", legacy_float), "a_max" => (:absorption, "max", legacy_float),
    "size_present" => (:size, "present", s -> present_list(legacy_int(s))),
    "color_present" => (:color, "present", s -> present_list(legacy_int(s))),
    "intensity_present" => (:intensity, "present", s -> present_list(legacy_int(s))),
    "absorption_present" => (:absorption, "present", s -> present_list(legacy_int(s))))

# per-species keys outside the field tables
const LEGACY_SPECIES_KEYS = Dict(
    "ptype" => ("ptype", legacy_int), "brightness" => ("brightness", legacy_float),
    "palette" => ("colormap", identity), "a_palette" => ("absorption_colormap", identity),
    "a_factor" => ("absorption_factor", legacy_float))

const LEGACY_SORT = Dict(0 => "none", 1 => "z", 2 => "value", 3 => "value_reverse", 4 => "size")

setpath!(d::AbstractDict, path::Vector{String}, v) =
    length(path) == 1 ? (d[path[1]] = v) : setpath!(get!(d, path[1], Dict{String,Any}()), path[2:end], v)

"""
    legacy_to_dict(params; basedir=pwd(), scene=false) -> (dict, warnings)

Map legacy parameters to a nested TOML dictionary. With `scene = true` only per-frame keys are
accepted (scene-table columns) and no defaults are added.
"""
function legacy_to_dict(params::AbstractVector{<:Pair}; basedir::AbstractString=pwd(), scene::Bool=false)
    P = Dict{String,String}(String(k) => String(v) for (k, v) in params)
    d = Dict{String,Any}()
    w = String[]
    used = Set{String}()
    get1(k) = (push!(used, k); P[k])
    has(k) = haskey(P, k)
    path(p) = isabspath(p) ? p : normpath(joinpath(basedir, p))

    # input
    if has("simtype")
        st = legacy_int(get1("simtype"))
        st == 2 ? setpath!(d, ["input", "format"], "gadget") :
        st == -1 ? setpath!(d, ["input", "format"], "none") :
        throw(ArgumentError("simtype = $st is not supported; write a custom reader (input.format = \"custom\")"))
    end
    if has("infile")
        infile = get1("infile")
        snapdir = has("snapdir") ? get1("snapdir") : ""
        datadir = has("datadir") ? get1("datadir") : ""
        s = ""
        isempty(datadir) || (s *= datadir * "/")
        isempty(snapdir) || (s *= snapdir * "%03d/")
        s *= infile * "%03d"
        setpath!(d, ["input", "snapshot"], isabspath(s) ? s : path(s))
    end
    has("fidx") && setpath!(d, ["input", "fidx"], legacy_float(get1("fidx")))
    has("periodic") && setpath!(d, ["input", "periodic"], legacy_bool(get1("periodic")))
    has("interpolation_mode") && setpath!(d, ["input", "interpolation", "mode"], legacy_int(get1("interpolation_mode")))
    has("snapshot_spacing") && setpath!(d, ["input", "interpolation", "spacing"], legacy_int(get1("snapshot_spacing")))
    has("snapshot_base1") && setpath!(d, ["input", "interpolation", "base1"], legacy_int(get1("snapshot_base1")))
    has("snapshot_base2") && setpath!(d, ["input", "interpolation", "base2"], legacy_int(get1("snapshot_base2")))
    has("l_unit") && setpath!(d, ["input", "units", "l_unit"], legacy_float(get1("l_unit")))
    has("v_unit") && setpath!(d, ["input", "units", "v_unit"], legacy_float(get1("v_unit")))

    # species
    nt = has("ptypes") ? legacy_int(get1("ptypes")) : 1
    if scene && !has("ptypes")
        idx = [parse(Int, m.captures[2]) for m in (match(r"^(.*?)(\d+)$", k) for k in keys(P))
               if !isnothing(m) && (haskey(LEGACY_FIELD_KEYS, m.captures[1]) || haskey(LEGACY_SPECIES_KEYS, m.captures[1]))]
        nt = isempty(idx) ? 0 : maximum(idx) + 1
    end
    species = [Dict{String,Any}() for _ in 1:nt]
    for (k, v) in P
        m = match(r"^(.*?)(\d+)$", k)
        isnothing(m) && continue
        stem, t = m.captures[1], parse(Int, m.captures[2])
        if haskey(LEGACY_FIELD_KEYS, stem) || haskey(LEGACY_SPECIES_KEYS, stem)
            push!(used, k)
            if t + 1 > nt
                push!(w, "$k refers to species $t but ptypes = $nt; ignored")
                continue
            end
            sp = species[t+1]
            if haskey(LEGACY_FIELD_KEYS, stem)
                fld, key, conv = LEGACY_FIELD_KEYS[stem]
                setpath!(sp, [String(fld), key], conv(v))
            else
                key, conv = LEGACY_SPECIES_KEYS[stem]
                val = conv(v)
                key in ("colormap", "absorption_colormap") && (val = path(val))
                sp[key] = val
            end
        elseif stem == "gray_absorption"
            push!(used, k)
            push!(w, "$k is never read by C++ Splotch (only the global gray_absorption is); dropped")
        end
    end
    for sp in species
        haskey(sp, "ptype") || scene || (sp["ptype"] = 0)
        # C++ "XXXX" labels select the fallback, the TOML default
        for fld in ("size", "color", "intensity", "absorption")
            haskey(sp, fld) || continue
            if get(sp[fld], "block", "") == "XXXX"
                delete!(sp[fld], "block")
            end
        end
        # a species absorbs independently when the deck configures absorption for it
        if !scene && (haskey(sp, "absorption") || haskey(sp, "absorption_colormap") || haskey(sp, "absorption_factor"))
            get!(sp, "absorption", Dict{String,Any}())
        end
    end
    nt > 0 && (d["species"] = species)
    scene && has("ptypes") && push!(w, "ptypes cannot change per scene")
    "A1" in keys(P) && push!(used, "A1")

    # camera
    # scene rows may override single components: missing ones are `nothing`, filled from the base
    vec3(prefix, default) = begin
        ks = ["$(prefix)_$c" for c in ("x", "y", "z")]
        any(has, ks) || return nothing
        scene && !all(has, ks) && return Union{Nothing,Float64}[has(k) ? legacy_float(get1(k)) : nothing for k in ks]
        [has(k) ? legacy_float(get1(k)) : default[i] for (i, k) in enumerate(ks)]
    end
    for (prefix, key, default) in (("camera", "position", [0.0, 0.0, 0.0]), ("lookat", "lookat", [0.0, 0.0, 0.0]),
                                   ("sky", "sky", [0.0, 0.0, 1.0]), ("center", "center", [0.0, 0.0, 0.0]))
        v = vec3(prefix, default)
        isnothing(v) || setpath!(d, ["camera", key], v)
    end
    has("fov") && setpath!(d, ["camera", "fov"], legacy_float(get1("fov")))
    has("zmin") && setpath!(d, ["camera", "zmin"], legacy_float(get1("zmin")))
    has("zmax") && setpath!(d, ["camera", "zmax"], legacy_float(get1("zmax")))
    has("EyeSeparation") && setpath!(d, ["camera", "eye_separation"], legacy_float(get1("EyeSeparation")))
    has("box") && setpath!(d, ["camera", "box"], legacy_bool(get1("box")))
    if has("projection")
        setpath!(d, ["camera", "projection"], legacy_bool(get1("projection")) ? "perspective" : "orthographic")
    end
    if has("new_renderer") && legacy_bool(get1("new_renderer"))
        dome = has("dome") && legacy_bool(get1("dome"))
        pano = has("panorama") && legacy_bool(get1("panorama"))
        if dome
            setpath!(d, ["camera", "projection"], "dome")
        elseif pano
            setpath!(d, ["camera", "projection"], "panorama")
        else
            push!(w, "new_renderer plane projection is rendered with the classic perspective projection")
        end
    else
        for k in ("dome", "panorama")
            if has(k)
                push!(used, k)
                legacy_bool(P[k]) && push!(w, "$k is only used with new_renderer = TRUE; ignored")
            end
        end
    end

    # render
    has("a_eq_e") && setpath!(d, ["render", "a_eq_e"], legacy_bool(get1("a_eq_e")))
    has("gray_absorption") && setpath!(d, ["render", "gray_absorption"], legacy_float(get1("gray_absorption")))
    if has("sort_type")
        st = legacy_int(get1("sort_type"))
        haskey(LEGACY_SORT, st) || throw(ArgumentError("unknown sort_type = $st"))
        setpath!(d, ["render", "sort"], LEGACY_SORT[st])
    end
    has("minrad_pix") && setpath!(d, ["render", "minrad_pix"], legacy_float(get1("minrad_pix")))

    # output
    has("outfile") && setpath!(d, ["output", "file"], get1("outfile"))
    has("xres") && setpath!(d, ["output", "xres"], legacy_int(get1("xres")))
    has("yres") && setpath!(d, ["output", "yres"], legacy_int(get1("yres")))
    if has("pictype")
        pt = legacy_int(get1("pictype"))
        pt == 0 ? setpath!(d, ["output", "format"], "tga") :
        pt == 2 ? setpath!(d, ["output", "format"], "ppm") :
        pt == 3 ? (setpath!(d, ["output", "format"], "tga"); push!(w, "pictype = 3 (run-length TGA) is written as uncompressed TGA")) :
        throw(ArgumentError("pictype = $pt is not supported (ASCII PPM was removed from C++ Splotch too)"))
    end
    has("colorbar") && setpath!(d, ["output", "colorbar"], legacy_bool(get1("colorbar")))
    has("pic_gamma") && setpath!(d, ["output", "gamma"], legacy_float(get1("pic_gamma")))
    has("pic_brighness") && setpath!(d, ["output", "brightness"], legacy_float(get1("pic_brighness")))
    has("pic_contrast") && setpath!(d, ["output", "contrast"], legacy_float(get1("pic_contrast")))

    # scenes
    for k in ("scene_file", "geometry_file")
        if has(k)
            k == "geometry_file" && push!(w, "geometry_file is mapped to scenes.file (C++ Splotch rejects it)")
            setpath!(d, ["scenes", "file"], path(get1(k)))
        end
    end
    has("scene_start") && setpath!(d, ["scenes", "start"], legacy_int(get1("scene_start")))
    has("scene_incr") && setpath!(d, ["scenes", "increment"], legacy_int(get1("scene_incr")))
    has("last_scene") && setpath!(d, ["scenes", "last"], legacy_int(get1("last_scene")))

    # diagnostics
    has("AnalyzeSimulationOnly") && setpath!(d, ["diagnostics", "analyze_only"], legacy_bool(get1("AnalyzeSimulationOnly")))
    has("bbox") && setpath!(d, ["diagnostics", "bbox"], legacy_bool(get1("bbox")))
    has("rth") && setpath!(d, ["diagnostics", "rth"], legacy_float(get1("rth")))

    if has("background")
        push!(used, "background")
        legacy_bool(P["background"]) && push!(w, "background images are not supported; background = TRUE dropped")
    end
    for (k, _) in params
        k in used && continue
        if k in LEGACY_DROPPED || startswith(k, "gpu_") || startswith(k, "cuda") || startswith(k, "tile_")
            push!(w, "$k is not used by the Julia port; dropped")
        else
            push!(w, "unknown key $k; dropped")
        end
    end

    if !scene && get(get(d, "input", Dict()), "format", "gadget") != "none" && !haskey(get(d, "camera", Dict()), "lookat")
        push!(w, "lookat_x/y/z missing: camera.lookat set to [0, 0, 0]")
        setpath!(d, ["camera", "lookat"], [0.0, 0.0, 0.0])
    end
    if !scene && !haskey(get(d, "output", Dict()), "file")
        push!(w, "outfile missing: output.file set to \"splotch\"")
        setpath!(d, ["output", "file"], "splotch")
    end
    if !scene && !haskey(d, "camera")
        d["camera"] = Dict{String,Any}("lookat" => [0.0, 0.0, 0.0])
    end
    return d, w
end

"""Write a TOML dictionary with a header comment; refuses to overwrite unless `force = true`."""
function write_toml(path::AbstractString, d::AbstractDict; header::AbstractString="", force::Bool=false)
    if isfile(path) && !force
        throw(ArgumentError("$path exists; pass force = true to overwrite it"))
    end
    open(path, "w") do io
        isempty(header) || println(io, header)
        TOML.print(io, d; sorted=true, by=toml_key_order)
    end
    return path
end

const TOML_ORDER = ["input", "species", "camera", "render", "output", "scenes", "parallel", "diagnostics",
                    "format", "snapshot", "fidx", "name", "ptype", "block", "function", "fac", "log",
                    "position", "lookat", "sky", "file", "xres", "yres"]
toml_key_order(k) = (i = findfirst(==(k), TOML_ORDER); isnothing(i) ? (length(TOML_ORDER) + 1, k) : (i, k))

"""
    convert_par(parfile, tomlfile=splitext(parfile)[1] * ".toml"; force=false) -> warnings

Convert a legacy Splotch parameter file to TOML. Relative paths are resolved against the
directory of `parfile`. A legacy scene file referenced by the deck stays a scene file
(`scenes.file`); its columns are mapped when the frames are planned. Refuses to overwrite an
existing TOML file unless `force = true`.
"""
function convert_par(parfile::AbstractString, tomlfile::AbstractString=splitext(parfile)[1] * ".toml";
                     force::Bool=false)
    params, w1 = parse_par(parfile)
    d, w2 = legacy_to_dict(params; basedir=dirname(abspath(parfile)))
    warnings = vcat(w1, w2)
    hdr = "# Converted from $(abspath(parfile)) by splotch.convert_par\n" *
          join(("# warning: $x" for x in warnings), "\n")
    write_toml(tomlfile, d; header=hdr, force)
    return warnings
end

"""
    read_scene_table(path; start=0, increment=1, last=1000000, basedir=dirname(path))
        -> Vector{Tuple{Int,Dict{String,Any}}}

Read a legacy scene table. The first line names the parameters of each column (the legacy
10-number format `camera_xyz lookat_xyz sky_xyz fidx` is recognised); each later row overrides
those parameters for one frame. Returns `(scene number, TOML overrides)` for rows `start`,
`start + increment`, … below `last`.
"""
function read_scene_table(path::AbstractString; start::Int=0, increment::Int=1, last::Int=1000000,
                          basedir::AbstractString=dirname(abspath(path)))
    lines = readlines(path)
    isempty(lines) && return Tuple{Int,Dict{String,Any}}[]
    hdr = split(lines[1])
    datalines = lines[2:end]
    if length(hdr) == 10 && all(x -> tryparse(Float64, x) !== nothing, hdr)
        hdr = split("camera_x camera_y camera_z lookat_x lookat_y lookat_z sky_x sky_y sky_z fidx")
        datalines = lines
    end
    frames = Tuple{Int,Dict{String,Any}}[]
    scene = start
    i = start + 1
    while i <= length(datalines) && scene < last
        vals = split(datalines[i])
        if isempty(vals)
            i += increment
            scene += increment
            continue
        end
        length(vals) == length(hdr) ||
            throw(ArgumentError("$path: row $(i) has $(length(vals)) values, header has $(length(hdr))"))
        d, w = legacy_to_dict([String(k) => String(v) for (k, v) in zip(hdr, vals)]; basedir, scene=true)
        isempty(w) || throw(ArgumentError("$path: scene columns not supported: " * join(w, "; ")))
        push!(frames, (scene, d))
        scene += increment
        i += increment
    end
    return frames
end
