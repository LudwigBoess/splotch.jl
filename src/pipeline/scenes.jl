# Frame list: scene tables or [[scenes.frame]] overrides, stereo pairs and box (cube) faces.

"""One output frame: its number, output base name (without extension) and resolved configuration."""
struct Frame
    number::Int
    name::String
    cfg::Config
end

frame_basename(cfg::Config, number::Int, prefix::AbstractString="") =
    joinpath(cfg.output.dir, prefix * cfg.output.file * lpad(number, cfg.output.frame_digits, '0'))

"""Camera vectors of a configuration (`center` defaults to the position)."""
function camera_vectors(c::CameraSpec)
    pos = SVector{3,Float64}(c.position)
    look = SVector{3,Float64}(c.lookat)
    sky = SVector{3,Float64}(c.sky)
    center = isnothing(c.center) ? pos : SVector{3,Float64}(c.center)
    return pos, look, sky, center
end

with_camera(raw::AbstractDict, kv::Pair...) = deep_merge(raw, Dict{String,Any}("camera" => Dict{String,Any}(kv...)))

"""
    plan_frames(cfg, raw) -> Vector{Frame}

Expand the base configuration into frames: one per scene row or `[[scenes.frame]]` table (or a
single frame), then stereo pairs (`right_`/`left_`) when any frame has `eye_separation ≠ 0`, or
the six 90° cube faces (`box1_` … `box6_`) when any frame has `box = true`.
"""
function plan_frames(cfg::Config, raw::AbstractDict)
    base = Dict{String,Any}(raw)
    haskey(base, "scenes") && (base["scenes"] = Dict{String,Any}(k => v for (k, v) in base["scenes"] if k != "frame"))
    sc = cfg.scenes
    rows = Tuple{Int,Dict{String,Any}}[]
    if !isempty(sc.file)
        rows = read_scene_table(sc.file; start=sc.start, increment=sc.increment, last=sc.last)
    elseif !isempty(sc.frame)
        k = sc.start
        while k + 1 <= length(sc.frame) && k < sc.last
            push!(rows, (k, sc.frame[k+1]))
            k += sc.increment
        end
    else
        push!(rows, (0, Dict{String,Any}()))
    end
    raws = [(n, deep_merge(base, o)) for (n, o) in rows]
    cfgs = [(n, r, config_from_dict(r)) for (n, r) in raws]
    stereo = any(c -> c.camera.eye_separation != 0, last.(cfgs))
    box = any(c -> c.camera.box, last.(cfgs))
    stereo && box && throw(ArgumentError("camera.box and camera.eye_separation cannot be combined"))
    frames = Frame[]
    for (n, r, c) in cfgs
        if stereo
            pos, look, sky, _ = camera_vectors(c.camera)
            view = look - pos
            right = cross(view, sky)
            norm(right) > 0 || throw(ArgumentError("frame $n: sky vector parallel to the view direction"))
            dist = deg2rad(c.camera.eye_separation) * norm(view)
            shift = right / norm(right) * dist * 0.5
            for (prefix, p) in (("right_", pos + shift), ("left_", pos - shift))
                rr = with_camera(r, "center" => collect(pos), "position" => collect(p))
                cc = config_from_dict(rr)
                push!(frames, Frame(n, frame_basename(cc, n, prefix), cc))
            end
        elseif box
            pos, look, sky, _ = camera_vectors(c.camera)
            xax = -normalize(pos - look)
            norm(cross(xax, sky)) > 0 || throw(ArgumentError("frame $n: sky vector parallel to the view direction"))
            yax = normalize(cross(sky, xax))
            zax = normalize(cross(xax, yax))
            ofs = ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
            skyx = (0, 0, 0, 0, -1, 1); skyz = (1, 1, 1, 1, 0, 0)
            for j in 1:6
                l = pos + xax * ofs[j][1] + yax * ofs[j][2] + zax * ofs[j][3]
                s = xax * skyx[j] + zax * skyz[j]
                rr = with_camera(r, "fov" => 90.0, "lookat" => collect(l), "sky" => collect(s))
                cc = config_from_dict(rr)
                push!(frames, Frame(n, frame_basename(cc, n, "box$(j)_"), cc))
            end
        else
            push!(frames, Frame(n, frame_basename(c, n), c))
        end
    end
    return frames
end
