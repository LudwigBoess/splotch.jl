# Time interpolation between snapshots.

function interpolate_snapshots(cfg::Config, s1, s2, frac; part=1, nparts=1, comm=nothing)
    throw(ArgumentError("time interpolation is not available yet"))
end
