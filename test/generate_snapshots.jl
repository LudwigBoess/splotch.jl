# Synthetic Gadget format-2 snapshots for the test suite and the backend check.
#
#   S1  single gas particle
#   S2  8000 gas + 2000 stars, Float32 blocks, UInt32 IDs, one file (readable by C++ Splotch)
#   S3  S2 split into 4 sub-files; stars only in files 2 and 3, per-file INFO flags
#   S4  two snapshots (000, 001) with cubic trajectories, IDs shuffled across 2 sub-files
#   S5  S2 in Float64 with UInt64 IDs
#
# All data are generated with StableRNGs, so files are identical across Julia versions.

using GadgetIO, StableRNGs, Logging

const SYN_BOX = 1000.0
const SYN_NGAS = 8000
const SYN_NSTAR = 2000

"""
    write_gadget_file(filename, h, blocks)

Write one Gadget format-2 file with header `h`, an INFO block and the data `blocks`.
`blocks` is a vector of `name => per_type`, where `per_type` is a length-6 vector holding an
array (length n, or 3×n for vectors) or `nothing` for each particle type. INFO flags mark a type
present iff the block holds data for it in this file. Blocks without data are not written.
"""
function write_gadget_file(filename::String, h::SnapshotHeader, blocks)
    info = InfoLine[]
    payload = Pair{String,Any}[]
    for (name, per_type) in blocks
        present = Int32[(!isnothing(per_type[t]) && size(per_type[t], ndims(per_type[t])) > 0) ? 1 : 0
                        for t in 1:6]
        sum(present) == 0 && continue
        arrays = [per_type[t] for t in 1:6 if present[t] == 1]
        data = ndims(first(arrays)) == 2 ? reduce(hcat, arrays) : reduce(vcat, arrays)
        ndim = Int32(ndims(data) == 2 ? size(data, 1) : 1)
        push!(info, InfoLine(name, eltype(data), ndim, present))
        push!(payload, name => data)
    end
    with_logger(NullLogger()) do
        open(filename, "w") do f
            write_header(f, h)
            write_info_block(f, info)
            for (name, data) in payload
                write_block(f, data, name)
            end
        end
    end
    return info
end

"""Header with per-file counts `npart_file`, totals `nall` and the synthetic cosmology."""
function syn_header(npart_file, nall; time=1.0, num_files=1, double=false)
    z = 1 / time - 1
    return SnapshotHeader(Int32.(npart_file), zeros(6), Float64(time), Float64(z),
                          Int32(1), Int32(1), UInt32.(nall), Int32(1), Int32(num_files),
                          SYN_BOX, 0.3, 0.7, 0.7, Int32(1), Int32(0), zeros(UInt32, 6),
                          Int32(0), Int32(double ? 1 : 0), Int32(0), 0.0f0, zeros(Int32, 12))
end

const SYN_BLOBS = [((500.0, 500.0, 500.0), 60.0, 0.45),
                   ((350.0, 600.0, 450.0), 40.0, 0.25),
                   ((650.0, 400.0, 560.0), 30.0, 0.15),
                   ((15.0, 500.0, 500.0), 30.0, 0.15)]      # straddles the x = 0 box face

wrapbox(x) = mod(x, SYN_BOX)

"""Analytic mass density of the gas blob mixture (unit particle mass) at `x`, periodic."""
function syn_density(x)
    ρ = 1.0e-6
    wsum = sum(b[3] for b in SYN_BLOBS)
    for (c, σ, w) in SYN_BLOBS
        d2 = 0.0
        for k in 1:3
            d = abs(x[k] - c[k])
            d = min(d, SYN_BOX - d)
            d2 += d^2
        end
        ρ += w / wsum * SYN_NGAS * exp(-d2 / (2σ^2)) / ((2π)^1.5 * σ^3)
    end
    return ρ
end

"""Particle data of S2 as a NamedTuple of Float64/UInt64 arrays (converted when written)."""
function syn_s2_data()
    rng = StableRNG(20261202)
    ws = [b[3] for b in SYN_BLOBS]
    cw = cumsum(ws) ./ sum(ws)
    function sample(n, shrink)
        pos = zeros(3, n)
        for i in 1:n
            b = searchsortedfirst(cw, rand(rng))
            c, σ, _ = SYN_BLOBS[b]
            for k in 1:3
                pos[k, i] = wrapbox(c[k] + σ * shrink * randn(rng))
            end
        end
        return pos
    end
    gpos = sample(SYN_NGAS, 1.0)
    spos = sample(SYN_NSTAR, 0.35)
    grho = [syn_density(view(gpos, :, i)) for i in 1:SYN_NGAS]
    ghsml = clamp.((64 / (4π / 3) ./ grho) .^ (1 / 3) .* (0.9 .+ 0.2 .* rand(rng, SYN_NGAS)), 2.0, 80.0)
    gu = 1.0e3 .* (0.2 .+ rand(rng, SYN_NGAS)) .* (grho ./ maximum(grho)) .^ 0.3
    gvel = 50.0 .* randn(rng, 3, SYN_NGAS)
    svel = 80.0 .* randn(rng, 3, SYN_NSTAR)
    shsms = 1.5 .+ 3.0 .* rand(rng, SYN_NSTAR)
    sage = 0.05 .+ 0.95 .* rand(rng, SYN_NSTAR)
    gmass = 1.0 .+ 0.1 .* rand(rng, SYN_NGAS)
    smass = 0.3 .+ 0.2 .* rand(rng, SYN_NSTAR)
    gid = collect(UInt64, 1:SYN_NGAS)
    sid = collect(UInt64, SYN_NGAS+1:SYN_NGAS+SYN_NSTAR)
    return (; gpos, spos, grho, ghsml, gu, gvel, svel, shsms, sage, gmass, smass, gid, sid)
end

"""Block list for gas indices `gi` and star indices `si` of `d` with float type `T`, ID type `I`."""
function syn_blocks(d, gi, si, ::Type{T}, ::Type{I}) where {T,I}
    g(x) = isempty(gi) ? nothing : (ndims(x) == 2 ? T.(x[:, gi]) : T.(x[gi]))
    s(x) = isempty(si) ? nothing : (ndims(x) == 2 ? T.(x[:, si]) : T.(x[si]))
    gI(x) = isempty(gi) ? nothing : I.(x[gi])
    sI(x) = isempty(si) ? nothing : I.(x[si])
    no = nothing
    return ["POS"  => [g(d.gpos), no, no, no, s(d.spos), no],
            "VEL"  => [g(d.gvel), no, no, no, s(d.svel), no],
            "ID"   => [gI(d.gid), no, no, no, sI(d.sid), no],
            "MASS" => [g(d.gmass), no, no, no, s(d.smass), no],
            "U"    => [g(d.gu), no, no, no, no, no],
            "RHO"  => [g(d.grho), no, no, no, no, no],
            "HSML" => [g(d.ghsml), no, no, no, no, no],
            "HSMS" => [no, no, no, no, s(d.shsms), no],
            "AGE"  => [no, no, no, no, s(d.sage), no]]
end

"""Write S2 (`double=false`) or S5 (`double=true`) to `base`; returns the generating data."""
function write_s2(base::String; double::Bool=false)
    d = syn_s2_data()
    T, I = double ? (Float64, UInt64) : (Float32, UInt32)
    np = [SYN_NGAS, 0, 0, 0, SYN_NSTAR, 0]
    h = syn_header(np, np; double)
    write_gadget_file(base, h, syn_blocks(d, 1:SYN_NGAS, 1:SYN_NSTAR, T, I))
    return d
end

"""Write S3 (S2 in 4 sub-files, stars only in files 2 and 3) to `base.0` … `base.3`."""
function write_s3(base::String)
    d = syn_s2_data()
    gparts = [collect(1+(k*SYN_NGAS)÷4:((k+1)*SYN_NGAS)÷4) for k in 0:3]
    sparts = [Int[], Int[], collect(1:SYN_NSTAR÷2), collect(SYN_NSTAR÷2+1:SYN_NSTAR)]
    nall = [SYN_NGAS, 0, 0, 0, SYN_NSTAR, 0]
    for k in 0:3
        np = [length(gparts[k+1]), 0, 0, 0, length(sparts[k+1]), 0]
        h = syn_header(np, nall; num_files=4)
        write_gadget_file("$base.$k", h, syn_blocks(d, gparts[k+1], sparts[k+1], Float32, UInt32))
    end
    return d, gparts, sparts
end

"""Write S1: one gas particle at `pos` with smoothing length `hsml`."""
function write_s1(base::String; pos=(500.0, 500.0, 500.0), hsml=10.0, rho=1.0, u=1.0)
    np = [1, 0, 0, 0, 0, 0]
    h = syn_header(np, np)
    no = nothing
    blocks = ["POS"  => [reshape(Float32.(collect(pos)), 3, 1), no, no, no, no, no],
              "VEL"  => [zeros(Float32, 3, 1), no, no, no, no, no],
              "ID"   => [UInt32[1], no, no, no, no, no],
              "MASS" => [Float32[1], no, no, no, no, no],
              "U"    => [Float32[u], no, no, no, no, no],
              "RHO"  => [Float32[rho], no, no, no, no, no],
              "HSML" => [Float32[hsml], no, no, no, no, no]]
    write_gadget_file(base, h, blocks)
    return nothing
end

"""
Velocity factor converting a Gadget velocity into a displacement per unit interpolation
fraction between scale factors `a1` and `a2`, from the closed-form age of a flat ΛCDM universe
(the formula C++ Splotch uses).
"""
function syn_vfac(a, a1, a2; Ωm=0.3, ΩΛ=0.7, h=0.7, l_unit=3.085678e21, v_unit=1.0e5)
    mpc = 3.0856780e24
    t(x) = log(sqrt(ΩΛ / Ωm * x^3) + sqrt(ΩΛ / Ωm * x^3 + 1)) / 1.5 / sqrt(ΩΛ) / h / 1e7 * mpc
    dt = (t(a2) - t(a1)) * h
    return v_unit / l_unit / sqrt(a) * dt
end

"""
Write S4: snapshots `base_000` and `base_001` (2 sub-files each) at scale factors 0.5 and 0.55.
Each particle follows a cubic trajectory `x(f)`, f ∈ [0, 1]; velocities are its derivatives
divided by the velocity factors, so cubic Hermite interpolation reproduces `x(f)` exactly.
5 % of the gas exists only in snapshot 000, another 5 % only in 001. Returns the coefficients.
"""
function write_s4(base::String; ngas=2000, nstar=500)
    rng = StableRNG(4444)
    a1, a2 = 0.5, 0.55
    vf1 = syn_vfac(a1, a1, a2)
    vf2 = syn_vfac(a2, a1, a2)
    n = ngas + nstar
    c0 = 200.0 .+ 600.0 .* rand(rng, 3, n)
    c1 = 20.0 .* randn(rng, 3, n)
    c2 = 5.0 .* randn(rng, 3, n)
    c3 = 3.0 .* randn(rng, 3, n)
    cross = 1:50                                    # these gas particles cross the x = 0 face
    c0[1, cross] .= 3.0 .+ rand(rng, length(cross))
    c1[1, cross] .= -10.0 .- rand(rng, length(cross))
    xof(f) = c0 .+ c1 .* f .+ c2 .* f^2 .+ c3 .* f^3
    vof(f) = c1 .+ 2 .* c2 .* f .+ 3 .* c3 .* f^2
    ids = collect(UInt64, 1:n) .* 7 .+ 3           # non-contiguous IDs
    hsml = 5.0 .+ 10.0 .* rand(rng, n)
    rho1 = 1.0 .+ rand(rng, n)
    rho2 = rho1 .* (0.8 .+ 0.4 .* rand(rng, n))
    gas = 1:ngas
    only1 = ngas-199:ngas-100                       # gas that disappears after 000
    only2 = ngas-99:ngas                            # gas that appears in 001
    for (snap, a, vf, rho, keep) in ((0, a1, vf1, rho1, setdiff(1:n, only2)),
                                     (1, a2, vf2, rho2, setdiff(1:n, only1)))
        f = Float64(snap)
        x = wrapbox.(xof(f))
        v = vof(f) ./ vf
        perm = keep[randperm_stable(rng, length(keep))]
        files = [perm[1:2:end], perm[2:2:end]]
        nall = [count(<=(ngas), keep), 0, 0, 0, count(>(ngas), keep), 0]
        for k in 0:1
            idx = files[k+1]
            gi = sort(filter(<=(ngas), idx), by=i -> ids[i] % 13)      # shuffled order
            si = sort(filter(>(ngas), idx), by=i -> ids[i] % 11)
            np = [length(gi), 0, 0, 0, length(si), 0]
            h = syn_header(np, nall; time=a, num_files=2)
            no = nothing
            G(y) = isempty(gi) ? nothing : (ndims(y) == 2 ? Float32.(y[:, gi]) : Float32.(y[gi]))
            S(y) = isempty(si) ? nothing : (ndims(y) == 2 ? Float32.(y[:, si]) : Float32.(y[si]))
            blocks = ["POS"  => [G(x), no, no, no, S(x), no],
                      "VEL"  => [G(v), no, no, no, S(v), no],
                      "ID"   => [UInt32.(ids[gi]), no, no, no, isempty(si) ? no : UInt32.(ids[si]), no],
                      "HSML" => [G(hsml), no, no, no, S(hsml), no],
                      "RHO"  => [G(rho), no, no, no, S(rho), no]]
            write_gadget_file("$(base)_$(lpad(snap, 3, '0')).$k", h, blocks)
        end
    end
    return (; c0, c1, c2, c3, ids, hsml, rho1, rho2, ngas, nstar, only1, only2, a1, a2, vf1, vf2)
end

"""Fisher–Yates permutation of 1:n driven by `rng` (stable across Julia versions)."""
function randperm_stable(rng, n)
    p = collect(1:n)
    for i in n:-1:2
        j = 1 + floor(Int, rand(rng) * i)
        j = min(j, i)
        p[i], p[j] = p[j], p[i]
    end
    return p
end

"""Write S1–S5 into `dir` and return their base names."""
function write_all_snapshots(dir::String)
    mkpath(dir)
    s1 = joinpath(dir, "s1_000")
    write_s1(s1)
    s2 = joinpath(dir, "s2_000")
    write_s2(s2)
    s3 = joinpath(dir, "s3_000")
    write_s3(s3)
    s4 = joinpath(dir, "s4")
    write_s4(s4)
    s5 = joinpath(dir, "s5_000")
    write_s2(s5; double=true)
    return (; s1, s2, s3, s4, s5)
end
