# User-supplied functions: quantity hooks, custom readers and particle filters.

"""
User functions are defined in this module (`input.user_functions` is included here on every
process). `splotch`, `GadgetIO`, `GadgetUnits` and `Cosmology` are available inside it.
"""
module User
import ..splotch
import ..splotch: GadgetIO, GadgetUnits, Cosmology
end

const USER_FILES = Set{String}()
const USER_FUNCTIONS = Dict{String,Any}()

"""Include a user-function file into `splotch.User` (once per process and path)."""
function load_user_functions(path::AbstractString)
    isempty(path) && return
    path = abspath(path)
    path in USER_FILES && return
    isfile(path) || throw(ArgumentError("input.user_functions: file $path not found"))
    Base.include(User, path)
    push!(USER_FILES, path)
    return
end

"""Register user functions programmatically (`render(...; functions = Dict(name => f))`)."""
register_functions!(fs::AbstractDict) = (for (k, v) in fs; USER_FUNCTIONS[String(k)] = v; end)

"""Look up a user function by name: registered functions first, then `splotch.User`."""
function user_function(name::AbstractString)
    haskey(USER_FUNCTIONS, name) && return USER_FUNCTIONS[name]
    s = Symbol(name)
    # user files are included after the package was loaded: look the binding up in the latest world
    Base.invokelatest(isdefined, User, s) ||
        throw(ArgumentError("user function '$name' is not defined; check input.user_functions or pass it with `functions`"))
    return Base.invokelatest(getglobal, User, s)
end

"""
    QuantityContext

Argument of quantity hooks and filters for one read slice (`n` particles of `parttype` from
`offset` in sub-file `filename`).

Fields: `filename`, `snap_base`, `snap_number`, `subfile`, `parttype`, `species` (named tuple
`index`, `name`, `spec`), `offset`, `n`, `header::SnapshotHeader`, `info::Vector{InfoLine}`,
`units::GadgetPhysical`, `args` (the TOML `args` table) and `cache` (a `Dict` shared by all
hooks of the slice). Read blocks with [`read_block(ctx, name)`](@ref).
"""
struct QuantityContext
    filename::String
    snap_base::String
    snap_number::Int
    subfile::Int
    parttype::Int
    species::NamedTuple{(:index, :name, :spec),Tuple{Int,String,SpeciesSpec}}
    offset::Int
    n::Int
    header::SnapshotHeader
    info::Vector{InfoLine}
    units::GadgetUnits.GadgetPhysical{Float64}
    args::Dict{String,Any}
    cache::Dict{String,Any}
end

with_args(ctx::QuantityContext, args) =
    QuantityContext(ctx.filename, ctx.snap_base, ctx.snap_number, ctx.subfile, ctx.parttype, ctx.species,
                    ctx.offset, ctx.n, ctx.header, ctx.info, ctx.units, args, ctx.cache)

"""
    read_block(ctx::QuantityContext, name) -> Array

Read block `name` for the particles of the slice described by `ctx` (cached per slice). Uses the
INFO block of the sub-file being read.
"""
function read_block(ctx::QuantityContext, name::AbstractString)
    key = "block:" * name
    haskey(ctx.cache, key) && return ctx.cache[key]
    il = findfirst(l -> l.block_name == name, ctx.info)
    data = if isnothing(il)
        GadgetIO.read_block(ctx.filename, name; parttype=ctx.parttype, offset=ctx.offset, n_to_read=ctx.n,
                            h=ctx.header)
    else
        GadgetIO.read_block(ctx.filename, name; parttype=ctx.parttype, offset=ctx.offset, n_to_read=ctx.n,
                            h=ctx.header, info=ctx.info[il])
    end
    ctx.cache[key] = data
    return data
end

"""
    call_quantity(name, ctx, vector, spec, where) -> Matrix{Float32}

Call quantity hook `name` and check its contract: `ctx.n` values (a `3 × n` matrix for vector
fields) of real numbers, finite unless `allow_nonfinite`. Returns a `1 × n` or `3 × n` matrix.
"""
function call_quantity(name::AbstractString, ctx::QuantityContext, vector::Bool, spec::FieldSpec, where::AbstractString)
    f = user_function(name)
    res = try
        Base.invokelatest(f, ctx)
    catch e
        throw(ErrorException("user function '$name' failed for $where on worker $(Distributed.myid()) " *
                             "(file $(ctx.filename), offset $(ctx.offset), n $(ctx.n)): " * sprint(showerror, e)))
    end
    return check_quantity(res, name, ctx.n, vector, spec, "$where, worker $(Distributed.myid()), file $(ctx.filename), offset $(ctx.offset)")
end

function check_quantity(res, name, n, vector, spec::FieldSpec, where)
    bad(msg) = throw(ArgumentError("user function '$name' ($where): $msg"))
    res isa AbstractArray || bad("returned $(typeof(res)), expected an array")
    eltype(res) <: Real || bad("returned elements of type $(eltype(res)), expected Real")
    m = if vector
        size(res) == (3, n) || bad("returned size $(size(res)), expected (3, $n)")
        Matrix{Float32}(res)
    else
        length(res) == n && ndims(res) <= 2 || bad("returned size $(size(res)), expected $n values")
        reshape(Float32.(vec(res)), 1, n)
    end
    nbad = count(!isfinite, m)
    if nbad > 0
        spec.allow_nonfinite || bad("$nbad non-finite values (set allow_nonfinite = true to replace them)")
        replace!(x -> isfinite(x) ? x : Float32(spec.nonfinite_value), m)
    end
    return m
end

"""Apply a particle filter hook; returns a `BitVector` of particles to keep."""
function call_filter(h::HookSpec, ctx::QuantityContext, where::AbstractString)
    f = user_function(h.var"function")
    res = Base.invokelatest(f, with_args(ctx, h.args))
    (res isa AbstractVector{Bool} && length(res) == ctx.n) ||
        throw(ArgumentError("filter '$(h.var"function")' ($where): expected a Bool vector of length $(ctx.n), got $(typeof(res)) of size $(size(res))"))
    return BitVector(res)
end

"""
    FileContext

Argument of custom readers: `filename`, `index` (position in the file list), `config`
(`Config`), `units` and `args` (`Dict`, empty).
"""
struct FileContext
    filename::String
    index::Int
    config::Config
    units::UnitsSpec
end
