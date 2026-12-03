# User functions

User functions compute particle quantities that are not stored as a block, select particles, or
read files in formats other than Gadget. They live in a Julia file named in
`input.user_functions` (path relative to the TOML file). The file is included on every process
into the module `splotch.User`, where `splotch`, `GadgetIO`, `GadgetUnits` and `Cosmology` are
available without `using`. Functions are looked up by name.

## Quantity functions

Any of `size`, `color`, `intensity` and `absorption` of a species can name a function instead of a
block:

```toml
[input]
user_functions = "quantities.jl"

[[species]]
ptype = 0
color = { function = "temperature_keV", log = true, args = { xH = 0.76 } }
intensity = { block = "RHO", log = true }
size = { block = "HSML", fac = 0.5 }
```

```julia
# quantities.jl
function temperature_keV(ctx)
    u = splotch.read_block(ctx, "U")
    return u .* ctx.units.T_eV ./ 1.0e3
end
```

The function receives a `splotch.QuantityContext` describing one read slice: `n` particles of
Gadget type `parttype`, starting at `offset` in sub-file `filename`.

| field | content |
|---|---|
| `filename` | sub-file being read |
| `snap_base`, `snap_number`, `subfile` | snapshot base name, number and sub-file index (to locate companion files) |
| `parttype` | Gadget particle type |
| `species` | named tuple `(index, name, spec)` with the species' TOML settings |
| `offset`, `n` | slice within the sub-file |
| `header`, `info` | `SnapshotHeader` and the sub-file's INFO block |
| `units` | `GadgetUnits.GadgetPhysical` for this snapshot and `input.units` |
| `args` | the `args` table of the TOML entry |
| `cache` | `Dict` shared by all functions of the slice |

`splotch.read_block(ctx, "NAME")` reads a block for exactly these particles, using the INFO block
of this sub-file, and caches it for the other functions of the slice.

Contract: return `ctx.n` real values (a `3 × n` matrix for `vector = true`). Anything else raises
an error naming the function, worker, file and slice. Non-finite values are an error unless
`allow_nonfinite = true` (they are then replaced by `nonfinite_value`). The returned values go
through the normal pipeline: `fac`, `log`/`asinh`, ranges, clamping, time interpolation. With
`whole_file = true`, files are never split between workers.

## Particle filters

```toml
filter = { function = "shocked", args = { mach_min = 1.5 } }
```

```julia
shocked(ctx) = splotch.read_block(ctx, "MACH") .> ctx.args["mach_min"]
```

A filter returns a `Bool` vector of length `ctx.n`; particles with `false` are dropped after all
fields of the slice are read. With time interpolation, a particle filtered out in one snapshot
fades like a particle that does not exist there.

## Custom readers

```toml
[input]
format = "custom"
reader = "read_my_format"
files = ["a.h5", "b.h5"]          # or glob = "data/*.h5"
user_functions = "readers.jl"
```

```julia
function read_my_format(ctx)       # ctx.filename, ctx.index, ctx.config, ctx.units
    # ... read ctx.filename ...
    return (pos = pos,              # 3 × n
            hsml = h,               # n
            color = c,              # n, or 3 × n for vector colours
            intensity = w,          # n
            species = s)            # optional: index into [[species]] (default 1)
end
```

Optional fields: `id`, `vel` (3 × n), `absorption`. The `fac` of each species field is applied.
Files are assigned whole to workers.

## Programmatic use and workers

```julia
splotch.render("params.toml"; functions = Dict("temperature_keV" => my_function))
```

Functions passed this way exist only in the calling process. With worker processes, define them
in `input.user_functions` (included on every worker) or with `@everywhere`.
