# Parameter reference generated from the schema.

const REFERENCE_TABLES = [("input", InputSpec), ("input.units", UnitsSpec), ("input.interpolation", InterpolationSpec),
                          ("[[species]]", SpeciesSpec), ("species.size / color / intensity / absorption", FieldSpec),
                          ("species.filter", HookSpec), ("species.colorbar", ColorbarLabelSpec), ("camera", CameraSpec),
                          ("render", RenderSpec), ("output", OutputSpec), ("output.overlay", OverlaySpec),
                          ("output.overlay.colorbar", ColorbarOverlaySpec), ("output.overlay.time", TimeOverlaySpec),
                          ("output.overlay.dome", DomeOverlaySpec),
                          ("scenes", ScenesSpec), ("parallel", ParallelSpec),
                          ("diagnostics", DiagnosticsSpec)]

typename(T) = T isa Union ? join(sort([typename(t) for t in Base.uniontypes(T) if t !== Nothing]), " | ") * " (optional)" :
              T <: AbstractVector ? "array of $(typename(eltype(T)))" :
              T <: AbstractDict ? "table" : string(nameof(T))

function default_string(T, name)
    d = Configurations.field_default(T, name)
    d === Configurations.no_default && return "**required**"
    d isa Configurations.OptionField && return "required"
    isnothing(d) && return "unset"
    Configurations.is_option(typeof(d)) && return "table (defaults below)"
    d isa AbstractVector && return isempty(d) ? "[]" : string(d)
    return d isa AbstractString ? "\"$d\"" : d isa AbstractDict ? "{}" : string(d)
end

"""
    parameter_reference([io]) 

Write a Markdown reference of all TOML parameters (tables, keys, types, defaults and the table
documentation) generated from the schema.
"""
function parameter_reference(io::IO=stdout)
    println(io, "# Parameter reference\n")
    println(io, "Generated from the schema with `splotch.parameter_reference()`. Unknown keys are an error.\n")
    for (title, T) in REFERENCE_TABLES
        println(io, "## `$title`\n")
        doc = string(Base.Docs.doc(T))
        doc = replace(doc, r"^\s*```.*?```\s*"s => "")
        println(io, strip(doc), "\n")
        println(io, "| key | type | default |")
        println(io, "|---|---|---|")
        for (n, t) in zip(fieldnames(T), fieldtypes(T))
            println(io, "| `$n` | $(typename(t)) | $(default_string(T, n)) |")
        end
        println(io)
    end
end
