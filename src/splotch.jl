"""
    splotch

Julia port of the Splotch SPH ray tracer (Dolag, Reinecke et al.) for movies of Gadget/OpenGadget3
simulations on CPUs and GPUs. Entry points: [`render`](@ref), [`convert_par`](@ref),
[`load_config`](@ref).
"""
module splotch

using Configurations
using TOML
using Printf
using LinearAlgebra
using StaticArrays
using Distributed
using Sockets
using ColorSchemes
using Colors
using FixedPointNumbers
using FileIO
using PNGFiles
using Netpbm
using KernelAbstractions
using Atomix
using Adapt
import AcceleratedKernels
using TimerOutputs
using GadgetIO
import GadgetUnits
import Cosmology
import Roots
import ElasticClusterManager
import MathTeXEngine
import FreeTypeAbstraction
import FreeType
using PrecompileTools: @setup_workload, @compile_workload

export render, load_config, convert_par, merge_frames, Config

include("config/schema.jl")
include("config/legacy.jl")
include("config/load.jl")
include("config/reference.jl")
include("types.jl")
include("colormaps.jl")
include("io/hooks.jl")
include("io/gadget.jl")
include("io/custom.jl")
include("io/images.jl")
include("io/merge.jl")
include("pipeline/normalize.jl")
include("pipeline/interpolate.jl")
include("pipeline/scenes.jl")
include("render/kernels.jl")
include("render/driver.jl")
include("render/prepare.jl")
include("render/cpu.jl")
include("render/dome_direct.jl")
include("render/cubemap.jl")
include("render/overlay.jl")
include("driver.jl")
include("parallel/comm.jl")
include("parallel/memory.jl")
include("parallel/workers.jl")
include("parallel/chunked.jl")

end
