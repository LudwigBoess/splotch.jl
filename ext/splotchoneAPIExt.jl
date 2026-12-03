module splotchoneAPIExt

using splotch, oneAPI

splotch.gpu_backend(::Val{:oneapi}) = oneAPIBackend()
splotch.device_name(::oneAPIBackend) = "oneAPI: " * oneAPI.oneL0.properties(oneAPI.device()).name
splotch.device_count(::Val{:oneapi}) = length(oneAPI.devices())
splotch.select_device!(::Val{:oneapi}, i::Integer) = oneAPI.device!(i + 1)
splotch.device_memory(::oneAPIBackend) = Int(oneAPI.oneL0.memory_properties(oneAPI.device())[1].totalSize)

function splotch.warm_up_backend(::Val{:oneapi})
    a = oneAPI.oneArray(zeros(Float32, 16))
    a .+= 1.0f0
    oneAPI.synchronize()
    return nothing
end

end
