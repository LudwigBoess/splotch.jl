module splotchMetalExt

using splotch, Metal

splotch.gpu_backend(::Val{:metal}) = MetalBackend()
splotch.device_name(::MetalBackend) = "Metal: " * String(Metal.device().name)
splotch.device_count(::Val{:metal}) = length(Metal.devices())
splotch.select_device!(::Val{:metal}, i::Integer) = Metal.device!(Metal.devices()[i+1])
splotch.device_memory(::MetalBackend) = Int(Metal.device().recommendedMaxWorkingSetSize)

end
