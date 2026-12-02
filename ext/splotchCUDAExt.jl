module splotchCUDAExt

using splotch, CUDA

splotch.gpu_backend(::Val{:cuda}) = CUDABackend()
splotch.device_name(::CUDABackend) = "CUDA: " * CUDA.name(CUDA.device())
splotch.device_count(::Val{:cuda}) = length(CUDA.devices())
splotch.select_device!(::Val{:cuda}, i::Integer) = CUDA.device!(i)
splotch.device_memory(::CUDABackend) = Int(CUDA.totalmem(CUDA.device()))

end
