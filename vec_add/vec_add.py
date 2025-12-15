import torch
import triton
import triton.language as tl

DEVICE = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")


@triton.jit
def add_kernel(X_ptr, Y_ptr, output_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements

    x = tl.load(X_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(Y_ptr + offsets, mask=mask, other=0.0)
    result = x + y
    tl.store(output_ptr + offsets, result, mask=mask)



def add(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    assert X.shape == Y.shape, "Input tensors must have the same shape"
    assert X.device == DEVICE and Y.device == DEVICE, "Input tensors must be on the correct device"
    output = torch.empty_like(X)

    num_elements = X.numel()

    grid = lambda meta: (triton.cdiv(num_elements, meta['BLOCK_SIZE']),)

    add_kernel[grid](
        X, Y, output,
        num_elements,
        BLOCK_SIZE=1024,
    )

    return output


def main(size, atol=1e-3, rtol=1e-3, device=DEVICE):
    torch.manual_seed(0)
    x = torch.randn(size, device=device, dtype=torch.float32)
    y = torch.randn(size, device=device, dtype=torch.float32)

    z = add(x,y)
    z_ref = x + y

    torch.testing.assert_close(z, z_ref, atol=atol, rtol=rtol)
    print("Test passed!")


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],  # argument names to use as x-axis for the plot
        x_vals=[2**i for i in range(10, 25)],  #
        x_log=True,  # whether to use a log scale for the x-axis
        line_arg='provider',  # argument name whose values will be plotted as individual lines
        line_names=['Triton', 'PyTorch'],  # names for the lines
        line_vals=['triton', 'torch'],  # values of 'line_arg' to plot
        styles=[('blue', '-'), ('orange', '-')],  # line styles for the lines
        ylabel='GB/s',  # label for the y-axis
        plot_name='vector_addition_performance',  # name of the plot file
        args={},  # other arguments to pass to the benchmarked functions
    )
)
def benchmark(size, provider, device=DEVICE):
    torch.manual_seed(0)
    x = torch.randn(size, device=device, dtype=torch.float32)
    y = torch.randn(size, device=device, dtype=torch.float32)

    quantiles = [0.5, 0.05,0.95]


    if provider == 'triton':
        fn = add
    else:
        fn = lambda x, y: x + y
    ms, min_ms, max_ms = triton.testing.do_bench(lambda: fn(x, y), quantiles=quantiles)
    gb_per_s = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gb_per_s(ms), gb_per_s(max_ms), gb_per_s(min_ms)

if __name__ == "__main__":
    main(size=4096)  # Test with a size that's a multiple of BLOCK_SIZE
    main(size=4099) # Test with a size that's not a multiple of BLOCK_SIZE
    main(size=1_000_000) # Test with a larger size

    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--benchmark":
        print("Running benchmark...")
        benchmark.run(save_path=".", print_data=True)
