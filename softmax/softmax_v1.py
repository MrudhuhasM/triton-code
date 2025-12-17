import argparse
import torch
import triton
import triton.language as tl


properties = triton.runtime.driver.active.utils.get_device_properties(torch.cuda.current_device())
NUM_SM = properties['multiprocessor_count']
WARP_SIZE = properties['warpSize']
NUM_REGS = properties['max_num_regs']
TOTAL_SHARED_MEM = properties['max_shared_mem']



@triton.jit
def _softmax_kernel(input_ptr, output_ptr, input_row_stride, output_row_stride, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row_start = input_ptr + pid * input_row_stride
    output_row_start = output_ptr + pid * output_row_stride

    col_offsets = tl.arange(0, BLOCK_SIZE)
    x_offsets = row_start + col_offsets
    mask = col_offsets < N
    x = tl.load(x_offsets, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)
    x_stable = x - x_max
    numerator = tl.exp(x_stable)
    denominator = tl.sum(numerator, axis=0)
    y = numerator / denominator
    y_offsets = output_row_start + col_offsets
    tl.store(y_offsets, y, mask=mask)


@triton.jit
def _online_softmax_kernel(input_ptr, output_ptr, input_row_stride, output_row_stride, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row_start = input_ptr + pid * input_row_stride
    output_row_start = output_ptr + pid * output_row_stride

    max_prev = -float('inf')
    denominator_prev = 0.0

    for offset in range(0, N, BLOCK_SIZE):
        col_offsets = tl.arange(0, BLOCK_SIZE) + offset
        x_offsets = row_start + col_offsets
        mask = col_offsets < N
        x = tl.load(x_offsets, mask=mask, other=-float('inf'))

        max_curr = tl.max(x, axis=0)
        denominator_curr = tl.sum(tl.exp(x - max_curr), axis=0)


        max_new = tl.maximum(max_prev, max_curr)
        denominator_prev = denominator_prev * tl.exp(max_prev - max_new) + denominator_curr * tl.exp(max_curr - max_new)
        max_prev = max_new

    for offset in range(0, N, BLOCK_SIZE):
        col_offsets = tl.arange(0, BLOCK_SIZE) + offset
        x_offsets = row_start + col_offsets
        mask = col_offsets < N
        x = tl.load(x_offsets, mask=mask, other=-float('inf'))

        y = tl.exp(x - max_prev) / denominator_prev
        y_offsets = output_row_start + col_offsets
        tl.store(y_offsets, y, mask=mask)
        
@triton.jit
def _softmax_kernel_v2(input_ptr,
                       output_ptr,
                       input_row_stride,
                       output_row_stride,
                       M, N, BLOCK_SIZE: tl.constexpr,
                       num_stages: tl.constexpr):
    pid = tl.program_id(0)
    row_step = tl.num_programs(0)

    for row_idx in tl.range(pid, M, row_step, num_stages=num_stages):
        row_start = input_ptr + row_idx * input_row_stride
        output_row_start = output_ptr + row_idx * output_row_stride

        col_offsets = tl.arange(0, BLOCK_SIZE)
        x_offsets = row_start + col_offsets
        mask = col_offsets < N
        x = tl.load(x_offsets, mask=mask, other=-float('inf'))
        x_max = tl.max(x, axis=0)
        x_stable = x - x_max
        numerator = tl.exp(x_stable)
        denominator = tl.sum(numerator, axis=0)
        y = numerator / denominator
        y_offsets = output_row_start + col_offsets
        tl.store(y_offsets, y, mask=mask)




def compute_softmax(X: torch.Tensor, kernel_type: str) -> torch.Tensor:
    M,N = X.shape
    y = torch.empty_like(X)

    num_warps = 4

    X_row_stride = X.stride(0)
    y_row_stride = y.stride(0)

    if kernel_type == 'standard':
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (M,1,1)
        _softmax_kernel[grid](X, y, X_row_stride, y_row_stride, M, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
    elif kernel_type == 'online':
        BLOCK_SIZE = 4096
        grid = (M,1,1)
        _online_softmax_kernel[grid](X, y, X_row_stride, y_row_stride, M, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
    elif kernel_type == 'v2':
        BLOCK_SIZE = triton.next_power_of_2(N)
        num_stages = 4
        num_warps = 4 if BLOCK_SIZE < 2048 else 8
        kernel = _softmax_kernel_v2.warmup(X, y, X_row_stride, y_row_stride, M, N, BLOCK_SIZE=BLOCK_SIZE, num_stages=num_stages, num_warps=num_warps, grid=(1,))
        kernel._init_handles()
        n_regs_per_program = kernel.n_regs
        sram_needed_per_program = kernel.metadata.shared
        reg_occupancy = NUM_REGS // (n_regs_per_program * WARP_SIZE * num_warps)
        occupancy = min(reg_occupancy, TOTAL_SHARED_MEM // sram_needed_per_program)
        num_programs = min(NUM_SM * occupancy, M)
        grid = (num_programs, 1, 1)
        _softmax_kernel_v2[grid](X, y, X_row_stride, y_row_stride, M, N, BLOCK_SIZE=BLOCK_SIZE, num_stages=num_stages, num_warps=num_warps)
    else:
        raise ValueError(f"Unknown kernel type: {kernel_type}")


    return y


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['N'],
        x_vals=[2**i for i in range(5, 17)],
        line_arg='provider',
        line_vals=['triton', 'torch', 'online'],
        line_names=['Triton', 'PyTorch', 'Online Triton'],
        styles=[('blue', '--'), ('green', '--'), ('red', '--')],
        ylabel='GB/s',
        plot_name='softmax_performance_v1',
        args={"M":4096},
    )
)
def benchmark_softmax(M, N, provider):
    X = torch.randn(M, N, device='cuda')

    if provider == 'triton':
        ms = triton.testing.do_bench(lambda: compute_softmax(X, kernel_type='standard'), warmup=5, rep=20)
    elif provider == 'online':
        ms = triton.testing.do_bench(lambda: compute_softmax(X, kernel_type='online'), warmup=5, rep=20)
    else:
        ms = triton.testing.do_bench(lambda: torch.softmax(X, dim=1), warmup=5, rep=20)
    gb_processed = lambda ms: 2 * X.numel() * X.element_size() * 1e-9 / (ms * 1e-3)
    return gb_processed(ms)


def main():
    X = torch.randn(1024, 512, device='cuda')
    y_triton = compute_softmax(X, kernel_type='standard')
    y_online = compute_softmax(X, kernel_type='online')
    y_torch = torch.softmax(X, dim=1)
    assert torch.allclose(y_triton, y_torch, atol=1e-5, rtol=1e-5)
    print("Standard Softmax computation is correct!")
    assert torch.allclose(y_online, y_torch, atol=1e-5, rtol=1e-5)
    print("Online Softmax computation is correct!")


if __name__ == "__main__":
    main()
    argparse = argparse.ArgumentParser()
    argparse.add_argument('--benchmark', action='store_true', help='Run benchmark')
    args = argparse.parse_args()
    if args.benchmark:
        benchmark_softmax.run(print_data=True, save_path='.')
    