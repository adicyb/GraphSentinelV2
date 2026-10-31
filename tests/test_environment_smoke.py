"""Environment smoke test suite for GraphSentinel.

NOTE: This file verifies the runtime machine and deep-learning environment
(Python, PyTorch, CUDA, PyG, GPU acceleration, and sampling backends).
It tests environment readiness only, not project application or detection logic.
"""

import pytest
import torch
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GATConv, SAGEConv


def test_versions() -> None:
    """Print runtime package and CUDA versions."""
    print(f"\nPyTorch Version: {torch.__version__}")
    print(f"CUDA Version (torch): {torch.version.cuda}")
    print(f"PyTorch Geometric Version: {torch_geometric.__version__}")
    assert torch.__version__ is not None
    assert torch_geometric.__version__ is not None


def test_cuda_device() -> None:
    """Verify CUDA availability and NVIDIA GeForce RTX 3050 GPU detection."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable on this machine; skipping GPU device assertion.")

    device_name = torch.cuda.get_device_name(0)
    print(f"\nDetected GPU 0: {device_name}")
    assert "3050" in device_name, f"Expected RTX 3050 GPU, but found: {device_name}"


def test_gpu_matmul() -> None:
    """Allocate a 2000x2000 float32 matmul on GPU and verify finiteness and memory."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable; skipping GPU matmul test.")

    torch.cuda.reset_peak_memory_stats()
    size = 2000
    a = torch.randn(size, size, dtype=torch.float32, device="cuda:0")
    b = torch.randn(size, size, dtype=torch.float32, device="cuda:0")
    c = torch.matmul(a, b)

    assert torch.isfinite(c).all(), "GPU matrix multiplication returned non-finite values."
    max_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print("\nGPU 2000x2000 float32 matmul successful.")
    print(f"Max memory allocated: {max_mem_mb:.2f} MiB")


def test_gnn_layers_forward_backward_cpu_and_gpu() -> None:
    """Run forward and backward passes for SAGEConv and GATConv on CPU and GPU."""
    num_nodes = 200
    num_edges = 1000
    in_channels = 16
    out_channels = 8

    torch.manual_seed(42)
    x = torch.randn(num_nodes, in_channels, dtype=torch.float32)
    edge_index = torch.randint(0, num_nodes, (2, num_edges), dtype=torch.long)

    # 1. CPU forward and backward passes
    sage_cpu = SAGEConv(in_channels, out_channels)
    out_sage_cpu = sage_cpu(x, edge_index)
    assert out_sage_cpu.shape == (num_nodes, out_channels)
    loss_sage_cpu = out_sage_cpu.sum()
    loss_sage_cpu.backward()
    assert torch.isfinite(loss_sage_cpu)

    gat_cpu = GATConv(in_channels, out_channels, heads=2)
    out_gat_cpu = gat_cpu(x, edge_index)
    assert out_gat_cpu.shape == (num_nodes, out_channels * 2)
    loss_gat_cpu = out_gat_cpu.sum()
    loss_gat_cpu.backward()
    assert torch.isfinite(loss_gat_cpu)

    print("\nCPU SAGEConv and GATConv forward/backward passes succeeded.")

    # 2. GPU forward and backward passes (if available)
    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping GPU GNN layer pass.")
        return

    x_gpu = x.to("cuda:0")
    edge_index_gpu = edge_index.to("cuda:0")

    sage_gpu = SAGEConv(in_channels, out_channels).to("cuda:0")
    out_sage_gpu = sage_gpu(x_gpu, edge_index_gpu)
    assert out_sage_gpu.shape == (num_nodes, out_channels)
    loss_sage_gpu = out_sage_gpu.sum()
    loss_sage_gpu.backward()
    assert torch.isfinite(loss_sage_gpu)

    gat_gpu = GATConv(in_channels, out_channels, heads=2).to("cuda:0")
    out_gat_gpu = gat_gpu(x_gpu, edge_index_gpu)
    assert out_gat_gpu.shape == (num_nodes, out_channels * 2)
    loss_gat_gpu = out_gat_gpu.sum()
    loss_gat_gpu.backward()
    assert torch.isfinite(loss_gat_gpu)

    print("GPU SAGEConv and GATConv forward/backward passes succeeded.")


def test_pyg_neighbor_loader_cpu() -> None:
    """Run NeighborLoader over a tiny graph on CPU and assert batches are produced."""
    num_nodes = 200
    num_edges = 1000
    in_channels = 16

    torch.manual_seed(42)
    x = torch.randn(num_nodes, in_channels, dtype=torch.float32)
    edge_index = torch.randint(0, num_nodes, (2, num_edges), dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)

    try:
        loader = NeighborLoader(
            data,
            num_neighbors=[5, 5],
            batch_size=32,
            shuffle=False,
        )
        batch_count = 0
        total_sampled_nodes = 0
        for batch in loader:
            batch_count += 1
            total_sampled_nodes += batch.num_nodes

        assert batch_count > 0, "NeighborLoader did not produce any batches."
        print(
            f"\nNeighborLoader generated {batch_count} batches "
            f"(total sampled nodes: {total_sampled_nodes})."
        )
    except ImportError as exc:
        error_msg = str(exc)
        print(f"\nCaught expected sampling backend error: {error_msg}")
        if "pyg-lib" in error_msg or "torch-sparse" in error_msg:
            pytest.skip(f"Missing sampling backend: {error_msg}")
        raise

