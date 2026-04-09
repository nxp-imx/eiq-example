## Copyright 2020-2026 NXP
## SPDX-License-Identifier: Apache-2.0
##
#!/usr/bin/env python3
"""CPU vs NPU Model Output Comparison Tool

This script automates the workflow of:
1. Running a model on CPU using benchmark_model
2. Running the same model on NPU using benchmark_model with delegate
3. Comparing output tensors between CPU and NPU execution
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from tensorflow.core.example.example_pb2 import Example

# ============================================================================
# Tensor Parsing and Comparison Functions
# ============================================================================

def parse_example_file(filepath):
    """Parse a .binpb file and extract tensor features."""
    example = Example()
    with open(filepath, "rb") as f:
        example.ParseFromString(f.read())

    tensors = {}
    for name, feature in example.features.feature.items():
        kind = feature.WhichOneof("kind")
        if kind == "float_list":
            values = np.array(feature.float_list.value, dtype=np.float32)
        elif kind == "int64_list":
            values = np.array(feature.int64_list.value, dtype=np.int64)
        elif kind == "bytes_list":
            values = np.array([b for b in feature.bytes_list.value])
        else:
            values = np.array([])
        tensors[name] = {"kind": kind, "values": values}

    return tensors


def compute_metrics(cpu_values, npu_values, mismatch_threshold=1e-5):
    """Compute numerical validation metrics between CPU and NPU tensors."""
    cpu = cpu_values.astype(np.float64)
    npu = npu_values.astype(np.float64)

    error = cpu - npu
    abs_error = np.abs(error)
    squared_error = error ** 2

    metrics = {}

    # Basic Error Statistics
    metrics["Error Min"] = np.min(error)
    metrics["Error Avg"] = np.mean(error)
    metrics["Error Max"] = np.max(error)

    # Absolute Error Statistics
    metrics["Error Abs Min"] = np.min(abs_error)
    metrics["Error Abs Avg"] = np.mean(abs_error)
    metrics["Error Abs Max"] = np.max(abs_error)

    # Squared Error Statistics
    metrics["Error Squared Min"] = np.min(squared_error)
    metrics["Error Squared Avg"] = np.mean(squared_error)
    metrics["Error Squared Max"] = np.max(squared_error)

    # Standard Deviation and Variance
    metrics["Error Std"] = np.std(error)
    metrics["Error Var"] = np.var(error)

    # MSE and RMSE
    mse = np.mean(squared_error)
    rmse = np.sqrt(mse)
    metrics["MSE"] = mse
    metrics["RMSE"] = rmse

    # RMSE Relative
    cpu_range = np.max(cpu) - np.min(cpu)
    if cpu_range > 0:
        metrics["RMSE Relative"] = rmse / cpu_range
    else:
        metrics["RMSE Relative"] = float('inf') if rmse > 0 else 0.0

    # Cosine Similarity
    cpu_norm = np.linalg.norm(cpu)
    npu_norm = np.linalg.norm(npu)
    if cpu_norm > 0 and npu_norm > 0:
        cos_similarity = np.dot(cpu, npu) / (cpu_norm * npu_norm)
        cos_similarity = np.clip(cos_similarity, -1.0, 1.0)
    else:
        cos_similarity = 0.0 if (cpu_norm == 0 and npu_norm == 0) else -1.0

    metrics["Cos Similarity"] = cos_similarity
    metrics["Cos Distance"] = 1.0 - cos_similarity

    # Mismatch Ratio
    mismatches = np.sum(abs_error > mismatch_threshold)
    metrics["Mismatch Ratio"] = mismatches / len(cpu) if len(cpu) > 0 else 0.0
    metrics["Mismatch Count"] = int(mismatches)
    metrics["Total Elements"] = len(cpu)

    return metrics


def print_metrics(tensor_name, metrics):
    """Print metrics in a formatted table."""
    print(f"\n{'='*70}")
    print(f"Tensor: {tensor_name}")
    print(f"{'='*70}")
    print(f"{'Metric':<25} {'Value':>20}")
    print(f"{'-'*70}")
    for metric_name, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric_name:<25} {value:>20.10e}")
        else:
            print(f"{metric_name:<25} {value:>20}")
    print(f"{'='*70}")


def print_summary(all_metrics):
    """Print a summary table of key metrics across all tensors."""
    if not all_metrics:
        return

    print(f"\n{'#'*70}")
    print("SUMMARY")
    print(f"{'#'*70}")

    key_metrics = ["Error Abs Max", "RMSE", "Cos Similarity", "Mismatch Ratio"]

    print(f"\n{'Tensor':<30} ", end="")
    for m in key_metrics:
        print(f"{m:<18} ", end="")
    print()
    print("-" * 110)

    for name, metrics in all_metrics.items():
        display_name = name[:28] + ".." if len(name) > 30 else name
        print(f"{display_name:<30} ", end="")
        for m in key_metrics:
            val = metrics.get(m, 0)
            print(f"{val:<18.6e} ", end="")
        print()

    print("-" * 110)

    # Overall pass/fail assessment
    print("\n" + "="*70)
    max_error = max(m["Error Abs Max"] for m in all_metrics.values())
    min_cos_sim = min(m["Cos Similarity"] for m in all_metrics.values())
    max_mismatch = max(m["Mismatch Ratio"] for m in all_metrics.values())

    print(f"Overall Max Absolute Error: {max_error:.6e}")
    print(f"Overall Min Cosine Similarity: {min_cos_sim:.6f}")
    print(f"Overall Max Mismatch Ratio: {max_mismatch:.6f}")

    if min_cos_sim >= 0.99 and max_mismatch < 0.01:
        print("\n PASS: NPU output closely matches CPU output")
    elif min_cos_sim >= 0.95:
        print("\n WARNING: NPU output has minor differences from CPU")
    else:
        print("\n FAIL: NPU output significantly differs from CPU output")

    print("="*70)


def compare_tensors(cpu_file, npu_file, mismatch_threshold=1e-5):
    """Compare tensors from CPU and NPU output files."""
    print(f"\nLoading CPU tensors from: {cpu_file}")
    cpu_tensors = parse_example_file(cpu_file)

    print(f"Loading NPU tensors from: {npu_file}")
    npu_tensors = parse_example_file(npu_file)

    cpu_names = set(cpu_tensors.keys())
    npu_names = set(npu_tensors.keys())
    common_names = cpu_names & npu_names

    if cpu_names - npu_names:
        print(f"\nWarning: Tensors only in CPU output: {cpu_names - npu_names}")
    if npu_names - cpu_names:
        print(f"\nWarning: Tensors only in NPU output: {npu_names - cpu_names}")

    if not common_names:
        print("Error: No common tensors found between CPU and NPU outputs!")
        return None

    print(f"\nComparing {len(common_names)} common tensor(s)...")
    print(f"Mismatch threshold: {mismatch_threshold}")

    all_metrics = {}

    for name in sorted(common_names):
        cpu_data = cpu_tensors[name]
        npu_data = npu_tensors[name]

        if cpu_data["kind"] != npu_data["kind"]:
            print(f"\nWarning: Type mismatch for tensor '{name}': "
                  f"CPU={cpu_data['kind']}, NPU={npu_data['kind']}")
            continue

        if cpu_data["kind"] == "bytes_list":
            print(f"\nSkipping tensor '{name}': bytes_list not supported")
            continue

        cpu_values = cpu_data["values"]
        npu_values = npu_data["values"]

        if cpu_values.shape != npu_values.shape:
            print(f"\nWarning: Shape mismatch for tensor '{name}': "
                  f"CPU={cpu_values.shape}, NPU={npu_values.shape}")
            continue

        if len(cpu_values) == 0:
            print(f"\nSkipping tensor '{name}': empty tensor")
            continue

        cpu_flat = cpu_values.flatten()
        npu_flat = npu_values.flatten()

        metrics = compute_metrics(cpu_flat, npu_flat, mismatch_threshold)
        all_metrics[name] = metrics
        print_metrics(name, metrics)

    print_summary(all_metrics)
    return all_metrics


# ============================================================================
# Benchmark Model Runner
# ============================================================================

class BenchmarkRunner:
    """Handles running benchmark_model for CPU and NPU."""

    def __init__(self, config):
        self.config = config
        self.benchmark_tool = config.benchmark_tool

    def _build_base_args(self):
        """Build common benchmark_model arguments."""
        args = [
            self.benchmark_tool,
            f"--num_threads={self.config.num_threads}",
        ]

        if self.config.input_layer:
            args.append(f"--input_layer={self.config.input_layer}")
        if self.config.input_layer_shape:
            args.append(f"--input_layer_shape={self.config.input_layer_shape}")
        if self.config.input_layer_value_files:
            args.append(f"--input_layer_value_files={self.config.input_layer_value_files}")
        if self.config.warmup_runs is not None:
            args.append(f"--warmup_runs={self.config.warmup_runs}")
        if self.config.num_runs is not None:
            args.append(f"--num_runs={self.config.num_runs}")

        return args

    def run_cpu(self, output_path):
        """Run model on CPU and save output."""
        print("\n" + "="*70)
        print("Running model on CPU...")
        print("="*70)

        args = self._build_base_args()
        args.extend([
            f"--graph={self.config.cpu_model}",
            f"--output_proto_filepath={output_path}",
        ])

        return self._execute(args, "CPU")

    def run_npu(self, output_path):
        """Run model on NPU with delegate and save output."""
        print("\n" + "="*70)
        print("Running model on NPU...")
        print("="*70)

        args = self._build_base_args()
        args.extend([
            f"--graph={self.config.npu_model}",
            f"--external_delegate_path={self.config.delegate_path}",
            f"--output_proto_filepath={output_path}",
        ])

        # Add delegate options if provided
        if self.config.delegate_options:
            args.append(f"--external_delegate_options={self.config.delegate_options}")

        return self._execute(args, "NPU")

    def _execute(self, args, target_name):
        """Execute benchmark_model command."""
        cmd_str = " \\\n    ".join(args)
        print(f"\nCommand:\n{cmd_str}\n")

        try:
            result = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=self.config.timeout
            )

            if result.returncode != 0:
                print(f"{target_name} execution failed!")
                print(f"STDERR:\n{result.stderr}")
                print(f"STDOUT:\n{result.stdout}")
                return False

            print(f"{target_name} execution completed successfully")
            if self.config.verbose:
                print(f"\nSTDOUT:\n{result.stdout}")

            return True

        except subprocess.TimeoutExpired:
            print(f"{target_name} execution timed out after {self.config.timeout}s")
            return False
        except FileNotFoundError:
            print(f"benchmark_model not found at: {self.benchmark_tool}")
            return False
        except Exception as e:
            print(f"{target_name} execution error: {e}")
            return False


# ============================================================================
# Configuration Class
# ============================================================================

class Config:
    """Configuration container for the comparison tool."""

    def __init__(self, args):
        # Benchmark tool path
        self.benchmark_tool = args.benchmark_tool

        # Model paths
        self.cpu_model = args.cpu_model
        self.npu_model = args.npu_model

        # Delegate configuration
        self.delegate_path = args.delegate_path
        self.delegate_options = args.delegate_options

        # Input configuration
        self.input_layer = args.input_layer
        self.input_layer_shape = args.input_layer_shape
        self.input_layer_value_files = args.input_layer_value_files

        # Execution configuration
        self.num_threads = args.num_threads
        self.warmup_runs = args.warmup_runs
        self.num_runs = args.num_runs
        self.timeout = args.timeout

        # Output configuration
        self.cpu_output = args.cpu_output
        self.npu_output = args.npu_output
        self.output_dir = args.output_dir

        # Comparison configuration
        self.threshold = args.threshold

        # Flags
        self.skip_cpu = args.skip_cpu
        self.skip_npu = args.skip_npu
        self.compare_only = args.compare_only
        self.verbose = args.verbose


# ============================================================================
# Main Workflow
# ============================================================================

def run_full_comparison(config):
    """Run the full CPU vs NPU comparison workflow."""
    print("\n" + "#"*70)
    print("  CPU vs NPU Model Output Comparison Tool")
    print("#"*70)

    # Determine output paths
    if config.output_dir:
        os.makedirs(config.output_dir, exist_ok=True)
        cpu_output = os.path.join(config.output_dir, "cpu_output.binpb")
        npu_output = os.path.join(config.output_dir, "npu_output.binpb")
    else:
        cpu_output = config.cpu_output or "cpu_output.binpb"
        npu_output = config.npu_output or "npu_output.binpb"

    # Compare-only mode: skip execution
    if config.compare_only:
        print("\n[Compare-only mode] Skipping model execution...")
        if not os.path.exists(cpu_output):
            print(f"ERROR: CPU output file not found: {cpu_output}")
            return False
        if not os.path.exists(npu_output):
            print(f"ERROR: NPU output file not found: {npu_output}")
            return False
    else:
        runner = BenchmarkRunner(config)

        # Run CPU model
        if not config.skip_cpu:
            if not config.cpu_model:
                print("ERROR: CPU model path is required (--cpu_model)")
                return False
            if not runner.run_cpu(cpu_output):
                return False
            if not os.path.exists(cpu_output):
                print(f"ERROR: CPU output file was not created: {cpu_output}")
                return False
        else:
            print("\n[Skipping CPU execution as requested]")
            if not os.path.exists(cpu_output):
                print(f"ERROR: CPU output file not found: {cpu_output}")
                return False

        # Run NPU model
        if not config.skip_npu:
            if not config.npu_model:
                print("ERROR: NPU model path is required (--npu_model)")
                return False
            if not runner.run_npu(npu_output):
                return False
            if not os.path.exists(npu_output):
                print(f"ERROR: NPU output file was not created: {npu_output}")
                return False
        else:
            print("\n[Skipping NPU execution as requested]")
            if not os.path.exists(npu_output):
                print(f"ERROR: NPU output file not found: {npu_output}")
                return False

    # Compare outputs
    print("\n" + "#"*70)
    print("  Comparing CPU and NPU Outputs")
    print("#"*70)

    metrics = compare_tensors(cpu_output, npu_output, config.threshold)
    return metrics is not None


def main():
    parser = argparse.ArgumentParser(
        description="CPU vs NPU Model Output Comparison Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:

  # Full workflow: run CPU, run NPU, compare
  %(prog)s \\
    --cpu_model=model.tflite \\
    --npu_model=model_npu.tflite \\
    --input_layer=input \\
    --input_layer_shape=1,224,224,3 \\
    --input_layer_value_files=input:input.bin

  # Compare existing output files only
  %(prog)s --compare_only \\
    --cpu_output=cpu_output.binpb \\
    --npu_output=npu_output.binpb

  # Skip CPU run (use existing CPU output)
  %(prog)s --skip_cpu \\
    --cpu_output=cpu_output.binpb \\
    --npu_model=model_npu.tflite
        """
    )

    # Model configuration
    model_group = parser.add_argument_group("Model Configuration")
    model_group.add_argument(
        "--cpu_model", "-c",
        help="Path to CPU TFLite model file"
    )
    model_group.add_argument(
        "--npu_model", "-n",
        help="Path to NPU TFLite model file"
    )

    # Benchmark tool configuration
    tool_group = parser.add_argument_group("Benchmark Tool Configuration")
    tool_group.add_argument(
        "--benchmark_tool",
        default="/usr/bin/tensorflow-lite-2.18.0/examples/benchmark_model",
        help="Path to benchmark_model executable"
    )
    tool_group.add_argument(
        "--delegate_path",
        default="/usr/lib/libneutron_delegate.so",
        help="Path to NPU delegate library"
    )
    tool_group.add_argument(
        "--delegate_options",
        help="Additional delegate options (key1:value1;key2:value2)"
    )

    # Input configuration
    input_group = parser.add_argument_group("Input Configuration")
    input_group.add_argument(
        "--input_layer",
        help="Comma-separated input layer names"
    )
    input_group.add_argument(
        "--input_layer_shape",
        help="Colon-separated input shapes (e.g., 1,224,224,3:1,10)"
    )
    input_group.add_argument(
        "--input_layer_value_files",
        help="Input value files (e.g., input1:file1.bin,input2:file2.bin)"
    )

    # Execution configuration
    exec_group = parser.add_argument_group("Execution Configuration")
    exec_group.add_argument(
        "--num_threads",
        type=int,
        default=4,
        help="Number of threads for CPU execution (default: 4)"
    )
    exec_group.add_argument(
        "--warmup_runs",
        type=int,
        default=1,
        help="Number of warmup runs (default: 1)"
    )
    exec_group.add_argument(
        "--num_runs",
        type=int,
        default=1,
        help="Number of benchmark runs (default: 1)"
    )
    exec_group.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Execution timeout in seconds (default: 300)"
    )

    # Output configuration
    output_group = parser.add_argument_group("Output Configuration")
    output_group.add_argument(
        "--cpu_output",
        help="Path for CPU output file (default: cpu_output.binpb)"
    )
    output_group.add_argument(
        "--npu_output",
        help="Path for NPU output file (default: npu_output.binpb)"
    )
    output_group.add_argument(
        "--output_dir", "-o",
        help="Directory for output files"
    )

    # Comparison configuration
    compare_group = parser.add_argument_group("Comparison Configuration")
    compare_group.add_argument(
        "--threshold", "-t",
        type=float,
        default=1e-5,
        help="Mismatch threshold for element comparison (default: 1e-5)"
    )

    # Workflow control flags
    flag_group = parser.add_argument_group("Workflow Control")
    flag_group.add_argument(
        "--skip_cpu",
        action="store_true",
        help="Skip CPU execution (use existing CPU output)"
    )
    flag_group.add_argument(
        "--skip_npu",
        action="store_true",
        help="Skip NPU execution (use existing NPU output)"
    )
    flag_group.add_argument(
        "--compare_only",
        action="store_true",
        help="Only compare existing output files"
    )
    flag_group.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )

    args = parser.parse_args()

    # Validation
    if not args.compare_only:
        if not args.skip_cpu and not args.cpu_model:
            parser.error("--cpu_model is required unless --skip_cpu or --compare_only is set")
        if not args.skip_npu and not args.npu_model:
            parser.error("--npu_model is required unless --skip_npu or --compare_only is set")
    else:
        if not args.cpu_output and not args.output_dir:
            parser.error("--cpu_output or --output_dir is required with --compare_only")
        if not args.npu_output and not args.output_dir:
            parser.error("--npu_output or --output_dir is required with --compare_only")

    config = Config(args)
    success = run_full_comparison(config)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

