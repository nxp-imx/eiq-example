#!/usr/bin/env python3
#
# Copyright 2026 NXP
#
# SPDX-License-Identifier: Apache-2.0
#
# Neutron Profiling Log Parser
#
# This script parses profiling output emitted by Neutron firmware / delegate.
#
# Two log formats are supported:
#   1) KERNEL TIMING TABLE format (current):
#        ############# BEGIN - KERNEL TIMING TABLE ###########
#        |   Index  | Kernel Kind |    Cycle Count    |
#        |--------------------------------------------|
#        |     0    |     41      |         6281      |
#        ...
#        #############  END - KERNEL TIMING TABLE ###########
#      Each row is one kernel execution; "Kernel Kind" is the kernel ID and
#      "Cycle Count" is the number of ticks that execution took.
#
#   2) PROFILING DUMP / <EVENT> format (legacy): kept for backward
#      compatibility with older firmware logs.
#
# Usage:
#     python neutron_profiling_parser.py <profiling_log_file> [--frequency 1GHz]

import argparse
import re
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


KOPC_CALLARGS = 0x06
DEFAULT_TICK_FREQUENCY_HZ = 1_000_000_000


class KernelKind:
    """User-facing kernel name resolver keyed by kernel ID."""

    DISPLAY_NAMES: List[str] = [
        "NotSupported",
        "Abs",
        "Activation",
        "Activation",
        "Activation",
        "Activation",
        "Activation",
        "Add",
        "Add",
        "Add",
        "BatchMatMul",
        "BatchNorm",
        "BatchNorm",
        "BatchNorm",
        "Concat",
        "Concat",
        "Conv1DDepthwise",
        "Conv1DStandard",
        "Conv2DAtrous",
        "Conv2DDense",
        "Conv2DDense",
        "Conv2DDense",
        "Conv2DDepthwise",
        "Conv2DDepthwise",
        "Conv2DDepthwise",
        "Conv2DDepthwise",
        "Conv2DDepthwise",
        "Conv2DDepthwise",
        "Conv2DDepthwise",
        "Conv2DDepthwise",
        "Conv2DDepthwise",
        "Conv2DDepthwise",
        "Conv2DPointwise",
        "Conv2DPointwise",
        "Conv2DPointwise",
        "Conv2DPointwise",
        "Conv2DPointwise",
        "Conv2DStandard",
        "Conv2DStandard",
        "Conv2DStandard",
        "Conv2DStandard",
        "Conv2DStandard",
        "Conv2DStandard",
        "Conv2DStandard",
        "Conv2DStandard",
        "Conv2DStandard",
        "FullyConnected",
        "Gather",
        "GlobalAvgPool",
        "GlobalAvgPool",
        "GlobalBiasScale",
        "GlobalBiasScale",
        "GlobalBiasScale",
        "GlobalMaxPool",
        "Interpolation",
        "Interpolation",
        "Interpolation",
        "Maximum",
        "Maximum",
        "Maximum",
        "MaxPool",
        "MaxPool",
        "MaxPool",
        "MaxPool",
        "Mul",
        "Mul",
        "Mul",
        "MemCpy",
        "MemCpy",
        "MemCpy",
        "MemCpy",
        "MemCpy",
        "MirrorPad",
        "Mul",
        "Mul",
        "Pad",
        "Pad",
        "PRelu",
        "ReduceArgMax",
        "Sequence",
        "Slice",
        "Pad",
        "Slice",
        "Slice",
        "Slice",
        "Softmax",
        "Softmax",
        "Softmax",
        "StridedSliceConcat",
        "StridedSliceConcat",
        "StridedSliceConcat",
        "Sub",
        "Sub",
        "Sub",
        "Transpose",
        "TransposeConv2D",
        "TransposeConv2D",
        "Transpose",
        "UpsampleAxisOnly",
        "UpsampleAxisOnly",
        "Upsample2DNearestNeighbor",
        "Upsample2DNearestNeighbor",
        "Upsample2DNearestNeighbor",
        "Upsample2D",
    ]

    @classmethod
    def get_display_name(cls, kernel_id: int) -> str:
        """Get the user-facing kernel category from ID."""
        if 0 <= kernel_id < len(cls.DISPLAY_NAMES):
            return cls.DISPLAY_NAMES[kernel_id]
        return f"UnknownKernel_{kernel_id}"


class ProfilingEvent:
    """Represents a single profiling event (legacy EVENT format)."""

    def __init__(self, event_type: int, data: Optional[List[int]] = None, timestamp: Optional[int] = None):
        self.event_type = event_type
        self.data = data
        self.timestamp = timestamp

    def __repr__(self):
        if self.data is not None:
            data_hex = " ".join(f"0x{byte:02X}" for byte in self.data)
            return f"DataEvent(type=0x{self.event_type:02X}, data={data_hex})"
        return f"TimestampEvent(type=0x{self.event_type:02X}, time={self.timestamp})"


class ProfilingParser:
    """Parser for Neutron profiling logs."""

    def __init__(self, log_file: str, tick_hz: float = DEFAULT_TICK_FREQUENCY_HZ):
        self.log_file = log_file
        self.tick_hz = tick_hz
        self.dump_stats: List[Tuple[str, Dict[str, Dict[str, Optional[int]]]]] = []
        self.truncated_dumps: List[str] = []

    @staticmethod
    def _create_kernel_stats():
        return defaultdict(lambda: {
            "count": 0,
            "total_ticks": 0,
            "min_ticks": None,
            "max_ticks": 0,
        })

    def _ticks_to_us(self, ticks: float) -> float:
        """Convert timestamp ticks to microseconds."""
        return ticks * 1_000_000.0 / self.tick_hz

    @staticmethod
    def _format_us(value: float) -> str:
        """Format microseconds with millisecond precision."""
        return f"{value:.3f}"

    def parse(self):
        """Parse the profiling log file, auto-detecting the log format."""
        print(f"Parsing {self.log_file}...")
        print(f"Timestamp frequency: {self.tick_hz:.0f} Hz")

        with open(self.log_file, "r") as f:
            content = f.read()

        # Prefer the current KERNEL TIMING TABLE format; fall back to the
        # legacy PROFILING DUMP / EVENT format when no table is present.
        if "KERNEL TIMING TABLE" in content:
            self._parse_timing_tables(content)
        else:
            self._parse_event_dumps(content)

    # ------------------------------------------------------------------
    # Current format: KERNEL TIMING TABLE
    # ------------------------------------------------------------------
    def _parse_timing_tables(self, content: str):
        begin_marker = "BEGIN - KERNEL TIMING TABLE"
        end_marker = "END - KERNEL TIMING TABLE"

        sections: List[Tuple[str, bool]] = []  # (body, is_truncated)
        for m in re.finditer(
            r"#+\s*BEGIN - KERNEL TIMING TABLE\s*#+(.*?)(?=#+\s*BEGIN - KERNEL TIMING TABLE\s*#+|$)",
            content,
            re.DOTALL,
        ):
            body = m.group(1)
            is_truncated = end_marker not in body
            # Trim everything after the END marker if present.
            if not is_truncated:
                body = body.split(end_marker, 1)[0]
            sections.append((body, is_truncated))

        if not sections:
            print("No profiling dumps found!")
            return

        truncated_count = sum(1 for _, t in sections if t)
        if truncated_count:
            print(f"NOTE: {truncated_count} timing table(s) are missing the END marker, parsing available data.\n")

        print(f"Found {len(sections)} profiling dump(s)\n")

        for idx, (body, is_truncated) in enumerate(sections, start=1):
            dump_name = f"Dump {idx}"
            if is_truncated:
                self.truncated_dumps.append(dump_name)
            print(f"--- Parsing {dump_name} ---")
            stats = self._parse_timing_table_body(body)
            self.dump_stats.append((dump_name, stats))
            print()

    def _parse_timing_table_body(self, body: str):
        """Parse the rows of a single KERNEL TIMING TABLE section."""
        dump_stats = self._create_kernel_stats()
        kernel_execution_count = 0
        malformed_rows = 0

        # A valid data row looks like:  |   0    |     41      |     6281      |
        # We deliberately require exactly three integer columns so that
        # header/separator lines and interleaved log noise are skipped.
        row_re = re.compile(r"^\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*$")

        for line in body.splitlines():
            m = row_re.match(line)
            if not m:
                # Count lines that look like a data row but are broken
                # (e.g. interleaved delegate output split a row in half).
                if line.count("|") >= 2 and re.search(r"\|\s*\d+\s*\|", line):
                    malformed_rows += 1
                continue

            index = int(m.group(1))
            kernel_id = int(m.group(2))
            cycle_count = int(m.group(3))

            display_name = KernelKind.get_display_name(kernel_id)
            self._record_kernel_execution(dump_stats, display_name, cycle_count)
            print(f"  [{index}] {display_name} (id {kernel_id}): "
                  f"{self._format_us(self._ticks_to_us(cycle_count))} us "
                  f"({cycle_count} cycles)")
            kernel_execution_count += 1

        if malformed_rows:
            print(f"NOTE: skipped {malformed_rows} malformed/interleaved row(s).")
        print(f"Kernel executions: {kernel_execution_count}")

        return dump_stats

    # ------------------------------------------------------------------
    # Legacy format: PROFILING DUMP / <EVENT>
    # ------------------------------------------------------------------
    def _parse_event_dumps(self, content: str):
        # Match complete dumps (with END marker)
        complete_sections = re.findall(
            r"############### BEGIN - PROFILING DUMP ###############.*?###############  END - PROFILING DUMP ###############",
            content,
            re.DOTALL,
        )

        truncated_sections = []
        for m in re.finditer(
            r"############### BEGIN - PROFILING DUMP ###############(.*?)(?=############### BEGIN - PROFILING DUMP ###############|$)",
            content,
            re.DOTALL,
        ):
            body = m.group(1)
            if "###############  END - PROFILING DUMP ###############" not in body:
                truncated_sections.append(body)

        if truncated_sections:
            print(f"NOTE: {len(truncated_sections)} profiling dump(s) are missing the END marker, parsing available data.\n")

        dump_sections = complete_sections + truncated_sections

        if not dump_sections:
            print("No profiling dumps found!")
            return

        print(f"Found {len(dump_sections)} profiling dump(s)\n")

        for idx, section in enumerate(dump_sections, start=1):
            dump_name = f"Dump {idx}"
            is_truncated = any(section is s for s in truncated_sections)
            if is_truncated:
                self.truncated_dumps.append(dump_name)
            print(f"--- Parsing {dump_name} ---")
            stats = self._parse_dump_section(section)
            self.dump_stats.append((dump_name, stats))
            print()

    def _parse_dump_section(self, section: str):
        """Parse a single profiling dump section (legacy EVENT format)."""
        events: List[ProfilingEvent] = []
        active_call: Optional[Tuple[int, int]] = None
        dump_stats = self._create_kernel_stats()
        logical_record_count = 0
        kernel_execution_count = 0
        callargs_start_count = 0
        callargs_end_count = 0
        orphan_start_events = 0
        orphan_end_events = 0
        non_kernel_record_counts = defaultdict(int)
        execution_index = 0

        version_match = re.search(r"NEUTRON CONVERTER VERSION (\S+)", section)
        if version_match:
            print(f"Converter Version: {version_match.group(1)}")

        event_blocks = re.findall(r"<EVENT>(.*?)</EVENT>", section, re.DOTALL)
        for block in event_blocks:
            event = self._parse_event_block(block)
            if event:
                events.append(event)

        data_event_count = sum(1 for event in events if event.data is not None)
        timestamp_event_count = sum(1 for event in events if event.timestamp is not None)
        print(
            f"Raw EVENT blocks: {len(events)} "
            f"({data_event_count} data + {timestamp_event_count} timestamp)"
        )

        i = 0
        while i < len(events):
            current_event = events[i]

            if current_event.event_type != 0x55 or not current_event.data:
                i += 1
                continue

            if i + 1 >= len(events) or events[i + 1].event_type != 0x65 or events[i + 1].timestamp is None:
                i += 1
                continue

            parsed_event = self._parse_data_event(current_event.data)
            if parsed_event is None:
                i += 2
                continue

            kernel_id, raw_instr = parsed_event
            instr_type = raw_instr & 0x7F
            is_start = (raw_instr & 0x80) != 0
            timestamp = events[i + 1].timestamp
            logical_record_count += 1

            if instr_type != KOPC_CALLARGS:
                non_kernel_record_counts[self._opcode_name(instr_type)] += 1
                i += 2
                continue

            if is_start:
                callargs_start_count += 1
                if active_call is not None:
                    orphan_start_events += 1
                active_call = (kernel_id, timestamp)
                i += 2
                continue

            callargs_end_count += 1
            if active_call is None:
                orphan_end_events += 1
                i += 2
                continue

            active_kernel_id, kernel_start_time = active_call
            if active_kernel_id != kernel_id:
                orphan_start_events += 1
                orphan_end_events += 1
                active_call = None
                i += 2
                continue

            exec_ticks = timestamp - kernel_start_time
            display_name = KernelKind.get_display_name(active_kernel_id)
            self._record_kernel_execution(dump_stats, display_name, exec_ticks)
            print(f"  [{execution_index}] {display_name}: {self._format_us(self._ticks_to_us(exec_ticks))} us")
            kernel_execution_count += 1
            execution_index += 1

            active_call = None
            i += 2

        if active_call is not None:
            orphan_start_events += 1

        print(f"Kernel executions: {kernel_execution_count}")

        return dump_stats

    def _parse_event_block(self, block: str) -> Optional[ProfilingEvent]:
        """Parse a single event block."""
        if "ERROR: unsupported event" in block:
            return None

        type_match = re.search(r"Type:\s*0x([0-9A-Fa-f]+)", block)
        data_match = re.search(r"Data:\s*(0x[0-9A-Fa-f]+\s+0x[0-9A-Fa-f]+)", block)
        time_match = re.search(r"Absolute time:\s*(\d+)", block)

        if not type_match:
            return None

        event_type = int(type_match.group(1), 16)

        if data_match:
            data = [int(byte_str, 16) for byte_str in data_match.group(1).split()]
            return ProfilingEvent(event_type, data=data)

        if time_match:
            timestamp = int(time_match.group(1))
            return ProfilingEvent(event_type, timestamp=timestamp)

        return None

    def _parse_data_event(self, data: List[int]) -> Optional[Tuple[int, int]]:
        """Extract the kernel ID and raw instruction byte from a data event."""
        if len(data) < 2:
            return None
        return data[0], data[1]

    @staticmethod
    def _opcode_name(instr_type: int) -> str:
        """Map an opcode number to a readable name."""
        return {
            0x01: "DONE",
            0x06: "CALLARGS",
            0x07: "LOADTILE",
        }.get(instr_type, f"OP_{instr_type}")

    @staticmethod
    def _record_kernel_execution(stats_map, kernel_name: str, exec_ticks: int):
        """Record kernel execution statistics."""
        stats = stats_map[kernel_name]
        stats["count"] += 1
        stats["total_ticks"] += exec_ticks
        if stats["min_ticks"] is None or exec_ticks < stats["min_ticks"]:
            stats["min_ticks"] = exec_ticks
        if exec_ticks > stats["max_ticks"]:
            stats["max_ticks"] = exec_ticks

    def print_summaries(self):
        """Print per-dump summaries."""
        for dump_name, dump_stats in self.dump_stats:
            self._print_summary(dump_stats, f"{dump_name.upper()} KERNEL EXECUTION SUMMARY")

        if self.truncated_dumps:
            names = ", ".join(self.truncated_dumps)
            print(f"\nWARNING: {names} - profiling data is incomplete (missing END marker). Results may be partial.")

    def _print_summary(self, kernel_stats, title: str):
        """Print summary statistics for a single stats map."""
        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)

        total_ticks = sum(stats["total_ticks"] for stats in kernel_stats.values())
        total_count = sum(stats["count"] for stats in kernel_stats.values())

        if total_count == 0:
            print("\nNo kernel executions found.")
            return

        sorted_kernels = sorted(
            kernel_stats.items(),
            key=lambda item: item[1]["total_ticks"],
            reverse=True,
        )

        print(f"\n{'Kernel':<50} {'Count':>8} {'Total(us)':>12} {'Avg(us)':>10} {'Min(us)':>10} {'Max(us)':>10}")
        print("-" * 110)

        for kernel_name, stats in sorted_kernels:
            total_us = self._ticks_to_us(stats["total_ticks"])
            avg_us = self._ticks_to_us(stats["total_ticks"] / stats["count"])
            min_us = self._ticks_to_us(stats["min_ticks"] if stats["min_ticks"] is not None else 0)
            max_us = self._ticks_to_us(stats["max_ticks"])
            print(
                f"{kernel_name:<50} {stats['count']:>8} {self._format_us(total_us):>12} "
                f"{self._format_us(avg_us):>10} {self._format_us(min_us):>10} {self._format_us(max_us):>10}"
            )

        print("-" * 110)
        print(f"{'TOTAL':<50} {total_count:>8} {self._format_us(self._ticks_to_us(total_ticks)):>12}")
        print(f"\nTotal unique kernels: {len(kernel_stats)}")
        print(f"Total execution time: {self._format_us(self._ticks_to_us(total_ticks))} us")


def parse_frequency_hz(frequency_text: str) -> float:
    """Parse a frequency string like 1000000000, 1000MHz, or 1GHz."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmg]?hz)?\s*", frequency_text, re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(
            f"Invalid frequency '{frequency_text}'. Use values like 1000000000, 1000MHz, or 1GHz."
        )

    value = float(match.group(1))
    unit = (match.group(2) or "hz").lower()
    scale = {
        "hz": 1.0,
        "khz": 1_000.0,
        "mhz": 1_000_000.0,
        "ghz": 1_000_000_000.0,
    }[unit]
    frequency_hz = value * scale

    if frequency_hz <= 0:
        raise argparse.ArgumentTypeError("Frequency must be greater than 0.")

    return frequency_hz


def parse_args(argv: List[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Parse Neutron profiling logs and convert tick timestamps to us.")
    parser.add_argument("log_file", help="Profiling log file to parse")
    parser.add_argument(
        "-f",
        "--frequency",
        default="1GHz",
        type=parse_frequency_hz,
        help="Tick frequency used by Cycle Count / Absolute time fields, for example 1GHz or 800MHz (default: 1GHz)",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args(sys.argv[1:])
    log_file = args.log_file

    try:
        parser = ProfilingParser(log_file, tick_hz=args.frequency)
        parser.parse()
        parser.print_summaries()
    except FileNotFoundError as e:
        if getattr(e, "filename", None) == log_file:
            print(f"Error: File '{log_file}' not found!")
        else:
            print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error parsing file: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
