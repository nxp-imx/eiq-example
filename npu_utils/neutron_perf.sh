#!/bin/bash

#
# Copyright 2020-2026 NXP
#
# SPDX-License-Identifier: Apache-2.0
#

# Simple NPU monitor using perf_counters interface
# Reads perf_counters and calculates NPU load and DDR bandwidth in userspace
#
# Register behavior: ALL registers are read-on-clear
# The value read IS the delta since last read

PERF_COUNTERS="/sys/kernel/debug/neutron/perf_counters"
INTERVAL=${1:-1}  # Default 1 second

if [ ! -e "$PERF_COUNTERS" ]; then
    echo "Error: $PERF_COUNTERS not found"
    echo "Ensure neutron driver is loaded and debugfs mounted"
    exit 1
fi

echo "Neutron NPU Monitor (Simplified)"
echo "Reading from: $PERF_COUNTERS"
echo "Interval: ${INTERVAL}s"
echo "Press Ctrl+C to stop"
echo ""
echo "NPU Load    DDR Bandwidth (Read/Write/Total)"
echo "------------------------------------------"

while true; do
    # Read perf_counters (space-separated hex values)
    read -r cycle_high cycle_low ddrlatent ddrspread ddrrcnts ddrwwords ddrrwords ddrstall nstall nact < "$PERF_COUNTERS"


    if [ -z "$cycle_high" ]; then
        echo "Error reading perf counters"
        sleep 1
        continue
    fi

    # Convert hex to decimal
    # All values are deltas since last read (read-on-clear)
    # Combine CYCHIGH and CYCLOW into 64-bit cycle count
    cycle_high_dec=$((cycle_high))
    cycle_low_dec=$((cycle_low))
    cycle_dec=$(( (cycle_high_dec << 32) | cycle_low_dec ))
    nact_dec=$((nact))
    ddr_rwords_dec=$((ddrrwords))
    ddr_wwords_dec=$((ddrwwords))
    ddr_spread_dec=$((ddrspread))

    # Calculate NPU load percentage
    # Formula: (NACT * 100) / cycle
    # These are already delta values from read-on-clear
    if [ "$cycle_dec" -gt 0 ]; then
        npu_load=$(( (nact_dec * 100) / cycle_dec ))
        if [ "$npu_load" -gt 100 ]; then
            npu_load=100
        fi
    else
        npu_load=0
    fi

    # Calculate total DDR cycles (read + write + idle)
    ddr_total_cycles=$((ddr_rwords_dec + ddr_wwords_dec + ddr_spread_dec))

    # Calculate DDR read bandwidth utilization percentage
    # Formula: (DDRRWORDS * 100) / (DDRRWORDS + DDRWWORDS + DDRSPREAD)
    if [ "$ddr_total_cycles" -gt 0 ]; then
        ddr_read_bw=$(( (ddr_rwords_dec * 100) / ddr_total_cycles ))
        ddr_write_bw=$(( (ddr_wwords_dec * 100) / ddr_total_cycles ))
        ddr_total_bw=$(( ((ddr_rwords_dec + ddr_wwords_dec) * 100) / ddr_total_cycles ))
        if [ "$ddr_read_bw" -gt 100 ]; then
            ddr_read_bw=100
        fi
        if [ "$ddr_write_bw" -gt 100 ]; then
            ddr_write_bw=100
        fi
        if [ "$ddr_total_bw" -gt 100 ]; then
            ddr_total_bw=100
        fi
    else
        ddr_read_bw=0
        ddr_write_bw=0
        ddr_total_bw=0
    fi

    printf "%6s%%    %4s%%(R) %4s%%(W) %4s%%(T)\n" "$npu_load" "$ddr_read_bw" "$ddr_write_bw" "$ddr_total_bw"

    sleep $INTERVAL
done
