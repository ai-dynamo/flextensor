# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for memory_transfer_interpolator module."""

import itertools

import pytest

from flextensor.memory_transfer_interpolator import (
    MemoryTransferInterpolator,
    create_interpolator_from_benchmarks,
)


class TestMemoryTransferInterpolatorInit:
    """Test cases for MemoryTransferInterpolator initialization."""

    def test_init_with_valid_data(self):
        """Test initialization with valid memory transfer data."""
        memory_transfers = {
            1024: 0.1,  # 1KB -> 0.1ms
            1024 * 1024: 1.0,  # 1MB -> 1.0ms
            1024 * 1024 * 1024: 100.0,  # 1GB -> 100.0ms
        }
        interpolator = MemoryTransferInterpolator(memory_transfers)

        assert interpolator.min_bytes == 1024
        assert interpolator.max_bytes == 1024 * 1024 * 1024
        assert interpolator.min_duration == 0.1
        assert interpolator.max_duration == 100.0

    def test_init_with_empty_dict_raises_error(self):
        """Test that empty dictionary raises ValueError."""
        with pytest.raises(ValueError, match="cannot be empty"):
            MemoryTransferInterpolator({})

    def test_init_with_single_data_point(self):
        """Test initialization with single data point."""
        memory_transfers = {1024 * 1024: 1.0}
        interpolator = MemoryTransferInterpolator(memory_transfers)

        assert interpolator.min_bytes == 1024 * 1024
        assert interpolator.max_bytes == 1024 * 1024
        assert len(interpolator.bytes_array) == 1

    def test_init_sorts_by_bytes(self):
        """Test that data is sorted by bytes."""
        # Provide data in unsorted order
        memory_transfers = {
            1024 * 1024: 1.0,
            1024: 0.1,
            1024 * 1024 * 1024: 100.0,
        }
        interpolator = MemoryTransferInterpolator(memory_transfers)

        # Verify sorted order
        assert interpolator.bytes_array[0] == 1024
        assert interpolator.bytes_array[1] == 1024 * 1024
        assert interpolator.bytes_array[2] == 1024 * 1024 * 1024


class TestBytesToDuration:
    """Test cases for bytes_to_duration method."""

    @pytest.fixture
    def interpolator(self):
        """Create a standard interpolator for tests."""
        memory_transfers = {
            1024: 0.01,  # 1KB -> 0.01ms
            1024 * 1024: 1.0,  # 1MB -> 1.0ms
            1024 * 1024 * 1024: 1000.0,  # 1GB -> 1000ms
        }
        return MemoryTransferInterpolator(memory_transfers)

    def test_bytes_to_duration_exact_match(self, interpolator):
        """Test duration for exact data point."""
        duration = interpolator.bytes_to_duration(float(1024 * 1024))
        assert abs(duration - 1.0) < 0.01

    def test_bytes_to_duration_interpolation(self, interpolator):
        """Test interpolation between data points."""
        # Value between 1MB and 1GB
        duration = interpolator.bytes_to_duration(float(100 * 1024 * 1024))  # 100MB
        # Should be between 1.0ms and 1000ms
        assert 1.0 < duration < 1000.0

    def test_bytes_to_duration_extrapolation_below(self, interpolator):
        """Test extrapolation below minimum."""
        duration = interpolator.bytes_to_duration(512.0)  # Below 1KB
        # Should be less than minimum duration
        assert duration < 0.01

    def test_bytes_to_duration_extrapolation_above(self, interpolator):
        """Test extrapolation above maximum."""
        duration = interpolator.bytes_to_duration(float(2 * 1024 * 1024 * 1024))  # 2GB
        # Should be greater than maximum duration
        assert duration > 1000.0

    def test_bytes_to_duration_zero_raises_error(self, interpolator):
        """Test that zero bytes raises ValueError."""
        with pytest.raises(ValueError, match="must be positive"):
            interpolator.bytes_to_duration(0.0)

    def test_bytes_to_duration_negative_raises_error(self, interpolator):
        """Test that negative bytes raises ValueError."""
        with pytest.raises(ValueError, match="must be positive"):
            interpolator.bytes_to_duration(-1024.0)

    def test_bytes_to_duration_single_data_point(self):
        """Test bytes_to_duration with single data point returns constant."""
        interpolator = MemoryTransferInterpolator({1024 * 1024: 5.0})

        # Any size should return the single known duration
        assert interpolator.bytes_to_duration(512.0) == 5.0
        assert interpolator.bytes_to_duration(float(1024 * 1024)) == 5.0
        assert interpolator.bytes_to_duration(float(1024 * 1024 * 1024)) == 5.0


class TestDurationToBytes:
    """Test cases for duration_to_bytes method."""

    @pytest.fixture
    def interpolator(self):
        """Create a standard interpolator for tests."""
        memory_transfers = {
            1024: 0.01,  # 1KB -> 0.01ms
            1024 * 1024: 1.0,  # 1MB -> 1.0ms
            1024 * 1024 * 1024: 1000.0,  # 1GB -> 1000ms
        }
        return MemoryTransferInterpolator(memory_transfers)

    def test_duration_to_bytes_exact_match(self, interpolator):
        """Test bytes for exact data point."""
        size = interpolator.duration_to_bytes(1.0)
        assert abs(size - 1024 * 1024) < 1024  # Within 1KB tolerance

    def test_duration_to_bytes_interpolation(self, interpolator):
        """Test interpolation between data points."""
        # Value between 1.0ms and 1000ms
        size = interpolator.duration_to_bytes(100.0)
        # Should be between 1MB and 1GB
        assert 1024 * 1024 < size < 1024 * 1024 * 1024

    def test_duration_to_bytes_extrapolation_below(self, interpolator):
        """Test extrapolation below minimum duration."""
        size = interpolator.duration_to_bytes(0.005)  # Below 0.01ms
        # Should be less than minimum bytes
        assert size < 1024

    def test_duration_to_bytes_extrapolation_above(self, interpolator):
        """Test extrapolation above maximum duration."""
        size = interpolator.duration_to_bytes(2000.0)  # Above 1000ms
        # Should be greater than maximum bytes
        assert size > 1024 * 1024 * 1024

    def test_duration_to_bytes_zero_raises_error(self, interpolator):
        """Test that zero duration raises ValueError."""
        with pytest.raises(ValueError, match="must be positive"):
            interpolator.duration_to_bytes(0.0)

    def test_duration_to_bytes_negative_raises_error(self, interpolator):
        """Test that negative duration raises ValueError."""
        with pytest.raises(ValueError, match="must be positive"):
            interpolator.duration_to_bytes(-1.0)

    def test_duration_to_bytes_single_data_point(self):
        """Test duration_to_bytes with single data point returns constant."""
        interpolator = MemoryTransferInterpolator({1024 * 1024: 5.0})

        # Any duration should return the single known bytes value
        assert interpolator.duration_to_bytes(1.0) == 1024 * 1024
        assert interpolator.duration_to_bytes(5.0) == 1024 * 1024
        assert interpolator.duration_to_bytes(100.0) == 1024 * 1024


class TestBidirectionalConsistency:
    """Test that bytes_to_duration and duration_to_bytes are inverses."""

    @pytest.fixture
    def interpolator(self):
        """Create a standard interpolator for tests."""
        memory_transfers = {
            1024: 0.01,
            1024 * 1024: 1.0,
            1024 * 1024 * 1024: 1000.0,
        }
        return MemoryTransferInterpolator(memory_transfers)

    def test_round_trip_bytes(self, interpolator):
        """Test that bytes -> duration -> bytes returns approximately original."""
        original_bytes = float(50 * 1024 * 1024)  # 50MB
        duration = interpolator.bytes_to_duration(original_bytes)
        recovered_bytes = interpolator.duration_to_bytes(duration)

        # Should be within 1% tolerance
        relative_error = abs(recovered_bytes - original_bytes) / original_bytes
        assert relative_error < 0.01

    def test_round_trip_duration(self, interpolator):
        """Test that duration -> bytes -> duration returns approximately original."""
        original_duration = 50.0  # 50ms
        size = interpolator.duration_to_bytes(original_duration)
        recovered_duration = interpolator.bytes_to_duration(size)

        # Should be within 1% tolerance
        relative_error = abs(recovered_duration - original_duration) / original_duration
        assert relative_error < 0.01


class TestNonMonotonicMeasurements:
    """Measured durations can dip from noise; predictions must stay ordered."""

    MB = 1024 * 1024

    def test_duration_to_bytes_is_monotonic_with_noisy_small_transfers(self):
        interpolator = MemoryTransferInterpolator({
            1024: 0.05,
            2048: 0.03,
            4096: 0.06,
            self.MB: 1.0,
            16 * self.MB: 10.0,
        })
        durations = [0.01, 0.03, 0.035, 0.04, 0.05, 0.055, 0.06, 0.1, 0.5, 1.0, 5.0, 10.0, 20.0]
        sizes = [interpolator.duration_to_bytes(d) for d in durations]
        assert all(a <= b for a, b in itertools.pairwise(sizes)), sizes

    def test_extrapolation_above_with_inverted_last_pair(self):
        # The largest transfer was measured slightly faster than the one below it.
        interpolator = MemoryTransferInterpolator({64 * self.MB: 5.0, 100 * self.MB: 8.0, 120 * self.MB: 7.9})

        assert interpolator.duration_to_bytes(10.0) > 120 * self.MB
        assert interpolator.duration_to_bytes(20.0) > interpolator.duration_to_bytes(10.0)

        at_200mb = interpolator.bytes_to_duration(200 * self.MB)
        at_500mb = interpolator.bytes_to_duration(500 * self.MB)
        assert 7.9 < at_200mb < at_500mb

    def test_extrapolation_below_with_inverted_first_pair(self):
        interpolator = MemoryTransferInterpolator({1024: 0.05, 2048: 0.04, self.MB: 1.0})

        assert interpolator.bytes_to_duration(512) < interpolator.bytes_to_duration(1024)
        assert interpolator.duration_to_bytes(0.01) < interpolator.duration_to_bytes(0.02) < 2048

    def test_bytes_to_duration_is_monotonic_in_range(self):
        interpolator = MemoryTransferInterpolator({
            1024: 0.05,
            2048: 0.03,
            4096: 0.06,
            self.MB: 1.0,
            16 * self.MB: 10.0,
        })
        sizes = [512, 1024, 1536, 2048, 3072, 4096, 65536, self.MB, 4 * self.MB, 16 * self.MB, 64 * self.MB]
        durations = [interpolator.bytes_to_duration(s) for s in sizes]
        assert all(a <= b for a, b in itertools.pairwise(durations)), durations
        # The dip at 2048 is lifted to the 1024 measurement, not predicted faster.
        assert interpolator.bytes_to_duration(2048) == pytest.approx(0.05)

    @pytest.mark.parametrize(
        "transfers",
        [
            {64 * MB: 5.0, 100 * MB: 8.0, 120 * MB: 7.9},
            {1024: 0.05, 2048: 0.04, MB: 1.0},
            {1024: 0.05, 2048: 0.03, 4096: 0.06, MB: 1.0, 16 * MB: 10.0},
        ],
    )
    def test_round_trip_outside_plateaus(self, transfers):
        interpolator = MemoryTransferInterpolator(transfers)
        smallest, largest = min(transfers), max(transfers)
        # Off the plateaus of the adjusted curve the two directions are inverses,
        # including the extrapolated edges.
        for size in [smallest / 8, smallest / 2, largest * 5 / 3, largest * 4]:
            recovered = interpolator.duration_to_bytes(interpolator.bytes_to_duration(size))
            assert recovered == pytest.approx(size, rel=1e-9)

    @pytest.mark.parametrize(
        "transfers",
        [
            {64 * MB: 5.0, 100 * MB: 8.0, 120 * MB: 7.9},
            {1024: 0.05, 2048: 0.04, MB: 1.0},
            {1024: 0.05, 2048: 0.03, 4096: 0.06, MB: 1.0, 16 * MB: 10.0},
            {MB: 1.0, 2 * MB: 2.0, 3 * MB: 1.5, 4 * MB: 1.8, 8 * MB: 4.0},
        ],
    )
    def test_round_trip_in_range_between_plateaus(self, transfers):
        interpolator = MemoryTransferInterpolator(transfers)
        sizes = sorted(transfers)
        # Every size where the adjusted curve rises, including the stretch just
        # before a plateau starts, inverts to itself.
        for lo, hi in itertools.pairwise(sizes):
            if interpolator.bytes_to_duration(hi) <= interpolator.bytes_to_duration(lo):
                continue
            for frac in (0.25, 0.5, 0.75):
                size = lo + frac * (hi - lo)
                recovered = interpolator.duration_to_bytes(interpolator.bytes_to_duration(size))
                assert recovered == pytest.approx(size, rel=1e-9)

    def test_inverse_before_plateau_does_not_overestimate(self):
        # 7.0 ms falls between 64 MB (5.0 ms) and the plateau that starts at 100 MB
        # (8.0 ms); the most that fits is on the 64 -> 100 MB segment, not past it.
        interpolator = MemoryTransferInterpolator({64 * self.MB: 5.0, 100 * self.MB: 8.0, 120 * self.MB: 7.9})

        size = interpolator.duration_to_bytes(7.0)
        assert 64 * self.MB < size < 100 * self.MB
        assert size == pytest.approx(88.09 * self.MB, rel=1e-3)
        assert interpolator.bytes_to_duration(size) == pytest.approx(7.0)

    def test_inverse_on_plateau_returns_largest_size(self):
        # 100 MB and 120 MB share the adjusted duration 8.0 ms.
        interpolator = MemoryTransferInterpolator({64 * self.MB: 5.0, 100 * self.MB: 8.0, 120 * self.MB: 7.9})

        assert interpolator.bytes_to_duration(110 * self.MB) == pytest.approx(8.0)
        assert interpolator.duration_to_bytes(8.0) == pytest.approx(120 * self.MB)
        size_200mb = interpolator.duration_to_bytes(interpolator.bytes_to_duration(200 * self.MB))
        assert size_200mb == pytest.approx(200 * self.MB)


class TestGetBandwidthMbps:
    """Test cases for get_bandwidth_mbps method."""

    def test_get_bandwidth_mbps(self):
        """Test bandwidth calculation."""
        # 1GB in 1 second = 1024 MB/s
        memory_transfers = {
            1024 * 1024 * 1024: 1000.0,  # 1GB in 1000ms (1 second)
        }
        interpolator = MemoryTransferInterpolator(memory_transfers)

        bandwidth = interpolator.get_bandwidth_mbps()
        assert abs(bandwidth - 1024.0) < 1.0  # Should be ~1024 MB/s

    def test_get_bandwidth_mbps_uses_largest_transfer(self):
        """Test that bandwidth uses the largest transfer for accuracy."""
        memory_transfers = {
            1024: 0.1,  # Small transfer (less accurate)
            1024 * 1024 * 1024: 1000.0,  # Large transfer (more accurate)
        }
        interpolator = MemoryTransferInterpolator(memory_transfers)

        bandwidth = interpolator.get_bandwidth_mbps()
        # Should be based on 1GB/1s = 1024 MB/s, not the small transfer
        assert abs(bandwidth - 1024.0) < 1.0


class TestRepr:
    """Test cases for __repr__ method."""

    def test_repr_format(self):
        """Test that repr returns expected format."""
        memory_transfers = {
            1024: 0.01,
            1024 * 1024 * 1024: 1000.0,
        }
        interpolator = MemoryTransferInterpolator(memory_transfers)

        repr_str = repr(interpolator)

        assert "MemoryTransferInterpolator" in repr_str
        assert "bytes_range" in repr_str
        assert "duration_range" in repr_str
        assert "bandwidth" in repr_str
        assert "MB/s" in repr_str


class TestCreateInterpolatorFromBenchmarks:
    """Test cases for create_interpolator_from_benchmarks function."""

    def test_create_interpolator_from_benchmarks(self):
        """Test convenience function creates valid interpolator."""
        memory_transfers = {
            1024 * 1024: 1.0,
            1024 * 1024 * 1024: 1000.0,
        }
        interpolator = create_interpolator_from_benchmarks(memory_transfers)

        assert isinstance(interpolator, MemoryTransferInterpolator)
        assert interpolator.min_bytes == 1024 * 1024
        assert interpolator.max_bytes == 1024 * 1024 * 1024

    def test_create_interpolator_empty_raises_error(self):
        """Test that empty dict raises error through convenience function."""
        with pytest.raises(ValueError, match="cannot be empty"):
            create_interpolator_from_benchmarks({})
