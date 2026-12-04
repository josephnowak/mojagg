"""Shared value-only CPU scheduling policy."""

from std.sys.info import num_logical_cores


struct DispatchPolicy(ImplicitlyCopyable):
    var workers: Int
    var parallel_threshold: Int
    var parallel_min_groups: Int
    var deterministic_serial: Bool

    def __init__(
        out self,
        workers: Int,
        parallel_threshold: Int,
        parallel_min_groups: Int,
        deterministic_serial: Bool = False,
    ):
        self.workers = workers
        self.parallel_threshold = parallel_threshold
        self.parallel_min_groups = parallel_min_groups
        self.deterministic_serial = deterministic_serial

    @always_inline
    def requested_workers(self) -> Int:
        return max(self.workers if self.workers > 0 else num_logical_cores(), 1)

    @always_inline
    def effective_workers(self, outer_count: Int, inner_length: Int) -> Int:
        if outer_count <= 1 or self.workers == 1:
            return 1
        # Parallel dispatch has two independent, inclusive gates: enough outer
        # invocations to distribute and enough work in each input core to make
        # the worker-pool launch worthwhile.
        if outer_count < max(self.parallel_min_groups, 1):
            return 1
        if inner_length < max(self.parallel_threshold, 0):
            return 1
        return min(self.requested_workers(), outer_count)
