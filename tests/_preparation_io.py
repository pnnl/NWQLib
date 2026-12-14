"""Run data limits and synthesis accounting for direct calls to circuit converters."""

from nwqlib._prepared_execution import Run
from nwqlib.execution import ExecutionLimits


class IO:
    limits = ExecutionLimits(max_data_bytes=1_000_000)
    _exact_dense_unitaries = Run._exact_dense_unitaries

    def __init__(self):
        self.synthesis_work = 0
        self._state = dict(backend_context={}, synthesis_cache={},
                           synthesis_cache_kept=0, synthesis_preparation="preparation")

    def check_data(self, size):
        if size > self.limits.max_data_bytes:
            raise ValueError("data exceeds max_data_bytes")

    def _record_synthesis(self, work):
        self.synthesis_work += work
