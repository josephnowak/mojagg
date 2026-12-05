"""Scheduling policies for already planned gufunc calls."""

from mojagg.core.dispatch import DispatchPolicy
from mojagg.drivers.guvectorize_layout import GUVectorizePlan


trait GUFuncSchedule:
    @staticmethod
    def work[N: Int](plan: GUVectorizePlan[N]) -> Int:
        return plan.input_work

    @staticmethod
    def workers[
        N: Int
    ](
        plan: GUVectorizePlan[N], policy: DispatchPolicy, first_address: Int
    ) -> Int:
        return policy.effective_workers(plan.outer_count, Self.work[N](plan))


struct OuterSchedule(GUFuncSchedule):
    pass
