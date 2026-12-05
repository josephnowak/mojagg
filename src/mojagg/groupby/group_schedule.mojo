"""Dispatch estimate shared by dense grouped reductions."""

from mojagg.drivers.guvectorize import GUFuncSchedule, GUVectorizePlan


struct GroupSchedule(GUFuncSchedule):
    @staticmethod
    def work[N: Int](plan: GUVectorizePlan[N]) -> Int:
        # Each core scans the values and visits a dense group result.
        return plan.operands[0].core_length + plan.operands[2].core_length
