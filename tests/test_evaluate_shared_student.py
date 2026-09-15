from __future__ import annotations

from tools.evaluate_shared_student import _values


class SparseMetric:
    ap_class_index = [1, 2, 3]
    p = [0.1, 0.2, 0.3]
    r = [0.4, 0.5, 0.6]
    ap50 = [0.7, 0.8, 0.9]
    ap = [0.11, 0.22, 0.33]

    def class_result(self, index: int):
        return self.p[index], self.r[index], self.ap50[index], self.ap[index]


def test_sparse_metric_uses_global_class_id_mapping() -> None:
    metric = SparseMetric()
    assert _values(metric, 0) is None
    assert _values(metric, 1) == {"precision": 0.1, "recall": 0.4, "map50": 0.7, "map50_95": 0.11}
    assert _values(metric, 3) == {"precision": 0.3, "recall": 0.6, "map50": 0.9, "map50_95": 0.33}
