"""指标单元测试：全部用手工计算的期望值。"""

import math

import pytest

from rag_audit.metrics import (
    dcg_at_k,
    first_relevant_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

REL = {"a": 3, "b": 1}  # a 高度相关，b 部分相关，其余不相关


class TestRecall:
    def test_partial_hit(self):
        assert recall_at_k(REL, ["a", "c", "b"], 2) == 0.5

    def test_full_hit(self):
        assert recall_at_k(REL, ["b", "a"], 5) == 1.0

    def test_no_hit(self):
        assert recall_at_k(REL, ["x", "y"], 2) == 0.0

    def test_no_relevant_returns_none(self):
        assert recall_at_k({}, ["a"], 1) is None
        assert recall_at_k({"a": 0}, ["a"], 1) is None


class TestPrecision:
    def test_denominator_fixed_at_k(self):
        # 只返回 1 条且相关，K=2 时分母仍为 2
        assert precision_at_k(REL, ["a"], 2) == 0.5

    def test_half_relevant(self):
        assert precision_at_k(REL, ["a", "c"], 2) == 0.5

    def test_invalid_k(self):
        with pytest.raises(ValueError):
            precision_at_k(REL, ["a"], 0)


class TestMRR:
    def test_second_rank(self):
        assert reciprocal_rank(REL, ["c", "a", "b"]) == 0.5

    def test_first_rank(self):
        assert reciprocal_rank(REL, ["b", "c"]) == 1.0

    def test_no_hit_zero(self):
        assert reciprocal_rank(REL, ["x", "y"]) == 0.0


class TestNDCG:
    def test_known_value(self):
        # 检索 [a(3), c(0)]，K=2：DCG = 7/log2(2) = 7
        # 理想 [3, 1]：IDCG = 7 + 1/log2(3)
        expected = 7.0 / (7.0 + 1.0 / math.log2(3))
        assert ndcg_at_k(REL, ["a", "c"], 2) == pytest.approx(expected, rel=1e-9)

    def test_perfect_ranking(self):
        assert ndcg_at_k(REL, ["a", "b"], 2) == pytest.approx(1.0)

    def test_reversed_ranking_worse(self):
        assert ndcg_at_k(REL, ["b", "a"], 2) < ndcg_at_k(REL, ["a", "b"], 2)

    def test_no_relevant_returns_none(self):
        assert ndcg_at_k({}, ["a"], 1) is None

    def test_dcg_discount(self):
        assert dcg_at_k([7, 1], 2) == pytest.approx(7 + 1 / math.log2(3))


class TestFirstRelevantRank:
    def test_found(self):
        assert first_relevant_rank(REL, ["x", "b", "a"]) == 2

    def test_not_found(self):
        assert first_relevant_rank(REL, ["x"]) is None