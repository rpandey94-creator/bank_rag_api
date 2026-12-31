from src.retrieval import reciprocal_rank_fusion, tokenize

def test_fusion_rewards_agreement_and_removes_duplicates():
    a, b, c = ({"id": i} for i in "abc")
    fused = reciprocal_rank_fusion([[a, b], [b, c]])
    assert [x["id"] for x in fused] == ["b", "a", "c"]

def test_tokenize_ignores_case_and_punctuation():
    assert tokenize("High-Risk, V-CIP!") == ["high", "risk", "v", "cip"]
