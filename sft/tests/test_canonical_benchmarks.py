from yuformer_sft.canonical_benchmarks import CanonicalBenchmarkIndex


def test_short_chinese_benchmark_in_user_wrapper_and_math_delimiter_variants():
    question='下列关于三角形的说法哪一个正确？'
    index=CanonicalBenchmarkIndex([('cn','ceval',question),('math','math500','Compute the value of $12345 + 67890$ exactly.')])
    assert index.scan([{'content':'请分析下面这道题：'+question+'并给出答案。'}])['references']==['cn']
    assert index.scan([{'content':'Compute the value of \\(12345 + 67890\\) exactly.'}])['references']==['math']
    assert index.scan([{'content':'Compute the value of 12346 + 67890 exactly.'}])['status']=='NO_MATCH_UNDER_DECLARED_POLICY'
