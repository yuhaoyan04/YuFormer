import copy

import pytest
from test_global_corpus import record
from yuformer_sft.question_reservation import QuestionReservations, DAPO_PREFIX, DAPO_SUFFIX, task_body


def test_wrapped_dapo_bare_sft_embedded_problem_and_math_delimiters_are_fenced():
    problem='A boat travels $34$ kilometers upstream and $21$ kilometers downstream. Find its speed.'
    rl=record(DAPO_PREFIX+problem+DAPO_SUFFIX,source='dapo_math',use='rl_math')
    sft=record('Please solve this question:\n'+problem.replace('$','')+'\nGive a proof.',source='teacher')
    index=QuestionReservations([rl]);prepared=index.fence(sft)
    assert prepared['metadata']['quality']['decision']=='review'
    assert prepared['metadata']['task_body_reservation']['status']=='RL_TASK_BODY_MATCH'
    variant=record(problem.replace('34','35'),source='teacher')
    assert index.fence(variant)['metadata']['quality']['decision']=='candidate'


def test_rl_aliases_cannot_move_heldout_to_train_and_unknown_wrappers_fail_closed():
    problem='Determine the number of arrangements of thirty four different blue and red blocks.'
    one=record(DAPO_PREFIX+problem+DAPO_SUFFIX,source='dapo_math',use='rl_math')
    two=record(problem,source='other_rl',use='rl_math',split='test')
    index=QuestionReservations([one,two]);assert index.aliases==1
    assert index.fence(one)['split']=='test'
    assert index.fence(record(problem))['split']=='test'
    bad=record('an unknown new wrapper '+problem,source='dapo_math',use='rl_math')
    with pytest.raises(ValueError,match='unknown DAPO'):task_body(bad)


def test_short_rl_question_embedded_in_sft_instructions_is_also_quarantined():
    rl=record('How much is 34 plus 21?',source='other_rl',use='rl_math')
    index=QuestionReservations([rl])
    assert index.fence(record('How much is 34 plus 21?'))['metadata']['quality']['decision']=='review'
    assert index.fence(record('Here are examples. How much is 34 plus 21? And another question.'))['metadata']['quality']['decision']=='review'


def test_rare_anchor_is_verified_against_full_question_and_index_has_byte_budget():
    problem='prefix '*20+'central '*40+'suffix '*20
    index=QuestionReservations([record(problem,source='other_rl',use='rl_math')])
    assert index.fence(record('central '*40))['metadata']['quality']['decision']=='candidate'
    with pytest.raises(MemoryError,match='budget'):
        QuestionReservations([record(problem,source='other_rl',use='rl_math')],max_normalized_bytes=20)
