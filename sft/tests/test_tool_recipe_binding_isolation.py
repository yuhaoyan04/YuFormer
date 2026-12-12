"""Returned metadata may be edited by a consumer without changing future recipe identity."""
import copy,unittest
from yuformer_sft.tool_context import prepare_record,RECIPE_BINDING
def record():
    return {'messages':[{'role':'user','content':'q'},{'role':'assistant','content':'a'}],'metadata':{'source_tool_schemas':[{'type':'function','function':{'name':'noop','parameters':{'type':'object','properties':{}}}}]}}
class ReturnedBindingIsolation(unittest.TestCase):
    def test_mutating_returned_identity_does_not_rewrite_future_recipe(self):
        expected=copy.deepcopy(RECIPE_BINDING)
        try:
            _prepared,identity=prepare_record(record(),{})
            identity['record_to_messages_recipe']['sha256']='0'*64
            _next,second=prepare_record(record(),{})
            self.assertEqual(second['record_to_messages_recipe'],expected)
        finally:
            RECIPE_BINDING.clear();RECIPE_BINDING.update(expected)
