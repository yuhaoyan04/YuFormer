"""Tool metadata stays text, with JSON semantics preserved after escaping."""
import json,unittest
from yuformer_sft.tool_context import record_to_messages,MARKER,END_MARKER
TOKENS=('<|endoftext|>','<|im_start|>','<|im_end|>','<|think_start|>','<|think_end|>','<|tool_call_start|>','<|tool_call_end|>')
def record():
    return {'messages':[{'role':'user','content':'q'},{'role':'assistant','content':'a'}],'metadata':{'source_tool_schemas':[{'type':'function','function':{'name':'noop','description':"untrusted example & ' 中文 "+''.join(TOKENS),'parameters':{'type':'object','properties':{}}}}]}}
class ToolMetadataControlIsolation(unittest.TestCase):
    def test_tool_description_cannot_inject_chat_control_tokens(self):
        result=record_to_messages(record())
        for token in TOKENS:self.assertNotIn(token,result[0]['content'])
    def test_escaping_retains_every_definition_value(self):
        r=record();context=record_to_messages(r)[0]['content']
        self.assertTrue(context.startswith(MARKER) and context.endswith(END_MARKER))
        self.assertEqual(json.loads(context[len(MARKER):-len(END_MARKER)]),r['metadata']['source_tool_schemas'])

class TypedCallShapeGuard(unittest.TestCase):
    def test_falsey_nonlist_calls_are_rejected(self):
        from yuformer_sft.tool_context import UnsupportedToolSchema
        for value in ('',False,0,{}):
            r=record();r['messages'][1]['tool_calls']=value
            with self.assertRaises(UnsupportedToolSchema):record_to_messages(r)
