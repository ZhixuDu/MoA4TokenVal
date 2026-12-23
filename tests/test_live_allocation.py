"""Exact-sequence checks for the experimental controllers, with tiny CPU LMs."""
import unittest
import json
from pathlib import Path
import tempfile
import os
from unittest.mock import patch
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from src.architecture_flops import ArchitectureFlops
from src.allocation_engine import CachedModel,self_test
from src.live_allocation import generate_route,generate_spec,acquire_map,read_jsonl


class Tokenizer:
    def decode(self,ids,skip_special_tokens=True):
        return ' '.join(map(str,ids))


class ControllersTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ALLOCATION_GPU_TEST')=='1','explicit GPU smoke test')
    def test_sharded_model(self):
        from accelerate import dispatch_model
        q,p=self.models()
        model=dispatch_model(p.model,device_map={'model.embed_tokens':3,'model.layers.0':3,
            'model.layers.1':5,'model.norm':5,'lm_head':5})
        engine=CachedModel(model,p.arch,3,128)
        histories={0:[1,4,6],1:[3,5,2,7]}
        for step in range(3):
            got=engine.predict([(s,h,1) for s,h in histories.items()],confidence=True)
            for s,h in histories.items():
                with torch.inference_mode():
                    expect=model(torch.tensor([h],device='cuda:3'),use_cache=False).logits[0,-1].argmax().item()
                self.assertEqual(got[s][0][0],expect)
                h.append(expect)

    def test_jsonl_unicode_separators(self):
        rows=[{'prompt':'a\u2028b\u0085c'},{'prompt':'second record'}]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'items.jsonl'
            p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
            self.assertEqual(read_jsonl(p),rows)

    def models(self,same=False):
        torch.set_num_threads(2)
        config=Qwen2Config(vocab_size=37,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
            max_position_embeddings=128,attention_dropout=0.)
        config._attn_implementation='sdpa'
        torch.manual_seed(732);big=Qwen2ForCausalLM(config).eval()
        torch.manual_seed(19);small=Qwen2ForCausalLM(config).eval()
        if same:small.load_state_dict(big.state_dict())
        arch=ArchitectureFlops.from_config(config.to_dict())
        return CachedModel(small,arch,3,128),CachedModel(big,arch,3,128)

    def test_cache(self):
        self_test()

    def test_chunked_prefill_and_requested_logits(self):
        q,p=self.models()
        q.model.load_state_dict(p.model.state_dict());q.max_query=3
        requests=[(0,[1,4,6,7,8,9,2,5,3,11,15],7),
                  (1,[2,7,9,11,3,5,6],1)]
        got=q.predict(requests,confidence=True);expected=p.predict(requests,confidence=True)
        for slot,_,_ in requests:
            self.assertEqual(got[slot][0],expected[slot][0])
            torch.testing.assert_close(torch.tensor(got[slot][1]),torch.tensor(expected[slot][1]))
            self.assertEqual(q.ledgers[slot].flops,p.ledgers[slot].flops)
            self.assertEqual(q.ledgers[slot].forwarded,p.ledgers[slot].forwarded)
        q.fp32_head=True;q.reset()
        self.assertEqual(q.predict(requests)[0][0],expected[0][0])

    def exercise(self,same,eos):
        q,p=self.models(same)
        items=[dict(item_id=f'test:{i}',dataset='gsm8k',prompt_ids=ids)
               for i,ids in enumerate([[1,4],[3,9,12,2,11],[4,6,8]])]
        tok=Tokenizer()
        with patch.dict('src.live_allocation.CAPS',{'gsm8k':24}):
            ref=generate_route(items,'target',q,p,tok,eos)
            maps=acquire_map(items,ref,q,p)
            actual=generate_route(items,'route_map',q,p,tok,eos,ref,maps)
            self.assertEqual([r['output_ids'] for r in actual],[r['output_ids'] for r in ref])
            for policy in ['spec_fixed_4','spec_fixed_16','spec_dynamic_0.4','spec_map']:
                got=generate_spec(items,policy,q,p,tok,eos,ref,maps)
                self.assertEqual([r['output_ids'] for r in got],[r['output_ids'] for r in ref],policy)
                for r in got:
                    self.assertEqual(r['drafted_tokens'],r['accepted_tokens']+r['discarded_tokens'])
                    self.assertGreater(r['logical_flops'],0)
                    self.assertGreaterEqual(r['padded_flops'],r['logical_flops'])
                    self.assertEqual(r['map_unavailable_steps'],0)
                if same:
                    self.assertEqual(sum(r['discarded_tokens'] for r in got),0)
            # Extreme confidence gates reproduce the appropriate standalone LM.
            small=generate_route(items,'small',q,p,tok,eos)
            low=generate_route(items,'route_0.0',q,p,tok,eos)
            high=generate_route(items,'route_1.0',q,p,tok,eos)
            self.assertEqual([r['output_ids'] for r in low],[r['output_ids'] for r in small])
            self.assertEqual([r['output_ids'] for r in high],[r['output_ids'] for r in ref])

    def test_different_models_and_output_caps(self):
        self.exercise(False,set())

    def test_identical_models(self):
        self.exercise(True,set())

    def test_early_eos(self):
        # IDs selected from the vocabulary ensure natural early stopping in at
        # least some of these deterministic tiny-model sequences.
        self.exercise(False,{1,4,8,12,16,20,24,28,32,36})

    def test_queued_cascade_matches_scalar_chow_rule(self):
        q,p=self.models()
        items=[dict(item_id=f'test:{i}',dataset='gsm8k',prompt_ids=ids)
               for i,ids in enumerate([[1,4],[3,9,12,2,11],[4,6,8]])]
        with patch.dict('src.live_allocation.CAPS',{'gsm8k':12}),torch.inference_mode():
            for threshold in [.031,.036,.041]:
                expected=[]
                for it in items:
                    history=list(it['prompt_ids']);output=[]
                    for _ in range(12):
                        logits=q.model(torch.tensor([history]),use_cache=False).logits[0,-1]
                        if logits.softmax(-1).max().item()<threshold:
                            logits=p.model(torch.tensor([history]),use_cache=False).logits[0,-1]
                        token=logits.argmax().item();history.append(token);output.append(token)
                    expected.append(output)
                got=generate_route(items,f'route_{threshold}',q,p,Tokenizer(),set())
                self.assertEqual([r['output_ids'] for r in got],expected)


if __name__=='__main__':unittest.main()
