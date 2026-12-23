"""Batched greedy inference with per-sequence, per-model KV caches.

Research backend: logical architecture FLOPs and padded tensor-shape FLOPs
are both logged. Timing includes cache packing and dispatch overhead.
"""
from dataclasses import dataclass, field
import time
import torch
from transformers.cache_utils import DynamicCache


@dataclass
class Ledger:
    flops: int = 0
    padded_flops: int = 0
    forwarded: int = 0
    calls: int = 0
    seconds: float = 0.0


class CachedModel:
    def __init__(self, model, architecture, batch_size=32, max_context=4096, max_query=128):
        self.model = model.eval()
        self.arch = architecture
        self.batch_size = batch_size
        self.max_context = max_context
        self.max_query = max_query
        self.input_device = model.get_input_embeddings().weight.device
        self.devices = sorted({p.device for p in model.parameters()}, key=str)
        self.fp32_head=False
        self.head_weight32=None
        self.capture_topk=False
        self.last_topk={}
        self.reset()

    def reset(self):
        self.pool = None
        self.valid = [0] * self.batch_size
        self.ledgers = [Ledger() for _ in range(self.batch_size)]

    def truncate(self, slot, length):
        self.valid[slot] = min(self.valid[slot], length)

    def sync(self):
        for dev in self.devices:
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)

    @torch.inference_mode()
    def predict(self, requests, confidence=False):
        """requests: (slot, complete_prefix_ids, number_of_final_logits).

        Returns slot -> (argmax IDs, max-token probabilities). The final N
        logits predict N successive tokens, starting at prefix[-N+1].
        """
        if not requests:
            return {}
        if max(len(ids)-self.valid[s] for s,ids,_ in requests)<=self.max_query:
            return self._predict(requests,confidence)
        result={s:([],[] if confidence else None) for s,_,_ in requests}
        pending=list(requests);topk={s:[] for s,_,_ in requests}
        while pending:
            chunk=[]
            for slot,history,keep in pending:
                end=min(len(history),self.valid[slot]+self.max_query)
                start=max(self.valid[slot],len(history)-keep)
                chunk.append((slot,history[:end],max(0,end-start)))
            got=self._predict(chunk,confidence)
            for slot,_,_ in chunk:
                result[slot][0].extend(got[slot][0])
                if confidence:result[slot][1].extend(got[slot][1])
                if self.capture_topk:topk[slot].extend(self.last_topk[slot])
            pending=[r for r in pending if self.valid[r[0]]<len(r[1])]
        if self.capture_topk:self.last_topk=topk
        return result

    @torch.inference_mode()
    def _predict(self, requests, confidence=False):
        self.sync(); t0 = time.perf_counter()
        slots = [r[0] for r in requests]
        assert len(set(slots)) == len(slots)
        lengths = [self.valid[s] for s in slots]
        ns = [len(ids)-past for (_, ids, _), past in zip(requests, lengths)]
        assert all(n > 0 for n in ns), (ns, lengths)
        assert max(len(ids) for _, ids, _ in requests) <= self.max_context
        assert all(0 <= keep <= n for (_, _, keep), n in zip(requests, ns))
        kmax, qmax = max(lengths), max(ns)
        b = len(requests)
        dev = self.input_device
        # Build metadata on CPU, then transfer once instead of issuing hundreds
        # of tiny device updates for each batch.
        ids = torch.zeros((b, qmax), dtype=torch.long)
        mask = torch.zeros((b, kmax+qmax), dtype=torch.long)
        positions = torch.zeros((b, qmax), dtype=torch.long)
        for i, ((slot, history, _), past, n) in enumerate(zip(requests, lengths, ns)):
            ids[i, :n] = torch.tensor(history[past:])
            if past:
                mask[i, kmax-past:kmax] = 1
            mask[i, kmax:kmax+n] = 1
            positions[i] = torch.arange(past, past+qmax)
        ids=ids.to(dev);mask=mask.to(dev);positions=positions.to(dev)
        legacy = []
        if kmax:
            assert self.pool is not None
            index_cache = {}
            for pk, pv in self.pool:
                d = pk.device
                if d not in index_cache:
                    si = torch.tensor(slots, device=d)
                    ix = torch.arange(kmax, device=d)[None,:] - kmax + torch.tensor(lengths,device=d)[:,None]
                    index_cache[d] = (si, ix.clamp(min=0)[:,None,:,None], (ix<0)[:,None,:,None])
                si, ix, invalid = index_cache[d]
                def pack(pool):
                    if min(lengths)==kmax:
                        if slots==list(range(b)):return pool[:b,:,:kmax,:]
                        return pool[:,:,:kmax,:].index_select(0,si)
                    source = pool[:, :, :kmax, :].index_select(0,si)
                    return source.gather(2,ix.expand(b,source.shape[1],kmax,source.shape[3])).masked_fill(invalid,0)
                legacy.append((pack(pk),pack(pv)))
        cache = DynamicCache.from_legacy_cache(tuple(legacy)) if kmax else DynamicCache()
        # Gather only the requested hidden states before vocabulary projection.
        # This supports sharded models (the last layer need not be on the input
        # device) and avoids computing a padded union of logits for every row.
        out = self.model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
            past_key_values=cache, cache_position=torch.arange(kmax,kmax+qmax,device=dev),
            use_cache=True, return_dict=True)
        hidden=out.last_hidden_state
        selected=torch.cat([hidden[i,n-keep:n,:] for i,((_,_,keep),n) in enumerate(zip(requests,ns))],dim=0)
        if self.fp32_head:
            if self.head_weight32 is None:
                self.head_weight32=self.model.lm_head.weight.detach().float()
            logits=torch.nn.functional.linear(selected.to(self.head_weight32.device).float(),self.head_weight32)
        else:
            logits=self.model.lm_head(selected.to(self.model.lm_head.weight.device))
        if self.capture_topk:
            values,indices=logits.topk(5,dim=-1)
            values=values.float().cpu().tolist();indices=indices.cpu().tolist()
            cursor=0;self.last_topk={}
            for slot,_,keep in requests:
                self.last_topk[slot]=[dict(ids=indices[j],logits=values[j]) for j in range(cursor,cursor+keep)]
                cursor+=keep
        best = logits.argmax(-1)
        probs = None
        if confidence:
            fp = logits.float()
            probs = (fp.max(-1).values - torch.logsumexp(fp,dim=-1)).exp().cpu().tolist()
            del fp
        best = best.cpu().tolist()
        legacy_out = out.past_key_values.to_legacy_cache()
        if self.pool is None:
            self.pool = [(torch.empty((self.batch_size,k.shape[1],self.max_context,k.shape[-1]),
                                     device=k.device,dtype=k.dtype),
                          torch.empty((self.batch_size,v.shape[1],self.max_context,v.shape[-1]),
                                     device=v.device,dtype=v.dtype)) for k,v in legacy_out]
        source_rows=[i for i,n in enumerate(ns) for _ in range(n)]
        source_pos=[kmax+j for n in ns for j in range(n)]
        dest_rows=[slot for slot,n in zip(slots,ns) for _ in range(n)]
        dest_pos=[past+j for past,n in zip(lengths,ns) for j in range(n)]
        write_indices={}
        for (pk,pv),(k,v) in zip(self.pool,legacy_out):
            d=pk.device
            if d not in write_indices:
                write_indices[d]=tuple(torch.tensor(x,device=d) for x in
                    [source_rows,source_pos,dest_rows,dest_pos])
            sr,sp,dr,dp=write_indices[d]
            pk.permute(0,2,1,3)[dr,dp]=k.permute(0,2,1,3)[sr,sp]
            pv.permute(0,2,1,3)[dr,dp]=v.permute(0,2,1,3)[sr,sp]
        result = {}
        cursor=0
        for i, ((slot, history, keep), past, n) in enumerate(zip(requests,lengths,ns)):
            self.valid[slot] = len(history)
            result[slot] = (best[cursor:cursor+keep],probs[cursor:cursor+keep] if probs is not None else None)
            cursor+=keep
            log = self.ledgers[slot]
            log.flops += (self.arch.body*n + self.arch.attention*(past*n+n*(n+1)//2)
                          + self.arch.logits*keep)
            log.padded_flops += (self.arch.body*qmax + self.arch.attention*(kmax*qmax+qmax*(qmax+1)//2)
                                + self.arch.logits*keep)
            log.forwarded += n; log.calls += 1
        self.sync(); elapsed = time.perf_counter()-t0
        for slot in slots:
            self.ledgers[slot].seconds += elapsed
        return result


def self_test():
    """Check variable-length packing, extension, rollback, and greedy verification."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from src.architecture_flops import ArchitectureFlops
    torch.manual_seed(911)
    torch.set_num_threads(2)
    config = Qwen2Config(vocab_size=67, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.)
    config._attn_implementation = 'sdpa'
    model = Qwen2ForCausalLM(config).eval()
    engine = CachedModel(model,ArchitectureFlops.from_config(config.to_dict()),3,128)
    histories = {0:[3,7,9],1:[6,2,5,1,8],2:[2]}
    def compare(requests):
        got = engine.predict(requests,confidence=True)
        for slot, ids, keep in requests:
            with torch.inference_mode():
                logits = model(torch.tensor([ids]),use_cache=False).logits[0,-keep:,:]
            assert got[slot][0] == logits.argmax(-1).tolist()
            torch.testing.assert_close(torch.tensor(got[slot][1]), logits.softmax(-1).max(-1).values,
                                       rtol=1e-5,atol=1e-6)
    compare([(s,h,1) for s,h in histories.items()])
    histories[0] += [11]; histories[1] += [15,4,23]
    compare([(0,histories[0],1),(1,histories[1],3)])
    engine.truncate(1,4); histories[1]=histories[1][:4]+[44,17]
    histories[2] += [21,22,23,24]
    compare([(1,histories[1],2),(2,histories[2],4)])
    engine.reset()
    history=[3,7,9]
    for _ in range(12):
        pred=engine.predict([(0,history,1)])[0][0][0]
        with torch.inference_mode():
            expected=model(torch.tensor([history]),use_cache=False).logits[0,-1].argmax().item()
        assert pred==expected
        history.append(pred)
    print('Cache tests passed: variable-length batching, rollback, multi-position logits, greedy continuation.',flush=True)


if __name__=='__main__':
    self_test()
