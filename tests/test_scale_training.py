import copy
from pathlib import Path
import sys
import tempfile
import unittest
import torch
from safetensors.torch import save_file,load_file
from transformers import Qwen3Config,Qwen3ForCausalLM

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/eval'))
import train_w3_scale as train


class Training(unittest.TestCase):
    def test_update_and_roundtrip(self):
        torch.manual_seed(174438191)
        cfg = Qwen3Config(vocab_size=64,hidden_size=128,intermediate_size=128,num_hidden_layers=1,
                          num_attention_heads=2,num_key_value_heads=2,head_dim=64,attention_dropout=0.)
        teacher = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
        pairs = [dict(problem_id='a',prompt=[2,3],prefix=1,pos=[4,5,6,7],neg=[4,8,9,10])]
        for arm in ('positive','preference','kl'):
            model = copy.deepcopy(teacher)
            proj = model.model.layers[0].mlp.down_proj
            initial = proj.weight.abs().amax(1,keepdim=True)/3
            codes = torch.round(proj.weight/initial).to(torch.int8)
            layer = train.ScaleLinear(codes,initial)
            model.model.layers[0].mlp.down_proj = layer
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
            groups = {'proj.weight_scale':layer}
            logs = []
            train.optimize(model,groups,pairs,arm,teacher if arm=='kl' else None,logs.append)
            self.assertEqual(len(logs),2)
            self.assertGreater(logs[0]['norm'],0)
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                save_file({'proj.weight_scale':initial,'fixed':codes},root/'model.safetensors')
                info = train.export(root,root/'export',groups)
                self.assertGreater(info['changed'],0)
                self.assertTrue(torch.equal(load_file(root/'export/model.safetensors')['fixed'],codes))

    def test_storage_bounds(self):
        scales = torch.linspace(.0001,.05,256).bfloat16().view(-1,1)
        layer = train.ScaleLinear(torch.ones(256,128,dtype=torch.int8),scales)
        for u in (train.LOW,train.HIGH,0):
            with torch.no_grad():
                layer.u.fill_(u)
            ratio = layer.scale().float()/scales.float()
            self.assertTrue(torch.all((ratio>=.98)&(ratio<=1.02)))
            if not u:
                self.assertTrue(torch.equal(layer.scale(),scales))

    def test_teacher_positions(self):
        from scale_teacher import select_positions,train_teacher,sampled_kl
        torch.manual_seed(174438191)
        cfg=Qwen3Config(vocab_size=64,hidden_size=128,intermediate_size=128,num_hidden_layers=1,
                        num_attention_heads=2,num_key_value_heads=2,head_dim=64,attention_dropout=0.)
        teacher=Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
        model=copy.deepcopy(teacher)
        proj=model.model.layers[0].mlp.down_proj
        initial=proj.weight.abs().amax(1,keepdim=True)/3
        layer=train.ScaleLinear(torch.round(proj.weight/initial).to(torch.int8),initial)
        model.model.layers[0].mlp.down_proj=layer
        rows=[dict(problem_id=str(i),prompt=[2,3],pos=list(range(4,11+i))) for i in range(5)]
        selected=select_positions(rows,21)
        self.assertEqual(selected,select_positions(rows,21))
        self.assertEqual(sum(len(set(r['positions'])) for r in selected),21)
        self.assertEqual(len(selected),5)
        r=selected[0]
        ids=torch.tensor([r['prompt']+r['pos']])
        idx=torch.tensor(r['positions'])+len(r['prompt'])-1
        def lp(m):
            return m(ids).logits[0,idx].log_softmax(-1)
        ref=(lp(teacher).exp()*(lp(teacher)-lp(model))).sum(-1).mean()
        torch.testing.assert_close(sampled_kl(model,teacher,r),ref)
        logs=[]
        train_teacher(model,{'proj.weight_scale':layer},selected,teacher,logs.append,steps=2)
        self.assertEqual(len(logs),4)
        self.assertEqual(sum(x['scored'] for step in logs for x in step['batch']),42)
        self.assertTrue(layer.u.abs().max()>0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
