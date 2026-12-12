"""Build a train-only byte BPE and disjoint FineWeb-Edu streams at fixed revision."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer,models,pre_tokenizers,trainers,decoders
base=Path(__file__).resolve().parent/'corpus'
rev='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
def shard(i):
    path=base/f'{i:03d}.parquet'
    if not path.exists():
        tmp=path.with_suffix('.part')
        url=f'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{rev}/sample/10BT/{i:03d}_00000.parquet'
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','900',url,'-o',str(tmp)],check=True)
        os.replace(tmp,path)
    return pq.ParquetFile(path)
def batches(f):
    for batch in f.iter_batches(batch_size=2048,columns=['text']):
        yield batch.column(0).to_pylist()
def key(text): return hashlib.sha256(text.encode()).digest()[:16]
def held(k):return int.from_bytes(k[:2],'little')%256==0
def bpe_documents():
    n=0
    for batch in batches(shard(0)):
        texts=[s for s in batch if not held(key(s))]
        yield texts;n+=len(texts)
        if n>=32768:break
tokfile=base/'tokenizer.json'
if tokfile.exists():tok=Tokenizer.from_file(str(tokfile))
else:
    tok=Tokenizer(models.BPE())
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator(bpe_documents(),trainers.BpeTrainer(vocab_size=16384,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=['<pad>','<eos>'],show_progress=False))
    tok.save(str(tokfile))
assert tok.get_vocab_size()==16384
if sys.argv[1]=='tokenizer':sys.exit(0)
size=int(sys.argv[1])
goals=[size+1,524289]; filled=[0,0];docs=[0,0];seen=set(); shards=[]
with (base/'natural.u16.partial').open('wb') as training,(base/'validation.u16.partial').open('wb') as validation:
    for num in range(50):
        shards.append(num)
        for texts in batches(shard(num)):
            groups=[[],[]]
            for text in texts:
                k=key(text); j=int(held(k))
                if filled[j]<goals[j] and k not in seen:
                    seen.add(k);groups[j].append(text)
            for j,fp in enumerate([training,validation]):
                if not groups[j]:continue
                enc=tok.encode_batch_fast(groups[j],add_special_tokens=False)
                buf=[]
                for obj in enc:
                    buf.extend(obj.ids);buf.append(1);docs[j]+=1
                    if filled[j]+len(buf)>=goals[j]:break
                data=np.asarray(buf[:goals[j]-filled[j]],dtype='<u2')
                fp.write(data.tobytes());filled[j]+=len(data)
            if filled==goals:break
        print(num,filled,flush=True)
        if filled==goals:break
assert filled==goals
for n in ['natural','validation']:os.replace(base/(n+'.u16.partial'),base/(n+'.u16'))
(base.parent/'natural-manifest.json').write_text(json.dumps(dict(revision=rev,shards=shards,tokens=filled,documents=docs,
    tokenizer_sha256=hashlib.sha256(tokfile.read_bytes()).hexdigest(),split='SHA256(document UTF8), first little-endian uint16 modulo 256 equals zero for validation'),indent=2))
