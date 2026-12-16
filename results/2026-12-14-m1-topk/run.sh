#!/usr/bin/env bash
set -euo pipefail
cd /root/m1kl
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
date -u +%FT%TZ
(cd runtime && sha256sum -c SHA256SUMS && tar xzf python.tar.gz)
py=runtime/python/bin/python3
"$py" -m pip install --no-index --no-deps --disable-pip-version-check runtime/numpy*.whl
"$py" -c 'import numpy,platform; print(platform.python_version(), numpy.__version__); assert numpy.__version__=="2.5.5"'
"$py" -m unittest -v test_m1_topk_score
date -u +%FT%TZ
sha256sum -c inputs.sha256
"$py" m1_topk_score.py logits out
date -u +%FT%TZ
