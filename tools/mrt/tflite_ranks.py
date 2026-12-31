"""List tflite ops that touch tensors of rank > 4 (the WebGPU delegate falls back on them)."""
import collections
import sys

from ai_edge_litert.interpreter import Interpreter

it = Interpreter(model_path=sys.argv[1])
det = {d['index']: d for d in it.get_tensor_details()}
bad = collections.Counter()
for op in it._get_ops_details():
  for i in list(op['inputs']) + list(op['outputs']):
    if i >= 0 and i in det and len(det[i]['shape']) > 4:
      bad[(op['op_name'], tuple(det[i]['shape']))] += 1
print('rank>4 uses:', dict(bad) or 'none')
