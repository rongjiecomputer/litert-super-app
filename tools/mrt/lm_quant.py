"""Weight-only post-training quantization of an exported graph with litert_quantizer.

  python tools/mrt/lm_quant.py in.tflite out.tflite int8|dyn8|dyn8m|fp16
"""
import sys

from litert_quantizer import quantizer as q
from litert_quantizer import qtyping

src, dst, mode = sys.argv[1:4]
qt = q.Quantizer(src)
if mode == 'dyn8m':
  # Same as dyn8, but tensors under 4096 elements stay float: the RMSNorm mean FCs (weight 1/dim)
  # would otherwise quantize their x^2 activations.
  from litert_quantizer import recipe as r
  rec = r.dynamic_legacy_wi8_afp32()
  rec[0]['op_config']['min_weight_elements'] = 4096
  qt.load_quantization_recipe(rec)
elif mode == 'dyn8':
  qt.add_dynamic_config(regex='.*', operation_name=qtyping.TFLOperationName.ALL_SUPPORTED, num_bits=8)
else:
  qt.add_weight_only_config(regex='.*', operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                            num_bits={'int8': 8, 'fp16': 16}[mode])
qt.quantize(serialize_to_path=dst)
