"""Dynamic-range int8 for the SpectroStream decoder step, convs only.

The iSTFT FULLY_CONNECTED (a 960x960 DFT matrix) is always left fp32. `regex` selects
the convs to quantize by their scope name (e.g. '^(?!.*out_conv).*$').

  python codec_quant.py in.tflite out.tflite [regex]
"""
import sys

from litert_quantizer import qtyping
from litert_quantizer import quantizer as q

src, dst = sys.argv[1:3]
regex = sys.argv[3] if len(sys.argv) > 3 else '.*'
qt = q.Quantizer(src)
qt.add_dynamic_config(regex=regex, operation_name=qtyping.TFLOperationName.CONV_2D, num_bits=8)
qt.quantize(serialize_to_path=dst)
