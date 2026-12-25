"""ConvNeXt-Tiny (ImageNet-1k, keras.applications) + FPN head."""
from tensorflow import keras
from tensorflow.keras import Input, layers, models

from .. import NUM_CLASSES
from .layers import CaffeToRGB255, fpn_head


def build_convnext_t(image_size=448, num_classes=NUM_CLASSES, imagenet=True):
    inp = Input(shape=(image_size, image_size, 3), name="w_input")
    x255 = CaffeToRGB255(name="w_caffe_to_rgb255")(inp)
    bb = keras.applications.ConvNeXtTiny(include_top=False, include_preprocessing=True,
                                         weights="imagenet" if imagenet else None,
                                         input_shape=(image_size, image_size, 3))
    taps = [bb.get_layer("convnext_tiny_downsampling_block_%d" % i).input for i in range(3)] + [bb.output]
    enc = models.Model(bb.input, taps, name="convnext_t_encoder")
    feats = [layers.LayerNormalization(epsilon=1e-6, name="cnx_out_norm%d" % i)(f) for i, f in enumerate(enc(x255))]
    return models.Model(inp, fpn_head(feats, image_size, num_classes), name="ConvNeXtT_FPN")
