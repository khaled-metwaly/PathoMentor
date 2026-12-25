"""DeepLabV3+ / ResNet-50 (output stride 16, low-level skip at stride 4)."""
from tensorflow import keras
from tensorflow.keras import Input, layers, models

from .. import NUM_CLASSES
from .layers import ASPP, ConvBlock


def build_deeplabv3plus(image_size=448, num_classes=NUM_CLASSES, imagenet=True):
    # Layer order is identical to the paper notebooks, so their .weights.h5 files load directly.
    inp = Input(shape=(image_size, image_size, 3))
    bb = keras.applications.ResNet50(weights="imagenet" if imagenet else None, include_top=False, input_tensor=inp)
    high = bb.get_layer("conv4_block6_2_relu").output
    low = bb.get_layer("conv2_block3_2_relu").output
    x = ASPP(256)(high)
    x = layers.UpSampling2D(size=(image_size // 4 // x.shape[1], image_size // 4 // x.shape[2]), interpolation="bilinear")(x)
    low = ConvBlock(48, 1)(low)
    x = layers.Concatenate()([x, low])
    x = ConvBlock(256, 3)(x)
    x = ConvBlock(256, 3)(x)
    x = layers.UpSampling2D(size=(image_size // x.shape[1], image_size // x.shape[2]), interpolation="bilinear")(x)
    logits = layers.Conv2D(num_classes, 1, padding="same")(x)
    return models.Model(inp, logits, name="DeepLabV3Plus")
