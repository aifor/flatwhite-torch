# -*- coding:utf-8 -*-

from inspect import isfunction
import tensorflow as tf
import tensorflow.keras as keras

from tensorflow.python.util import dispatch
from tensorflow.keras.initializers import Zeros
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Layer

try:
  unicode
except NameError:
  unicode = str


class Dice(Layer):
  """The Data Adaptive Activation Function in DIN,which can be viewed as a generalization of PReLu and can adaptively adjust the rectified point according to distribution of input data.

    Input shape
      - Arbitrary. Use the keyword argument `input_shape` (tuple of integers, does not include the samples axis) when using this layer as the first layer in a model.

    Output shape
      - Same shape as the input.

    Arguments
      - **axis** : Integer, the axis that should be used to compute data distribution (typically the features axis).

      - **epsilon** : Small float added to variance to avoid dividing by zero.

    References
      - [Zhou G, Zhu X, Song C, et al. Deep interest network for click-through rate prediction[C]//Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. ACM, 2018: 1059-1068.](https://arxiv.org/pdf/1706.06978.pdf)
  """

  def __init__(self, axis=-1, epsilon=1e-9, **kwargs):
    self.axis = axis
    self.epsilon = epsilon
    super(Dice, self).__init__(**kwargs)

  def build(self, input_shape):
    dtype = tf.dtypes.as_dtype(self.dtype or K.floatx())
    if not (dtype.is_floating or dtype.is_complex):
      raise TypeError('Unable to build `Dense` layer with non-floating point '
                      'dtype %s' % (dtype,))

    self.bn = keras.layers.BatchNormalization(
        axis=self.axis, epsilon=self.epsilon, center=False, scale=False)
    self.alphas = self.add_weight(shape=(input_shape[-1],), initializer=Zeros(
    ), dtype=self.compute_dtype, name='dice_alpha')  # name='alpha_'+self.name
    super(Dice, self).build(input_shape)  # Be sure to call this somewhere!
    self.uses_learning_phase = True

  def call(self, inputs, training=None, **kwargs):
    inputs_normed = self.bn(inputs, training=training)
    # tf.layers.batch_normalization(
    # inputs, axis=self.axis, epsilon=self.epsilon, center=False, scale=False)
    x_p = tf.sigmoid(inputs_normed)
    return self.alphas * (1.0 - x_p) * inputs + x_p * inputs

  def compute_output_shape(self, input_shape):
    return input_shape

  def get_config(self, ):
    config = {'axis': self.axis, 'epsilon': self.epsilon}
    base_config = super(Dice, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))


class PSwish(Layer):
  """ PSwish Layer
  """

  def __init__(self, axis=-1, **kwargs):
    self.axis = axis
    super(PSwish, self).__init__(**kwargs)


  def build(self, input_shape):
    dtype = tf.dtypes.as_dtype(self.dtype or K.floatx())
    if not (dtype.is_floating or dtype.is_complex):
      raise TypeError('Unable to build `Dense` layer with non-floating point '
                      'dtype %s' % (dtype,))
                      
    self.beta = self.add_weight(shape=(input_shape[-1],), initializer=tf.constant_initializer(1.0),
      dtype=self.compute_dtype, name='pswish_beta')  # name='beta_'+self.name
    super(PSwish, self).build(input_shape)  # Be sure to call this somewhere!
    self.uses_learning_phase = True


  def call(self, inputs, **kwargs):
    return inputs * tf.sigmoid(self.beta * inputs)


  def compute_output_shape(self, input_shape):
    return input_shape


  def get_config(self, ):
    config = {'axis': self.axis}
    base_config = super(PSwish, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))


class HSwish(Layer):
  """ HSwish Layer
  """

  def __init__(self, axis=-1, **kwargs):
    self.axis = axis
    super(HSwish, self).__init__(**kwargs)


  def build(self, input_shape):
    super(HSwish, self).build(input_shape)  # Be sure to call this somewhere!
    self.uses_learning_phase = True


  def call(self, inputs, **kwargs):
    return inputs * tf.nn.relu6(inputs + tf.constant(3.)) / 6.


  def compute_output_shape(self, input_shape):
    return input_shape


  def get_config(self, ):
    config = {'axis': self.axis}
    base_config = super(HSwish, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))


class Mish(Layer):
  """ Mish Layer
  """

  def __init__(self, axis=-1, **kwargs):
    self.axis = axis
    super(Mish, self).__init__(**kwargs)


  def build(self, input_shape):
    super(Mish, self).build(input_shape)  # Be sure to call this somewhere!
    self.uses_learning_phase = True


  def call(self, inputs, **kwargs):
    return inputs * tf.nn.tanh(tf.nn.softplus(inputs))


  def compute_output_shape(self, input_shape):
    return input_shape


  def get_config(self, ):
    config = {'axis': self.axis}
    base_config = super(Mish, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))


class Gelu2(Layer):
  """ Gelu2 Layer
  """

  def __init__(self, axis=-1, **kwargs):
    self.axis = axis
    super(Gelu2, self).__init__(**kwargs)


  def build(self, input_shape):
    super(Gelu2, self).build(input_shape)  # Be sure to call this somewhere!
    self.uses_learning_phase = True


  def call(self, inputs, **kwargs):
    return 0.5 * inputs * (1 + tf.tanh(tf.sqrt(2. / 3.1415926) * (inputs + 0.044715 * tf.pow(inputs, 3))))


  def compute_output_shape(self, input_shape):
    return input_shape


  def get_config(self, ):
    config = {'axis': self.axis}
    base_config = super(Gelu2, self).get_config()
    return dict(list(base_config.items()) + list(config.items()))


# @dispatch.add_dispatch_support
# def h_swish(x):
#   return x * tf.nn.relu6(x + tf.constant(3.)) / 6.


# @dispatch.add_dispatch_support
# def mish(x):
#   return x * tf.nn.tanh(tf.nn.softplus(x))


# @dispatch.add_dispatch_support
# def gelu2(x):
#   return 0.5 * x * (1 + tf.tanh(tf.sqrt(2. / 3.1415926) * (x + 0.044715 * tf.pow(x, 3))))


def activation_layer(activation):
  if isinstance(activation, (str, unicode)):
    if activation.lower() == "dice":
      act_layer = Dice()
    elif activation.lower() == "pswish":
      act_layer = PSwish()
    elif activation.lower() == "hswish":
      # act_layer = keras.layers.Activation(h_swish)
      act_layer = HSwish()
    elif activation.lower() == "prelu":
      act_layer = keras.layers.PReLU(alpha_initializer=tf.constant_initializer(0.1))
    elif activation.lower() == "mish":
      # act_layer = keras.layers.Activation(mish)
      act_layer = Mish()
    elif activation.lower() == "gelu2":
      # act_layer = keras.layers.Activation(gelu2)
      act_layer = Gelu2()
    else:
      act_layer = keras.layers.Activation(activation)
  elif isfunction(activation):
    act_layer = keras.layers.Activation(activation)
  elif issubclass(activation, Layer):
    act_layer = activation()
  else:
    raise ValueError(
        "Invalid activation,found %s.You should use a str or a Activation Layer Class." % (activation))
  return act_layer
