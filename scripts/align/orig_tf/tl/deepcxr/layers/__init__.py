import tensorflow as tf

from .activation import Dice, PSwish, HSwish, Mish, Gelu2
from .core import DNN, LocalActivationUnit, PredictionLayer, MissValueLayer, DeepHashEmbedding, RegulationLayer
from .interaction import (CIN, FM, AFMLayer, BiInteractionPooling, CrossNet, CrossNetMix,
                          InnerProductLayer, InteractingLayer,
                          OutterProductLayer, FGCNNLayer, SENETLayer, BilinearInteraction,
                          FieldWiseBiInteraction, FwFMLayer, FEFMLayer, BridgeLayer)
from .normalization import LayerNormalization
from .sequence import (AttentionSequencePoolingLayer, BiasEncoding, BiLSTM,
                       KMaxPooling, SequencePoolingLayer, WeightedSequenceLayer, WeightedPoolingLayer,
                       Transformer, DynamicGRU, PositionEncoding)

from .utils import NoMask, Hash, Linear, _Add, CypherMask, combined_dnn_input, softmax, reduce_sum, Concat, CascadeIn, TimestepDropout

tfra_objects = dict()
try:
  import tensorflow_recommenders_addons as tfra
  from tensorflow_recommenders_addons import dynamic_embedding as de
  from tl.deepcxr.layers import dy_embedding
  from .dy_embedding import BasicEmbedding, FieldWiseEmbedding, SquashedEmbedding
  tfra_objects = {
      'BasicEmbedding': BasicEmbedding,
      'FieldWiseEmbedding': FieldWiseEmbedding,
      'SquashedEmbedding': SquashedEmbedding,
      'tfra': tfra,
      'de': de
  }
except ImportError:
  pass

custom_objects = {'tf': tf,
                  'InnerProductLayer': InnerProductLayer,
                  'OutterProductLayer': OutterProductLayer,
                  'DNN': DNN,
                  'PredictionLayer': PredictionLayer,
                  'FM': FM,
                  'AFMLayer': AFMLayer,
                  'CrossNet': CrossNet,
                  'CrossNetMix': CrossNetMix,
                  'BiInteractionPooling': BiInteractionPooling,
                  'LocalActivationUnit': LocalActivationUnit,
                  'Dice': Dice,
                  'PSwish': PSwish,
                  'HSwish': HSwish,
                  'Mish': Mish,
                  'Gelu2': Gelu2,
                  'SequencePoolingLayer': SequencePoolingLayer,
                  'WeightedPoolingLayer': WeightedPoolingLayer,
                  'AttentionSequencePoolingLayer': AttentionSequencePoolingLayer,
                  'CIN': CIN,
                  'InteractingLayer': InteractingLayer,
                  'LayerNormalization': LayerNormalization,
                  'BiLSTM': BiLSTM,
                  'Transformer': Transformer,
                  'NoMask': NoMask,
                  'BiasEncoding': BiasEncoding,
                  'KMaxPooling': KMaxPooling,
                  'FGCNNLayer': FGCNNLayer,
                  'Hash': Hash,
                  'Linear': Linear,
                  'Concat': Concat,
                  'CascadeIn': CascadeIn,
                  'TimestepDropout': TimestepDropout,
                  'DynamicGRU': DynamicGRU,
                  'SENETLayer': SENETLayer,
                  'BilinearInteraction': BilinearInteraction,
                  'WeightedSequenceLayer': WeightedSequenceLayer,
                  '_Add': _Add,
                  'CypherMask': CypherMask,
                  'FieldWiseBiInteraction': FieldWiseBiInteraction,
                  'FwFMLayer': FwFMLayer,
                  'softmax': softmax,
                  'FEFMLayer': FEFMLayer,
                  'reduce_sum': reduce_sum,
                  'PositionEncoding': PositionEncoding,
                  'MissValueLayer': MissValueLayer,
                  'DeepHashEmbedding': DeepHashEmbedding,
                  'RegulationLayer': RegulationLayer,
                  'BridgeLayer': BridgeLayer
                  }
custom_objects.update(tfra_objects)
