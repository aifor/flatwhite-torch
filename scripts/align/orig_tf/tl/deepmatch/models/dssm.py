"""
Reference:
Huang P S , He X , Gao J , et al. Learning deep structured semantic models for web search using clickthrough data[C]// Acm International Conference on Conference on Information & Knowledge Management. ACM, 2013.
"""

import tensorflow as tf
import tensorflow.keras as keras

from collections import OrderedDict
from tl.deepcxr.feature_column import build_input_features, create_embedding_matrix, build_cypher_input_features
from tl.deepcxr.layers import PredictionLayer, DNN, combined_dnn_input
from tensorflow.keras.models import Model

from ..inputs import input_from_feature_columns
from ..layers.core import InBatchSoftmaxLayer
from ..utils import l2_normalize, inner_product


def DSSM(user_feature_columns, item_feature_columns, user_dnn_hidden_units=(64, 32), item_dnn_hidden_units=(64, 32),
         dnn_activation='swish', dnn_use_bn=False, l2_reg_dnn=0, l2_reg_embedding=1e-6, dnn_dropout=0, loss_type='softmax',
         temperature=0.05, sampler_config=None, seed=9901, extra_raw_out:dict=None,
         dynamic=False, is_cypher=False, cypher_mask=0X3FFFFFFFFFFFF):
  """Instantiates the Deep Structured Semantic Model architecture.
  Instruction
    -extra_raw_out may like {'user': {key: value}, 'item': {key: value}, 'user_x_item': {key: value}
  
  :param user_feature_columns: An iterable containing user's features used by  the model.
  :param item_feature_columns: An iterable containing item's features used by  the model.
  :param user_dnn_hidden_units: list,list of positive integer or empty list, the layer number and units in each layer of user tower
  :param item_dnn_hidden_units: list,list of positive integer or empty list, the layer number and units in each layer of item tower
  :param dnn_activation: Activation function to use in deep net
  :param dnn_use_bn: bool. Whether use BatchNormalization before activation or not in deep net
  :param l2_reg_dnn: float. L2 regularizer strength applied to DNN
  :param l2_reg_embedding: float. L2 regularizer strength applied to embedding vector
  :param dnn_dropout: float in [0,1), the probability we will drop out a given DNN coordinate.
  :param loss_type: string. Loss type.
  :param temperature: float. Scaling factor.
  :param sampler_config: negative sample config.
  :param seed: integer ,to use as random seed.
  :return: A Keras model instance.

  """

  embedding_matrix_dict = create_embedding_matrix(user_feature_columns + item_feature_columns, l2_reg_embedding,
                                                  seed=seed,
                                                  seq_mask_zero=True)
  if is_cypher:
    user_features, user_inputs_list = build_cypher_input_features(user_feature_columns, is_cypher=is_cypher, cypher_mask=cypher_mask)
  else:
    user_features, user_inputs_list = build_input_features(user_feature_columns)
  user_sparse_embedding_list, user_dense_value_list = input_from_feature_columns(user_features,
                                                                                 user_feature_columns,
                                                                                 l2_reg_embedding, seed=seed,
                                                                                 embedding_matrix_dict=embedding_matrix_dict, dynamic=dynamic)
  user_dnn_input = combined_dnn_input(user_sparse_embedding_list, user_dense_value_list)

  if is_cypher:
    item_features, item_inputs_list = build_cypher_input_features(item_feature_columns, is_cypher=is_cypher, cypher_mask=cypher_mask)
  else:
    item_features, item_inputs_list = build_input_features(item_feature_columns)
  item_sparse_embedding_list, item_dense_value_list = input_from_feature_columns(item_features,
                                                                                 item_feature_columns,
                                                                                 l2_reg_embedding, seed=seed,
                                                                                 embedding_matrix_dict=embedding_matrix_dict, dynamic=dynamic)
  item_dnn_input = combined_dnn_input(item_sparse_embedding_list, item_dense_value_list)

  user_dnn_out = DNN(user_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout,
                     dnn_use_bn, output_activation='linear', seed=seed)(user_dnn_input)
  user_dnn_out = l2_normalize(user_dnn_out)
  user_dnn_out = keras.layers.Activation('linear', dtype='float32', name='user_vector')(user_dnn_out)

  if len(item_dnn_hidden_units) > 0:
    item_dnn_out = DNN(item_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout,
                       dnn_use_bn, output_activation='linear', seed=seed)(item_dnn_input)
  else:
    item_dnn_out = item_dnn_input
  item_dnn_out = l2_normalize(item_dnn_out)
  item_dnn_out = keras.layers.Activation('linear', dtype='float32', name='item_vector')(item_dnn_out)

  if loss_type == "logistic":
    score = inner_product(user_dnn_out, item_dnn_out, temperature)
    output = PredictionLayer("binary", False)(score)

  elif loss_type == "softmax":
    output = InBatchSoftmaxLayer(sampler_config._asdict(), temperature)(
        [user_dnn_out, item_dnn_out, item_features[sampler_config.item_name]])
  else:
    raise ValueError(' `loss_type` must be `logistic` or `softmax` ')

  # used to match mixed precision
  output = keras.layers.Activation('linear', dtype='float32')(output)

  train_input_list = OrderedDict()
  train_input_list.update(user_inputs_list)
  train_input_list.update(item_inputs_list)
  model = Model(inputs=train_input_list, outputs=output)
  # [userid, dish_id, store_id, i_brand_id]
  
  if extra_raw_out:
    for _, vals in extra_raw_out.items():
      for field, id in vals.items():
        model.__setattr__(field, train_input_list[id])
  
  # model.__setattr__("user_input", user_inputs_list)
  # model.__setattr__("item_input", item_inputs_list)
  model.__setattr__("user_vector", user_dnn_out)
  model.__setattr__("item_vector", item_dnn_out)

  u_group_key = 'user'
  i_group_key = 'item'
  x_group_key = 'user_x_item'

  user_vec_model = Model(inputs=user_inputs_list, outputs=user_dnn_out)
  if extra_raw_out and u_group_key in extra_raw_out:
    for field, id in extra_raw_out[u_group_key].items():
      user_vec_model.__setattr__(field, train_input_list[id])
  
  item_vec_model = Model(inputs=item_inputs_list, outputs=item_dnn_out)
  if extra_raw_out:
    if extra_raw_out[i_group_key]:
      for field, id in extra_raw_out[i_group_key].items():
        item_vec_model.__setattr__(field, train_input_list[id])
    if extra_raw_out[x_group_key]:
      for field, id in extra_raw_out[x_group_key].items():
        item_vec_model.__setattr__(field, train_input_list[id])
  
  return {'model': model, 'user_model': user_vec_model, 'item_model': item_vec_model}
