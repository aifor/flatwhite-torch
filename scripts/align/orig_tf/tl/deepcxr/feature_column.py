from collections import OrderedDict, namedtuple
from copy import copy, deepcopy
from itertools import chain

import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras.initializers import RandomNormal, Zeros
from tensorflow.keras.layers import Input, Lambda

from .inputs import (create_embedding_matrix, embedding_lookup,
                     get_dense_input, get_varlen_pooling_list, mergeDict,
                     varlen_embedding_lookup)
from .layers import Linear
from .layers.utils import CypherMask, concat_func, reduce_sum

DEFAULT_GROUP_NAME = "default_group"


class SparseFeat(namedtuple('SparseFeat',
                            ['name', 'vocabulary_size', 'embedding_dim', 'use_hash', 'vocabulary_path', 'dtype', 'embeddings_initializer', 'embedding_name',
                             'group_name', 'trainable', 'discret_fn', 'dhe'])):
  """ Sparse feature
  Args:
      *args: TODO
      discret_fn: If not `None`, a function that can be used to transform
      values of the feature into int64.  the function takes the input Tensor as its
      argument, and returns the output Tensor. Work only when dtype='float32'
      (e.g. lambda x: tf.cast((x - 3.0) / 4.2, tf.int64)).
      dhe: If True, use DeepHashEmbedding to encode the feature.
  """
  __slots__ = ()

  def __new__(cls, name, vocabulary_size, embedding_dim=4, use_hash=False, vocabulary_path=None, dtype="int64", embeddings_initializer=None,
              embedding_name=None,
              group_name=DEFAULT_GROUP_NAME, trainable=True, discret_fn=None, dhe=False):

    if embedding_name is None:
      embedding_name = name

    if embedding_dim == "auto":
      embedding_dim = auto_emb_dim(vocabulary_size, 0)
    if embeddings_initializer is None:
      embeddings_initializer = RandomNormal(mean=0.0, stddev=0.0001, seed=2022)

    return super(SparseFeat, cls).__new__(cls, name, vocabulary_size, embedding_dim, use_hash, vocabulary_path, dtype,
                                          embeddings_initializer,
                                          embedding_name, group_name, trainable, discret_fn, dhe)

  def __hash__(self):
    return self.name.__hash__()


class VarLenSparseFeat(namedtuple('VarLenSparseFeat',
                                  ['sparsefeat', 'maxlen', 'combiner', 'length_name', 'weight_name', 'weight_norm', 'sparse'])):
  __slots__ = ()

  def __new__(cls, sparsefeat, maxlen, combiner="mean", length_name=None, weight_name=None, weight_norm=True, sparse=False):
    return super(VarLenSparseFeat, cls).__new__(cls, sparsefeat, maxlen, combiner, length_name, weight_name,
                                                weight_norm, sparse)

  @property
  def name(self):
    return self.sparsefeat.name

  @property
  def vocabulary_size(self):
    return self.sparsefeat.vocabulary_size

  @property
  def embedding_dim(self):
    return self.sparsefeat.embedding_dim

  @property
  def use_hash(self):
    return self.sparsefeat.use_hash

  @property
  def vocabulary_path(self):
    return self.sparsefeat.vocabulary_path

  @property
  def dtype(self):
    return self.sparsefeat.dtype

  @property
  def embeddings_initializer(self):
    return self.sparsefeat.embeddings_initializer

  @property
  def embedding_name(self):
    return self.sparsefeat.embedding_name

  @property
  def group_name(self):
    return self.sparsefeat.group_name

  @property
  def trainable(self):
    return self.sparsefeat.trainable

  @property
  def discret_fn(self):
    return self.sparsefeat.discret_fn

  @property
  def dhe(self):
    return self.sparsefeat.dhe

  def __hash__(self):
    return self.name.__hash__()


class DenseFeat(namedtuple('DenseFeat', ['name', 'dimension', 'dtype', 'transform_fn'])):
  """ Dense feature
  Args:
      name: feature name,
      dimension: dimension of the feature, default = 1.
      dtype: dtype of the feature, default="float32".
      transform_fn: If not `None` , a function that can be used to transform
      values of the feature.  the function takes the input Tensor as its
      argument, and returns the output Tensor.
      (e.g. lambda x: (x - 3.0) / 4.2).
  """
  __slots__ = ()

  def __new__(cls, name, dimension=1, dtype="float32", transform_fn=None):
    return super(DenseFeat, cls).__new__(cls, name, dimension, dtype, transform_fn)

  def __hash__(self):
    return self.name.__hash__()

  # def __eq__(self, other):
  #     if self.name == other.name:
  #         return True
  #     return False

  # def __repr__(self):
  #     return 'DenseFeat:'+self.name


class VarLenDenseFeat(namedtuple('VarLenDenseFeat',
                                 ['densefeat', 'maxlen', 'combiner'])):
  __slots__ = ()

  def __new__(cls, densefeat, maxlen, combiner="mean"):
    return super(VarLenDenseFeat, cls).__new__(cls, densefeat, maxlen, combiner)

  @property
  def name(self):
    return self.densefeat.name

  @property
  def dimension(self):
    return self.densefeat.dimension

  @property
  def dtype(self):
    return self.densefeat.dtype

  @property
  def transform_fn(self):
    return self.densefeat.transform_fn

  def __hash__(self):
    return self.name.__hash__()


def change_sparse_feat_conf(feat, emb_dim=None, emb_name=None, dhe=False):
  if isinstance(feat, SparseFeat):
    if emb_dim is not None:
      feat = feat._replace(embedding_dim=emb_dim)
    if emb_name is not None:
      feat = feat._replace(embedding_name=emb_name)
    if dhe:
      feat = feat._replace(dhe=dhe)
  elif isinstance(feat, VarLenSparseFeat):
    if emb_dim is not None:
      feat = feat._replace(sparsefeat=feat.sparsefeat._replace(embedding_dim=emb_dim))
    if emb_name is not None:
      feat = feat._replace(sparsefeat=feat.sparsefeat._replace(embedding_name=emb_name))
    if dhe:
      feat = feat._replace(sparsefeat=feat.sparsefeat._replace(dhe=dhe))

  return feat


def auto_emb_dim(vocab_size, type=0):
  if not type or type <= 0:
    emb_dim = 2 ** (int(np.log2(vocab_size ** 0.25)))
  elif type == 1:
    emb_dim = 2 ** (int(np.log2(vocab_size ** 0.25)) + 1)
  elif type == 2:
    emb_dim = 2 ** (int(np.log2(vocab_size ** 0.25)) + 2)
  elif type == 3:
    emb_dim = int(pow(vocab_size, 0.25))
  else:
    emb_dim = 6 * int(pow(vocab_size, 0.25))

  return emb_dim


def get_feature_names(feature_columns):
  features = build_input_features(feature_columns)
  return list(features.keys())


# NOTE: the first step, setting all input values (placeholder in v1)
def build_input_features(feature_columns, prefix=''):
  """
    Args:
      -feature_columns: feature configuration namedtuple
      -prefix: input feature name
    Returns:
      input_features: keras input layers
  """
  input_features = OrderedDict()
  for fc in feature_columns:
    # skip features already setted
    if fc.name in input_features:
      continue

    if isinstance(fc, SparseFeat):
      input_features[fc.name] = Input(shape=(1,), name=prefix + fc.name, dtype=fc.dtype)
    elif isinstance(fc, DenseFeat):
      input_features[fc.name] = Input(
          shape=(fc.dimension,), name=prefix + fc.name, dtype=fc.dtype)
    elif isinstance(fc, VarLenSparseFeat):
      input_features[fc.name] = Input(shape=(fc.maxlen,), name=prefix + fc.name, dtype=fc.dtype, sparse=fc.sparse)
      if (fc.weight_name is not None) and (fc.weight_name not in input_features):
        input_features[fc.weight_name] = Input(shape=(fc.maxlen, 1), name=prefix + fc.weight_name, dtype='float32')
      if (fc.length_name is not None) and (fc.length_name not in input_features):
        input_features[fc.length_name] = Input((1,), name=prefix + fc.length_name, dtype='float32')
    else:
      raise TypeError("Invalid feature column type,got", type(fc))

  # return input_features
  # NOTE: get_source_inputs only performs a citation, not a copy result, when input_features changed, it will also changed
  return input_features, keras.utils.get_source_inputs(input_features.copy())


def build_cypher_input_features(feature_columns, prefix='', is_cypher=False, cypher_mask=0X3FFFFFFFFFFFF):
  """
    Args:
      -feature_columns: feature configuration namedtuple
      -prefix: input feature name
      -is_cypher: whether is cypher sample
      -cypher_mask: mask tag prefix
    Returns:
      input_features: keras input layers
  """
  input_features = OrderedDict()
  cypher_features = OrderedDict()
  for fc in feature_columns:
    # skip features already setted
    if fc.name in input_features:
      continue

    if isinstance(fc, SparseFeat):
      in_layer = Input(shape=(1,), name=prefix + fc.name, dtype=fc.dtype)
      mask_in_layer = in_layer
      if is_cypher:
        mask_in_layer = CypherMask(is_cypher, cypher_mask)(in_layer)
      input_features[fc.name] = in_layer
      cypher_features[fc.name] = mask_in_layer
    elif isinstance(fc, DenseFeat):
      in_layer = Input(shape=(fc.dimension,), name=prefix + fc.name, dtype=fc.dtype)
      input_features[fc.name] = in_layer
      cypher_features[fc.name] = in_layer
    elif isinstance(fc, VarLenSparseFeat):
      in_layer = Input(shape=(fc.maxlen,), name=prefix + fc.name, dtype=fc.dtype, sparse=fc.sparse)
      mask_in_layer = in_layer
      if is_cypher:
        mask_in_layer = CypherMask(is_cypher, cypher_mask)(in_layer)
      input_features[fc.name] = in_layer
      cypher_features[fc.name] = mask_in_layer
      if (fc.weight_name is not None) and (fc.weight_name not in input_features):
        weight_in_layer = Input(shape=(fc.maxlen, 1), name=prefix + fc.weight_name, dtype='float32')
        input_features[fc.weight_name] = weight_in_layer
        cypher_features[fc.weight_name] = weight_in_layer
      if (fc.length_name is not None) and (fc.length_name not in input_features):
        lenght_in_layer = Input((1,), name=prefix + fc.length_name, dtype='float32')
        input_features[fc.length_name] = lenght_in_layer
        cypher_features[fc.length_name] = lenght_in_layer
    else:
      raise TypeError("Invalid feature column type,got", type(fc))

  # return cypher_features, keras.utils.get_source_inputs(input_features), input_features
  return cypher_features, keras.utils.get_source_inputs(input_features)


def labels_input_map(label_columns, prefix=''):
  """
    Args:
      -label_columns: label list
      -prefix: input label name
    Returns:
      input_labels: keras input layers
  """
  input_labels = OrderedDict()
  for lc in label_columns:
    if isinstance(lc, DenseFeat):
      input_labels[lc.name] = Input(
          shape=(lc.dimension,), name=prefix + lc.name, dtype=lc.dtype)
    else:
      input_labels[lc[0]] = Input(
          shape=(lc[1],), name=prefix + lc[0], dtype=lc[2])

  return input_labels


def prepare_linear_feas(features, feature_columns, units=1, seed=9901, prefix='linear', l2_reg=0, dynamic=False):
  linear_feature_columns = deepcopy(feature_columns)
  for i in range(len(linear_feature_columns)):
    if isinstance(linear_feature_columns[i], SparseFeat):
      linear_feature_columns[i] = linear_feature_columns[i]._replace(embedding_dim=1, embeddings_initializer=Zeros())
    if isinstance(linear_feature_columns[i], VarLenSparseFeat):
      linear_feature_columns[i] = linear_feature_columns[i]._replace(
          sparsefeat=linear_feature_columns[i].sparsefeat._replace(embedding_dim=1, embeddings_initializer=Zeros()))
  dense_input_list = dense_input_from_columns(
      features, linear_feature_columns)
  linear_emb_list = [embedding_vec_input_from_columns(features, linear_feature_columns, l2_reg, seed, prefix=prefix + str(i), dynamic=dynamic) for i in range(units)]

  return linear_emb_list, dense_input_list


def get_linear_logit(features, feature_columns, units=1,
                     use_bias=False, seed=9901, prefix='linear',
                     l2_reg=0, sparse_feat_refine_weight=None, dynamic=False):
  linear_emb_list, dense_input_list = prepare_linear_feas(features, feature_columns, units, seed, prefix, l2_reg, dynamic)
  linear_logit_list = []
  for i in range(units):
    if len(linear_emb_list[i]) > 0 and len(dense_input_list) > 0:
      sparse_input = concat_func(linear_emb_list[i])
      dense_input = concat_func(dense_input_list)
      if sparse_feat_refine_weight is not None:
        sparse_input = Lambda(lambda x: x[0] * tf.expand_dims(x[1], axis=1))([sparse_input, sparse_feat_refine_weight])
      linear_logit = Linear(l2_reg, mode=2, use_bias=use_bias,
                            seed=seed+i)([sparse_input, dense_input])
    elif len(linear_emb_list[i]) > 0:
      sparse_input = concat_func(linear_emb_list[i])
      if sparse_feat_refine_weight is not None:
        sparse_input = Lambda(lambda x: x[0] * tf.expand_dims(x[1], axis=1))([sparse_input, sparse_feat_refine_weight])
      linear_logit = Linear(l2_reg, mode=0, use_bias=use_bias, seed=seed+i)(sparse_input)
    elif len(dense_input_list) > 0:
      dense_input = concat_func(dense_input_list)
      linear_logit = Linear(l2_reg, mode=1, use_bias=use_bias, seed=seed+i)(dense_input)
    else:  # empty feature_columns
      return Lambda(lambda x: tf.constant([[0.]]))(list(features.values())[0])
    linear_logit_list.append(linear_logit)

  return concat_func(linear_logit_list)


# TODO: finish and revise this
def get_linear_vecs(features, feature_columns, seed=9901, prefix='linear',
                    l2_reg=0, sparse_feat_refine_weight=None, dynamic=False):
  linear_emb_list, dense_input_list = prepare_linear_feas(features, feature_columns, 1, seed, prefix+'_vec', l2_reg, dynamic)
  linear_emb = linear_emb_list[0]
  if len(linear_emb) > 0 and len(dense_input_list) > 0:
    sparse_input = concat_func(linear_emb)
    dense_input = concat_func(dense_input_list)
    if sparse_feat_refine_weight is not None:
      sparse_input = Lambda(lambda x: x[0] * tf.expand_dims(x[1], axis=1))([sparse_input, sparse_feat_refine_weight])

    return reduce_sum(sparse_input, axis=-1, keep_dims=False), dense_input
  elif len(linear_emb) > 0:
    sparse_input = concat_func(linear_emb)
    if sparse_feat_refine_weight is not None:
      sparse_input = Lambda(lambda x: x[0] * tf.expand_dims(x[1], axis=1))([sparse_input, sparse_feat_refine_weight])
    return reduce_sum(sparse_input, axis=-1, keep_dims=True), None
  elif len(dense_input_list) > 0:
    dense_input = concat_func(dense_input_list)

    return Lambda(lambda x: tf.constant([[0.]]))(list(features.values())[0]), dense_input
  else:  # empty feature_columns
    return Lambda(lambda x: tf.constant([[0.]]))(list(features.values())[0]), None


def trans_linear_vecs(features, feature_columns, seed=9901, prefix='linear',
                      l2_reg=0, sparse_feat_refine_weight=None, dynamic=False):
  linear_emb_list, dense_input_list = prepare_linear_feas(features, feature_columns, 1, seed, prefix+'_vec', l2_reg, dynamic)
  linear_emb = linear_emb_list[0]

  if len(linear_emb) > 0 and len(dense_input_list) > 0:
    sparse_input = concat_func(linear_emb)
    dense_input = concat_func(dense_input_list)
    if sparse_feat_refine_weight is not None:
      sparse_input = Lambda(lambda x: x[0] * tf.expand_dims(x[1], axis=1))([sparse_input, sparse_feat_refine_weight])

    return sparse_input, dense_input
  elif len(linear_emb) > 0:
    sparse_input = concat_func(linear_emb)
    if sparse_feat_refine_weight is not None:
      sparse_input = Lambda(lambda x: x[0] * tf.expand_dims(x[1], axis=1))([sparse_input, sparse_feat_refine_weight])
    return sparse_input, None
  elif len(dense_input_list) > 0:
    dense_input = concat_func(dense_input_list)

    return None, dense_input
  else:  # empty feature_columns
    return None, None


# seperate dealing parts for dense input
def dense_input_from_columns(features, feature_columns):
  dense_value_list = get_dense_input(features, feature_columns)
  return dense_value_list


# separate dealing parts for sparse input
def embedding_vec_input_from_columns(features, feature_columns,
                                     l2_reg, seed, prefix='',
                                     seq_mask_zero=True,
                                     support_group=False,
                                     dynamic=False):
  sparse_feature_columns = list(
      filter(lambda x: isinstance(x, SparseFeat), feature_columns)) if feature_columns else []
  varlen_sparse_feature_columns = list(
      filter(lambda x: isinstance(x, VarLenSparseFeat), feature_columns)) if feature_columns else []

  embedding_matrix_dict = create_embedding_matrix(feature_columns, l2_reg, seed, prefix=prefix, seq_mask_zero=seq_mask_zero, dynamic=dynamic)
  group_sparse_embedding_dict = embedding_lookup(
      embedding_matrix_dict, features, sparse_feature_columns, dynamic=dynamic, suffix=prefix+'_index')

  sequence_embed_dict = varlen_embedding_lookup(
      embedding_matrix_dict, features, varlen_sparse_feature_columns, dynamic=dynamic, suffix=prefix+'_index')
  group_varlen_sparse_embedding_dict = get_varlen_pooling_list(sequence_embed_dict, features, varlen_sparse_feature_columns)
  group_embedding_dict = mergeDict(group_sparse_embedding_dict, group_varlen_sparse_embedding_dict)
  if not support_group:
    group_embedding_dict = list(chain.from_iterable(group_embedding_dict.values()))
  return group_embedding_dict


# priority: 0, all inputs except dense(vector) are following by (bucket) embedding layer closely
def input_from_feature_columns(features, feature_columns, l2_reg,
                               seed, spatio_dropout=0, prefix='', seq_mask_zero=True,
                               support_dense=True, support_group=False, dynamic=False):
  sparse_feature_columns = list(
      filter(lambda x: isinstance(x, SparseFeat), feature_columns)) if feature_columns else []
  varlen_sparse_feature_columns = list(
      filter(lambda x: isinstance(x, VarLenSparseFeat), feature_columns)) if feature_columns else []

  embedding_matrix_dict = create_embedding_matrix(feature_columns, l2_reg, seed, prefix=prefix, seq_mask_zero=seq_mask_zero, dynamic=dynamic)
  group_sparse_embedding_dict = embedding_lookup(
      embedding_matrix_dict, features, sparse_feature_columns, spatio_dropout=spatio_dropout, dynamic=dynamic, suffix=prefix+'_index')
  dense_value_list = get_dense_input(features, feature_columns)
  if not support_dense and len(dense_value_list) > 0:
    raise ValueError("DenseFeat is not supported in dnn_feature_columns")

  sequence_embed_dict = varlen_embedding_lookup(
      embedding_matrix_dict, features, varlen_sparse_feature_columns, spatio_dropout=spatio_dropout, dynamic=dynamic, suffix=prefix+'_index')
  group_varlen_sparse_embedding_dict = get_varlen_pooling_list(sequence_embed_dict, features, varlen_sparse_feature_columns)
  group_embedding_dict = mergeDict(group_sparse_embedding_dict, group_varlen_sparse_embedding_dict)
  if not support_group:
    group_embedding_dict = list(chain.from_iterable(group_embedding_dict.values()))
  return group_embedding_dict, dense_value_list
