# -*- coding:utf-8 -*-

import tensorflow as tf

from collections import defaultdict, OrderedDict
from itertools import chain

from tensorflow.keras.layers import Embedding, Lambda, SpatialDropout1D
from tensorflow.keras.regularizers import l2
from tensorflow.keras.initializers import RandomNormal

try:
  from .layers import BasicEmbedding
except ImportError:
  # 对齐工具链补丁：tensorflow_recommenders_addons 未安装；dynamic=False 路径
  # 使用 keras Embedding，BasicEmbedding 实际不会被实例化，仅占位。
  class BasicEmbedding:  # noqa
    def __init__(self, *a, **k):
      raise ImportError("BasicEmbedding 需要 tensorflow_recommenders_addons（对齐用不到）")

from .layers.sequence import SequencePoolingLayer, WeightedSequenceLayer
from .layers.utils import Hash
from .layers.core import MissValueLayer, DeepHashEmbedding
from .utils import sigmoid_bk_fn, re_index_fn, max_vacab_size

from . import MAX_KEY_VAL, MAX_BUCKET_NUM

def get_inputs_list(inputs):
  return list(chain(*list(map(lambda x: x.values(), filter(lambda x: x is not None, inputs)))))


def add_emb_layer(sparse_feat, emb_layer_dict, l2_reg, prefix='sparse_', mask_zero=True, redim=None, dynamic=False):
  vocab_size = (sparse_feat.vocabulary_size + 1) if mask_zero else sparse_feat.vocabulary_size
  sparse_feat = sparse_feat._replace(vocabulary_size=vocab_size)
  
  emb_dim = sparse_feat.embedding_dim if not redim else redim
  name = prefix + '_emb_' + sparse_feat.embedding_name
  if sparse_feat.embedding_name in emb_layer_dict:
    name=prefix + '_share_emb_' + sparse_feat.embedding_name
  
  if dynamic:
    # emb = BasicEmbedding(emb_dim, key_dtype=tf.int64, combiner='sum', initializer=sparse_feat.embeddings_initializer, devices=['CPU:0'], name=name)
    emb = BasicEmbedding(emb_dim, key_dtype=tf.int64, combiner='sum', initializer=sparse_feat.embeddings_initializer, name=name)
  else:
    # NOTE: Override settings and re-initialization
    emb = Embedding(vocab_size, emb_dim,
                    embeddings_initializer=sparse_feat.embeddings_initializer,
                    embeddings_regularizer=l2(l2_reg),
                    name=name, mask_zero=mask_zero)
  emb.trainable = sparse_feat.trainable
  emb_layer_dict[sparse_feat.embedding_name] = emb

  return emb


def add_seq_emb_layer(varlen_sparse_feat, emb_layer_dict, l2_reg, prefix='sparse_', seq_mask_zero=True, redim=None, dynamic=False):
  vocab_size = (varlen_sparse_feat.vocabulary_size + 1) if seq_mask_zero else varlen_sparse_feat.vocabulary_size
  varlen_sparse_feat = varlen_sparse_feat._replace(sparsefeat=varlen_sparse_feat.sparsefeat._replace(vocabulary_size=vocab_size))

  emb_dim = varlen_sparse_feat.embedding_dim if not redim else redim
  name = prefix + '_seq_emb_' + varlen_sparse_feat.embedding_name
  if varlen_sparse_feat.embedding_name in emb_layer_dict:
    name=prefix + '_share_emb_' + varlen_sparse_feat.embedding_name
  
  if dynamic:
    # emb = BasicEmbedding(emb_dim, key_dtype=tf.int64, combiner='sum', initializer=varlen_sparse_feat.embeddings_initializer, devices=['CPU:0'], name=name)
    emb = BasicEmbedding(emb_dim, key_dtype=tf.int64, combiner='sum', initializer=varlen_sparse_feat.embeddings_initializer, name=name)
  else:
    # NOTE: Override settings and re-initialization
    emb = Embedding(vocab_size, emb_dim,
                    embeddings_initializer=varlen_sparse_feat.embeddings_initializer,
                    embeddings_regularizer=l2(l2_reg),
                    name=name, mask_zero=seq_mask_zero)
  emb.trainable = varlen_sparse_feat.trainable
  emb_layer_dict[varlen_sparse_feat.embedding_name] = emb

  return emb


def create_sparse_emb_dict(sparse_feature_columns, emb_layer_dict, seed, l2_reg,
                           prefix='sparse_', mask_zero=True, dynamic=False):
  # TODO: optimize embedding initialization of different seeds
  assert isinstance(emb_layer_dict, dict)
  # make sure sparse_feature_columns is not empty
  if sparse_feature_columns and len(sparse_feature_columns) > 0:
    for feat in sparse_feature_columns:
      add_emb_layer(feat, emb_layer_dict, l2_reg, prefix, mask_zero, dynamic=dynamic)
    

def create_varlen_sparse_emb_dict(varlen_sparse_feature_columns, emb_layer_dict, seed, l2_reg,
                                  prefix='sparse_', seq_mask_zero=True, dynamic=False):
  # TODO: optimize embedding initialization of different seeds
  assert isinstance(emb_layer_dict, dict)
  # make sure varlen_sparse_feature_columns is not empty
  if varlen_sparse_feature_columns and len(varlen_sparse_feature_columns) > 0:
    for feat in varlen_sparse_feature_columns:
      add_seq_emb_layer(feat, emb_layer_dict, l2_reg, prefix, seq_mask_zero, dynamic=dynamic)


def create_descart_sparse_emb_dict(left_sparse_feature_columns, right_sparse_feature_columns, descart_emb_layer_dict, seed, l2_reg,
                                   prefix='cartp_sparse_', mask_zero=True, max_vocab_size=None, dynamic=False):
  # TODO: optimize embedding initialization of different seeds
  assert isinstance(descart_emb_layer_dict, dict)
  # make sure sparse_feature_columns is not empty
  if left_sparse_feature_columns and len(left_sparse_feature_columns) > 0 and right_sparse_feature_columns and len(right_sparse_feature_columns) > 0:
    from . import feature_column as fc_lib

    cnt = 0
    for feat_i in left_sparse_feature_columns:
      if feat_i.embedding_name not in descart_emb_layer_dict:
        descart_emb_layer_dict[feat_i.embedding_name] = dict()
      for feat_j in right_sparse_feature_columns:
        mask_zero=isinstance(feat_i, fc_lib.VarLenSparseFeat)
        vocab_size = (feat_i.vocabulary_size + 1) if mask_zero else feat_i.vocabulary_size
        # mask_zero=isinstance(feat_i, fc_lib.VarLenSparseFeat) or isinstance(feat_j, fc_lib.VarLenSparseFeat)
        # vocab_size = max_vacab_size(feat_i.vocabulary_size, feat_j.vocabulary_size, max_vocab_size)
        # if mask_zero:
        #   vocab_size += 1
        
        cnt += 1
        emb_init = RandomNormal(mean=0.0, stddev=0.0001, seed=seed+cnt)
        name = prefix + '_emb_' + feat_i.embedding_name + '_' + feat_j.embedding_name
        if feat_i.embedding_name in descart_emb_layer_dict and feat_j.embedding_name in descart_emb_layer_dict[feat_i.embedding_name]:
          name=prefix + '_share_emb_' + feat_i.embedding_name + '_' + feat_j.embedding_name
        if dynamic:
          emb = BasicEmbedding(feat_i.embedding_dim, key_dtype=tf.int64, combiner='sum', initializer=emb_init, name=name)
        else:
          # NOTE: Override settings and re-initialization
          emb = Embedding(vocab_size, feat_i.embedding_dim,
                          embeddings_initializer=emb_init,
                          embeddings_regularizer=l2(l2_reg),
                          mask_zero=mask_zero,
                          name=name)
    
        emb.trainable = feat_i.trainable
        descart_emb_layer_dict[feat_i.embedding_name][feat_j.embedding_name] = emb


def create_embedding_dict(sparse_feature_columns, varlen_sparse_feature_columns, seed, l2_reg,
                          prefix='sparse_', seq_mask_zero=True, dynamic=False):
  sparse_embedding = dict()
  create_sparse_emb_dict(sparse_feature_columns, sparse_embedding, seed, l2_reg, prefix, seq_mask_zero, dynamic)
  create_varlen_sparse_emb_dict(varlen_sparse_feature_columns, sparse_embedding, seed, l2_reg, prefix, seq_mask_zero, dynamic)
 
  return sparse_embedding


def create_embedding_matrix(feature_columns, l2_reg, seed, prefix="", seq_mask_zero=True, dynamic=False):
  from . import feature_column as fc_lib

  sparse_feature_columns = list(
      filter(lambda x: isinstance(x, fc_lib.SparseFeat), feature_columns)) if feature_columns else []
  varlen_sparse_feature_columns = list(
      filter(lambda x: isinstance(x, fc_lib.VarLenSparseFeat), feature_columns)) if feature_columns else []
  sparse_emb_dict = create_embedding_dict(sparse_feature_columns, varlen_sparse_feature_columns, seed,
                                          l2_reg, prefix=prefix + 'sparse', seq_mask_zero=seq_mask_zero, dynamic=dynamic)
  return sparse_emb_dict


def single_emb(emb_layer, in_layer, feat, mask_zero=False, dynamic=False, suffix='_index'):
  feat_name = feat.name
  if feat.dtype == 'float32':
    if not feat.discret_fn:
      in_layer = Lambda(sigmoid_bk_fn(feat.vocabulary_size), name='valmap_'+feat_name+suffix)(in_layer)
    else:
      in_layer = Lambda(feat.discret_fn, name='valmap_'+feat_name+suffix)(in_layer)
  if dynamic:
    if feat.dtype == 'string':
      int_key = Hash(MAX_BUCKET_NUM, mask_zero=True, vocabulary_path=feat.vocabulary_path, name='hash_'+feat_name+suffix, use_fast=False)(in_layer)
    else:
      int_key = in_layer
    emb = emb_layer(int_key)
  else:
    if feat.dhe:
      emb = DeepHashEmbedding(identity_vec_dim=512, hidden_dim=512, hidden_num=5, emb_dim=feat.embedding_dim, seed=9991)(in_layer)
    else:
      if feat.use_hash:
        lookup_idx = Hash(feat.vocabulary_size, mask_zero=mask_zero, vocabulary_path=feat.vocabulary_path, name='hash_'+feat_name+suffix, use_fast=True)(
            in_layer)
      else:
        lookup_idx = Lambda(re_index_fn(feat.vocabulary_size), name='reidt_'+feat_name+suffix)(in_layer)
      emb = emb_layer(lookup_idx)
  
  return emb


def single_emb_lookup(sparse_embedding_dict, sparse_input_dict, feat, mask_zero=False, dynamic=False, suffix='_index'):
  feat_name = feat.name
  embedding_name = feat.embedding_name
  emb_layer = sparse_embedding_dict[embedding_name]
  in_layer = sparse_input_dict[feat_name]

  return single_emb(emb_layer, in_layer, feat, mask_zero, dynamic, suffix)


def get_embedding_vec_list(embedding_dict, input_dict, sparse_feature_columns, return_feat_list=(), mask_feat_list=(), spatio_dropout=0, dynamic=False, suffix='_index'):
  embedding_vec_list = []
  for fg in sparse_feature_columns:
    feat_name = fg.name
    mask_zero = (feat_name in mask_feat_list)
    if len(return_feat_list) == 0 or feat_name in return_feat_list:
      emb = single_emb_lookup(embedding_dict, input_dict, fg, mask_zero=mask_zero, dynamic=dynamic, suffix=suffix)
      if spatio_dropout > 0:
        emb = SpatialDropout1D(spatio_dropout)(emb)
      embedding_vec_list.append(emb)
  return embedding_vec_list


# NOTE: return without consider input order
def embedding_lookup(sparse_embedding_dict, sparse_input_dict, sparse_feature_columns, return_feat_list=(),
                     mask_feat_list=(), to_list=False, spatio_dropout=0, dynamic=False, suffix='_index'):
  group_embedding_vec_dict = defaultdict(list)
  for fc in sparse_feature_columns:
    feat_name = fc.name
    mask_zero = (feat_name in mask_feat_list)
    if (len(return_feat_list) == 0 or feat_name in return_feat_list):
      emb = single_emb_lookup(sparse_embedding_dict, sparse_input_dict, fc, mask_zero=mask_zero, dynamic=dynamic, suffix=suffix)
      if spatio_dropout > 0:
        emb = SpatialDropout1D(spatio_dropout)(emb)
      group_embedding_vec_dict[fc.group_name].append(emb)
  if to_list:
    return list(chain.from_iterable(group_embedding_vec_dict.values()))
  return group_embedding_vec_dict


# NOTE: return without consider input order
def embedding_lookup_dict(sparse_embedding_dict, sparse_input_dict, sparse_feature_columns, return_feat_set=set(),
                          mask_feat_set=set(), to_list=False, spatio_dropout=0, dynamic=False, suffix='_index'):
  feat_emb_dict = dict()
  for fc in sparse_feature_columns:
    feat_name = fc.name
    mask_zero = (feat_name in mask_feat_set)
    if (len(return_feat_set) == 0 or feat_name in return_feat_set):
      emb = single_emb_lookup(sparse_embedding_dict, sparse_input_dict, fc, mask_zero=mask_zero, dynamic=dynamic, suffix=suffix)
      if spatio_dropout > 0:
        emb = SpatialDropout1D(spatio_dropout)(emb)
      feat_emb_dict[feat_name] = emb
  if to_list:
    return list(chain.from_iterable(feat_emb_dict.values()))
  return feat_emb_dict


# NOTE: if assigned reture_feat_list, return with consider input order, otherwise, return without consider input order
def embedding_lookup_list(sparse_embedding_dict, sparse_input_dict, sparse_feature_columns, return_feat_list=(),
                          mask_feat_set=set(), spatio_dropout=0, dynamic=False, suffix='_index'):
  feat_embs = [None] * len(return_feat_list)
  for fc in sparse_feature_columns:
    feat_name = fc.name
    mask_zero = (feat_name in mask_feat_set)
    if (len(return_feat_list) == 0 or feat_name in return_feat_list):
      idx = -1
      try:
        idx = return_feat_list.index(feat_name)
      except ValueError:
        pass
      emb = single_emb_lookup(sparse_embedding_dict, sparse_input_dict, fc, mask_zero=mask_zero, dynamic=dynamic, suffix=suffix)
      if spatio_dropout > 0:
        emb = SpatialDropout1D(spatio_dropout)(emb)
      if idx >= 0:
        feat_embs[idx] = emb
      else:
        feat_embs.append(emb)
  return feat_embs


def single_varlen_emb(emb_layer, in_layer, feat, dynamic=False, suffix='_index'):
  feat_name = feat.name
  if dynamic:
    if feat.dtype == 'string':
      int_key = Hash(MAX_BUCKET_NUM, mask_zero=True, vocabulary_path=feat.vocabulary_path, name='hash_'+feat_name+suffix, use_fast=False)(in_layer)
    else:
      int_key = in_layer
    emb = emb_layer(int_key)
  else:
    if feat.dhe:
      emb = DeepHashEmbedding(identity_vec_dim=512, hidden_dim=512, hidden_num=5, emb_dim=feat.embedding_dim, seed=9991)(in_layer)
    else:
      if feat.use_hash:
        lookup_idx = Hash(feat.vocabulary_size, mask_zero=True, vocabulary_path=feat.vocabulary_path, name='hash_'+feat_name+suffix, use_fast=True)(in_layer)
      else:
        lookup_idx = Lambda(re_index_fn(feat.vocabulary_size), name='reidt_'+feat_name+suffix)(in_layer)
      emb = emb_layer(lookup_idx)
  
  return emb


def single_varlen_emb_lookup(embedding_dict, sequence_input_dict, feat, dynamic=False, suffix='_index'):
  feat_name = feat.name
  embedding_name = feat.embedding_name
  emb_layer = embedding_dict[embedding_name]
  in_layer = sequence_input_dict[feat_name]

  return single_varlen_emb(emb_layer, in_layer, feat, dynamic, suffix)


# NOTE: get dense embedding vector after embedding layer, for following application like pooling and attetion
def varlen_embedding_lookup(embedding_dict, sequence_input_dict, varlen_sparse_feature_columns, spatio_dropout=0, dynamic=False, suffix='_index'):
  varlen_embedding_vec_dict = {}
  for fc in varlen_sparse_feature_columns:
    feat_name = fc.name
    emb = single_varlen_emb_lookup(embedding_dict, sequence_input_dict, fc, dynamic=dynamic, suffix=suffix)
    if spatio_dropout > 0:
      emb = SpatialDropout1D(spatio_dropout)(emb)
    varlen_embedding_vec_dict[feat_name] = emb
  return varlen_embedding_vec_dict


def get_varlen_pooling_list(varlen_embedding_vec_dict, features, varlen_sparse_feature_columns, to_list=False):
  pooling_vec_list = defaultdict(list)
  for fc in varlen_sparse_feature_columns:
    feat_name = fc.name
    combiner = fc.combiner
    feature_length_name = fc.length_name
    if feature_length_name is not None:
      fea_len_col = Lambda(lambda x: tf.cast(x, tf.int32))(features[feature_length_name])
      if fc.weight_name is not None:
        seq_input = WeightedSequenceLayer(weight_normalization=fc.weight_norm)(
            [varlen_embedding_vec_dict[feat_name], fea_len_col, features[fc.weight_name]])
      else:
        seq_input = varlen_embedding_vec_dict[feat_name]
      vec = SequencePoolingLayer(combiner, supports_masking=False)(
          [seq_input, fea_len_col])
    else:
      if fc.weight_name is not None:
        seq_input = WeightedSequenceLayer(weight_normalization=fc.weight_norm, supports_masking=True)(
            [varlen_embedding_vec_dict[feat_name], features[fc.weight_name]])
      else:
        seq_input = varlen_embedding_vec_dict[feat_name]
      vec = SequencePoolingLayer(combiner, supports_masking=True)(
          seq_input)
    pooling_vec_list[fc.group_name].append(vec)
  if to_list:
    return chain.from_iterable(pooling_vec_list.values())
  return pooling_vec_list


# def get_dense_input(features, feature_columns, learn_miss_value=False):
def get_dense_input(features, feature_columns, learn_miss_value=True):
  from . import feature_column as fc_lib
  dense_feature_columns = list(
      filter(lambda x: isinstance(x, fc_lib.DenseFeat), feature_columns)) if feature_columns else []
  dense_input_list = []
  for fc in dense_feature_columns:
    fea_in = features[fc.name] if fc.transform_fn is None else Lambda(fc.transform_fn)(features[fc.name])
    if learn_miss_value:
      dense_input_list.append(MissValueLayer()(fea_in))
    else:
      dense_input_list.append(fea_in)
    
  return dense_input_list


def mergeDict(a, b):
  c = defaultdict(list)
  for k, v in a.items():
    c[k].extend(v)
  for k, v in b.items():
    c[k].extend(v)
  return c
