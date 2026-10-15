from .utils import check_version, sigmoid_bk_fn, re_index_fn

__version__ = 'v3.3_beta'
# check_version(__version__)

all_cust_objs = {'sigmoid_bk_fn': sigmoid_bk_fn,
                're_index_fn': re_index_fn,
}

MAX_KEY_VAL = 9223372036854775807
MAX_BUCKET_NUM = 2147483648

def deepcxr_cust_objs():
  def merge_dicts(*dict_args):
    """
    Given any number of dicts, shallow copy and merge into a new dict,
    precedence goes to key value pairs in latter dicts.
    """
    result = {}
    for dictionary in dict_args:
        result.update(dictionary)
    return result
  
  from .layers import custom_objects
  custom_obj = merge_dicts(custom_objects, all_cust_objs)

  return custom_obj