import os
import pickle
from tqdm import tqdm
import random
import numpy as np
from datasets import load_dataset
from watermarking.prc import KeyGen, Encode, str_to_bin, bin_to_str

def retrieve_model_keys(model_id, n, message_length=512, fpr=1e-9, prc_t=3, g=None, r=None, noise_rate=None):
    '''
    Warning:
    Need to change pkl files name including variables I want to change (e.g. n, prc_t, ...)
    '''
    keys_path = f'keys/{model_id}.pkl'
    if not os.path.exists(keys_path):  # Generate watermark key for the first time and save it to a file
        (encoding_key_ori, decoding_key_ori) = KeyGen(n, false_positive_rate=fpr, t=prc_t)  # Sample PRC keys
        with open(keys_path, 'wb') as f:  # Save the keys to a file
            pickle.dump((encoding_key_ori, decoding_key_ori), f)
        print(f'Generated PRC keys and stored in file {keys_path}')
        with open(keys_path, 'rb') as f:  # Load the keys from a file
            encoding_key, decoding_key = pickle.load(f)
        assert encoding_key[0].all() == encoding_key_ori[0].all()
    else:  # Or we can just load the keys from a file
        with open(keys_path, 'rb') as f:
            encoding_key, decoding_key = pickle.load(f)
    print(f'Loaded PRC keys from file {keys_path}')
    return encoding_key, decoding_key