from dataclasses import dataclass
from typing import Any, Optional, Union
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.special import binom, lambertw
from ldpc import BpDecoder
import sys
import galois
import os
import pickle
import torch.nn.functional as F
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.tokenizer import get_tokenizer

class WatermarkScheme:
    def __init__(
            self, 
            model_id, 
            max_token_bits, 
            sampling_params: SamplingParams,
        ):
        self.model_id = model_id
        self.max_token_bits = max_token_bits
        self.n_multiplier = sampling_params.prc_n_multiplier
        self.message_length = sampling_params.prc_message_length
        self.max_tokens = sampling_params.max_tokens
        self.fpr = sampling_params.prc_fpr
        self.t = sampling_params.prc_t
        self.g = sampling_params.prc_g
        self.r = sampling_params.prc_r
        self.noise_rate = sampling_params.prc_noise_rate

        ### setup watermarking scheme ###
        self.prc_enckey, self.prc_deckey, self.prc_a = WatermarkSetup(
            n = self.n_multiplier * self.max_token_bits,
            model_id = self.model_id,
            message_length = self.message_length * self.max_token_bits,
            max_txt_len = self.max_tokens * self.max_token_bits,
            false_positive_rate = self.fpr,
            t = self.t,
            g = self.g,
            r = self.r,
            noise_rate = self.noise_rate,
        )
        self.prc_codewords: dict[int, torch.Tensor] = {}    # seq_group_id -> codeword
        self.prc_history: dict[int, list[torch.Tensor]] = {}    # seq_group_id -> list of bits generated so far

    def generate_new_codeword(self, seq_id, block_id):
        self.prc_codewords[seq_id] = CodewordGen(self.prc_enckey) ^ self.prc_a[block_id]
        if seq_id not in self.prc_history:
            self.prc_history[seq_id] = []
        self.prc_history[seq_id].append(self.prc_codewords[seq_id])

GF = galois.GF(2)

def apply_channel_probs(x, channel_probs):
    e = GF(np.random.binomial(1, channel_probs))
    return x + e

### Given a GF(2) matrix, do row elimination and return the first k rows of A that form an invertible matrix
def boolean_row_reduce(A, print_progress=False):
    n, k = A.shape
    A_rr = A.copy()
    perm = np.arange(n)
    for j in range(k):
        idxs = j + np.nonzero(A_rr[j:, j])[0]
        if idxs.size == 0:
            print("The given matrix is not invertible")
            return None
        A_rr[[j, idxs[0]]] = A_rr[[idxs[0], j]]  # For matrices you have to swap them this way
        (perm[j], perm[idxs[0]]) = (perm[idxs[0]], perm[j])  # Weirdly, this is MUCH faster if you swap this way instead of using perm[[i,j]]=perm[[j,i]]
        A_rr[idxs[1:]] += A_rr[j]
        if print_progress and (j%5==0 or j+1==k):
            sys.stdout.write(f'\rDecoding progress: {j + 1} / {k}')
            sys.stdout.flush()
    if print_progress: print()
    return perm[:k]


def str_to_bin(string):
    bin_str = ''.join(format(i, '08b') for i in bytearray(string, encoding ='utf-8'))
    return [int(b) for b in bin_str]

def bin_to_str(bin_list):
    bin_str = ''.join(map(str, bin_list))
    byte_array = bytearray(int(bin_str[i:i+8], 2) for i in range(0, len(bin_str), 8) if bin_str[i:i+8]!='00000000')
    return byte_array.decode('utf-8')

def tok_to_bin(
    token: int, 
    vocab_size: int = None,
    pad_to_bits: int = None,
    as_numpy: bool = False
) -> Union[str, np.ndarray]:
    """
    Convert token IDs to binary string representations.
    
    Args:
        token_ids: List of token IDs to convert
        vocab_size: Size of vocabulary to determine bit width (default: None, will use power of 2)
        pad_to_bits: Pad all binary strings to this fixed width (default: None)
        as_numpy: Return numpy array of 0/1 ints instead of string (default: False)
        
    Returns:
        Binary string (or numpy array if as_numpy=True)
    """
    
    if vocab_size is None:
        max_token = max(token_ids)
        bit_width = max(8, (max_token).bit_length())
        bit_width = 2 ** (bit_width - 1).bit_length()
    else:
        bit_width = (vocab_size - 1).bit_length()
    
    if pad_to_bits is not None:
        bit_width = pad_to_bits
        
    binary_string = format(token, f'0{bit_width}b')
    
    # Convert to numpy array if requested
    if as_numpy:
        binary_array = [int(bit) for bit in binary_string].to_numpy()
        return binary_array
    
    return binary_string

def bin_to_tok(
        binary: Union[str, np.ndarray]
    ) -> int:
    """
    Convert a binary string or binary array back to a token ID.
    
    Args:
        binary: Binary representation as string, list of 0/1, or numpy array
        as_int: Return as integer (True) or list of digits (False)
        
    Returns:
        Token ID as integer (if as_int=True) or list of digits (if as_int=False)
    """

    if isinstance(binary, (list, np.ndarray, torch.Tensor)):
        if isinstance(binary, torch.Tensor):
            binary = binary.cpu().numpy()
        binary = ''.join(str(int(bit)) for bit in binary)
    
    return int(binary, 2)

def tokenized_to_bits(tokenized_x: torch.Tensor, token_bits: int) -> torch.Tensor:
    """Convert a batch of tokenized sequences to their bit representations."""

    *rest, seq_len = tokenized_x.shape
    bit_len = seq_len * token_bits

    # Expand tokens to bits using broadcasting and bitwise operations
    shifts = torch.arange(token_bits - 1, -1, -1, device=tokenized_x.device)
    bits = ((tokenized_x.unsqueeze(-1) >> shifts) & 1).reshape((*rest, bit_len)).to(torch.int8)

    return bits

def bits_to_signed(x: torch.Tensor):
    return (2 * x - 1)

def decoding_key_to_bitwise(
    token_bits: int,
    generator_matrix,
    parity_check_matrix,
    one_time_pad,
    false_positive_rate_key,
    noise_rate,
    test_tokens,
    g,
    max_bp_iter_key,
    t,
):
    gm_bit = tokenized_to_bits(torch.tensor(generator_matrix, dtype=torch.long), token_bits)
    otp_bit = tokenized_to_bits(torch.tensor(one_time_pad, dtype=torch.long), token_bits)
    fpr_key_bit = false_positive_rate_key
    noise_rate_bit = noise_rate / token_bits
    test_tokens_bit = tokenized_to_bits(torch.tensor(test_tokens, dtype=torch.long), token_bits)
    g_bit = g * token_bits
    max_bp_iter_key_bit = max_bp_iter_key
    t_bit = t * token_bits
    return (gm_bit, parity_check_matrix, otp_bit, fpr_key_bit, noise_rate_bit, test_tokens_bit, g_bit, max_bp_iter_key_bit, t_bit)

def token_probs_to_binary_probs(thres_bit, lbounds: torch.Tensor, ubounds: torch.Tensor, probs: torch.Tensor):

    vocab_size = probs.shape[1]

    col_idx = torch.arange(vocab_size, device=probs.device).unsqueeze(0)

    mask_den = (col_idx >= lbounds) & (col_idx < ubounds)
    mask_num = mask_den & ((col_idx & thres_bit) > 0)

    num = torch.sum(probs * mask_num, 1)
    den = torch.sum(probs * mask_den, 1)

    mask_div = den > 0
    bin_probs = torch.zeros_like(num, device=probs.device)
    bin_probs[mask_div] = num[mask_div] / den[mask_div]

    return bin_probs

def update_sampling_range(thres_bit, lbounds, ubounds, sampled_bits):
    lmask = sampled_bits == 1
    umask = ~lmask
    lbounds[lmask] = torch.maximum(lbounds[lmask], lbounds[lmask]+thres_bit)
    ubounds[umask] = torch.minimum(ubounds[umask], lbounds[umask]+thres_bit)
    return lbounds, ubounds

### Key generation algorithm.
## Inputs:
# n - block length (i.e., length of PRC codeword).
# message_length - length of messages you want to encode
# false_positive_rate - the false positive rate you're willing to tolerate
# t - sparsity of parity checks. larger values help pseudorandomness
# g - dimension of random code used. larger values help pseudorandomness
# r - number of parity checks used. smaller values help pseudorandomness
# noise_rate - amount of noise for Encode to add to codewords. larger values help pseudorandomness
def KeyGen(n, message_length=512, false_positive_rate=1e-9, t=3, g=None, r=None, noise_rate=None):
    # Set basic scheme parameters
    num_test_bits = int(np.ceil(np.log2(1 / false_positive_rate)))
    secpar = int(np.log2(binom(n, t)))
    if g is None: g = secpar
    # if noise_rate is None: noise_rate = np.exp(lambertw(-np.log(2) / secpar, -1)).real
    # if noise_rate is None: noise_rate = 1 - 2**(-(secpar - 3*np.log2(g))/g**2)
    if noise_rate is None: noise_rate = 1 - 2 ** (-secpar / g ** 2)
    k = message_length + g + num_test_bits
    if r is None: r = n - k - secpar

    # Sample n by k generator matrix (all but the first n-r of these will be over-written)
    generator_matrix = GF.Random((n, k))

    # Sample scipy.sparse parity-check matrix together with the last n-r rows of the generator matrix
    row_indices = []
    col_indices = []
    data = []
    for row in range(r):
        chosen_indices = np.random.choice(n - r + row, t - 1, replace=False)
        chosen_indices = np.append(chosen_indices, n - r + row)
        row_indices.extend([row] * t)
        col_indices.extend(chosen_indices)
        data.extend([1] * t)
        generator_matrix[n - r + row] = generator_matrix[chosen_indices[:-1]].sum(axis=0)
    parity_check_matrix = csr_matrix((data, (row_indices, col_indices)))

    # Compute scheme parameters
    max_bp_iter = int(np.log(n) / np.log(t))

    # Sample one-time pad and test bits
    one_time_pad = GF.Random(n)
    test_bits = GF.Random(num_test_bits)

    # Permute bits
    permutation = np.random.permutation(n)
    generator_matrix = generator_matrix[permutation]
    one_time_pad = one_time_pad[permutation]
    parity_check_matrix = parity_check_matrix[:, permutation]

    encoding_key = (generator_matrix, one_time_pad, test_bits, g, noise_rate)
    decoding_key = (generator_matrix, parity_check_matrix, one_time_pad, false_positive_rate, noise_rate, test_bits, g, max_bp_iter, t)

    return encoding_key, decoding_key


def WatermarkSetup(n, model_id, message_length=32, max_txt_len=1024, false_positive_rate=1e-9, t=3, g=None, r=None, noise_rate=None):
    # Set up the watermarking scheme with the given keys.
    model_id = model_id.replace("/", "::")
    fpr = str(false_positive_rate).replace('.', 'd')
    keys_path = f'vllm/model_executor/watermarking/keys/long_bits/{model_id}--params-n{n}-msglen{message_length}-txtlen{max_txt_len}-fpr{fpr}-t{t}-g{g if g is not None else ""}-r{r if r is not None else ""}-noise{noise_rate if noise_rate is not None else ""}.pkl'
    if not os.path.exists(keys_path):  # Generate watermark key for the first time and save it to a file
        encoding_key_ori, decoding_key_ori = KeyGen(n, message_length, false_positive_rate, t, g, r, noise_rate)  # Sample PRC keys
        n_blocks = int(np.ceil(max_txt_len / n))
        a_matrix = torch.from_numpy(np.array([np.random.randint(0, 2, size=n) for _ in range(n_blocks)]))
        with open(keys_path, 'wb') as f:  # Save the keys to a file
            pickle.dump((encoding_key_ori, decoding_key_ori, a_matrix), f)
        print(f'Generated PRC keys and stored in file {keys_path}')
        with open(keys_path, 'rb') as f:  # Load the keys from a file
            encoding_key, decoding_key, a_matrix = pickle.load(f)
        assert encoding_key[0].all() == encoding_key_ori[0].all()
    else:  # Or we can just load the keys from a file
        with open(keys_path, 'rb') as f:
            encoding_key, decoding_key, a_matrix = pickle.load(f)
    print(f'Loaded PRC keys from file {keys_path}')

    return (encoding_key, decoding_key, a_matrix)


### Encoding algorithm
## Inputs:
# encoding_key - Encoding key output by KeyGen.
# message - Message to encode, as an array of k bits. If none is provided a random message is used.
def Encode(encoding_key, message=None):
    generator_matrix, one_time_pad, test_bits, g, noise_rate = encoding_key
    n, k = generator_matrix.shape

    if message is None:
        payload = np.concatenate((test_bits, GF.Random(k - len(test_bits))))
    else:
        assert len(message) <= k-len(test_bits)-g, "Message is too long"
        payload = np.concatenate((test_bits, GF.Random(g), GF(message), GF.Zeros(k-len(test_bits)-g-len(message))))

    error = GF(np.random.binomial(1, noise_rate, n))

    return 1 - 2 * torch.tensor(payload @ generator_matrix.T + one_time_pad + error, dtype=float)


def CodewordGen(encoding_key, message=None):
    encoding_result = Encode(encoding_key, message)
    processed_codeword = torch.where(encoding_result == -1, 0, encoding_result).to(dtype=int)
    return processed_codeword

### Detector
## Inputs:
# decoding_key - Decoding key output by KeyGen.
# posteriors - The posterior expectations of sign(z) as a torch.tensor.
## Returns:
# True/False - Detection result.
def Detect(decoding_key, posteriors, false_positive_rate=None):
    generator_matrix, parity_check_matrix, one_time_pad, false_positive_rate_key, noise_rate, test_bits, g, max_bp_iter, t = decoding_key
    if false_positive_rate is not None:
        fpr = false_positive_rate
    else:
        fpr = false_positive_rate_key

    posteriors = (1 - 2 * noise_rate) * (1 - 2 * np.array(one_time_pad, dtype=float)) * posteriors.numpy(force=True)

    r = parity_check_matrix.shape[0]
    Pi = np.prod(posteriors[parity_check_matrix.indices.reshape(r, t)], axis=1)
    log_plus = np.log((1 + Pi) / 2)
    log_minus = np.log((1 - Pi) / 2)
    log_prod = log_plus + log_minus

    const = 0.5 * np.sum(np.power(log_plus, 2) + np.power(log_minus, 2) - 0.5 * np.power(log_prod, 2))
    threshold = np.sqrt(2 * const * np.log(1 / fpr)) + 0.5 * log_prod.sum()

    return log_plus.sum() >= threshold


### Decoder
## Inputs:
# decoding_key - Decoding key output by KeyGen.
# posteriors - The posterior expectations of sign(z) as a torch.tensor.
## Returns:
# recovered_message - The recovered message. If the test bits are incorrect, outputs None.
def Decode(decoding_key, posteriors, print_progress=False, max_bp_iter=None):
    generator_matrix, parity_check_matrix, one_time_pad, false_positive_rate_key, noise_rate, test_bits, g, max_bp_iter_key, t = decoding_key
    if max_bp_iter is None:
        max_bp_iter = max_bp_iter_key

    posteriors = (1 - 2 * noise_rate) * (1 - 2 * np.array(one_time_pad, dtype=float)) * posteriors.numpy(force=True)
    channel_probs = (1 - np.abs(posteriors)) / 2
    x_recovered = (1 - np.sign(posteriors)) // 2

    # Apply the belief-propagation decoder.
    if print_progress:
        print("Running belief propagation...")
    bpd = BpDecoder(parity_check_matrix, channel_probs=channel_probs, max_iter=max_bp_iter, bp_method="product_sum")
    x_decoded = bpd.decode(x_recovered)

    # Compute a confidence score.
    bpd_probs = 1 / (1 + np.exp(bpd.log_prob_ratios))
    confidences = 2 * np.abs(0.5 - bpd_probs)

    # Order codeword bits by confidence.
    confidence_order = np.argsort(-confidences)
    ordered_generator_matrix = generator_matrix[confidence_order]
    ordered_x_decoded = x_decoded[confidence_order]

    # Find the first (according to the confidence order) linearly independent set of rows of the generator matrix.
    top_invertible_rows = boolean_row_reduce(ordered_generator_matrix, print_progress=print_progress)
    if top_invertible_rows is None:
        return None

    # Solve the system.
    if print_progress:
        print("Solving linear system...")
    if ordered_x_decoded.dtype != int:
        ordered_x_decoded = ordered_x_decoded.astype(int)
    recovered_string = np.linalg.solve(ordered_generator_matrix[top_invertible_rows], GF(ordered_x_decoded[top_invertible_rows]))

    if not (recovered_string[:len(test_bits)] == test_bits).all():
        return None
    return np.array(recovered_string[len(test_bits) + g:])


def WatDetect(
    decoding_key: tuple[Any], 
    a_matrix: torch.Tensor, 
    text: torch.Tensor, 
    token_bits: int,
    max_txt_len: int = 1024,
    max_bp_iter: Optional[int] = None
):
    # bitwise_dec_key = decoding_key_to_bitwise(*decoding_key)
    text = torch.tensor(text)
    txt_len = text.shape[0]    # [45, 512, 2, 2980, 5, ...]
    n = a_matrix.shape[1] // token_bits   # block_size = block_size_multiplier * token_bits
    n_blocks = max_txt_len // n
    for i in range(txt_len):
        padded_text = torch.zeros((n,)).long()
        for j in range(i+1, min(i + n, txt_len+1)):
            padded_text[j-i-1] = text[j-1]
            for k in range(n_blocks):
                xor_result = tokenized_to_bits(padded_text, token_bits) ^ a_matrix[k] # tokenized: 425 bit: [1,0,1,0,..]
                xor_result_processed = bits_to_signed(xor_result)
                decoded = Decode(decoding_key, xor_result_processed, print_progress=False, max_bp_iter=max_bp_iter)
                if decoded is not None:
                    return True
    return False



### Model recognition
## Inputs:
# keys_folder - The folder where all the models' keys are stored.
# text - The tokens corresponding to the text of which model is to be detected.
## Returns:
# detected_model - The model that produced the message. If no model can be recognised, outputs None; if multiple models are detected, outputs a warning and returns one of them.
def DetectModel(keys_folder, text, max_txt_len=1024, max_bp_iter=None):
    detected_model = None
    for filename in os.listdir(keys_folder):
        if filename.endswith('.pkl'):
            model_id = filename.split('--params')[0]
            model_id = model_id.replace("::", "/")
            model_tokenizer = get_tokenizer(model_id)  # Replace with appropriate model tokenizer
            tokenized_text = model_tokenizer.encode(text)
            vocab_size = model_tokenizer.vocab_size
            bit_width = (vocab_size - 1).bit_length()
            bit_text = torch.tensor([int(i) for token in tokenized_text for i in format(token, f'0{bit_width}b')])
            with open(os.path.join(keys_folder, filename), 'rb') as f:
                _, decoding_key, a_matrix = pickle.load(f)
            print(f'Checking model {model_id}...')
            if WatDetect(decoding_key, a_matrix, tokenized_text, bit_width, max_txt_len, max_bp_iter):
                if detected_model is not None:
                    print(f"Warning: multiple models detected: {detected_model} and {model_id}")
                detected_model = model_id
    return detected_model