import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from typing import Optional
import logging
import time
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_device_info():
	"""Get current device information"""
	if torch.cuda.is_available():
		device_id = torch.cuda.current_device()
		device_name = torch.cuda.get_device_name(device_id)
		global_rank = int(os.environ.get('RANK', 0))
		return f"GPU-{device_id}(global_rank-{global_rank})"
	else:
		return "CPU"

import torch
import gc

def print_gpu_tensors(device=0, limit=30):
	"""
	Print information about all tensors currently alive in GPU memory.

	device: GPU id to inspect
	limit: maximum number of tensors to display (sorted by memory usage)
	"""
	torch.cuda.synchronize(device)
	objs = gc.get_objects()
	tensors = []
	
	for obj in objs:
		try:
			if torch.is_tensor(obj) and obj.is_cuda and obj.device.index == device:
				tensors.append(obj)
			elif hasattr(obj, 'data') and torch.is_tensor(obj.data) and obj.data.is_cuda and obj.data.device.index == device:
				tensors.append(obj.data)
		except:
			pass
	
	# deduplicate
	tensors = list(set(tensors))
	
	# compute sizes
	tensor_info = []
	for t in tensors:
		size_mb = t.numel() * t.element_size() / 1024**2
		tensor_info.append((tuple(t.shape), str(t.dtype), size_mb))
	
	# sort by size
	tensor_info.sort(key=lambda x: x[2], reverse=True)
	
	print(f"=== GPU-{device} Currently alive tensors (top {len(tensor_info)}) ===")
	total_mb = 0
	for shape, dtype, size_mb in tensor_info:
		print(f"Shape: {str(shape):<25}  Dtype: {dtype:<10}  Size: {size_mb:>8.2f} MB")
		total_mb += size_mb
	print(f"=== Total GPU memory used (active tensors): {total_mb:.2f} MB ===\n")


class LongFilterModel(nn.Module):
	"""
	A wrapper class for HuggingFace models focused on loss computation.
	
	Args:
		model_name (str): HuggingFace model name, default 'Qwen/Qwen3-0.6B'
		short_length (int, optional): Length to split sequence into chunks
	"""
	
	def __init__(
		self,
		model_name,
		short_length: Optional[int] = None,
		overlap: bool = True
	):
		super().__init__()
		
		self.model_name = model_name
		self.short_length = short_length
		self.overlap = overlap
		
		# Load model
		device_info = get_device_info()
		logger.info(f"[{device_info}] Loading model {model_name}")
		self.model = self._load_model()
		self.model.eval()        
		logger.info(f"[{device_info}] Model loaded and set to evaluation mode")
	
	def _load_model(self) -> AutoModelForCausalLM:
		"""Load model with default configuration"""
		model = AutoModelForCausalLM.from_pretrained(
			self.model_name,
			trust_remote_code=True,
			torch_dtype=torch.bfloat16,
			attn_implementation="flash_attention_2",
		)
		return model

	
	def compute_cross_entropy_chunked(
		self,
		logits: torch.Tensor,
		target_ids: torch.Tensor,
		num_chunks: int = 4,
		log_progress: bool = True
	) -> torch.Tensor:
		"""
		Compute cross entropy loss in chunks to save GPU memory
		
		Args:
			logits: Model logits (batch_size, seq_len, vocab_size)
			target_ids: Target token ids (batch_size, seq_len)
			num_chunks: Number of chunks to split into, default 4
			log_progress: Whether to log progress information
			
		Returns:
			Cross entropy loss results (batch_size, seq_len)
		"""
		batch_size, seq_len, vocab_size = logits.shape
		chunk_size = seq_len // num_chunks
		ce_results = []
		
		for i in range(num_chunks):
			start_idx = i * chunk_size
			if i == num_chunks - 1:  # Last chunk contains all remaining tokens
				end_idx = seq_len
			else:
				end_idx = (i + 1) * chunk_size
			
			# Compute cross entropy for this chunk
			chunk_logits = logits[:, start_idx:end_idx, :]
			chunk_targets = target_ids[:, start_idx:end_idx]
			
			chunk_loss = F.cross_entropy(
				chunk_logits.view(-1, vocab_size),
				chunk_targets.view(-1),
				reduction='none'
			)
			chunk_loss = chunk_loss.view(chunk_targets.shape)
			ce_results.append(chunk_loss)
		
		# Merge all results
		return torch.cat(ce_results, dim=1)

	def compute_short_logits(
		self,
		input_ids: torch.Tensor,
		short_length: int
	) -> torch.Tensor:
		"""
		Compute short logits with optional overlap processing.
		
		Args:
			input_ids: Input token ids (batch_size, seq_len)
			short_length: Length to split sequence into chunks
			
		Returns:
			Short logits tensor (num_chunks, short_length, vocab_size)
		"""
		device_info = get_device_info()

		# Compute short_logits
		start_time = time.time()
		short_logits = self.model(
			input_ids=input_ids.view(-1, short_length), 
			return_dict=True,
		).logits
		short_logits_time = time.time() - start_time

		logger.info(f"[{device_info}] Short logits computation time: {short_logits_time:.4f} seconds")

		if torch.cuda.is_available():
			torch.cuda.empty_cache()
			allocated_memory = torch.cuda.memory_allocated() / 1024**3  # GB
			reserved_memory = torch.cuda.memory_reserved() / 1024**3   # GB
			logger.info(f"[{device_info}] GPU memory after short_logits - Allocated: {allocated_memory:.2f} GB, Reserved: {reserved_memory:.2f} GB")

		# Handle overlap if enabled
		if self.overlap is True:
			overlap_start_time = time.time()
			half_length = short_length // 2
			short_logits_shifted = self.model(
				input_ids=input_ids[:, half_length : -half_length].reshape(-1, short_length), 
				return_dict=True,
			).logits
			short_logits[1:, :half_length] = short_logits_shifted[:, half_length:]
			del short_logits_shifted
			overlap_time = time.time() - overlap_start_time
			logger.info(f"[{device_info}] Overlap processing time: {overlap_time:.4f} seconds")

		if torch.cuda.is_available():
			gc.collect()
			torch.cuda.empty_cache()
			allocated_memory = torch.cuda.memory_allocated() / 1024**3  # GB
			reserved_memory = torch.cuda.memory_reserved() / 1024**3   # GB
			logger.info(f"[{device_info}] GPU memory after overlap - Allocated: {allocated_memory:.2f} GB, Reserved: {reserved_memory:.2f} GB")

		return short_logits

	def compute_kl_divergence_chunked(
		self,
		long_logits: torch.Tensor,
		short_logits: torch.Tensor,
		num_chunks: int = 4,
		log_progress: bool = True
	) -> torch.Tensor:
		"""
		Compute KL divergence in chunks to save GPU memory
		
		Args:
			long_logits: Log probabilities from long sequence (batch_size, seq_len, vocab_size)
			short_logits: Log probabilities from short sequence (batch_size, seq_len, vocab_size)
			num_chunks: Number of chunks to split into, default 4
			log_progress: Whether to log progress information
			
		Returns:
			KL divergence results (batch_size, seq_len)
		"""
		batch_size, seq_len, vocab_size = long_logits.shape
		chunk_size = seq_len // num_chunks
		kl_results = []
		
		for i in range(num_chunks):
			start_idx = i * chunk_size
			if i == num_chunks - 1:  # Last chunk contains all remaining tokens
				end_idx = seq_len
			else:
				end_idx = (i + 1) * chunk_size
			kl_results.append(
				F.kl_div(
					input=long_logits[:, start_idx:end_idx, :],
					target=short_logits[:, start_idx:end_idx, :],
					log_target=True,
					reduction='none'
				).sum(-1)
			)
		
		# Merge all results
		return torch.cat(kl_results, dim=1)
	
	def forward(
		self, 
		input_ids: torch.Tensor, 
		attention_mask: Optional[torch.Tensor] = None,
		temperature: float = 1.0,
	) -> torch.Tensor:
		"""
		Compute KL divergence between long and short context logits.
		
		Args:
			input_ids (torch.Tensor): Input token ids
			attention_mask (torch.Tensor, optional): Attention mask
			short_length (int, optional): Length to split sequence into chunks
			temperature (float): Temperature parameter for probability smoothing
			
		Returns:
			torch.Tensor: KL divergence per token (batch_size, seq_len)
		"""
		# if self.short_length is not None:
		short_length = self.short_length
		if short_length is None:
			raise ValueError("short_length must be specified for KL divergence computation")

		# If input_ids length is not a multiple of short_length, truncate to the nearest multiple
		seq_len = input_ids.shape[-1]
		if seq_len % short_length != 0:
			truncated_len = (seq_len // short_length) * short_length
			if truncated_len > 65536:
				truncated_len = 65536
			input_ids = input_ids[..., :truncated_len]

		# Ensure input_ids is correct data type
		input_ids = input_ids.contiguous()

		with torch.no_grad():
			device_info = get_device_info()
			
			# Compute short_logits using the dedicated method
			short_logits = self.compute_short_logits(input_ids, short_length)

			# Compute long_logits
			long_start_time = time.time()
			long_logits = self.model(
				input_ids=input_ids, 
				return_dict=True
			).logits
			long_logits_time = time.time() - long_start_time
			logger.info(f"[{device_info}] Long logits computation time: {long_logits_time:.4f} seconds")
				
			# Compute cross entropy loss using chunked method
			cross_entropy_start_time = time.time()
			short_logits = short_logits.view(long_logits.shape)

			if torch.cuda.is_available():
				gc.collect()
				torch.cuda.empty_cache()
				allocated_memory = torch.cuda.memory_allocated() / 1024**3  # GB
				reserved_memory = torch.cuda.memory_reserved() / 1024**3   # GB
				print(f"[{device_info}] GPU memory before LM loss - Allocated: {allocated_memory:.2f} GB, Reserved: {reserved_memory:.2f} GB")


			short_lm_loss = self.compute_cross_entropy_chunked(
				logits=short_logits[..., :-1, :],
				target_ids=input_ids[..., 1:],
				num_chunks=8,  # Can be adjusted based on memory availability
				log_progress=False
			)

			long_lm_loss = self.compute_cross_entropy_chunked(
				logits=long_logits[..., :-1, :],
				target_ids=input_ids[..., 1:],
				num_chunks=8,  # Can be adjusted based on memory availability
				log_progress=False
			)

			cross_entropy_time = time.time() - cross_entropy_start_time
			logger.info(f"[{device_info}] Cross entropy computation time: {cross_entropy_time:.4f} seconds")

			# Compute softmax
			softmax_start_time = time.time()
			torch.log_softmax(short_logits, dim=-1, out=short_logits)
			torch.log_softmax(long_logits, dim=-1, out=long_logits)
			softmax_time = time.time() - softmax_start_time
			logger.info(f"[{device_info}] Softmax computation time: {softmax_time:.4f} seconds")
			
			# Log GPU memory and clear cache
			if torch.cuda.is_available():
				gc.collect()
				torch.cuda.empty_cache()
				allocated_memory = torch.cuda.memory_allocated() / 1024**3  # GB
				reserved_memory = torch.cuda.memory_reserved() / 1024**3   # GB
				logger.info(f"[{device_info}] GPU memory after softmax - Allocated: {allocated_memory:.2f} GB, Reserved: {reserved_memory:.2f} GB")

			# Compute KL divergence using chunked function
			kl_start_time = time.time()
			kl_per_token = self.compute_kl_divergence_chunked(
				long_logits=long_logits,
				short_logits=short_logits,
				num_chunks=8,  # Can be adjusted based on memory availability
				log_progress=False
			)
			
			kl_computation_time = time.time() - kl_start_time
			logger.info(f"[{device_info}] KL divergence computation time: {kl_computation_time:.4f} seconds")
			
			# Compute total time (note: short_logits computation time is already logged in compute_short_logits)
			total_time = long_logits_time + cross_entropy_time + softmax_time + kl_computation_time
			logger.info(f"[{device_info}] Total forward pass time (excluding short_logits): {total_time:.4f} seconds")
			
			# Final GPU memory state
			if torch.cuda.is_available():
				allocated_memory = torch.cuda.memory_allocated() / 1024**3  # GB
				reserved_memory = torch.cuda.memory_reserved() / 1024**3   # GB
				logger.info(f"[{device_info}] Final GPU memory - Allocated: {allocated_memory:.2f} GB, Reserved: {reserved_memory:.2f} GB")
				# print(torch.cuda.memory_summary())

		return {
			"kl_div": kl_per_token,
			"short_lm_loss": short_lm_loss,
			"long_lm_loss": long_lm_loss,
			# "delta_loss": short_lm_loss-long_lm_loss,  # Loss difference per token
		}