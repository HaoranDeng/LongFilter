import argparse
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from streaming import StreamingDataset, MDSWriter
from transformers import DataCollatorForLanguageModeling, AutoTokenizer
from tqdm import tqdm
from accelerate import Accelerator
import os
import shutil
import threading
import queue
import time

from utils.collator import CustomDataCollator
from utils.save_result import SaveResult
from src.model import LongFilterModel


os.environ.pop("TORCH_USE_CUDA_DSA", None)
os.environ.pop("CUDA_LAUNCH_BLOCKING", None)

# Check hardware and PyTorch environment
print("="*50)
print("Device:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Float32 MatMul Precision:", torch.get_float32_matmul_precision())
print("="*50)


class AsyncWriter:
    """Asynchronous writer that handles data writing in a background thread"""
    
    def __init__(self, out_root, columns, compression=None, queue_size=100):
        self.out_root = out_root
        self.columns = columns
        self.compression = compression
        self.write_queue = queue.Queue(maxsize=queue_size)
        self.writer_thread = None
        self.stop_event = threading.Event()
        self.exception = None
        
    def start(self):
        """Start the background writing thread"""
        self.writer_thread = threading.Thread(target=self._writer_worker)
        self.writer_thread.daemon = True
        self.writer_thread.start()
        
    def _writer_worker(self):
        """Worker function for the background writing thread"""
        try:
            with MDSWriter(out=self.out_root, columns=self.columns, compression=self.compression) as out:
                while not self.stop_event.is_set():
                    try:
                        # Wait for data with timeout to respond to stop signal
                        data = self.write_queue.get(timeout=1.0)
                        if data is None:  # Stop signal
                            break
                        out.write(data)
                        self.write_queue.task_done()
                    except queue.Empty:
                        continue
                        
                # Process remaining data in the queue
                while not self.write_queue.empty():
                    try:
                        data = self.write_queue.get_nowait()
                        if data is not None:
                            out.write(data)
                        self.write_queue.task_done()
                    except queue.Empty:
                        break
                        
        except Exception as e:
            self.exception = e
            
    def write_async(self, data):
        """Write data asynchronously"""
        if self.exception:
            raise self.exception
        self.write_queue.put(data)
        
    def stop(self):
        """Stop the asynchronous writer"""
        # Send stop signal
        self.write_queue.put(None)
        self.stop_event.set()
        
        # Wait for the writing thread to complete
        if self.writer_thread:
            self.writer_thread.join()
            
        # If there's an exception, raise it
        if self.exception:
            raise self.exception
            
    def queue_size(self):
        """Return current queue size"""
        return self.write_queue.qsize()


# Parse command line arguments
parser = argparse.ArgumentParser(description='Test dataset processing')
parser.add_argument('--batch_size', type=int, default=1, help='Batch size for data loading (default: 2)')
parser.add_argument('--input_dataset_path', type=str, required=True, help='Path to input dataset')
parser.add_argument('--output_dataset_path', type=str, required=True, help='Path to output dataset')
parser.add_argument('--model_name', type=str, required=True, help='Model name to use')
parser.add_argument('--sync_every_n_batches', type=int, default=16, help='Synchronize all processes every N batches (default: 16)')
parser.add_argument('--overlap', action='store_true', help='Enable overlap mode in the model (default: False)')
args = parser.parse_args()


# Initialize accelerator first to get rank and world_size
accelerator = Accelerator()
global_rank = accelerator.process_index
batch_size = args.batch_size
sync_every_n_batches = args.sync_every_n_batches
chunk_length = 65536  # Set chunk length for processing
short_length = 4096

model_name = args.model_name
input_dataset_path = args.input_dataset_path
output_dataset_path = args.output_dataset_path

# Initialize tokenizer for decoding
tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Create dataset with sharding for multi-GPU
dataset = StreamingDataset(
    local=input_dataset_path,
    batch_size=1,
    partition_algo='relaxed',  # Optional 'relaxed'
    num_canonical_nodes=accelerator.num_processes,  # Very important
    shuffle_algo='py1e',  # Explicitly specify to avoid warnings
    shuffle_block_size= 128000,  # Or 262144, maintain consistency
    # num_workers=16,
)

dataloader = DataLoader(
    dataset=dataset,
    batch_size=batch_size,  # Use the actual batch_size from args
    shuffle=False,
    num_workers=16,
    pin_memory=torch.cuda.is_available(),
    collate_fn=CustomDataCollator(),
)

model = LongFilterModel(
    model_name=model_name,
    short_length=short_length,
    overlap=args.overlap,
)

# DO NOT prepare dataloader with accelerator when using mosaicml-streaming dataset
# model, dataloader = accelerator.prepare(model, dataloader)
model = accelerator.prepare(model)

columns = {
    'text': 'str',
    'input_ids': 'ndarray',
    'kl_div': 'ndarray',
    'short_lm_loss': 'ndarray',
    'long_lm_loss': 'ndarray',
    # 'delta_loss': 'ndarray',
}

output_file_name = f"shard_gpu{global_rank}"
out_root = os.path.join(output_dataset_path, output_file_name)
# Check if out_root exists and remove it
if os.path.exists(out_root):
    print(f"Removing existing output directory: {out_root}")
    shutil.rmtree(out_root)
    print("Output directory removed successfully.")

print(f"[GPU {global_rank}] begin to process dataset...")
print(f"[GPU {global_rank}] Global rank:", accelerator.process_index)
print(f"[GPU {global_rank}] Sync every {sync_every_n_batches} batches")

# 创建异步写入器
async_writer = AsyncWriter(out_root=out_root, columns=columns, queue_size=200)
async_writer.start()

# Add batch counter
batch_count = 0

try:
    for batch in tqdm(dataloader):
        batch_count += 1

        # Move input data to the same device as the model
        input_ids = batch['input_ids'].to(accelerator.device)
        
        res = model(
            input_ids=input_ids, 
        )
    
        # if accelerator.is_main_process:
        print(f"[GPU {global_rank}] Batch {batch_count}: kl_div: ", res['kl_div'].mean())
        print(f"[GPU {global_rank}] Batch {batch_count}: short_lm_loss: ", res['short_lm_loss'].mean())
        print(f"[GPU {global_rank}] Batch {batch_count}: long_lm_loss: ", res['long_lm_loss'].mean())
        print(f"[GPU {global_rank}] Batch {batch_count}: Write queue size: {async_writer.queue_size()}")

        for i in range(input_ids.size(0)):
            # Decode input_ids to get original text
            original_text = tokenizer.decode(input_ids.cpu().numpy()[i], skip_special_tokens=True)
            
            # Write data asynchronously (won't block model computation)
            data_to_write = {
                'text': original_text,
                'input_ids': input_ids.cpu().numpy()[i],
                'kl_div': res['kl_div'].cpu().float().numpy()[i],
                'short_lm_loss': res['short_lm_loss'].cpu().float().numpy()[i],
                'long_lm_loss': res['long_lm_loss'].cpu().float().numpy()[i],
            }
            async_writer.write_async(data_to_write)
            
        # Synchronize all processes every sync_every_n_batches batches
        if batch_count % sync_every_n_batches == 0:
            print(f"[GPU {global_rank}] Synchronizing all processes at batch {batch_count}")
            accelerator.wait_for_everyone()
            print(f"[GPU {global_rank}] Synchronization completed at batch {batch_count}")

finally:
    # Ensure all data is written
    print(f"[GPU {global_rank}] Stopping async writer and waiting for all data to be written...")
    async_writer.stop()
    print(f"[GPU {global_rank}] All data has been written to disk.")
