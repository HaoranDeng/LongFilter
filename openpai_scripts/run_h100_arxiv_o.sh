set -e

# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=ALL
# export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576
# Temporarily increase timeout for easier reproduction:
export NCCL_TIMEOUT=3000

export MASTER_ADDR=${PAI_HOST_IP_worker_0}
export MASTER_PORT=${PAI_PORT_LIST_worker_0_http}
export GPUS_PER_NODE=8
export NUM_NODES=${PAI_TASK_ROLE_TASK_COUNT_worker}
export NODE_RANK=${PAI_CURRENT_TASK_ROLE_CURRENT_TASK_INDEX}
export TOTAL_PROCESSES=$((NUM_NODES * GPUS_PER_NODE))
# for mosaic-streaming datasets
export WORLD_SIZE=$TOTAL_PROCESSES # WORLD_SIZE: Total number of processes to be launched across all nodes.
export LOCAL_WORLD_SIZE=$GPUS_PER_NODE # LOCAL_WORLD_SIZE: Number of processes to be launched on each node.
export RANK=$((NODE_RANK * GPUS_PER_NODE)) # RANK: Global ID of the current process, ranging from 0 to WORLD_SIZE - 1.
# MASTER_ADDR: Hostname of the node where process 0 is located.
# MASTER_PORT: Port number used by process 0 for communication.


echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "GPUS_PER_NODE: $GPUS_PER_NODE"
echo "NUM_NODES: $NUM_NODES"
echo "NODE_RANK: $NODE_RANK"
echo "TOTAL_PROCESSES: $TOTAL_PROCESSES"


input_dataset_path="/mnt/blob-pretraining-hptraining/long_corpus/packed/SlimPajama_RedPajamaArXiv_Llama-3.1-8B_64k"
output_dataset_path="/mnt/blob-pretraining-hptraining/long_corpus/scored/SlimPajama_RedPajamaArXiv_Llama-3.1-8B_64k_scored_o"


# Use accelerate launch parameters directly
accelerate launch \
  --multi_gpu \
  --num_machines $NUM_NODES \
  --num_processes $TOTAL_PROCESSES \
  --machine_rank $NODE_RANK \
  --main_process_ip $MASTER_ADDR \
  --main_process_port $MASTER_PORT \
  --dynamo_backend no \
  test_dataset.py \
  --batch_size 1 \
  --model_name "meta-llama/Meta-Llama-3.1-8B" \
  --input_dataset_path $input_dataset_path \
  --output_dataset_path $output_dataset_path \
  --overlap