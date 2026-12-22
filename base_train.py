import argparse
import json
import time
import math
from dataclasses import asdict
import numpy as np

# PyTorch libraries
import torch
from torch import nn

# Distributed training libraries
import os
import torch.distributed as dist
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

# Import the GPTConfig dataclass
from nanollm.model_args import GPTConfig
# Import the GPT model class
from nanollm.model import GPT


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain nanoLLM with MLA")
    parser.add_argument("--log-dir", type=str, default="logs", help="Directory for logs, metrics, and checkpoints")
    parser.add_argument("--log-file", type=str, default=None, help="Path to training log file (default: <log_dir>/training_log.txt)")
    parser.add_argument("--max-steps", type=int, default=1668 * 4, help="Total training steps (default: 6672)")
    parser.add_argument("--warmup-iters", type=int, default=50, help="Linear warmup steps")
    parser.add_argument("--val-every", type=int, default=250, help="Run validation every N steps (0 disables periodic validation)")
    parser.add_argument("--val-steps", type=int, default=10, help="Number of validation batches per eval")
    parser.add_argument("--ckpt-every", type=int, default=5000, help="Save periodic checkpoint every N steps (0 disables intermediate checkpoints)")
    parser.add_argument("--save-final-ckpt", action=argparse.BooleanOptionalAction, default=True, help="Save checkpoint on final step")
    parser.add_argument("--batch-size", type=int, default=64, help="Micro batch size per GPU")
    parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length")
    parser.add_argument("--total-batch-size", type=int, default=524288, help="Global batch size in tokens")
    parser.add_argument("--max-lr", type=float, default=6e-4, help="Peak learning rate")
    parser.add_argument("--min-lr", type=float, default=6e-5, help="Minimum learning rate")
    parser.add_argument("--peak-tflops", type=float, default=1307.4, help="Per-GPU BF16 dense peak TFLOP/s for MFU calculation")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    parser.add_argument("--no-compile", action="store_true", default=False, help="Skip torch.compile")
    return parser.parse_args()


args = parse_args()

ddp = int(os.environ.get('RANK', -1)) != -1
if ddp:
    assert torch.cuda.is_available(), "Distributed training requires CUDA"
    init_process_group(backend='nccl')
    ddp_rank = int(os.environ.get('RANK', -1))
    ddp_local_rank = int(os.environ.get('LOCAL_RANK', -1))
    ddp_world_size = int(os.environ.get('WORLD_SIZE', -1))
    device = torch.device(f'cuda:{ddp_local_rank}')
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    if master_process:
        print(f"Running DDP on AMD ROCm (HIP {torch.version.hip}) across {ddp_world_size} GPUs: {torch.cuda.get_device_name(0)}") 
else:
    # Non DDP run, on a single GPU or CPU
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    # Device configuration
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if master_process:
            if torch.version.hip is not None:
                print(f"Running on AMD ROCm (HIP {torch.version.hip}): {torch.cuda.get_device_name(0)}")
            else:
                print(f"Running on NVIDIA CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Running on CPU")

def load_tokens(filename):
    npt = np.load(filename)
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt

# DataLoader
class DataLoaderLite:
    def __init__(self, batch_size, seq_len, device, process_rank=0, world_size=1, split='train'):
        self.B = batch_size
        self.T = seq_len
        self.device = device
        self.process_rank = process_rank
        self.world_size = world_size
        assert split in {'train', 'val'}, "split must be either 'train' or 'val'"
        self.split = split

        # get the shard filenames
        data_root = 'climbmix_small/tokens/'
        shards = os.listdir(data_root)
        shards = [s for s in shards if self.split in s]
        shards.sort() # sort the shards to ensure consistent ordering
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards

        assert len(self.shards) > 0, f"No shards found for split {self.split} in {data_root}"
        if master_process:
            print(f"Found {len(self.shards)} shards for split {self.split}")

        # reset state for the DataLoader
        self.reset()

    def reset(self):
        self.current_shard_idx = 0
        self.tokens = load_tokens(self.shards[self.current_shard_idx]) # load the first shard
        self.current_position = self.B * self.T * self.process_rank # each process starts at a different position in the dataset

    def next_batch(self):
        buf = self.tokens[self.current_position:self.current_position + self.B * self.T + 1]
        x = buf[:-1].view(self.B, self.T).to(self.device) # [B, T]
        y = buf[1:].view(self.B, self.T).to(self.device) # [B, T]

        self.current_position += self.B * self.T * self.world_size # move to the next position for this process

        # if we have reached the end of the current shard, load the next shard
        if self.current_position + (self.B * self.T * self.world_size + 1) > len(self.tokens):
            self.current_shard_idx = (self.current_shard_idx + 1) % len(self.shards) # wrap around to the first shard if we reach the end
            self.tokens = load_tokens(self.shards[self.current_shard_idx])
            self.current_position = self.B * self.T * self.process_rank

        return x, y

# ---------------------------------------------------------------------------------------------------------------------------------------
# Training loop

torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)

# Cosine Annealing Learning Rate Scheduler
max_lr = args.max_lr
min_lr = args.min_lr
warmup_iters = args.warmup_iters
max_steps = args.max_steps

assert max_steps > 0, "max_steps must be positive"
assert args.val_steps > 0, "val_steps must be positive"
assert args.peak_tflops > 0, "peak_tflops must be positive"

def get_lr(it):
    # 1. Linear warmup for the first warmup_iters steps
    if warmup_iters > 0 and it < warmup_iters:
        return max_lr * (it + 1) / warmup_iters
    # 2. If iter > lr_decay_iters or max_steps <= warmup_iters, then return min_lr
    if it > max_steps or max_steps <= warmup_iters:
        return min_lr
    # 3. Cosine annealing from max_lr to min_lr
    decay_ratio = (it - warmup_iters) / (max_steps - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges from 1 to 0
    return min_lr + coeff * (max_lr - min_lr)

total_batch_size = args.total_batch_size # default: 2**19, ~0.5M, in number of tokens
B = args.batch_size # micro batch size
T = args.seq_len # sequence length
assert B > 0 and T > 0, "batch_size and seq_len must be positive"
assert total_batch_size % (B * T * ddp_world_size) == 0, f"total_batch_size must be divisible by B * T * ddp_world_size"
grad_accum_steps = total_batch_size // (B * T * ddp_world_size) # each GPU will process B * T tokens, and there are ddp_world_size GPUs.

if master_process:
    print(f"Total desired batch size: {total_batch_size}")
    print(f"==> Calculated gradient accumulation steps: {grad_accum_steps} (micro batch size: {B}, sequence length: {T}, number of GPUs: {ddp_world_size})")


train_loader = DataLoaderLite(batch_size=B, seq_len=T, device=device, process_rank=ddp_rank, world_size=ddp_world_size, split='train')
val_loader = DataLoaderLite(batch_size=B, seq_len=T, device=device, process_rank=ddp_rank, world_size=ddp_world_size, split='val')

# Using TensorFloat32 (TF32)
torch.set_float32_matmul_precision('high')

# Create Model
model = GPT(GPTConfig(vocab_size=50304, max_seq_len=max(1024, T)))
model.to(device)
if not args.no_compile:
    model = torch.compile(model)
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

raw_model = model.module if ddp else model

# Get the number of parameters and FLOPs per token
nparams, num_flops_per_token = raw_model.model_args.get_nparams_and_flops(raw_model, T)

if master_process:
    print(f"Number of parameters: {nparams}")
    print(f"Number of FLOPs per token: {num_flops_per_token}")

# Optimizer
optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=min_lr, device=device)

# Create a log directory for saving checkpoints and logs
log_dir = args.log_dir
log_file = args.log_file if args.log_file is not None else os.path.join(log_dir, 'training_log.txt')
metrics_file = os.path.join(log_dir, 'metrics.jsonl')
run_config_file = os.path.join(log_dir, 'run_config.json')
if master_process:
    os.makedirs(log_dir, exist_ok=True)
    log_parent = os.path.dirname(log_file)
    if log_parent:
        os.makedirs(log_parent, exist_ok=True)
    with open(log_file, 'w') as f:
        pass # just create an empty log file
    with open(metrics_file, 'w') as f:
        pass
    run_config = {
        'model_args': asdict(raw_model.model_args),
        'nparams': int(nparams),
        'flops_per_token': int(num_flops_per_token),
        'cli_args': vars(args),
        'ddp': ddp,
        'ddp_world_size': ddp_world_size,
        'grad_accum_steps': grad_accum_steps,
        'tokens_per_step': int(B * T * grad_accum_steps * ddp_world_size),
        'torch_version': torch.__version__,
        'hip_version': getattr(torch.version, 'hip', None),
        'cuda_version': getattr(torch.version, 'cuda', None),
        'device_type': device.type,
        'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    }
    with open(run_config_file, 'w') as f:
        json.dump(run_config, f, indent=2)


train_start_time = time.time()
for iter in range(max_steps):
    # Training step
    model.train()
    t0 = time.time()
    last_step = iter == max_steps - 1
    optimizer.zero_grad()
    loss_accum = 0.0
    # Doing gradient accumulation across grad_accum_steps micro batches
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch()
        if ddp:
            model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1) # only sync gradients on the last micro step
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits, loss = model(x, y)
        loss = loss / grad_accum_steps # Normalize the loss because it is accumulated
        loss_accum += loss.detach()
        loss.backward()

    if ddp:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG) # average the loss across all GPUs

    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    # Determine and set the learning rate for this iteration
    lr = get_lr(iter)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()
    elapsed_step_s = max(t1 - t0, 1e-12)
    dt = (t1 - t0) * 1000  # milliseconds

    tokens_processed = train_loader.B * train_loader.T * grad_accum_steps * ddp_world_size
    tokens_per_second = tokens_processed / elapsed_step_s
    achieved_tflops = (num_flops_per_token * tokens_per_second) / 1e12
    mfu_pct = 100.0 * achieved_tflops / (ddp_world_size * args.peak_tflops)

    # Measure peak VRAM across all ranks before entering master_process guard
    local_vram_gib = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == 'cuda' else 0.0
    if ddp:
        vram_tensor = torch.tensor(local_vram_gib, device=device, dtype=torch.float64)
        dist.all_reduce(vram_tensor, op=dist.ReduceOp.MAX)
        max_vram_gib = vram_tensor.item()
    else:
        max_vram_gib = local_vram_gib

    if master_process:
        with open(metrics_file, 'a') as f:
            f.write(json.dumps({
                'event': 'train',
                'step': iter,
                'tokens_seen': (iter + 1) * tokens_processed,
                'elapsed_sec': t1 - train_start_time,
                'loss': loss_accum.item(),
                'norm': norm.item(),
                'dt_ms': dt,
                'tokens_per_sec': tokens_per_second,
                'lr': lr,
                'achieved_tflops': achieved_tflops,
                'mfu_pct': mfu_pct,
                'max_vram_gib': max_vram_gib,
            }) + '\n')

    if master_process and (iter < 10 or iter % 10 == 0 or last_step):
        with open(log_file, 'a') as f:
            f.write(
                f"Step {iter}| Loss: {loss_accum.item():.6f}| Norm: {norm.item():.4f}| Time: {dt:.2f} ms| "
                f"Tokens/sec: {tokens_per_second:.2f}| LR: {lr:.6e}| Achieved TFLOPs: {achieved_tflops:.2f}| "
                f"MFU: {mfu_pct:.2f}%| MaxVRAM: {max_vram_gib:.2f} GiB\n"
            )

    if master_process and ((args.ckpt_every > 0 and iter > 0 and iter % args.ckpt_every == 0) or (args.save_final_ckpt and last_step)):
        checkpoint_path = os.path.join(log_dir, f"checkpoint_iter_{iter}.pt")
        checkpoint = {
            'model_state_dict': raw_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'iter': iter,
            'loss': loss_accum.item(),
        }
        torch.save(checkpoint, checkpoint_path)
        with open(log_file, 'a') as f:
            f.write(f"Saved checkpoint to {checkpoint_path}\n")

    # Validation step
    if (args.val_every > 0 and iter % args.val_every == 0) or last_step:
        model.eval()
        val_loader.reset() # reset the validation loader to start from the beginning

        with torch.no_grad():
            val_loss_accum = 0.0
            val_steps = args.val_steps
            for _ in range(val_steps):
                x, y = val_loader.next_batch()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    logits, val_loss = model(x, y)
                val_loss = val_loss / val_steps # Normalize the loss because it is accumulated
                val_loss_accum += val_loss.detach()
        if ddp:
            dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG) # average the validation loss across all GPUs
        if master_process:
            with open(log_file, 'a') as f:
                f.write(f"Validation Loss: {val_loss_accum.item():.6f}\n")
            with open(metrics_file, 'a') as f:
                f.write(json.dumps({
                    'event': 'val',
                    'step': iter,
                    'tokens_seen': (iter + 1) * tokens_processed,
                    'elapsed_sec': time.time() - train_start_time,
                    'val_loss': val_loss_accum.item(),
                }) + '\n')

if ddp:
    destroy_process_group()