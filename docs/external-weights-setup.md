# Setup Guide: Export and Serve External Weights

## Prerequisites

- OpenRL training environment configured and accessible
- vLLM instance available for serving
- S3-compatible storage (AWS S3, MinIO, Azure Blob Storage, etc.)
- Python 3.9+ with required dependencies installed
- CAIPE gateway instance running

## Step 1: Configure Storage & Signing

### Setting Up the External Weights Secret

External weights URLs are HMAC-signed. Configure the signing secret:

```bash
# Option A: Environment variable (single process)
export OPEN_RL_EXTERNAL_WEIGHTS_SECRET="your-secret-key-here"

# Option B: Use default ephemeral secret (per-process, doesn't work across replicas)
# (Don't set env var, OpenRL will generate a random secret)
```

**⚠️ Important for Production:**
If using multiple vLLM instances or load balancers behind CAIPE:
- All instances must share the same `OPEN_RL_EXTERNAL_WEIGHTS_SECRET`
- Rotate regularly (e.g., monthly)
- Use secure secret management (Kubernetes Secrets, Vault, etc.)

### Configuring Storage Backend

**AWS S3:**
```bash
export AWS_ACCESS_KEY_ID="your-key"
export AWS_SECRET_ACCESS_KEY="your-secret"
export AWS_DEFAULT_REGION="us-west-2"
# Bucket is configured in checkpoint save config
```

**MinIO (Local Testing):**
```bash
export MINIO_ROOT_USER="minioadmin"
export MINIO_ROOT_PASSWORD="minioadmin"
export MINIO_ENDPOINT="http://localhost:9000"
```

**Azure Blob Storage:**
```bash
export AZURE_STORAGE_ACCOUNT_NAME="mystorageaccount"
export AZURE_STORAGE_ACCOUNT_KEY="your-key"
```

## Step 2: Train & Export Checkpoint

### In OpenRL Training Code

```python
from openrl.api.callbacks import CheckpointCallback
from openrl.api.utils import save_weights_external

# During training
callback = CheckpointCallback(
    save_freq=10000,
    save_path="./checkpoints",
    name_prefix="run1"
)

# After training completes or at save points
checkpoint_path = "./checkpoints/run1_final"
checkpoint_id = "run1_final_v1"

# Export weights to external storage
# Returns list of (file_path, signed_url) tuples
exported_files = save_weights_external(
    checkpoint_path=checkpoint_path,
    checkpoint_id=checkpoint_id,
    storage_backend="s3",  # or "azure", "minio"
    bucket_name="my-model-weights",
    ttl_seconds=3600,  # URLs valid for 1 hour
)

# URLs are ready to use with vLLM
print("Exported files:")
for file_path, signed_url in exported_files:
    print(f"  {file_path}: {signed_url[:80]}...")
```

### Example Output
```json
{
  "checkpoint_id": "run1_final_v1",
  "exported_at": "2026-12-24T10:30:00Z",
  "files": [
    {
      "path": "model.safetensors",
      "url": "https://storage.example.com/weights/run1_final_v1/model.safetensors?signature=...",
      "size_bytes": 5368709120
    },
    {
      "path": "config.json",
      "url": "https://storage.example.com/weights/run1_final_v1/config.json?signature=...",
      "size_bytes": 2048
    }
  ]
}
```

## Step 3: Configure vLLM to Use External Weights

### Via Command Line

```bash
# Start vLLM with external weights
vllm serve \
  --model run1_final_v1 \
  --external-weights-urls \
    "https://storage.example.com/weights/run1_final_v1/model.safetensors?signature=..." \
    "https://storage.example.com/weights/run1_final_v1/config.json?signature=..." \
  --gpu-memory-utilization 0.8 \
  --max-num-seqs 128
```

### Via Config File (`vllm_config.yaml`)

```yaml
model: "run1_final_v1"

# External weights configuration
external_weights:
  urls:
    - "https://storage.example.com/weights/run1_final_v1/model.safetensors?signature=..."
    - "https://storage.example.com/weights/run1_final_v1/config.json?signature=..."
  ttl_seconds: 3600

# vLLM performance tuning
gpu_memory_utilization: 0.8
max_num_seqs: 128
max_model_len: 8192
enable_prefix_caching: true
```

### Via Python API

```python
from vllm import LLM
from vllm.config import LLMConfig

config = LLMConfig(
    model="run1_final_v1",
    external_weights={
        "urls": [
            "https://storage.example.com/weights/run1_final_v1/model.safetensors?signature=...",
            "https://storage.example.com/weights/run1_final_v1/config.json?signature=..."
        ],
        "ttl_seconds": 3600,
    }
)

llm = LLM(config=config)
```

## Step 4: Register Model with CAIPE Gateway

### Via CAIPE API

```bash
curl -X POST http://caipe-gateway:8000/api/v1/models \
  -H "Content-Type: application/json" \
  -d '{
    "name": "run1_final_v1",
    "type": "llm",
    "version": "1.0",
    "serving_backend": "vllm",
    "serving_config": {
      "model_id": "run1_final_v1",
      "external_weights_urls": [
        "https://storage.example.com/weights/run1_final_v1/model.safetensors?signature=...",
        "https://storage.example.com/weights/run1_final_v1/config.json?signature=..."
      ]
    }
  }'
```

### Via CAIPE UI

1. Navigate to **Models** → **Add Model**
2. Select **Type**: `Language Model`
3. Select **Backend**: `vLLM`
4. Enter **Model ID**: `run1_final_v1`
5. Under **External Weights**, paste each signed URL
6. Set **Cache TTL**: `3600` seconds
7. Click **Create**

## Step 5: Test Inference

### Via CAIPE Gateway

```bash
curl -X POST http://caipe-gateway:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "run1_final_v1",
    "messages": [
      {"role": "user", "content": "Hello, what is your name?"}
    ],
    "max_tokens": 100
  }'
```

### Via vLLM Direct (if exposed)

```python
from vllm import LLM
from vllm.sampling_params import SamplingParams

llm = LLM(model="run1_final_v1", ...)
outputs = llm.generate(
    ["Hello, what is your name?"],
    SamplingParams(max_tokens=100)
)
print(outputs[0].outputs[0].text)
```

## Troubleshooting Setup

### "Invalid HMAC signature" error

**Cause:** URL corrupted or modified during transmission
**Fix:**
```bash
# Re-generate fresh URLs
# Check no copy-paste errors, truncation, or encoding issues
# Verify signing secret matches between OpenRL and vLLM
```

### "Connection timeout downloading weights"

**Cause:** Storage backend unreachable or network issue
**Fix:**
```bash
# Test connectivity
curl -I "https://storage.example.com/health"

# Check firewall rules
# Verify storage credentials are correct
# Increase vLLM download timeout: --load-timeout 300
```

### "Checkpoint not found" in CAIPE logs

**Cause:** Checkpoint doesn't exist in OpenRL
**Fix:**
```bash
# List available checkpoints
curl http://openrl-api:8000/api/v1/checkpoints/list

# Verify checkpoint_id matches exactly
# Check checkpoint hasn't been deleted
```

### vLLM loads but serves errors on first request

**Cause:** Model weights download still in progress, TTL expired, or file corruption
**Fix:**
```bash
# Check vLLM logs for download progress
# Regenerate signed URLs if >1 hour old
# Monitor disk space for weight files

# Increase TTL during development
save_weights_external(..., ttl_seconds=86400)  # 24 hours
```

## Next Steps

- **[Complete Workflow Examples](./external-weights-examples.md)** — Copy-paste ready scripts
- **[API Reference](./external-weights-api.md)** — Endpoint documentation
- **[Performance Tuning](./external-weights-performance.md)** — Optimize for your hardware
