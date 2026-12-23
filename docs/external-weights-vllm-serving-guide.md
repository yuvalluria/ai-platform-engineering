# External Weights & vLLM Serving Guide

## Overview

This guide walks through the complete workflow for training models in OpenRL, exporting their weights to external storage, and serving them with vLLM through CAIPE's gateway.

## Architecture

```
┌─────────────────┐
│   Model Train   │  OpenRL training produces checkpoints
└────────┬────────┘
         │
         ↓
┌─────────────────────────────┐
│  Checkpoint Archive Export  │  save_weights_external() → tar.gz
└────────┬────────────────────┘
         │
         ↓
┌──────────────────────────────────┐
│  External Storage (S3/Azure/...)  │  Signed, time-limited URLs
└────────┬───────────────────────────┘
         │
         ↓
┌─────────────────────────────┐
│  vLLM Model Download/Load   │  get_external_weights_urls() flow
└────────┬────────────────────┘
         │
         ↓
┌──────────────────────────┐
│  CAIPE Gateway Serving   │  REST API endpoints
└──────────────────────────┘
```

## Key Components

### 1. OpenRL Training & Checkpoints
- Models trained with OpenRL produce weight checkpoints
- Checkpoints can use `delta` (incremental) or `fft` (full) strategies
- Training state includes: model weights, optimizer state, training metadata

### 2. External Weights Export
- `save_weights_external()`: Exports checkpoint weights to a tar.gz archive
- Weights stored separately from optimizer state (reduces size)
- URLs are:
  - **HMAC-signed** (prevents tampering)
  - **Time-limited** (expire after configurable TTL, default 1 hour)
  - **Per-file** (each weight file gets its own signed URL)

### 3. vLLM Integration
- vLLM can download weights from signed URLs
- No authentication credentials needed in serving code
- Weights cached locally on first access
- Support for both full models and LoRA adapters

### 4. CAIPE Gateway
- Exposes inference endpoints (chat completions, embeddings, etc.)
- Automatically manages model loading/unloading
- Routes requests to available vLLM instances
- Tracks metrics and errors

## Security Considerations

### URL Signing
- Each external weights URL includes an HMAC signature
- Signature includes: checkpoint ID, timestamp, file path, TTL
- Server verifies signature before granting access
- Prevents unauthorized access to any checkpoint, even with network access

### Time-Limited Access
- URLs expire after a fixed duration (default: 1 hour from generation)
- Requesting an expired URL returns `410 Gone`
- Fine-grained time control per request
- Recommended: Request URLs immediately before serving

### Model Isolation
- Each model's weights stored in isolated checkpoint directory
- Path traversal protection: `/..` segments rejected
- Absolute paths disallowed
- Checkpoint ID must exist in registry

## Common Workflows

### Workflow 1: Train → Export → Serve (Basic)
1. Train model in OpenRL
2. Call `save_weights_external()` on the checkpoint
3. Receive list of signed download URLs
4. Configure vLLM with model name and URLs
5. Start serving
6. Access model through CAIPE gateway

### Workflow 2: Multiple Checkpoints / A/B Testing
1. Train multiple checkpoint variants
2. Export each to external storage
3. Provision separate vLLM instances per model
4. Route gateway traffic by model selection
5. Compare metrics/latency

### Workflow 3: LoRA Adapter Serving
1. Train base model normally
2. Train LoRA adapter on specific task
3. Export base model + adapter to external storage
4. vLLM loads base model, mounts adapter
5. Requests can select adapter by ID

## Failure Modes & Recovery

### Scenario: Network Failure During Download
- vLLM retries failed chunks (up to 3 attempts)
- Partial downloads cleaned up automatically
- Next inference request re-triggers download

### Scenario: URL Expired
- Call `get_external_weights_urls()` again to get fresh URLs
- Provision vLLM with new URLs
- Restart model serving

### Scenario: Checkpoint Deleted While Serving
- Existing in-memory model continues to work
- New requests for that model fail (404)
- Admin must provision alternate model or restore checkpoint

## Performance Tips

### Download Optimization
- Request URLs for all checkpoint files at once (batch efficiency)
- Cache URLs in memory if reused within TTL window
- Monitor download bandwidth (not bottleneck for most deployments)

### Model Serving
- Warm up vLLM instances before receiving traffic
- Use `enable-prefix-caching` for multi-turn conversations
- Tune `max-num-seqs` / `max-model-len` per hardware

### Cost Optimization
- Share external weights across multiple vLLM instances (copy-on-read)
- Compress checkpoints before archiving (10-30% size reduction typical)
- Delete old checkpoint archives when no longer needed

## Troubleshooting

### "Invalid HMAC signature"
- **Cause:** URL tampered or truncated
- **Fix:** Request fresh URLs from API, verify no corruption in transmission

### "Checkpoint not found"
- **Cause:** Checkpoint ID doesn't exist or was deleted
- **Fix:** Verify checkpoint ID matches `list_checkpoints_for_model()` output

### "URL expired"
- **Cause:** More than TTL (default 1h) passed since URL generation
- **Fix:** Call `get_external_weights_urls()` again, don't cache old URLs

## Next Steps

- **[Complete Setup Guide](./external-weights-setup.md)** — Step-by-step walkthrough
- **[API Reference](./external-weights-api.md)** — Detailed endpoint documentation
- **[Examples](../examples/external-weights/)** — Working code samples
