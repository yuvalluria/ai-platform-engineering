# External Weights API Reference

Complete API documentation for external weights endpoints.

## Endpoints

### OpenRL API

#### `POST /api/v1/checkpoints/{checkpoint_id}/export-weights`

Export a checkpoint's weights to external storage and get signed download URLs.

**Request:**
```json
{
  "storage_backend": "s3",
  "bucket_name": "my-weights",
  "ttl_seconds": 3600,
  "compression": "gzip"
}
```

**Parameters:**
- `storage_backend` (string, required): `"s3"`, `"azure"`, `"minio"`, or `"local"`
- `bucket_name` (string, required): Target bucket/container name
- `ttl_seconds` (integer): URL expiration time (default: 3600, max: 86400)
- `compression` (string): `"gzip"`, `"bzip2"`, or `"none"` (default: `"gzip"`)

**Response (200 OK):**
```json
{
  "checkpoint_id": "run1_v1",
  "exported_at": "2026-12-24T10:30:00Z",
  "files": [
    {
      "path": "model.safetensors",
      "url": "https://storage.example.com/weights/run1_v1/model.safetensors?signature=...",
      "size_bytes": 5368709120,
      "checksum_sha256": "abc123..."
    }
  ],
  "total_size_bytes": 5368709120,
  "signature_valid_until": "2026-12-24T11:30:00Z"
}
```

**Error Responses:**
- `400 Bad Request`: Invalid parameters (e.g., TTL > 24h)
- `404 Not Found`: Checkpoint doesn't exist
- `409 Conflict`: Export already in progress
- `503 Service Unavailable`: Storage backend unavailable

---

#### `GET /api/v1/checkpoints/{checkpoint_id}/weights-status`

Check the export status of a checkpoint's weights.

**Response (200 OK):**
```json
{
  "checkpoint_id": "run1_v1",
  "status": "ready",
  "exported_at": "2026-12-24T10:30:00Z",
  "files_count": 2,
  "total_size_bytes": 5368709120,
  "urls_expire_at": "2026-12-24T11:30:00Z",
  "last_accessed_at": "2026-12-24T10:35:00Z"
}
```

**Status Values:**
- `"pending"`: Export queued, waiting to start
- `"in_progress"`: Currently uploading to storage
- `"ready"`: Uploaded, URLs available
- `"failed"`: Export failed (check error message)
- `"expired"`: URLs have expired, need to re-export

---

### vLLM API Extensions

#### `GET /v1/models`

List available models, including those loaded from external weights.

**Response:**
```json
{
  "object": "list",
  "data": [
    {
      "id": "run1_final_v1",
      "object": "model",
      "owned_by": "external-weights",
      "external_weights": {
        "exported_at": "2026-12-24T10:30:00Z",
        "file_count": 2,
        "total_size_bytes": 5368709120
      }
    }
  ]
}
```

---

#### `POST /v1/models/load`

Dynamically load a model from external weights (if supported by vLLM backend).

**Request:**
```json
{
  "model_id": "run1_final_v1",
  "external_weights_urls": [
    "https://storage.example.com/weights/run1_final_v1/model.safetensors?signature=...",
    "https://storage.example.com/weights/run1_final_v1/config.json?signature=..."
  ]
}
```

**Response (200 OK):**
```json
{
  "model_id": "run1_final_v1",
  "status": "loading",
  "progress": {
    "current_bytes": 1234567890,
    "total_bytes": 5368709120,
    "percent": 23
  }
}
```

---

### CAIPE Gateway API

#### `POST /api/v1/models`

Register a new model with the CAIPE gateway.

**Request:**
```json
{
  "name": "run1_final_v1",
  "type": "llm",
  "version": "1.0",
  "serving_backend": "vllm",
  "serving_config": {
    "model_id": "run1_final_v1",
    "external_weights_urls": [
      "https://storage.example.com/weights/run1_final_v1/model.safetensors?signature=..."
    ],
    "max_num_seqs": 128,
    "gpu_memory_utilization": 0.8
  },
  "metadata": {
    "task": "instruction_following",
    "base_model": "meta-llama/Llama-2-7b",
    "fine_tune_data": "custom_dataset_v2"
  }
}
```

**Response (201 Created):**
```json
{
  "id": "model_12345",
  "name": "run1_final_v1",
  "status": "ready",
  "serving_instance": {
    "id": "vllm_instance_1",
    "status": "running",
    "url": "http://vllm1:8000"
  }
}
```

---

#### `GET /api/v1/models/{model_id}`

Get model details including serving status.

**Response:**
```json
{
  "id": "model_12345",
  "name": "run1_final_v1",
  "status": "ready",
  "serving_backend": "vllm",
  "metrics": {
    "inference_requests": 1234,
    "avg_latency_ms": 450,
    "avg_first_token_latency_ms": 150,
    "tokens_generated": 456789
  }
}
```

---

#### `DELETE /api/v1/models/{model_id}`

Unload and unregister a model.

**Response (204 No Content)**

---

## Authentication

All requests to OpenRL and CAIPE APIs require authentication. Include the token in the Authorization header:

```bash
curl -H "Authorization: Bearer YOUR_TOKEN" \
  https://api.example.com/api/v1/checkpoints/run1/export-weights
```

Obtain a token via:
```bash
# OpenRL
openrl auth login

# CAIPE
caipe auth get-token
```

---

## Rate Limiting

- **Export requests**: 10 per hour per checkpoint
- **Inference requests**: 1000 per minute per model
- **Status checks**: 100 per minute

Requests exceeding limits return `429 Too Many Requests` with `Retry-After` header.

---

## Signature Verification

External weight URLs include HMAC signatures. To verify a signature manually:

```python
import hmac
import hashlib

def verify_signature(url: str, secret: str) -> bool:
    # Extract signature from query params
    signature_from_url = url.split("signature=")[1]
    
    # Compute expected signature
    path_and_params = url.split("?")[0] + "?" + "&".join(
        p for p in url.split("?")[1].split("&") if not p.startswith("signature=")
    )
    
    expected_signature = hmac.new(
        secret.encode(),
        path_and_params.encode(),
        hashlib.sha256,
    ).hexdigest()
    
    return hmac.compare_digest(signature_from_url, expected_signature)
```

---

## Error Codes

| Code | Meaning | Action |
|------|---------|--------|
| 400 | Bad Request | Check request format and parameters |
| 401 | Unauthorized | Verify API token |
| 403 | Forbidden | Insufficient permissions for resource |
| 404 | Not Found | Resource (checkpoint/model) doesn't exist |
| 409 | Conflict | Resource busy or in conflicting state |
| 410 | Gone | URL expired, request fresh URLs |
| 429 | Too Many Requests | Wait and retry (see `Retry-After` header) |
| 500 | Internal Server Error | Retry with exponential backoff |
| 503 | Service Unavailable | Storage backend or service down |

---

## Retry Strategy

Implement exponential backoff for transient failures:

```python
import time

def retry_api_call(func, max_attempts=3):
    for attempt in range(max_attempts):
        try:
            return func()
        except requests.RequestException as e:
            if attempt == max_attempts - 1:
                raise
            
            # Exponential backoff: 1s, 2s, 4s
            wait_time = 2 ** attempt
            print(f"Retrying after {wait_time}s...")
            time.sleep(wait_time)
```

---

## Webhooks (Optional)

Receive notifications when export status changes:

**Register Webhook:**
```bash
curl -X POST https://api.example.com/api/v1/webhooks \
  -H "Content-Type: application/json" \
  -d '{
    "event_type": "checkpoint.export_complete",
    "url": "https://your-service.com/webhooks/checkpoint-ready",
    "checkpoint_pattern": "run1_*"
  }'
```

**Webhook Payload:**
```json
{
  "event": "checkpoint.export_complete",
  "checkpoint_id": "run1_v1",
  "timestamp": "2026-12-24T10:30:00Z",
  "files_count": 2,
  "total_size_bytes": 5368709120
}
```
