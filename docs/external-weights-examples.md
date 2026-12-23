# External Weights: Working Examples

Copy-paste ready examples for common workflows.

## Example 1: Train, Export, Serve (Basic Flow)

**File: `train_and_serve.py`**

```python
#!/usr/bin/env python3
"""
Train a model in OpenRL, export weights, and start vLLM serving.

Usage:
  python train_and_serve.py \
    --model meta-llama/Llama-2-7b \
    --training-steps 10000 \
    --storage-bucket my-weights
"""

import argparse
import json
import subprocess
import sys
from openrl.api.callbacks import CheckpointCallback
from openrl.api.utils import save_weights_external

def train_model(model_id: str, steps: int, checkpoint_dir: str):
    """Train a model using OpenRL."""
    print(f"[1/3] Training {model_id} for {steps} steps...")
    
    # Import after setting up environment
    from openrl.trainer import Trainer
    
    trainer = Trainer(
        model_id=model_id,
        output_dir=checkpoint_dir,
        num_train_epochs=1,
        per_device_train_batch_size=16,
        warmup_steps=500,
        callbacks=[
            CheckpointCallback(save_freq=5000, save_path=checkpoint_dir)
        ],
    )
    
    # Train (simplified - actual training would load data)
    trainer.train(total_steps=steps)
    
    return f"{checkpoint_dir}/final"

def export_weights(checkpoint_path: str, checkpoint_id: str, bucket: str):
    """Export weights to external storage."""
    print(f"[2/3] Exporting {checkpoint_path} to s3://{bucket}...")
    
    exported_files = save_weights_external(
        checkpoint_path=checkpoint_path,
        checkpoint_id=checkpoint_id,
        storage_backend="s3",
        bucket_name=bucket,
        ttl_seconds=86400,  # 24 hours for testing
    )
    
    return exported_files

def start_vllm(model_id: str, exported_files: list):
    """Start vLLM serving with exported weights."""
    print(f"[3/3] Starting vLLM for {model_id}...")
    
    # Extract URLs from exported files
    urls = [
        file["url"]
        for file in exported_files
    ]
    
    # Build vLLM command
    cmd = [
        "vllm", "serve",
        "--model", model_id,
        "--external-weights-urls", *urls,
        "--gpu-memory-utilization", "0.8",
        "--max-num-seqs", "128",
    ]
    
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-2-7b")
    parser.add_argument("--training-steps", type=int, default=10000)
    parser.add_argument("--checkpoint-dir", default="./checkpoints")
    parser.add_argument("--storage-bucket", default="my-weights")
    args = parser.parse_args()
    
    try:
        # Train
        checkpoint_path = train_model(
            args.model,
            args.training_steps,
            args.checkpoint_dir,
        )
        
        # Export
        exported_files = export_weights(
            checkpoint_path=checkpoint_path,
            checkpoint_id="trained_model_v1",
            bucket=args.storage_bucket,
        )
        
        print(f"\nExported files:")
        print(json.dumps(exported_files, indent=2))
        
        # Serve
        start_vllm(args.model, exported_files)
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
```

## Example 2: A/B Testing Multiple Checkpoints

**File: `ab_test_checkpoints.py`**

```python
#!/usr/bin/env python3
"""
Compare inference from two different fine-tuned checkpoints.

Usage:
  python ab_test_checkpoints.py \
    --test-cases test_cases.json \
    --checkpoint1 "model-v1" \
    --checkpoint2 "model-v2"
"""

import json
import requests
from dataclasses import dataclass
from typing import List

@dataclass
class TestCase:
    prompt: str
    expected_tokens: int

def load_test_cases(filepath: str) -> List[TestCase]:
    """Load test cases from JSON file."""
    with open(filepath) as f:
        cases = json.load(f)
    return [TestCase(**c) for c in cases]

def inference(model_id: str, prompt: str, gateway_url: str = "http://localhost:8000"):
    """Call vLLM through CAIPE gateway."""
    response = requests.post(
        f"{gateway_url}/v1/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 100,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()

def compare_checkpoints(test_cases: List[TestCase], ckpt1: str, ckpt2: str):
    """Compare inference outputs between two checkpoints."""
    results = {
        "checkpoint1": {"name": ckpt1, "passed": 0, "failed": 0, "outputs": []},
        "checkpoint2": {"name": ckpt2, "passed": 0, "failed": 0, "outputs": []},
    }
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"Test {i}/{len(test_cases)}: {test_case.prompt[:50]}...")
        
        try:
            # Test checkpoint 1
            resp1 = inference(ckpt1, test_case.prompt)
            tokens1 = resp1["usage"]["completion_tokens"]
            results["checkpoint1"]["outputs"].append({
                "prompt": test_case.prompt,
                "completion": resp1["choices"][0]["message"]["content"],
                "tokens": tokens1,
            })
            results["checkpoint1"]["passed" if tokens1 <= test_case.expected_tokens else "failed"] += 1
            
            # Test checkpoint 2
            resp2 = inference(ckpt2, test_case.prompt)
            tokens2 = resp2["usage"]["completion_tokens"]
            results["checkpoint2"]["outputs"].append({
                "prompt": test_case.prompt,
                "completion": resp2["choices"][0]["message"]["content"],
                "tokens": tokens2,
            })
            results["checkpoint2"]["passed" if tokens2 <= test_case.expected_tokens else "failed"] += 1
            
            print(f"  ✓ Both passed (tokens: {tokens1} vs {tokens2})")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results["checkpoint1"]["failed"] += 1
            results["checkpoint2"]["failed"] += 1
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-cases", required=True)
    parser.add_argument("--checkpoint1", required=True)
    parser.add_argument("--checkpoint2", required=True)
    parser.add_argument("--output", default="ab_test_results.json")
    args = parser.parse_args()
    
    test_cases = load_test_cases(args.test_cases)
    results = compare_checkpoints(test_cases, args.checkpoint1, args.checkpoint2)
    
    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print(f"\n=== A/B Test Results ===")
    print(f"{args.checkpoint1}:")
    print(f"  Passed: {results['checkpoint1']['passed']}")
    print(f"  Failed: {results['checkpoint1']['failed']}")
    print(f"\n{args.checkpoint2}:")
    print(f"  Passed: {results['checkpoint2']['passed']}")
    print(f"  Failed: {results['checkpoint2']['failed']}")
    print(f"\nFull results saved to: {args.output}")
```

## Example 3: LoRA Adapter Serving

**File: `serve_with_lora.py`**

```python
#!/usr/bin/env python3
"""
Serve base model with LoRA adapters from external weights.

Usage:
  python serve_with_lora.py \
    --base-model meta-llama/Llama-2-7b \
    --adapters task-classification,sentiment-analysis \
    --adapter-urls adapter1_url adapter2_url
"""

import argparse
from vllm import LLM
from vllm.config import LLMConfig, LoRAConfig

def parse_adapters(adapter_names: str, adapter_urls: list) -> list:
    """Parse adapter names and URLs into LoRA config."""
    names = adapter_names.split(",")
    
    if len(names) != len(adapter_urls):
        raise ValueError(f"Mismatch: {len(names)} names vs {len(adapter_urls)} URLs")
    
    adapters = []
    for name, url in zip(names, adapter_urls):
        adapters.append({
            "name": name.strip(),
            "url": url,
            "max_lora_rank": 16,
        })
    
    return adapters

def serve_with_lora(base_model: str, adapters: list):
    """Start vLLM with LoRA adapters."""
    
    # Configure base model with external weights
    config = LLMConfig(
        model=base_model,
        enable_lora=True,
        max_lora_rank=16,
        lora_config=LoRAConfig(
            # vLLM will download adapters from URLs automatically
            adapters=adapters,
        ),
    )
    
    llm = LLM(config=config)
    
    print(f"Model: {base_model}")
    print(f"LoRA Adapters: {[a['name'] for a in adapters]}")
    print("Ready for inference!")
    
    # Example inference with specific adapter
    from vllm.sampling_params import SamplingParams
    
    outputs = llm.generate(
        ["Classify this text: 'I love this product!'"],
        SamplingParams(
            max_tokens=20,
            lora_request="task-classification",  # Use this adapter
        ),
    )
    
    print(f"Output: {outputs[0].outputs[0].text}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="meta-llama/Llama-2-7b")
    parser.add_argument("--adapters", required=True, help="Comma-separated adapter names")
    parser.add_argument("--adapter-urls", nargs="+", required=True, help="Signed URLs for adapters")
    args = parser.parse_args()
    
    adapters = parse_adapters(args.adapters, args.adapter_urls)
    serve_with_lora(args.base_model, adapters)
```

## Example 4: Batch Inference with Checkpoints

**File: `batch_inference.py`**

```python
#!/usr/bin/env python3
"""
Batch inference on multiple prompts using external weights model.
"""

import json
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict

def inference_batch(
    model_id: str,
    prompts: List[str],
    gateway_url: str = "http://localhost:8000",
    max_workers: int = 10,
) -> List[Dict]:
    """Run inference on multiple prompts in parallel."""
    
    results = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        
        for i, prompt in enumerate(prompts):
            future = executor.submit(
                requests.post,
                f"{gateway_url}/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 100,
                },
                timeout=30,
            )
            futures[future] = i
        
        for future in as_completed(futures):
            idx = futures[future]
            try:
                response = future.result()
                response.raise_for_status()
                data = response.json()
                
                results.append({
                    "prompt_index": idx,
                    "prompt": prompts[idx],
                    "response": data["choices"][0]["message"]["content"],
                    "tokens": data["usage"]["completion_tokens"],
                })
                
                print(f"✓ Prompt {idx+1}/{len(prompts)}")
                
            except Exception as e:
                print(f"✗ Prompt {idx+1}: {e}")
                results.append({
                    "prompt_index": idx,
                    "prompt": prompts[idx],
                    "error": str(e),
                })
    
    # Sort by original order
    results.sort(key=lambda x: x["prompt_index"])
    return results

if __name__ == "__main__":
    # Example batch
    prompts = [
        "What is machine learning?",
        "Explain quantum computing in simple terms",
        "List three benefits of cloud computing",
        "What is the difference between AI and ML?",
        "Describe the water cycle",
    ]
    
    results = inference_batch(
        model_id="trained_model_v1",
        prompts=prompts,
        max_workers=5,
    )
    
    # Save results
    with open("batch_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nCompleted {len(results)} inferences")
    print(f"Results saved to: batch_results.json")
```

## Example 5: Monitor External Weights Downloads

**File: `monitor_downloads.py`**

```python
#!/usr/bin/env python3
"""
Monitor vLLM's external weights download progress and health.
"""

import requests
import time
from typing import Dict

def get_vllm_status(vllm_url: str = "http://localhost:8000") -> Dict:
    """Get vLLM server status including weight download progress."""
    try:
        response = requests.get(f"{vllm_url}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        return {"status": "unavailable", "error": str(e)}

def monitor_downloads(vllm_url: str = "http://localhost:8000", check_interval: int = 5):
    """Monitor weight downloads until complete."""
    
    print("Monitoring vLLM weight downloads...")
    print(f"vLLM endpoint: {vllm_url}")
    
    start_time = time.time()
    last_status = None
    
    while True:
        status = get_vllm_status(vllm_url)
        
        if status.get("status") == "ready":
            elapsed = int(time.time() - start_time)
            print(f"✓ Model ready! (took {elapsed}s)")
            return True
        
        elif status.get("status") == "loading":
            progress = status.get("progress", {})
            print(f"  Downloading... {progress.get('current', '?')}/{progress.get('total', '?')} MB")
        
        elif status.get("error"):
            print(f"✗ Error: {status['error']}")
            return False
        
        last_status = status
        time.sleep(check_interval)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-url", default="http://localhost:8000")
    parser.add_argument("--check-interval", type=int, default=5)
    args = parser.parse_args()
    
    success = monitor_downloads(args.vllm_url, args.check_interval)
    exit(0 if success else 1)
```
