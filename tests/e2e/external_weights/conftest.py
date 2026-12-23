"""
Fixtures for external weights E2E tests.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Generator, Tuple
from unittest.mock import MagicMock, patch

import pytest
import requests


@pytest.fixture
def temp_checkpoint_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test checkpoints."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_storage_backend():
    """Mock S3-compatible storage backend."""
    with patch("openrl.api.utils.save_weights_external") as mock_save:
        def save_weights_external_impl(
            checkpoint_path: str,
            checkpoint_id: str,
            storage_backend: str = "s3",
            bucket_name: str = "test-bucket",
            ttl_seconds: int = 3600,
            **kwargs
        ) -> list:
            """Simulate weights export with signed URLs."""
            return [
                {
                    "path": "model.safetensors",
                    "url": f"https://storage.example.com/weights/{checkpoint_id}/model.safetensors?signature=mock_sig_1",
                    "size_bytes": 5368709120,
                    "checksum_sha256": "abc123def456",
                },
                {
                    "path": "config.json",
                    "url": f"https://storage.example.com/weights/{checkpoint_id}/config.json?signature=mock_sig_2",
                    "size_bytes": 2048,
                    "checksum_sha256": "xyz789",
                },
            ]

        mock_save.side_effect = save_weights_external_impl
        yield mock_save


@pytest.fixture
def mock_vllm_server():
    """Mock vLLM inference server."""
    class MockVLLMServer:
        def __init__(self, base_url: str = "http://localhost:8000"):
            self.base_url = base_url
            self.models = {}
            self.requests_count = 0

        def health(self) -> dict:
            """Get server health status."""
            return {
                "status": "ready",
                "model": list(self.models.keys())[0] if self.models else None,
            }

        def list_models(self) -> list:
            """List loaded models."""
            return [{"id": model_id} for model_id in self.models.keys()]

        def load_model(self, model_id: str, external_weights_urls: list = None) -> dict:
            """Simulate model loading."""
            self.models[model_id] = {
                "urls": external_weights_urls or [],
                "loaded_at": "2026-12-24T10:00:00Z",
            }
            return {"model_id": model_id, "status": "ready"}

        def inference(
            self,
            model_id: str,
            prompt: str,
            max_tokens: int = 100,
            lora_request: str = None,
        ) -> dict:
            """Simulate inference."""
            self.requests_count += 1
            return {
                "id": f"cmpl-{self.requests_count}",
                "object": "text_completion",
                "created": 1703423400,
                "model": model_id,
                "choices": [
                    {
                        "text": "This is a mock response.",
                        "index": 0,
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }

    return MockVLLMServer()


@pytest.fixture
def mock_caipe_gateway():
    """Mock CAIPE gateway API."""
    class MockCAIPEGateway:
        def __init__(self, base_url: str = "http://localhost:8080"):
            self.base_url = base_url
            self.models = {}

        def register_model(
            self,
            name: str,
            serving_config: dict,
            metadata: dict = None,
        ) -> dict:
            """Register a model with the gateway."""
            model_id = f"model_{len(self.models)+1}"
            self.models[model_id] = {
                "name": name,
                "serving_config": serving_config,
                "metadata": metadata or {},
                "status": "ready",
            }
            return {"id": model_id, "status": "ready"}

        def get_model(self, model_id: str) -> dict:
            """Get model details."""
            if model_id not in self.models:
                raise ValueError(f"Model {model_id} not found")
            return self.models[model_id]

        def list_models(self) -> list:
            """List all registered models."""
            return list(self.models.values())

        def inference(
            self,
            model_id: str,
            prompt: str,
            max_tokens: int = 100,
        ) -> dict:
            """Run inference through the gateway."""
            if model_id not in self.models:
                raise ValueError(f"Model {model_id} not found")
            return {
                "model": model_id,
                "response": "Mock response from gateway",
                "tokens": 15,
            }

    return MockCAIPEGateway()


@pytest.fixture
def test_config() -> dict:
    """Test configuration."""
    return {
        "storage": {
            "backend": "s3",
            "bucket": "test-weights",
            "region": "us-west-2",
        },
        "vllm": {
            "url": "http://localhost:8000",
            "gpu_memory_utilization": 0.8,
            "max_num_seqs": 128,
        },
        "gateway": {
            "url": "http://localhost:8080",
        },
        "models": {
            "base_model": "meta-llama/Llama-2-7b",
            "adapters": ["task-classification", "sentiment-analysis"],
        },
    }


@pytest.fixture
def test_prompts() -> list:
    """Test prompts for inference."""
    return [
        "What is machine learning?",
        "Explain quantum computing in simple terms",
        "List three benefits of cloud computing",
        "What is the difference between AI and ML?",
        "Describe the water cycle",
    ]


@pytest.fixture
def test_lora_configs() -> dict:
    """LoRA adapter configurations."""
    return {
        "task-classification": {
            "name": "task-classification",
            "max_lora_rank": 16,
            "url": "https://storage.example.com/weights/lora/task-classification/adapter.safetensors?signature=sig1",
        },
        "sentiment-analysis": {
            "name": "sentiment-analysis",
            "max_lora_rank": 16,
            "url": "https://storage.example.com/weights/lora/sentiment-analysis/adapter.safetensors?signature=sig2",
        },
    }


@pytest.fixture(autouse=True)
def cleanup_test_data():
    """Clean up test data after each test."""
    yield
    # Cleanup code here if needed
