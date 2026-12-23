"""
E2E tests for vLLM model loading from external weights.
"""

import pytest


class TestModelLoading:
    """Test vLLM model loading with external weights."""

    def test_load_model_from_external_weights(self, mock_vllm_server, mock_storage_backend, temp_checkpoint_dir):
        """Test loading a model from external weight URLs."""
        # Export checkpoint
        checkpoint_path = temp_checkpoint_dir / "model_v1"
        checkpoint_path.mkdir()

        exported = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="model_v1",
        )

        urls = [f["url"] for f in exported]

        # Load model in vLLM
        result = mock_vllm_server.load_model(
            model_id="model_v1",
            external_weights_urls=urls,
        )

        assert result["model_id"] == "model_v1"
        assert result["status"] == "ready"

    def test_model_health_check(self, mock_vllm_server):
        """Test health check after model loading."""
        mock_vllm_server.load_model("test_model", external_weights_urls=[])

        health = mock_vllm_server.health()

        assert health["status"] == "ready"
        assert health["model"] == "test_model"

    def test_list_loaded_models(self, mock_vllm_server):
        """Test listing all loaded models."""
        mock_vllm_server.load_model("model_1", external_weights_urls=[])
        mock_vllm_server.load_model("model_2", external_weights_urls=[])

        models = mock_vllm_server.list_models()

        assert len(models) == 2
        assert any(m["id"] == "model_1" for m in models)
        assert any(m["id"] == "model_2" for m in models)

    def test_load_multiple_models_sequentially(self, mock_vllm_server):
        """Test loading multiple models one after another."""
        for i in range(3):
            result = mock_vllm_server.load_model(f"model_{i}")
            assert result["status"] == "ready"

        models = mock_vllm_server.list_models()
        assert len(models) == 3

    def test_model_loading_with_config(self, mock_vllm_server, test_config):
        """Test model loading with vLLM configuration."""
        external_weights_urls = [
            "https://storage.example.com/model.safetensors?signature=sig",
            "https://storage.example.com/config.json?signature=sig",
        ]

        result = mock_vllm_server.load_model(
            model_id="configured_model",
            external_weights_urls=external_weights_urls,
        )

        assert result["status"] == "ready"
        # In real implementation, config would be applied
        assert mock_vllm_server.models["configured_model"]["urls"] == external_weights_urls

    def test_load_model_preserves_url_order(self, mock_vllm_server):
        """Test that URL order is preserved during model loading."""
        urls = [
            "https://storage.example.com/weights/model.safetensors?signature=sig1",
            "https://storage.example.com/weights/config.json?signature=sig2",
            "https://storage.example.com/weights/special_tokens_map.json?signature=sig3",
        ]

        mock_vllm_server.load_model("model", external_weights_urls=urls)

        stored_urls = mock_vllm_server.models["model"]["urls"]
        assert stored_urls == urls

    def test_concurrent_model_loading(self, mock_vllm_server):
        """Test loading models with concurrent requests."""
        import concurrent.futures

        def load_model_i(i):
            return mock_vllm_server.load_model(f"concurrent_model_{i}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            results = list(executor.map(load_model_i, range(3)))

        assert all(r["status"] == "ready" for r in results)
        models = mock_vllm_server.list_models()
        assert len(models) == 3

    def test_model_loading_idempotency(self, mock_vllm_server):
        """Test that loading the same model twice is safe."""
        urls = ["https://storage.example.com/model.safetensors?signature=sig"]

        # Load twice
        result1 = mock_vllm_server.load_model("idempotent", external_weights_urls=urls)
        result2 = mock_vllm_server.load_model("idempotent", external_weights_urls=urls)

        assert result1["status"] == result2["status"]
        # Only one model should exist
        models = mock_vllm_server.list_models()
        assert len([m for m in models if m["id"] == "idempotent"]) == 1

    def test_model_loading_with_empty_urls(self, mock_vllm_server):
        """Test loading model with empty URL list (should still work)."""
        result = mock_vllm_server.load_model("empty_urls_model", external_weights_urls=[])

        # Should still load (might use cached weights or fail gracefully)
        assert result["status"] == "ready"


class TestModelInference:
    """Test inference on loaded models."""

    def test_inference_on_loaded_model(self, mock_vllm_server):
        """Test running inference on a loaded model."""
        mock_vllm_server.load_model("test_model")

        result = mock_vllm_server.inference(
            model_id="test_model",
            prompt="Hello, what is AI?",
        )

        assert result["model"] == "test_model"
        assert "choices" in result
        assert len(result["choices"]) > 0
        assert "text" in result["choices"][0]

    def test_inference_counts_requests(self, mock_vllm_server):
        """Test that inference requests are counted."""
        mock_vllm_server.load_model("test_model")

        initial_count = mock_vllm_server.requests_count
        mock_vllm_server.inference(model_id="test_model", prompt="Test 1")
        mock_vllm_server.inference(model_id="test_model", prompt="Test 2")

        assert mock_vllm_server.requests_count == initial_count + 2

    def test_inference_respects_max_tokens(self, mock_vllm_server):
        """Test that max_tokens parameter is respected."""
        mock_vllm_server.load_model("test_model")

        result = mock_vllm_server.inference(
            model_id="test_model",
            prompt="Explain quantum computing",
            max_tokens=50,
        )

        assert result["usage"]["completion_tokens"] <= 50

    def test_inference_returns_proper_format(self, mock_vllm_server):
        """Test that inference returns proper OpenAI-compatible format."""
        mock_vllm_server.load_model("test_model")

        result = mock_vllm_server.inference(
            model_id="test_model",
            prompt="Test prompt",
        )

        # Check OpenAI format
        assert "id" in result
        assert "object" in result
        assert "created" in result
        assert "model" in result
        assert "choices" in result
        assert "usage" in result

        # Check usage fields
        assert "prompt_tokens" in result["usage"]
        assert "completion_tokens" in result["usage"]
        assert "total_tokens" in result["usage"]

    def test_batch_inference(self, mock_vllm_server):
        """Test batch inference on multiple prompts."""
        mock_vllm_server.load_model("test_model")

        prompts = [
            "What is AI?",
            "Explain ML",
            "Describe deep learning",
        ]

        results = []
        for prompt in prompts:
            result = mock_vllm_server.inference(
                model_id="test_model",
                prompt=prompt,
            )
            results.append(result)

        assert len(results) == len(prompts)
        assert mock_vllm_server.requests_count >= len(prompts)

    def test_inference_with_different_max_tokens(self, mock_vllm_server):
        """Test inference with varying max_tokens."""
        mock_vllm_server.load_model("test_model")

        for max_tokens in [10, 50, 100, 200]:
            result = mock_vllm_server.inference(
                model_id="test_model",
                prompt="Test",
                max_tokens=max_tokens,
            )

            assert result["usage"]["completion_tokens"] <= max_tokens
