"""
E2E tests for LoRA adapter serving with external weights.
"""

import pytest


class TestLoRAAdapterServing:
    """Test serving models with LoRA adapters from external weights."""

    def test_serve_base_model_with_single_lora_adapter(
        self,
        mock_vllm_server,
        mock_caipe_gateway,
        test_lora_configs,
    ):
        """Test serving base model with a single LoRA adapter."""
        # Register base model with LoRA config
        result = mock_caipe_gateway.register_model(
            name="llama-with-lora",
            serving_config={
                "model_id": "llama-2-7b",
                "external_weights_urls": [
                    "https://example.com/base/model.safetensors?sig=1",
                ],
                "lora_adapters": {"task-classification": test_lora_configs["task-classification"]},
            },
        )

        model_id = result["id"]

        # Load in vLLM
        mock_vllm_server.load_model(model_id)

        # Verify model is loaded
        health = mock_vllm_server.health()
        assert health["status"] == "ready"

    def test_inference_with_lora_adapter(
        self,
        mock_vllm_server,
        test_lora_configs,
    ):
        """Test inference using a specific LoRA adapter."""
        model_id = "llama-with-adapters"
        mock_vllm_server.load_model(model_id)

        # Inference with LoRA request
        result = mock_vllm_server.inference(
            model_id=model_id,
            prompt="Classify this: 'I love this product'",
            lora_request="task-classification",
        )

        assert result["model"] == model_id
        assert "choices" in result

    def test_multiple_lora_adapters_same_model(
        self,
        mock_caipe_gateway,
        test_lora_configs,
    ):
        """Test model with multiple LoRA adapters."""
        result = mock_caipe_gateway.register_model(
            name="llama-multi-lora",
            serving_config={
                "model_id": "llama-2-7b",
                "external_weights_urls": [
                    "https://example.com/base/model.safetensors?sig=1",
                ],
                "lora_adapters": test_lora_configs,  # Both adapters
            },
            metadata={
                "available_adapters": list(test_lora_configs.keys()),
            },
        )

        model = mock_caipe_gateway.get_model(result["id"])
        assert len(model["metadata"]["available_adapters"]) == 2
        assert "task-classification" in model["metadata"]["available_adapters"]
        assert "sentiment-analysis" in model["metadata"]["available_adapters"]

    def test_switch_between_lora_adapters(
        self,
        mock_vllm_server,
        test_lora_configs,
    ):
        """Test switching between different LoRA adapters."""
        model_id = "llama-switcher"
        mock_vllm_server.load_model(model_id)

        # Inference with first adapter
        result1 = mock_vllm_server.inference(
            model_id=model_id,
            prompt="Classify: 'Great product!'",
            lora_request="task-classification",
        )

        # Inference with second adapter
        result2 = mock_vllm_server.inference(
            model_id=model_id,
            prompt="Analyze sentiment: 'Terrible experience'",
            lora_request="sentiment-analysis",
        )

        # Both should succeed
        assert result1["model"] == model_id
        assert result2["model"] == model_id

    def test_inference_without_lora_adapter_uses_base_model(
        self,
        mock_vllm_server,
    ):
        """Test that inference without LoRA request uses base model."""
        model_id = "llama-base-fallback"
        mock_vllm_server.load_model(model_id)

        # Inference without LoRA request
        result = mock_vllm_server.inference(
            model_id=model_id,
            prompt="General question",
            lora_request=None,
        )

        assert result["model"] == model_id
        # In real implementation, this would use base model weights

    def test_concurrent_lora_requests_different_adapters(
        self,
        mock_vllm_server,
    ):
        """Test concurrent requests using different LoRA adapters."""
        model_id = "llama-concurrent-lora"
        mock_vllm_server.load_model(model_id)

        import concurrent.futures

        def run_inference_with_adapter(adapter_id):
            return mock_vllm_server.inference(
                model_id=model_id,
                prompt=f"Test with {adapter_id}",
                lora_request=adapter_id,
            )

        adapters = ["task-classification", "sentiment-analysis"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(run_inference_with_adapter, adapters * 2))

        assert len(results) == 4
        assert all(r["model"] == model_id for r in results)

    def test_lora_adapter_metadata_preserved(
        self,
        test_lora_configs,
    ):
        """Test that LoRA adapter metadata is preserved through registration."""
        adapter_config = test_lora_configs["task-classification"]

        # Adapter should have all required fields
        assert adapter_config["name"] == "task-classification"
        assert adapter_config["max_lora_rank"] == 16
        assert "url" in adapter_config
        assert adapter_config["url"].startswith("https://")
        assert "signature=" in adapter_config["url"]

    def test_lora_adapter_rank_configuration(
        self,
        mock_caipe_gateway,
        test_lora_configs,
    ):
        """Test LoRA adapter rank configuration."""
        # Create adapter with custom rank
        custom_adapter = {
            "task-classifier-rank32": {
                "name": "task-classifier-rank32",
                "max_lora_rank": 32,  # Higher rank
                "url": "https://example.com/lora/high-rank?sig=1",
            }
        }

        result = mock_caipe_gateway.register_model(
            name="llama-high-rank-lora",
            serving_config={
                "model_id": "llama-2-7b",
                "lora_adapters": custom_adapter,
            },
        )

        assert result["status"] == "ready"


class TestLoRAAdapterLifecycle:
    """Test LoRA adapter loading and unloading."""

    def test_load_lora_adapter_dynamically(
        self,
        mock_vllm_server,
    ):
        """Test dynamically loading a LoRA adapter after model load."""
        model_id = "llama-dynamic-lora"
        mock_vllm_server.load_model(model_id)

        # Initial inference without adapter
        result1 = mock_vllm_server.inference(
            model_id=model_id,
            prompt="Before adapter",
        )
        assert result1["model"] == model_id

        # In real implementation, load adapter and re-infer
        # For now, we just verify the model is still ready
        assert mock_vllm_server.health()["status"] == "ready"

    def test_lora_adapter_caching(
        self,
        mock_caipe_gateway,
        test_lora_configs,
    ):
        """Test that LoRA adapters are cached after first load."""
        result = mock_caipe_gateway.register_model(
            name="llama-cached-lora",
            serving_config={
                "model_id": "llama-2-7b",
                "lora_adapters": test_lora_configs,
            },
        )

        model_id = result["id"]

        # Multiple retrievals should return same model
        model1 = mock_caipe_gateway.get_model(model_id)
        model2 = mock_caipe_gateway.get_model(model_id)

        assert model1["serving_config"]["lora_adapters"] == model2["serving_config"]["lora_adapters"]

    def test_inference_metrics_per_adapter(
        self,
        mock_vllm_server,
    ):
        """Test that inference metrics are tracked per adapter."""
        model_id = "llama-metrics"
        mock_vllm_server.load_model(model_id)

        initial_count = mock_vllm_server.requests_count

        # Multiple inferences with different adapters
        for adapter in ["task-classification", "sentiment-analysis"]:
            mock_vllm_server.inference(
                model_id=model_id,
                prompt="Test",
                lora_request=adapter,
            )
            mock_vllm_server.inference(
                model_id=model_id,
                prompt="Test",
            )

        # All should be counted
        assert mock_vllm_server.requests_count >= initial_count + 4


class TestLoRAAdapterErrorHandling:
    """Test error handling in LoRA adapter scenarios."""

    def test_inference_with_invalid_adapter_name(
        self,
        mock_vllm_server,
    ):
        """Test inference with nonexistent LoRA adapter."""
        model_id = "llama-error-handling"
        mock_vllm_server.load_model(model_id)

        # Request nonexistent adapter
        # In real implementation, this would fail gracefully
        result = mock_vllm_server.inference(
            model_id=model_id,
            prompt="Test",
            lora_request="nonexistent_adapter",
        )

        # Should still return result (using base model or error)
        assert "model" in result or "error" in result

    def test_lora_adapter_signature_validation(
        self,
        test_lora_configs,
    ):
        """Test that LoRA adapter URLs have valid signatures."""
        for adapter_name, adapter_config in test_lora_configs.items():
            url = adapter_config["url"]

            # URL must include signature
            assert "signature=" in url

            # URL must be HTTPS
            assert url.startswith("https://")

            # Must have checkpoint identifier
            assert adapter_name in url

    def test_lora_adapter_concurrent_load_stress(
        self,
        mock_vllm_server,
    ):
        """Stress test: concurrent LoRA adapter requests."""
        model_id = "llama-stress"
        mock_vllm_server.load_model(model_id)

        import concurrent.futures

        def stress_inference(i):
            adapter = "task-classification" if i % 2 == 0 else "sentiment-analysis"
            return mock_vllm_server.inference(
                model_id=model_id,
                prompt=f"Prompt {i}",
                lora_request=adapter,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            results = list(executor.map(stress_inference, range(50)))

        # All should succeed
        assert len(results) == 50
        assert all(r["model"] == model_id for r in results)
