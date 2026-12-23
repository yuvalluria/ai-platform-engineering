"""
E2E tests for CAIPE gateway model registration with external weights.
"""

import pytest


class TestModelRegistration:
    """Test registering models with CAIPE gateway."""

    def test_register_model_with_external_weights(self, mock_caipe_gateway, mock_storage_backend, temp_checkpoint_dir):
        """Test registering a model with external weight URLs."""
        # Export checkpoint
        checkpoint_path = temp_checkpoint_dir / "model_v1"
        checkpoint_path.mkdir()

        exported = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="model_v1",
        )

        urls = [f["url"] for f in exported]

        # Register with gateway
        result = mock_caipe_gateway.register_model(
            name="llama-2-7b-custom",
            serving_config={
                "model_id": "model_v1",
                "external_weights_urls": urls,
                "max_num_seqs": 128,
                "gpu_memory_utilization": 0.8,
            },
        )

        assert "id" in result
        assert result["status"] == "ready"

    def test_register_model_with_metadata(self, mock_caipe_gateway):
        """Test registering model with custom metadata."""
        result = mock_caipe_gateway.register_model(
            name="llama-2-7b-custom",
            serving_config={
                "model_id": "run1_v1",
                "external_weights_urls": ["https://example.com/weights?sig=1"],
            },
            metadata={
                "task": "instruction_following",
                "base_model": "meta-llama/Llama-2-7b",
                "fine_tune_dataset": "custom_data",
                "training_steps": 10000,
            },
        )

        model = mock_caipe_gateway.get_model(result["id"])
        assert model["metadata"]["task"] == "instruction_following"
        assert model["metadata"]["training_steps"] == 10000

    def test_list_registered_models(self, mock_caipe_gateway):
        """Test listing all registered models."""
        # Register multiple models
        for i in range(3):
            mock_caipe_gateway.register_model(
                name=f"model-{i}",
                serving_config={"model_id": f"model_{i}"},
            )

        models = mock_caipe_gateway.list_models()
        assert len(models) == 3

    def test_get_model_details(self, mock_caipe_gateway):
        """Test retrieving details of a registered model."""
        result = mock_caipe_gateway.register_model(
            name="test-model",
            serving_config={
                "model_id": "test",
                "external_weights_urls": ["https://example.com/weights?sig=1"],
            },
        )

        model = mock_caipe_gateway.get_model(result["id"])

        assert model["name"] == "test-model"
        assert "serving_config" in model
        assert model["status"] == "ready"

    def test_register_multiple_models_concurrently(self, mock_caipe_gateway):
        """Test registering multiple models concurrently."""
        import concurrent.futures

        def register_model_i(i):
            return mock_caipe_gateway.register_model(
                name=f"concurrent-model-{i}",
                serving_config={"model_id": f"model_{i}"},
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            results = list(executor.map(register_model_i, range(3)))

        assert len(results) == 3
        assert all(r["status"] == "ready" for r in results)

    def test_register_model_with_different_backends(self, mock_caipe_gateway):
        """Test registering models with different serving backends."""
        backends = ["vllm", "text-generation-inference"]

        for backend in backends:
            result = mock_caipe_gateway.register_model(
                name=f"model-{backend}",
                serving_config={
                    "serving_backend": backend,
                    "model_id": f"model_{backend}",
                },
            )

            assert result["status"] == "ready"

    def test_register_model_idempotency(self, mock_caipe_gateway):
        """Test that registering the same model twice is handled correctly."""
        config = {
            "model_id": "idempotent_model",
            "external_weights_urls": ["https://example.com/weights?sig=1"],
        }

        result1 = mock_caipe_gateway.register_model(
            name="idempotent",
            serving_config=config,
        )

        result2 = mock_caipe_gateway.register_model(
            name="idempotent",
            serving_config=config,
        )

        # Both should succeed (might update or create new)
        assert result1["status"] == "ready"
        assert result2["status"] == "ready"

    def test_register_model_with_lora_config(self, mock_caipe_gateway, test_lora_configs):
        """Test registering a model with LoRA adapters."""
        result = mock_caipe_gateway.register_model(
            name="llama-with-lora",
            serving_config={
                "model_id": "llama-2-7b",
                "external_weights_urls": ["https://example.com/base?sig=1"],
                "lora_adapters": test_lora_configs,
            },
            metadata={
                "adapters": list(test_lora_configs.keys()),
            },
        )

        model = mock_caipe_gateway.get_model(result["id"])
        assert "adapters" in model["metadata"]
        assert len(model["metadata"]["adapters"]) == 2


class TestGatewayInference:
    """Test inference through CAIPE gateway."""

    def test_inference_via_gateway(self, mock_caipe_gateway):
        """Test running inference through the gateway."""
        # Register model
        result = mock_caipe_gateway.register_model(
            name="test-model",
            serving_config={"model_id": "test"},
        )
        model_id = result["id"]

        # Run inference
        inference_result = mock_caipe_gateway.inference(
            model_id=model_id,
            prompt="What is AI?",
        )

        assert inference_result["model"] == model_id
        assert "response" in inference_result
        assert "tokens" in inference_result

    def test_batch_inference_via_gateway(self, mock_caipe_gateway):
        """Test batch inference through the gateway."""
        # Register model
        result = mock_caipe_gateway.register_model(
            name="batch-model",
            serving_config={"model_id": "batch"},
        )
        model_id = result["id"]

        # Batch inference
        prompts = [
            "What is AI?",
            "Explain ML",
            "Describe deep learning",
        ]

        results = []
        for prompt in prompts:
            inference_result = mock_caipe_gateway.inference(
                model_id=model_id,
                prompt=prompt,
            )
            results.append(inference_result)

        assert len(results) == len(prompts)
        assert all(r["model"] == model_id for r in results)

    def test_inference_on_nonexistent_model_fails(self, mock_caipe_gateway):
        """Test that inference on unregistered model fails."""
        with pytest.raises(ValueError, match="not found"):
            mock_caipe_gateway.inference(
                model_id="nonexistent_model",
                prompt="Test",
            )

    def test_inference_respects_max_tokens(self, mock_caipe_gateway):
        """Test that gateway passes max_tokens to backend."""
        result = mock_caipe_gateway.register_model(
            name="max-tokens-model",
            serving_config={"model_id": "test"},
        )
        model_id = result["id"]

        inference_result = mock_caipe_gateway.inference(
            model_id=model_id,
            prompt="Test",
            max_tokens=50,
        )

        assert "tokens" in inference_result

    def test_concurrent_inference_requests(self, mock_caipe_gateway):
        """Test concurrent inference requests to the same model."""
        result = mock_caipe_gateway.register_model(
            name="concurrent-model",
            serving_config={"model_id": "test"},
        )
        model_id = result["id"]

        import concurrent.futures

        def run_inference(i):
            return mock_caipe_gateway.inference(
                model_id=model_id,
                prompt=f"Prompt {i}",
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(run_inference, range(5)))

        assert len(results) == 5
        assert all(r["model"] == model_id for r in results)
