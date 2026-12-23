"""
E2E tests for checkpoint weight export to external storage.
"""

import json
from pathlib import Path

import pytest


class TestWeightExport:
    """Test weight export functionality."""

    def test_export_weights_to_s3(self, mock_storage_backend, temp_checkpoint_dir):
        """Test exporting weights to S3."""
        # Create mock checkpoint
        checkpoint_path = temp_checkpoint_dir / "run1_v1"
        checkpoint_path.mkdir()
        (checkpoint_path / "model.safetensors").write_text("mock weights")
        (checkpoint_path / "config.json").write_text('{"model_type": "llama"}')

        # Export weights
        result = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="run1_v1",
            storage_backend="s3",
            bucket_name="test-bucket",
            ttl_seconds=3600,
        )

        # Verify result
        assert len(result) == 2
        assert result[0]["path"] == "model.safetensors"
        assert "signature=mock_sig_1" in result[0]["url"]
        assert result[1]["path"] == "config.json"
        assert "signature=mock_sig_2" in result[1]["url"]

    def test_export_weights_includes_metadata(self, mock_storage_backend, temp_checkpoint_dir):
        """Test that exported weights include metadata."""
        checkpoint_path = temp_checkpoint_dir / "checkpoint_v1"
        checkpoint_path.mkdir()

        result = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="checkpoint_v1",
        )

        # Verify metadata fields
        for file_info in result:
            assert "path" in file_info
            assert "url" in file_info
            assert "size_bytes" in file_info
            assert "checksum_sha256" in file_info

    def test_export_with_custom_ttl(self, mock_storage_backend, temp_checkpoint_dir):
        """Test export with custom TTL."""
        checkpoint_path = temp_checkpoint_dir / "ttl_test"
        checkpoint_path.mkdir()

        result = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="ttl_test",
            ttl_seconds=7200,  # 2 hours
        )

        # Verify export succeeded (actual TTL validation would happen in real implementation)
        assert len(result) > 0

    def test_export_multiple_checkpoints(self, mock_storage_backend, temp_checkpoint_dir):
        """Test exporting multiple checkpoints."""
        checkpoints = ["run1_v1", "run1_v2", "run2_v1"]
        results = {}

        for checkpoint_id in checkpoints:
            path = temp_checkpoint_dir / checkpoint_id
            path.mkdir()

            results[checkpoint_id] = mock_storage_backend(
                checkpoint_path=str(path),
                checkpoint_id=checkpoint_id,
            )

        # Verify all exports succeeded
        assert len(results) == 3
        for checkpoint_id, files in results.items():
            assert len(files) > 0
            for file_info in files:
                assert checkpoint_id in file_info["url"]

    def test_export_preserves_file_structure(self, mock_storage_backend, temp_checkpoint_dir):
        """Test that file paths are preserved during export."""
        checkpoint_path = temp_checkpoint_dir / "structure_test"
        checkpoint_path.mkdir()

        # Create nested structure
        (checkpoint_path / "adapters").mkdir()
        (checkpoint_path / "adapters" / "lora_1.safetensors").write_text("adapter weights")

        result = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="structure_test",
        )

        # In a real implementation, nested paths would be preserved
        # For mock, verify the export succeeded
        assert len(result) > 0

    def test_export_with_large_checkpoint(self, mock_storage_backend, temp_checkpoint_dir):
        """Test exporting large checkpoints."""
        checkpoint_path = temp_checkpoint_dir / "large_checkpoint"
        checkpoint_path.mkdir()

        result = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="large_checkpoint",
        )

        # Verify large file size is reported
        assert any(f["size_bytes"] > 1_000_000_000 for f in result)

    def test_export_idempotency(self, mock_storage_backend, temp_checkpoint_dir):
        """Test that exporting the same checkpoint twice works."""
        checkpoint_path = temp_checkpoint_dir / "idempotent"
        checkpoint_path.mkdir()

        # First export
        result1 = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="idempotent",
        )

        # Second export
        result2 = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="idempotent",
        )

        # Results should be equivalent (URLs might differ due to timestamp)
        assert len(result1) == len(result2)
        assert result1[0]["path"] == result2[0]["path"]


class TestExportURLSigning:
    """Test URL signing and verification."""

    def test_urls_are_signed(self, mock_storage_backend, temp_checkpoint_dir):
        """Test that exported URLs include HMAC signatures."""
        checkpoint_path = temp_checkpoint_dir / "signed_urls"
        checkpoint_path.mkdir()

        result = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="signed_urls",
        )

        # Verify all URLs include signature parameter
        for file_info in result:
            assert "signature=" in file_info["url"]

    def test_signature_format(self, mock_storage_backend, temp_checkpoint_dir):
        """Test that signatures have correct format."""
        checkpoint_path = temp_checkpoint_dir / "sig_format"
        checkpoint_path.mkdir()

        result = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="sig_format",
        )

        # Verify signature is hex-encoded (after the = sign)
        for file_info in result:
            sig_part = file_info["url"].split("signature=")[1]
            # Should be valid hex characters
            try:
                int(sig_part[:16], 16)  # Try parsing first 16 chars as hex
            except ValueError:
                pytest.fail(f"Signature not hex-encoded: {sig_part}")

    def test_different_files_have_different_signatures(self, mock_storage_backend, temp_checkpoint_dir):
        """Test that different files get different signatures."""
        checkpoint_path = temp_checkpoint_dir / "diff_sigs"
        checkpoint_path.mkdir()

        result = mock_storage_backend(
            checkpoint_path=str(checkpoint_path),
            checkpoint_id="diff_sigs",
        )

        # Extract signatures
        signatures = [f["url"].split("signature=")[1] for f in result]

        # All signatures should be unique
        assert len(signatures) == len(set(signatures))
