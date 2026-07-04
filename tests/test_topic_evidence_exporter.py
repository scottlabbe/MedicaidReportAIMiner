import copy
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from services.topic_evidence.exporter import (
    generate_signing_keypair,
    load_private_key,
    load_public_key,
    sign_bundle,
    validate_bundle,
    verify_bundle_signature,
)


def valid_unsigned_bundle():
    return {
        "schemaVersion": "topic-evidence-bundle/1",
        "bundleId": str(uuid.uuid4()),
        "bundleKind": "reviewed-report-snapshot-delta",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "producer": {
            "sourceSystem": "medicaid-report-ai-miner",
            "codeRevision": "test-revision",
            "classificationRunId": str(uuid.uuid4()),
        },
        "taxonomy": {"version": "1", "sha256": "a" * 64},
        "classifier": {
            "provider": "openai",
            "model": "test-model",
            "modelRevision": None,
            "promptVersion": "topic-prompt/1",
            "outputSchemaVersion": "topic-proposal/1",
        },
        "reports": [],
    }


class TopicEvidenceExporterTests(unittest.TestCase):
    def test_signature_detects_payload_tampering(self):
        private_key = Ed25519PrivateKey.generate()
        bundle = sign_bundle(valid_unsigned_bundle(), private_key, key_id="test-key")
        verify_bundle_signature(bundle, private_key.public_key())

        tampered = copy.deepcopy(bundle)
        tampered["producer"]["codeRevision"] = "tampered"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_bundle_signature(tampered, private_key.public_key())

    def test_signature_detects_signature_tampering(self):
        private_key = Ed25519PrivateKey.generate()
        bundle = sign_bundle(valid_unsigned_bundle(), private_key, key_id="test-key")
        signature = bundle["integrity"]["detachedSignature"]
        bundle["integrity"]["detachedSignature"] = (
            ("B" if signature[0] == "A" else "A") + signature[1:]
        )
        with self.assertRaises(InvalidSignature):
            verify_bundle_signature(bundle, private_key.public_key())

    def test_generated_keypair_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            private_path = Path(directory) / "private.pem"
            public_path = Path(directory) / "public.pem"
            generate_signing_keypair(private_path, public_path)
            bundle = sign_bundle(
                valid_unsigned_bundle(),
                load_private_key(private_path),
                key_id="test-key",
            )
            verify_bundle_signature(bundle, load_public_key(public_path))
            self.assertEqual(private_path.stat().st_mode & 0o777, 0o600)

    def test_bundle_matches_website_contract(self):
        private_key = Ed25519PrivateKey.generate()
        bundle = sign_bundle(valid_unsigned_bundle(), private_key, key_id="test-key")
        contract = (
            Path(__file__).resolve().parents[2]
            / "MedicaidAuditIntelligence"
            / "shared"
            / "contracts"
            / "topic-evidence-bundle-v1.schema.json"
        )
        if not contract.is_file():
            self.skipTest("Website contract repository is not checked out")
        validate_bundle(bundle, contract)


if __name__ == "__main__":
    unittest.main()
