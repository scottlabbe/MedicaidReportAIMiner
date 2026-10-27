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


def agent_reviewed_report_entry():
    return {
        "sourceIdentity": {"reportUid": str(uuid.uuid4())},
        "websiteIdentity": {"reportId": 1},
        "sourceContentSha256": "b" * 64,
        "classifierInputSha256": "c" * 64,
        "review": {
            "state": "complete",
            "reviewId": str(uuid.uuid4()),
            "reviewerId": "agent:topic-auto-review/v1",
            "completedAt": datetime.now(timezone.utc).isoformat(),
            "origin": "agent",
            "auditStatus": "unaudited",
            "autoFlags": [
                {"code": "defaulted-exclude", "topicKey": "managed-care"},
                {"code": "sampled"},
            ],
        },
        "replacement": {
            "mode": "replace-all-reviewed-topics",
            "previousAssignmentSetSha256": None,
            "retireTopicKeys": [],
        },
        "assignments": [
            {
                "assignmentUid": str(uuid.uuid4()),
                "topicKey": "rebates",
                "operation": "activate",
                "rationale": "Findings describe rebate collection failures.",
                "modelConfidence": 0.91,
                "confidenceCalibrated": False,
                "evidence": [
                    {
                        "sourceType": "finding",
                        "sourceUid": str(uuid.uuid4()),
                        "websiteId": 10,
                        "textSha256": "d" * 64,
                        "snapshot": "The agency did not collect rebates.",
                        "rank": 1,
                    }
                ],
            }
        ],
        "validation": {
            "status": "valid",
            "checks": [
                "review-complete",
                "report-active-and-visible",
                "classifier-input-current",
            ],
        },
    }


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

    def website_contract_path(self):
        contract = (
            Path(__file__).resolve().parents[2]
            / "MedicaidAuditIntelligence"
            / "shared"
            / "contracts"
            / "topic-evidence-bundle-v1.schema.json"
        )
        if not contract.is_file():
            self.skipTest("Website contract repository is not checked out")
        return contract

    def test_bundle_matches_website_contract(self):
        private_key = Ed25519PrivateKey.generate()
        bundle = sign_bundle(valid_unsigned_bundle(), private_key, key_id="test-key")
        validate_bundle(bundle, self.website_contract_path())

    def test_agent_review_provenance_matches_website_contract(self):
        private_key = Ed25519PrivateKey.generate()
        unsigned = valid_unsigned_bundle()
        unsigned["reports"] = [agent_reviewed_report_entry()]
        bundle = sign_bundle(unsigned, private_key, key_id="test-key")
        validate_bundle(bundle, self.website_contract_path())

    def test_review_without_provenance_still_matches_contract(self):
        private_key = Ed25519PrivateKey.generate()
        unsigned = valid_unsigned_bundle()
        entry = agent_reviewed_report_entry()
        for key in ("origin", "auditStatus", "autoFlags"):
            del entry["review"][key]
        unsigned["reports"] = [entry]
        bundle = sign_bundle(unsigned, private_key, key_id="test-key")
        validate_bundle(bundle, self.website_contract_path())


if __name__ == "__main__":
    unittest.main()
