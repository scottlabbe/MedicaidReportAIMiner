"""Verifier that blocks unsupported claims and uncited outputs."""
from __future__ import annotations

from collections import defaultdict

from ..types import EvidenceItem, FinalAnswer, VerifierIssue, VerifierResult


class Verifier:
    def verify(self, answer: FinalAnswer, evidence: list[EvidenceItem]) -> VerifierResult:
        evidence_ids = {item.evidence_id for item in evidence}
        issues: list[VerifierIssue] = []

        claim_to_citations = defaultdict(list)
        for citation in answer.citations:
            claim_to_citations[citation.claim_id].append(citation)

        if answer.key_findings and not answer.citations:
            issues.append(
                VerifierIssue(
                    claim_id="global",
                    reason="Answer has key findings but no citations",
                )
            )

        for claim_id, citations in claim_to_citations.items():
            for citation in citations:
                if citation.evidence_id not in evidence_ids:
                    issues.append(
                        VerifierIssue(
                            claim_id=claim_id,
                            reason=f"Citation references missing evidence id '{citation.evidence_id}'",
                        )
                    )

        # Basic support check: cited evidence should not all be errors.
        for claim_id, citations in claim_to_citations.items():
            claim_evidence = [item for item in evidence if any(c.evidence_id == item.evidence_id for c in citations)]
            if claim_evidence and all(item.error for item in claim_evidence):
                issues.append(
                    VerifierIssue(
                        claim_id=claim_id,
                        reason="Claim cites only errored tool outputs",
                    )
                )

        return VerifierResult(approved=len(issues) == 0, issues=issues)
