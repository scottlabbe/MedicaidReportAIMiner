import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from services.research_agent.config import ResearchAgentConfig
from services.research_agent.evidence_reducer import reduce_evidence
from services.research_agent.intent import parse_research_intent
from services.research_agent.quality_checks import (
    _duplicate_sentences,
    _money_values,
    validate_report,
)
from services.research_agent.query_catalog import (
    build_evidence_queries,
    build_report_discovery_query,
)
from services.research_agent.report_writer import (
    ResearchReportWriter,
    _excerpt,
    _financial_items,
    _recommendation_items,
    _select_themes,
)
from services.research_agent.retrieval import ResearchRetriever, validate_read_only_sql
from services.research_agent.service import ResearchAgentService
from services.research_agent.types import (
    Citation,
    EvidenceItem,
    QueryExecution,
    QuerySpec,
    ResearchRequest,
    ThemeSummary,
)


REPORT_ROWS = [
    {
        "report_id": 118,
        "report_title": "Capitation Payments for Deceased Enrollees",
        "audit_organization": "HHS OIG",
        "state": "US",
        "publication_date": "2025-12-01",
        "original_report_source_url": "https://example.test/118.pdf",
        "audit_scope": "Managed care capitation payments",
    },
    {
        "report_id": 119,
        "report_title": "Enrollment Controls Audit",
        "audit_organization": "State Auditor",
        "state": "IL",
        "publication_date": "2025-06-01",
        "original_report_source_url": "https://example.test/119.pdf",
        "audit_scope": "Managed care enrollment controls",
    },
]

FINDING_ROWS = [
    {
        "finding_id": 10,
        "report_id": 118,
        "report_title": "Capitation Payments for Deceased Enrollees",
        "finding_text": "The state made improper capitation payments for deceased enrollees.",
        "severity_score": 8,
        "severity_label": "significant_deficiency",
        "extracted_amount_cents": 830_000_000,
        "financial_impact": None,
    },
    {
        "finding_id": 11,
        "report_id": 119,
        "report_title": "Enrollment Controls Audit",
        "finding_text": "Enrollment controls did not identify out-of-state members.",
        "severity_score": 7,
        "severity_label": "deficiency",
        "extracted_amount_cents": None,
        "financial_impact": None,
    },
]

RECOMMENDATION_ROWS = [
    {
        "recommendation_id": 20,
        "report_id": 118,
        "report_title": "Capitation Payments for Deceased Enrollees",
        "recommendation_text": "Recover overpayments and improve enrollment matching.",
        "category": "payments",
        "subcategory": "recovery",
    }
]


class _Mappings:
    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return self.rows


class _Result:
    def __init__(self, rows):
        self.rows = rows

    def mappings(self):
        return _Mappings(self.rows)


class _Session:
    def __init__(self, rows=None, error=None):
        self.rows = rows or []
        self.error = error
        self.closed = False
        self.rollback_count = 0
        self.execute_count = 0

    def execute(self, statement, params=None):
        self.execute_count += 1
        if self.execute_count <= 2:  # SET TRANSACTION READ ONLY; SET LOCAL timeout
            return _Result([])
        if self.error:
            raise self.error
        return _Result(self.rows)

    def rollback(self):
        self.rollback_count += 1

    def close(self):
        self.closed = True


class _SessionFactory:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.sessions = []

    def __call__(self):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            session = _Session(error=outcome)
        else:
            session = _Session(rows=outcome)
        self.sessions.append(session)
        return session


def _executions():
    return [
        QueryExecution(
            query_id="reports.discovery",
            family="reports",
            ok=True,
            rows=REPORT_ROWS,
            row_count=len(REPORT_ROWS),
        ),
        QueryExecution(
            query_id="findings.by_report_ids",
            family="findings",
            ok=True,
            rows=FINDING_ROWS,
            row_count=len(FINDING_ROWS),
        ),
        QueryExecution(
            query_id="recommendations.by_report_ids",
            family="recommendations",
            ok=True,
            rows=RECOMMENDATION_ROWS,
            row_count=len(RECOMMENDATION_ROWS),
        ),
    ]


def _structured_report(findings: str) -> str:
    return (
        "# Managed Care\n\n"
        "## Executive Summary\n\nSummary.\n\n"
        f"## Key Findings\n\n{findings}\n\n"
        "## Financial Exposure\n\nNo structured amounts.\n\n"
        "## Priority Audit Procedures\n\n1. Test the complete population.\n\n"
        "## Questions for Agency Leaders\n\n- Can the agency reconcile its records?\n\n"
        "## Scope and Evidence\n\nThis is a risk-focused evidence set.\n\n"
        "## Sources\n\n- [R118] Source\n"
    )


class ResearchIntentTests(unittest.TestCase):
    def test_extracts_topic_dates_and_dimensions(self):
        intent = parse_research_intent(
            "Summarize managed care findings and recommendations from 2022 through 2026"
        )
        self.assertEqual(intent.topic_terms[0], "managed care")
        self.assertEqual(intent.topic, "managed care")
        self.assertEqual(str(intent.date_start), "2022-01-01")
        self.assertEqual(str(intent.date_end), "2026-12-31")
        self.assertIn("findings", intent.requested_dimensions)
        self.assertIn("recommendations", intent.requested_dimensions)

    def test_question_words_do_not_leak_into_topic(self):
        intent = parse_research_intent(
            "What are the most common Medicaid managed care audit findings and recommendations?"
        )
        self.assertEqual(intent.topic, "managed care")

    def test_multiword_data_quality_topics_are_preserved(self):
        intent = parse_research_intent(
            "Summarize findings involving encounter data, data quality, reporting accuracy, "
            "coding errors, and incomplete records"
        )
        self.assertEqual(
            intent.topic_terms[:5],
            [
                "encounter data",
                "data quality",
                "reporting accuracy",
                "coding errors",
                "incomplete records",
            ],
        )
        self.assertNotIn("involving", intent.topic_terms)

    def test_query_family_is_typed_not_inferred_from_prose(self):
        intent = parse_research_intent("Compare managed care findings and recommendations")
        queries = build_evidence_queries(intent, [118, 119], row_limit=50)
        self.assertEqual([item.family for item in queries], ["findings", "recommendations"])

    def test_report_discovery_ranks_term_matches_before_recency(self):
        intent = parse_research_intent("Summarize data quality and reporting accuracy")
        query = build_report_discovery_query(intent, row_limit=25)
        self.assertIn("AS relevance_score", query.sql)
        self.assertIn("ORDER BY relevance_score DESC", query.sql)
        self.assertTrue(query.sql.endswith("LIMIT 25"))


class RetrievalTests(unittest.TestCase):
    def test_rejects_write_sql(self):
        with self.assertRaises(ValueError):
            validate_read_only_sql("DELETE FROM reports")

    def test_uses_and_closes_independent_sessions(self):
        factory = _SessionFactory([[{"report_id": 1}], [{"report_id": 2}]])
        retriever = ResearchRetriever(factory, statement_timeout_ms=1000)
        spec = QuerySpec(
            query_id="reports.test",
            family="reports",
            sql="SELECT 1 AS report_id",
        )
        first = retriever.execute(spec)
        second = retriever.execute(spec)
        self.assertTrue(first.ok)
        self.assertTrue(second.ok)
        self.assertEqual(len(factory.sessions), 2)
        self.assertTrue(all(session.closed for session in factory.sessions))
        self.assertTrue(all(session.rollback_count == 1 for session in factory.sessions))

    def test_failed_session_does_not_poison_next_query(self):
        factory = _SessionFactory([RuntimeError("transaction aborted"), [{"report_id": 2}]])
        retriever = ResearchRetriever(factory, statement_timeout_ms=1000)
        spec = QuerySpec(
            query_id="reports.test",
            family="reports",
            sql="SELECT 1 AS report_id",
        )
        failed = retriever.execute(spec)
        succeeded = retriever.execute(spec)
        self.assertFalse(failed.ok)
        self.assertTrue(succeeded.ok)
        self.assertIsNot(factory.sessions[0], factory.sessions[1])
        self.assertTrue(all(session.closed for session in factory.sessions))


class EvidenceAndWritingTests(unittest.TestCase):
    def test_reducer_deduplicates_and_separates_themes(self):
        intent = parse_research_intent("Summarize managed care findings and recommendations")
        executions = _executions()
        executions[1].rows.append(dict(FINDING_ROWS[0]))
        executions[1].row_count += 1
        bundle = reduce_evidence(intent, executions)
        self.assertEqual(bundle.status, "complete")
        self.assertEqual(
            {theme.theme_id for theme in bundle.themes},
            {"payments-capitation", "eligibility-enrollment"},
        )
        finding_ids = [
            item.evidence_id for item in bundle.evidence if item.evidence_type == "finding"
        ]
        self.assertEqual(finding_ids.count("finding-10"), 1)

    def test_deterministic_report_passes_quality_budget(self):
        intent = parse_research_intent("Summarize managed care findings and recommendations")
        bundle = reduce_evidence(intent, _executions())
        config = ResearchAgentConfig(use_llm_writer=False, persist_artifacts=False)
        report = ResearchReportWriter(config).write_deterministic(bundle)
        quality = validate_report(
            report,
            bundle,
            max_scope_note_words=80,
            max_caveat_phrases=2,
        )
        self.assertTrue(quality.passed, quality.issues)
        self.assertIn("[R118]", report)
        self.assertIn("## Financial Exposure", report)
        self.assertIn("## Priority Audit Procedures", report)
        self.assertIn("**Evidence strength:**", report)
        self.assertNotIn("Methodology", report)
        self.assertNotIn("Limitations and caveats", report)

    def test_data_quality_report_uses_readable_title(self):
        intent = parse_research_intent(
            "Summarize findings involving encounter data, data quality, and reporting accuracy"
        )
        bundle = reduce_evidence(intent, _executions())
        report = ResearchReportWriter(
            ResearchAgentConfig(use_llm_writer=False, persist_artifacts=False)
        ).write_deterministic(bundle)
        self.assertTrue(
            report.startswith(
                "# Medicaid Data Quality and Reporting: Recurring Findings and Audit Priorities"
            )
        )

    def test_other_controls_theme_is_not_selected_for_public_report(self):
        intent = parse_research_intent("Summarize managed care findings")
        bundle = reduce_evidence(intent, _executions())
        bundle.themes.insert(
            0,
            ThemeSummary(
                theme_id="other-controls",
                title="Other control and compliance issues",
                conclusion="Catch-all evidence.",
                report_ids=[118, 119],
                report_count=2,
                evidence_count=20,
                confidence="moderate",
            ),
        )
        selected = _select_themes(bundle, 5)
        self.assertNotIn("other-controls", [theme.theme_id for theme in selected])

    def test_requested_dimension_summaries_are_rendered(self):
        intent = parse_research_intent(
            "Compare managed care severity by state and show publication trends"
        )
        bundle = reduce_evidence(intent, _executions())
        config = ResearchAgentConfig(
            use_llm_writer=False,
            persist_artifacts=False,
            max_themes=5,
        )
        report = ResearchReportWriter(config).write_deterministic(bundle)
        self.assertIn("### Geographic coverage", report)
        self.assertIn("### Publication trend", report)
        self.assertIn("### Severity profile", report)

    def test_quality_checker_rejects_process_language_and_repetition(self):
        intent = parse_research_intent("Summarize managed care findings")
        bundle = reduce_evidence(intent, _executions())
        report = (
            "# Report\n\n## Findings\n\n"
            "The SQL query failed during the retrieval attempt and needs a retry. "
            "The SQL query failed during the retrieval attempt and needs a retry.\n"
        )
        quality = validate_report(
            report,
            bundle,
            max_scope_note_words=80,
            max_caveat_phrases=2,
        )
        self.assertFalse(quality.passed)
        self.assertGreater(quality.metrics["process_language_count"], 0)
        self.assertGreater(quality.metrics["duplicate_sentence_count"], 0)

    def test_quality_checker_accepts_display_precision_rounding(self):
        intent = parse_research_intent("Summarize managed care findings")
        bundle = reduce_evidence(intent, _executions())
        bundle.themes[0].key_amounts = [1_050_000_000, 1_873_100_000_000]
        report = _structured_report(
            "Documented amounts include $1.1 billion and $1.9 trillion. "
            "The finding is supported by [R118]."
        )
        quality = validate_report(
            report,
            bundle,
            max_scope_note_words=80,
            max_caveat_phrases=2,
        )
        self.assertTrue(quality.passed, quality.issues)

    def test_quality_checker_accepts_scaled_amount_abbreviations(self):
        intent = parse_research_intent("Summarize managed care findings")
        bundle = reduce_evidence(intent, _executions())
        bundle.themes[0].key_amounts = [109_500_000, 1_900_000_000]
        report = _structured_report(
            "Documented amounts include $109.5M and $1.9B [R118]."
        )
        quality = validate_report(
            report,
            bundle,
            max_scope_note_words=80,
            max_caveat_phrases=2,
        )
        self.assertTrue(quality.passed, quality.issues)

    def test_money_parser_does_not_treat_following_word_as_billion(self):
        self.assertEqual(
            _money_values("The agency recovered $290,584 because the claim was corrected."),
            [290_584],
        )

    def test_duplicate_checker_ignores_repeated_table_classifications(self):
        report = (
            "Narrative finding one is long enough to be checked for duplication.\n"
            "| Amount | Classification | Source |\n"
            "|---:|---|---|\n"
            "| 100 | Identified improper amount or overpayment | R27 |\n"
            "| 200 | Identified improper amount or overpayment | R27 |\n"
        )
        self.assertEqual(_duplicate_sentences(report), [])

    def test_financial_table_excludes_mismatched_mixed_and_unclassified_amounts(self):
        intent = parse_research_intent("Summarize data quality financial findings")
        bundle = reduce_evidence(intent, _executions())
        good = EvidenceItem(
            evidence_id="finding-good",
            evidence_type="finding",
            report_id=119,
            report_title="EVV Review",
            text="$14.5 billion in services did not have matching EVV records.",
            amount_dollars=14_500_000_000,
        )
        mismatch = EvidenceItem(
            evidence_id="finding-mismatch",
            evidence_type="finding",
            report_id=118,
            report_title="School Services",
            text="The review estimated $46.8 million in possible savings.",
            amount_dollars=1_900_000_000_000,
        )
        mixed = EvidenceItem(
            evidence_id="finding-mixed",
            evidence_type="finding",
            report_id=118,
            report_title="National Estimate",
            text="$100 billion in improper payments for Medicare and Medicaid.",
            amount_dollars=100_000_000_000,
        )
        volume = EvidenceItem(
            evidence_id="finding-volume",
            evidence_type="finding",
            report_id=119,
            report_title="Payment Volume",
            text="$7.6 billion in fee-for-service payments was processed.",
            amount_dollars=7_600_000_000,
        )
        bundle.evidence.extend([good, mismatch, mixed, volume])
        theme = ThemeSummary(
            theme_id="data-reporting",
            title="Data quality and reporting",
            conclusion="Data was incomplete.",
            report_ids=[118, 119],
            report_count=2,
            evidence_count=4,
            supporting_evidence_ids=[
                good.evidence_id,
                mismatch.evidence_id,
                mixed.evidence_id,
                volume.evidence_id,
            ],
            confidence="moderate",
        )
        selected = _financial_items(bundle, [theme])
        self.assertEqual([item.evidence_id for item in selected], ["finding-good"])

    def test_priority_recommendations_cover_multiple_themes_and_reports(self):
        intent = parse_research_intent("Summarize data quality recommendations")
        bundle = reduce_evidence(intent, _executions())
        second = EvidenceItem(
            evidence_id="recommendation-21",
            evidence_type="recommendation",
            report_id=119,
            report_title="Enrollment Controls Audit",
            text="Reconcile enrollment changes to monthly capitation reports.",
            category="eligibility",
        )
        bundle.evidence.append(second)
        themes = [
            ThemeSummary(
                theme_id="payments-capitation",
                title="Payments and capitation",
                conclusion="Payment controls were weak.",
                report_ids=[118],
                supporting_evidence_ids=["finding-10"],
            ),
            ThemeSummary(
                theme_id="eligibility-enrollment",
                title="Eligibility and enrollment controls",
                conclusion="Enrollment controls were weak.",
                report_ids=[119],
                supporting_evidence_ids=["finding-11"],
            ),
        ]
        selected = _recommendation_items(bundle, themes)
        self.assertEqual({item.report_id for item in selected[:2]}, {118, 119})

    def test_sources_include_every_report_referenced_in_the_report(self):
        intent = parse_research_intent("Summarize data quality recommendations")
        bundle = reduce_evidence(intent, _executions())
        bundle.citations = [
            Citation(
                report_id=report_id,
                report_title=f"Report {report_id}",
                source_url=f"https://example.test/{report_id}",
            )
            for report_id in range(1, 17)
        ]
        bundle.evidence = [
            EvidenceItem(
                evidence_id=f"finding-{report_id}",
                evidence_type="finding",
                report_id=report_id,
                report_title=f"Report {report_id}",
                text=f"Data record issue documented in report {report_id}.",
            )
            for report_id in range(1, 16)
        ]
        bundle.evidence.append(
            EvidenceItem(
                evidence_id="recommendation-16",
                evidence_type="recommendation",
                report_id=16,
                report_title="Report 16",
                text="Reconcile encounter data to accepted submissions.",
            )
        )
        bundle.themes = [
            ThemeSummary(
                theme_id=f"theme-{index}",
                title=f"Data quality theme {index}",
                conclusion=f"Data quality conclusion {index}.",
                report_ids=(
                    list(range((index * 3) + 1, (index * 3) + 4))
                    + ([16] if index == 0 else [])
                ),
                report_count=4 if index == 0 else 3,
                evidence_count=4 if index == 0 else 3,
                supporting_evidence_ids=[
                    f"finding-{report_id}"
                    for report_id in range((index * 3) + 1, (index * 3) + 4)
                ],
                confidence="moderate",
            )
            for index in range(5)
        ]
        report = ResearchReportWriter(
            ResearchAgentConfig(use_llm_writer=False, persist_artifacts=False)
        ).write_deterministic(bundle)
        sources = report.split("## Sources", 1)[1]
        for report_id in range(1, 17):
            self.assertIn(f"[R{report_id}]", sources)

    def test_excerpt_never_truncates_inside_scaled_amount(self):
        item = EvidenceItem(
            evidence_id="finding-99",
            evidence_type="finding",
            report_id=118,
            report_title="Long finding",
            text=("x" * 171) + " $2.8 million in questioned payments.",
        )
        excerpt = _excerpt(item)
        self.assertNotIn("$2.8", excerpt)
        self.assertTrue(excerpt.endswith("..."))

    def test_quality_checker_requires_markdown_report_structure(self):
        intent = parse_research_intent("Summarize managed care findings")
        bundle = reduce_evidence(intent, _executions())
        quality = validate_report(
            "Conclusions: Payment controls were weak [R118].",
            bundle,
            max_scope_note_words=80,
            max_caveat_phrases=2,
        )
        self.assertFalse(quality.passed)
        self.assertEqual(quality.metrics["missing_required_section_count"], 8)

    def test_quality_checker_rejects_control_characters_and_null_sources(self):
        intent = parse_research_intent("Summarize managed care findings")
        bundle = reduce_evidence(intent, _executions())
        report = _structured_report(
            "States\x19 records were incomplete [R118]. source_url: null"
        )
        quality = validate_report(
            report,
            bundle,
            max_scope_note_words=80,
            max_caveat_phrases=2,
        )
        self.assertFalse(quality.passed)
        self.assertEqual(quality.metrics["invalid_control_character_count"], 1)
        self.assertEqual(quality.metrics["null_source_placeholder_count"], 1)

    def test_quality_checker_requires_depth_for_large_evidence_sets(self):
        intent = parse_research_intent("Summarize managed care findings")
        bundle = reduce_evidence(intent, _executions())
        bundle.citations = bundle.citations * 4
        bundle.themes = bundle.themes * 2
        quality = validate_report(
            _structured_report("Payment controls were weak [R118]."),
            bundle,
            max_scope_note_words=80,
            max_caveat_phrases=2,
        )
        self.assertFalse(quality.passed)
        self.assertEqual(quality.metrics["minimum_report_words_applied"], 900)
        self.assertTrue(any("minimum is 900" in issue for issue in quality.issues))


class ServiceTests(unittest.TestCase):
    def test_service_generates_concise_report_from_three_independent_queries(self):
        factory = _SessionFactory([REPORT_ROWS, FINDING_ROWS, RECOMMENDATION_ROWS])
        config = ResearchAgentConfig(use_llm_writer=False, persist_artifacts=False)
        service = ResearchAgentService(session_factory=factory, config=config)
        result = service.run(
            ResearchRequest(query="Summarize managed care findings and recommendations")
        )
        self.assertEqual(result.status, "complete")
        self.assertTrue(result.quality.passed, result.quality.issues)
        self.assertIn("## Key Findings", result.report_markdown_public)
        self.assertIn("## Scope and Evidence", result.report_markdown_public)
        self.assertEqual(len(factory.sessions), 3)
        self.assertTrue(all(session.closed for session in factory.sessions))

    def test_service_returns_status_message_instead_of_failure_report(self):
        factory = _SessionFactory([RuntimeError("database unavailable")])
        config = ResearchAgentConfig(use_llm_writer=False, persist_artifacts=False)
        service = ResearchAgentService(session_factory=factory, config=config)
        result = service.run(ResearchRequest(query="Summarize managed care findings"))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.report_markdown_public, "")
        self.assertIn("could not be completed", result.message_markdown)

    def test_service_persists_diagnostics_outside_database(self):
        factory = _SessionFactory([REPORT_ROWS, FINDING_ROWS, RECOMMENDATION_ROWS])
        with TemporaryDirectory() as directory:
            config = ResearchAgentConfig(
                use_llm_writer=False,
                persist_artifacts=True,
                artifact_root=directory,
            )
            result = ResearchAgentService(
                session_factory=factory,
                config=config,
            ).run(
                ResearchRequest(
                    query="Summarize managed care findings and recommendations"
                )
            )
            paths = result.diagnostics["output_paths"]
            self.assertTrue(Path(paths["run_summary_json"]).exists())
            self.assertTrue(Path(paths["final_report_md"]).exists())


if __name__ == "__main__":
    unittest.main()
