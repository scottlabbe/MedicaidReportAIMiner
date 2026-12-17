import logging
import json
import uuid
from datetime import datetime
from flask import current_app
from app import db
from models import (
    AIProcessingLog,
    Finding,
    GlossaryTerm,
    Keyword,
    Objective,
    Recommendation,
    Report,
    TopicProposalFindingEvidence,
    TopicProposalRecommendationEvidence,
)
from utils.entity_updates import normalize_text_rows, plan_reconciliation
from utils.source_identity import assign_entity_source_uids


def check_duplicate_report(file_hash, filename):
    """
    Check if a report with the same file hash or filename already exists.
    
    Args:
        file_hash: SHA-256 hash of the file
        filename: Original filename of the report
        
    Returns:
        tuple: (is_duplicate, existing_report, reason, is_hidden)
    """
    # Check for exact content match (file hash) - including hidden reports
    existing_report = Report.query.filter_by(file_hash=file_hash).first()
    if existing_report:
        return (True, existing_report, "file_hash", existing_report.hidden)

    # Check for filename match (might be different content) - including hidden reports
    existing_report = Report.query.filter_by(
        original_filename=filename).first()
    if existing_report:
        return (True, existing_report, "filename", existing_report.hidden)

    return (False, None, None, False)


def save_report_to_db(report_data, file_metadata, ai_log):
    """
    Save a report and related data to the database in a transaction.
    
    Args:
        report_data: Extracted report data (ReportData object)
        file_metadata: Tuple of (filename, file_size, file_hash)
        ai_log: AI extraction log data (AIExtractionLog object)
        
    Returns:
        Report: The saved Report object
    """
    try:
        # Start a transaction
        filename, file_size, file_hash = file_metadata

        # Create a new Report object
        # Handle both attribute access (Pydantic) and dictionary access patterns
        is_dict = isinstance(report_data, dict)

        report = Report(
            report_title=report_data['report_title']
            if is_dict else report_data.report_title,
            audit_organization=report_data['audit_organization']
            if is_dict else report_data.audit_organization,
            publication_year=report_data['publication_year']
            if is_dict else report_data.publication_year,
            publication_month=report_data['publication_month']
            if is_dict else report_data.publication_month,
            publication_day=report_data['publication_day']
            if is_dict else report_data.publication_day,
            overall_conclusion=report_data['overall_conclusion']
            if is_dict else report_data.overall_conclusion,
            llm_insight=report_data['llm_insight']
            if is_dict else report_data.llm_insight,
            potential_objective_summary=report_data[
                'potential_objective_summary']
            if is_dict else report_data.potential_objective_summary,
            original_report_source_url=report_data['original_report_source_url']
            if is_dict else report_data.original_report_source_url,
            state=(
                report_data.get('state') if is_dict
                else getattr(report_data, 'state', None)
            ),
            audit_scope=report_data['audit_scope']
            if is_dict else report_data.audit_scope,
            original_filename=filename,
            file_hash=file_hash,
            pdf_storage_path="",  # Empty string as we no longer store PDFs
            file_size_bytes=file_size,
            status='processing',
            processing_status='extracted',
            hidden=True,
            lifecycle_status='quarantined',
            jurisdiction_contract_version='jurisdiction-v1',
            source_jurisdiction_review_status='unresolved',
            jurisdiction_scope_type='unknown',
            jurisdiction_review_status='unresolved')

        # Add the report to the session
        db.session.add(report)
        db.session.flush()  # Flush to get the report ID

        publisher_name = (
            report_data.get('publisher_organization')
            if is_dict
            else getattr(report_data, 'publisher_organization', None)
        )
        from services.publisher.service import stage_publisher_resolution
        stage_publisher_resolution(
            report,
            raw_name=publisher_name,
            source_url=report.original_report_source_url,
        )

        from services.jurisdiction.service import stage_extracted_jurisdictions
        stage_extracted_jurisdictions(
            db.session,
            report,
            report_data,
            source_url=report.original_report_source_url,
            source_content_sha256=report.content_sha256,
        )

        objective_texts = (
            report_data['objectives'] if is_dict else report_data.objectives
        )
        for obj_text, source_uid in zip(
            objective_texts,
            assign_entity_source_uids(report.source_uid, "objective", objective_texts),
        ):
            db.session.add(
                Objective(
                    report_id=report.id,
                    source_uid=source_uid,
                    objective_text=obj_text,
                )
            )

        finding_texts = report_data['findings'] if is_dict else report_data.findings
        for finding_text, source_uid in zip(
            finding_texts,
            assign_entity_source_uids(report.source_uid, "finding", finding_texts),
        ):
            db.session.add(
                Finding(
                    report_id=report.id,
                    source_uid=source_uid,
                    finding_text=finding_text,
                    financial_impact=None,
                )
            )

        recommendation_texts = (
            report_data['recommendations'] if is_dict else report_data.recommendations
        )
        for rec_text, source_uid in zip(
            recommendation_texts,
            assign_entity_source_uids(
                report.source_uid, "recommendation", recommendation_texts
            ),
        ):
            db.session.add(
                Recommendation(
                    report_id=report.id,
                    source_uid=source_uid,
                    recommendation_text=rec_text,
                )
            )

        # Add keywords - with many-to-many relationship
        if is_dict:
            keyword_texts = report_data['extracted_keywords']
        else:
            keyword_texts = report_data.extracted_keywords

        for kw_text in keyword_texts:
            # Check if keyword already exists
            keyword = Keyword.query.filter_by(keyword_text=kw_text).first()
            if not keyword:
                # Create new keyword if it doesn't exist
                keyword = Keyword()
                keyword.keyword_text = kw_text
                db.session.add(keyword)
                db.session.flush()  # Flush to get the keyword ID

            # Add keyword to report's keywords collection
            report.keywords.append(keyword)

        # Add AI processing log
        is_ai_log_dict = isinstance(ai_log, dict)

        ai_processing_log = AIProcessingLog()
        ai_processing_log.report_id = report.id
        ai_processing_log.model_name = ai_log[
            'model_name'] if is_ai_log_dict else ai_log.model_name
        ai_processing_log.input_tokens = ai_log[
            'input_tokens'] if is_ai_log_dict else ai_log.input_tokens
        ai_processing_log.output_tokens = ai_log[
            'output_tokens'] if is_ai_log_dict else ai_log.output_tokens
        ai_processing_log.total_tokens = ai_log[
            'total_tokens'] if is_ai_log_dict else ai_log.total_tokens
        ai_processing_log.input_cost = ai_log[
            'input_cost'] if is_ai_log_dict else ai_log.input_cost
        ai_processing_log.output_cost = ai_log[
            'output_cost'] if is_ai_log_dict else ai_log.output_cost
        ai_processing_log.total_cost = ai_log[
            'total_cost'] if is_ai_log_dict else ai_log.total_cost
        ai_processing_log.processing_time_ms = ai_log[
            'processing_time_ms'] if is_ai_log_dict else ai_log.processing_time_ms
        ai_processing_log.extraction_status = ai_log[
            'extraction_status'] if is_ai_log_dict else ai_log.extraction_status
        ai_processing_log.error_details = ai_log[
            'error_details'] if is_ai_log_dict and 'error_details' in ai_log else (
                ai_log.error_details if not is_ai_log_dict else None)
        db.session.add(ai_processing_log)

        # Commit the transaction
        db.session.commit()

        return report

    except Exception as e:
        # Rollback the transaction in case of error
        db.session.rollback()
        logging.error(f"Error saving report to database: {e}")
        raise ValueError(f"Failed to save report to database: {e}")


def update_report_in_db(report_id, updated_data):
    """
    Update an existing report with edited data.
    
    Args:
        report_id: ID of the report to update
        updated_data: Dictionary containing updated report data
        
    Returns:
        Report: The updated Report object
    """
    # Log the update attempt
    logging.info(f"Starting update of report ID {report_id}")

    try:
        # Validate input data
        if not updated_data:
            raise ValueError("No update data provided")

        # Start explicit transaction
        report = Report.query.get(report_id)
        if not report:
            raise ValueError(f"Report with ID {report_id} not found")

        # Update main report fields.
        # Support both:
        # - nested payload: {"report": {...}}
        # - flat payload from review form: {"report_title": "...", ...}
        editable_report_fields = {
            'report_title',
            'audit_organization',
            'publication_year',
            'publication_month',
            'publication_day',
            'overall_conclusion',
            'llm_insight',
            'potential_objective_summary',
            'original_report_source_url',
            'audit_scope',
        }
        report_data = updated_data.get('report', {})
        if not report_data:
            report_data = {
                key: updated_data[key]
                for key in editable_report_fields
                if key in updated_data
            }

        if report_data:
            logging.info(f"Updating {len(report_data)} main report fields")
            for key, value in report_data.items():
                if key in editable_report_fields and hasattr(report, key):
                    setattr(report, key, value)
                    logging.debug(f"Updated field {key}")
                else:
                    logging.warning(f"Ignoring unknown field: {key}")

        # Reconcile child rows in place. Stable IDs preserve enrichment and
        # evidence records that refer to findings and recommendations.
        if 'objectives' in updated_data:
            objective_rows = normalize_text_rows(
                updated_data['objectives'], 'objective_text'
            )
            existing_objectives = Objective.query.filter_by(
                report_id=report_id
            ).order_by(Objective.id).all()
            objectives_by_id = {item.id: item for item in existing_objectives}
            objective_plan = plan_reconciliation(
                objectives_by_id, objective_rows
            )
            for entity_id, item in objective_plan.updates:
                objectives_by_id[entity_id].objective_text = item['objective_text']
            for entity_id in objective_plan.deletes:
                db.session.delete(objectives_by_id[entity_id])
            for item in objective_plan.creates:
                db.session.add(Objective(
                    report_id=report_id,
                    source_uid=uuid.uuid4(),
                    objective_text=item['objective_text'],
                ))

        # Findings and recommendations are planned together because both may
        # be referenced by topic evidence and recommendations link to findings.
        finding_rows = None
        if 'findings' in updated_data:
            finding_rows = normalize_text_rows(
                updated_data['findings'],
                'finding_text',
                extra_keys=('financial_impact',),
            )

        recommendation_rows = None
        if 'recommendations' in updated_data:
            recommendation_rows = normalize_text_rows(
                updated_data['recommendations'], 'recommendation_text'
            )

        existing_findings = Finding.query.filter_by(
            report_id=report_id
        ).order_by(Finding.id).all()
        findings_by_id = {item.id: item for item in existing_findings}
        finding_plan = None
        if finding_rows is not None:
            finding_plan = plan_reconciliation(
                findings_by_id, finding_rows
            )

        existing_recommendations = Recommendation.query.filter_by(
            report_id=report_id
        ).order_by(Recommendation.id).all()
        recommendations_by_id = {
            item.id: item for item in existing_recommendations
        }
        recommendation_plan = None
        if recommendation_rows is not None:
            recommendation_plan = plan_reconciliation(
                recommendations_by_id, recommendation_rows
            )

        # Explicit deletion is allowed only when retained evidence will not be
        # invalidated. Text edits retain the entity ID and its enrichment.
        if recommendation_plan and recommendation_plan.deletes:
            referenced = TopicProposalRecommendationEvidence.query.filter(
                TopicProposalRecommendationEvidence.recommendation_id.in_(
                    recommendation_plan.deletes
                )
            ).first()
            if referenced:
                raise ValueError(
                    "A recommendation with retained topic evidence cannot be removed."
                )

        if finding_plan and finding_plan.deletes:
            referenced = TopicProposalFindingEvidence.query.filter(
                TopicProposalFindingEvidence.finding_id.in_(finding_plan.deletes)
            ).first()
            if referenced:
                raise ValueError(
                    "A finding with retained topic evidence cannot be removed."
                )

        if recommendation_plan:
            for entity_id, item in recommendation_plan.updates:
                recommendations_by_id[entity_id].recommendation_text = item[
                    'recommendation_text'
                ]
            for entity_id in recommendation_plan.deletes:
                db.session.delete(recommendations_by_id[entity_id])

        if finding_plan:
            for entity_id, item in finding_plan.updates:
                finding = findings_by_id[entity_id]
                finding.finding_text = item['finding_text']
                if 'financial_impact' in item:
                    finding.financial_impact = item['financial_impact']

            if finding_plan.deletes:
                Recommendation.query.filter(
                    Recommendation.report_id == report_id,
                    Recommendation.related_finding_id.in_(finding_plan.deletes),
                ).update(
                    {Recommendation.related_finding_id: None},
                    synchronize_session='fetch',
                )
            for entity_id in finding_plan.deletes:
                db.session.delete(findings_by_id[entity_id])
            for item in finding_plan.creates:
                db.session.add(Finding(
                    report_id=report_id,
                    source_uid=uuid.uuid4(),
                    finding_text=item['finding_text'],
                    financial_impact=item.get('financial_impact'),
                ))

        if recommendation_plan:
            for item in recommendation_plan.creates:
                db.session.add(Recommendation(
                    report_id=report_id,
                    source_uid=uuid.uuid4(),
                    recommendation_text=item['recommendation_text'],
                ))

        # Reconcile glossary terms in place as well, keeping source UIDs stable.
        if 'glossary' in updated_data:
            glossary_rows = []
            seen_acronyms = set()
            normalized_glossary = normalize_text_rows(
                updated_data['glossary'],
                'acronym',
                extra_keys=('definition', 'source'),
            )
            for item in normalized_glossary:
                acronym = item['acronym']
                definition = str(item.get('definition') or '').strip()
                if not acronym or not definition:
                    continue
                dedupe_key = acronym.upper()
                if dedupe_key in seen_acronyms:
                    continue
                seen_acronyms.add(dedupe_key)
                glossary_rows.append({
                    "id": item.get('id'),
                    "acronym": acronym,
                    "definition": definition,
                    "source": item.get('source') or 'manual',
                })

            existing_glossary = (
                GlossaryTerm.query.filter_by(report_id=report_id)
                .order_by(GlossaryTerm.id).all()
            )
            glossary_by_id = {item.id: item for item in existing_glossary}
            glossary_plan = plan_reconciliation(glossary_by_id, glossary_rows)
            for entity_id, item in glossary_plan.updates:
                term = glossary_by_id[entity_id]
                term.acronym = item['acronym']
                term.definition = item['definition']
                term.source = item['source']
            for entity_id in glossary_plan.deletes:
                db.session.delete(glossary_by_id[entity_id])
            for item in glossary_plan.creates:
                db.session.add(GlossaryTerm(
                    report_id=report_id,
                    source_uid=uuid.uuid4(),
                    acronym=item['acronym'],
                    definition=item['definition'],
                    source=item['source'],
                ))

        # Update keywords - with many-to-many relationship
        keywords_data = None
        if 'keywords' in updated_data:
            keywords_data = updated_data['keywords']
        elif 'extracted_keywords' in updated_data:
            keywords_data = updated_data['extracted_keywords']

        if keywords_data is not None:
            keyword_texts = []
            seen_keywords = set()
            for value in keywords_data:
                text = str(value or '').strip()
                if not text or text in seen_keywords:
                    continue
                seen_keywords.add(text)
                keyword_texts.append(text)

            logging.info(f"Updating {len(keyword_texts)} keywords")

            # Clear existing keyword associations
            report.keywords = []

            # Fetch all existing terms in one query instead of one query per
            # keyword, then create only the missing values.
            existing_keywords = {
                item.keyword_text: item
                for item in Keyword.query.filter(
                    Keyword.keyword_text.in_(keyword_texts)
                ).all()
            } if keyword_texts else {}
            for keyword_text in keyword_texts:
                keyword = existing_keywords.get(keyword_text)
                if keyword is None:
                    keyword = Keyword(keyword_text=keyword_text)
                    db.session.add(keyword)
                    logging.debug(f"Created new keyword: {keyword_text}")
                report.keywords.append(keyword)

        # Update timestamp
        report.updated_at = datetime.utcnow()

        # Commit the transaction
        db.session.commit()
        logging.info(f"Successfully updated report ID {report_id}")

        return report

    except Exception as e:
        # Rollback the transaction in case of error
        db.session.rollback()

        # Provide detailed error logging
        error_msg = f"Error updating report ID {report_id}: {str(e)}"
        logging.error(error_msg, exc_info=True)

        # Re-raise with user-friendly message
        if "constraint" in str(e).lower():
            raise ValueError(
                "Data validation failed. Please check your input and try again."
            )
        elif "not found" in str(e).lower():
            raise ValueError(f"Report with ID {report_id} was not found.")
        else:
            raise ValueError(f"Unable to save changes: {str(e)}")


def print_report_data(report_id=None, report=None):
    """
    Print the report data in a structured format to the console.
    
    Args:
        report_id: ID of the report to print (optional if report object is provided)
        report: Report object to print (optional if report_id is provided)
        
    Returns:
        None
    """
    try:
        # Get the report if only ID is provided
        if report is None and report_id is not None:
            report = Report.query.get(report_id)

        if report is None:
            logging.error("No report provided for printing")
            return

        # Create a structured representation
        report_dict = {
            "REPORT DETAILS": {
                "ID":
                report.id,
                "Title":
                report.report_title,
                "Audit Organization":
                report.audit_organization,
                "Publication Date":
                f"{report.publication_year}-{report.publication_month:02d}-{report.publication_day or 'N/A'}",
                "State":
                report.state,
                "Audit Scope":
                report.audit_scope,
                "File Details": {
                    "Original Filename": report.original_filename,
                    "File Size": f"{report.file_size_bytes:,} bytes",
                    "File Hash": report.file_hash
                },
                "Overall Conclusion":
                report.overall_conclusion,
                "AI Insight":
                report.llm_insight,
                "Potential Objective Summary":
                report.potential_objective_summary,
                "Original Report URL":
                report.original_report_source_url or "N/A",
                "Status":
                report.status,
                "Processing Status":
                report.processing_status,
                "Created":
                report.created_at.strftime("%Y-%m-%d %H:%M:%S")
                if report.created_at else "N/A",
                "Last Updated":
                report.updated_at.strftime("%Y-%m-%d %H:%M:%S")
                if report.updated_at else "N/A"
            },
            "OBJECTIVES": [],
            "FINDINGS": [],
            "RECOMMENDATIONS": [],
            "KEYWORDS": [],
            "AI PROCESSING LOGS": []
        }

        # Add objectives
        for obj in report.objectives:
            report_dict["OBJECTIVES"].append({
                "ID": obj.id,
                "Text": obj.objective_text
            })

        # Add findings
        for finding in report.findings:
            report_dict["FINDINGS"].append({
                "ID":
                finding.id,
                "Text":
                finding.finding_text,
                "Financial Impact":
                f"${finding.financial_impact:,.2f}"
                if finding.financial_impact else "N/A"
            })

        # Add recommendations
        for rec in report.recommendations:
            report_dict["RECOMMENDATIONS"].append({
                "ID":
                rec.id,
                "Text":
                rec.recommendation_text,
                "Related Finding ID":
                rec.related_finding_id or "N/A"
            })

        # Add keywords
        for kw in report.keywords:
            report_dict["KEYWORDS"].append(kw.keyword_text)

        # Add AI processing logs
        for log in report.ai_logs:
            report_dict["AI PROCESSING LOGS"].append({
                "ID":
                log.id,
                "Model":
                log.model_name,
                "Status":
                log.extraction_status,
                "Tokens":
                f"{log.total_tokens:,} ({log.input_tokens:,} in, {log.output_tokens:,} out)",
                "Cost":
                f"${log.total_cost:.6f}",
                "Processing Time":
                f"{log.processing_time_ms:,} ms",
                "Error":
                log.error_details or "None"
            })

        # Print the structured report
        print("\n" + "=" * 80)
        print(f"REPORT DATA FOR: {report.report_title}")
        print("=" * 80 + "\n")

        # Print the report in a nicely formatted way
        print(json.dumps(report_dict, indent=2))

        print("\n" + "=" * 80)
        print("END OF REPORT DATA")
        print("=" * 80 + "\n")

    except Exception as e:
        logging.error(f"Error printing report data: {e}")
        print(f"Error printing report data: {e}")
