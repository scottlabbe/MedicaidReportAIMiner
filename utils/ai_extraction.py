import os
import time
import logging
import json
from datetime import datetime
import instructor
from instructor import Mode
from typing import List, Optional
from pydantic import BaseModel, Field, model_validator
from openai import OpenAI
from utils.token_usage_logger import TokenUsageLogger
from services.jurisdiction.schemas import (
    JurisdictionExtractionFields,
    normalize_extraction_jurisdiction_payload,
)

# OpenAI model options
OPENAI_MODEL_GPT41_NANO = "gpt-4.1-nano"  # Legacy model
OPENAI_MODEL_GPT5_NANO = "gpt-5-nano"  # New model
OPENAI_MODEL_DEFAULT = OPENAI_MODEL_GPT5_NANO  # Default to latest model

# Import Gemini extraction function for AI provider choice
try:
    from utils.gemini_extraction import extract_data_with_gemini
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


class GlossaryEntry(BaseModel):
    acronym: str = Field(
        ...,
        description="The acronym or initialism exactly as it appears in the extracted fields, e.g. 'MCO'"
    )
    definition: str = Field(
        ...,
        description="The expanded form, preferring the expansion given in the report itself"
    )
    from_document: bool = Field(
        ...,
        description="True if the report text itself expands this acronym; False if the definition is inferred from general knowledge"
    )


class ReportData(JurisdictionExtractionFields):
    @model_validator(mode="before")
    @classmethod
    def normalize_jurisdiction_proposal(cls, value):
        return normalize_extraction_jurisdiction_payload(value)

    report_title: str = Field(
        ...,
        description=
        "Exact full report title in Title Case; no quotes, abbreviations, report numbers or surrounding labels."
    )
    audit_organization: str = Field(
        ...,
        description=
        "Full legal name of the auditing organization. No abbreviations or acronyms"
    )
    publisher_organization: Optional[str] = Field(
        None,
        description=(
            "Full legal name of the organization that issued or published the report. "
            "Use the auditing organization when they are the same; distinguish a "
            "commissioning or publishing government authority from a contractor."
        ),
    )
    publication_year: int = Field(
        ..., description="The year the report was published (4-digit)")
    publication_month: int = Field(
        ..., description="The month the report was published (1-12)")
    publication_day: Optional[int] = Field(
        None,
        description="The day the report was published (1-31), if available")
    objectives: List[str] = Field(
        [],
        description=
        "List of distinct audit objective texts. Each objective should be a separate string in the list; no numbering or labels."
    )
    findings: List[str] = Field(
        [],
        description=
        "List of distinct audit finding texts. Each finding should be a separate string in the list.(no 'Finding 1:' prefixes, numbering, or headers)"
    )
    recommendations: List[str] = Field(
        [],
        description=
        "List of distinct audit recommendation texts. Each recommendation should be a separate string in the list (no numbering or headers)."
    )
    overall_conclusion: Optional[str] = Field(
        None, description="The overall conclusion of the audit report")
    llm_insight: str = Field(
        ..., description="An AI-generated summary/insight about the report")
    potential_objective_summary: Optional[str] = Field(
        None,
        description=
        "An AI-generated summary of the audit objective, scope, and overall conclusion to build on the findings of this report to other relevant Medicaid audits"
    )
    original_report_source_url: Optional[str] = Field(
        None, description="URL to the original report, if available")
    audit_scope: str = Field(
        ..., description="The scope of the audit, including the time period.")
    extracted_keywords: List[str] = Field(
        [], description="Relevant keywords extracted from the report content")
    glossary: List[GlossaryEntry] = Field(
        [],
        description=
        "Glossary of every acronym or initialism that appears in the extracted objectives, findings, recommendations, overall conclusion, or audit scope above. Prefer the report's own expansion of each acronym; set from_document=False when the definition comes from general knowledge instead."
    )


class AIExtractionLog(BaseModel):
    model_name: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_cost: float
    output_cost: float
    total_cost: float
    processing_time_ms: int
    extraction_status: str
    error_details: Optional[str] = None


class AIExtractionFailure(ValueError):
    """Extraction failure that retains usage metadata for persistence."""

    def __init__(self, message: str, ai_log: AIExtractionLog):
        super().__init__(message)
        self.ai_log = ai_log


def _openai_costs(model: str, input_tokens: int, output_tokens: int):
    if model == OPENAI_MODEL_GPT5_NANO:
        input_cost = input_tokens * 0.00000005
        output_cost = output_tokens * 0.0000004
    elif model == "gpt-4o-mini":
        input_cost = input_tokens * 0.00000015
        output_cost = output_tokens * 0.0000006
    else:
        input_cost = input_tokens * 0.00001
        output_cost = output_tokens * 0.00003
    return input_cost, output_cost, input_cost + output_cost


def _failed_usage(error):
    usage = getattr(error, "total_usage", None)
    if usage is None:
        return 0, 0, 0
    input_tokens = getattr(usage, "prompt_tokens", 0) or 0
    output_tokens = getattr(usage, "completion_tokens", 0) or 0
    total_tokens = getattr(usage, "total_tokens", 0) or (
        input_tokens + output_tokens
    )
    return input_tokens, output_tokens, total_tokens


def _concise_extraction_error(error: Exception, max_length: int = 1200) -> str:
    """Describe the validation cause without logging the full model completion."""
    failed_attempts = getattr(error, "failed_attempts", None) or []
    cause = failed_attempts[-1].exception if failed_attempts else error
    message = " ".join(str(cause).split())
    summary = f"{type(cause).__name__}: {message}"
    if len(summary) > max_length:
        summary = summary[: max_length - 1].rstrip() + "…"
    return summary


def extract_data_with_openai(pdf_text, api_key, model=OPENAI_MODEL_DEFAULT):
    """
    Extract structured data from PDF text using OpenAI's API with instructor.
    
    Args:
        pdf_text: Text content of the PDF
        api_key: OpenAI API key
        model: OpenAI model to use (default: gpt-5-nano)
        
    Returns:
        tuple: (ReportData object, AIExtractionLog object)
    """
    start_time = time.time()

    try:
        # Initialize the OpenAI client with instructor for structured output
        # Use TOOLS mode for compatibility with gpt-4.1-nano model
        client = instructor.patch(OpenAI(api_key=api_key), mode=Mode.TOOLS)

        # Prepare the system prompt
        system_prompt = """
        You are an AI assistant specialized in extracting structured information from Medicaid audit reports.
        Your task is to extract specific data points from the provided report text and format them according to the specified schema.
        Focus on accuracy and be as detailed as possible. If some information is not present in the text, leave those fields empty or null.
        
        Always generate a potential_objective_summary that builds on the report objectives of the audit for future audits in a concise paragraph.

        Jurisdictions must answer two separate questions:
        - publisher_organization is the government or other authority that issued or
          published the report. Keep audit_organization as the party that performed the
          work; they may differ when a contractor or partner auditor conducted it.
        - source_jurisdiction_code is the publishing or commissioning authority. HHS OIG,
          CMS, and GAO are US even when the report audits one state. Leave it null rather
          than guessing.
        - subject_jurisdictions are only the states, district, or territories substantively
          examined in the title, objective, scope, source metadata, or source document.
          Do not add incidental mentions. A national report has no blanket state list.
          A multi_jurisdiction report must enumerate every explicitly included state found
          in the supplied text. Each jurisdiction code may appear only once; if it could be
          both primary_subject and included_in_scope, use primary_subject. Never use the
          literal code "unknown". When an authoritative bounded list is unavailable, set
          jurisdiction_scope_type to unknown and return an empty subject_jurisdictions list.

        Glossary: build a glossary defining every acronym or initialism that appears in the
        objectives, findings, recommendations, overall conclusion, or audit scope you extract.
        Audit reports usually expand an acronym on first use - prefer that expansion and set
        from_document=true. If the report never expands an acronym, define it from general
        knowledge of Medicaid/government auditing and set from_document=false. Do not define
        acronyms that only appear elsewhere in the report, US state codes, or report numbers.
        """

        # Prepare the user prompt
        user_prompt = f"""
        Please extract structured data from the following Medicaid audit report text. 
        Here's the report text:
        {pdf_text[:80000]}  # Limiting to first 80k characters for token limits
        
        If the report text is cut off, please extract as much information as possible from the provided text.
        """

        # Make the API call with structured output using instructor and specified model
        # Note: GPT-5 models only support default temperature (1.0)
        api_params = {
            "model":
            model,
            "response_model":
            ReportData,
            "messages": [{
                "role": "system",
                "content": system_prompt
            }, {
                "role": "user",
                "content": user_prompt
            }]
        }

        # Only add temperature for models that support it (GPT-4.1-nano)
        if model == OPENAI_MODEL_GPT41_NANO:
            api_params["temperature"] = 0.2

        response = client.chat.completions.create(**api_params)

        # Access the actual token usage from the raw OpenAI response
        # When using instructor, the raw response is stored in _raw_response
        actual_usage = None
        if hasattr(response, '_raw_response'):
            # Instructor wraps the response, access the original
            raw_response = response._raw_response
            if hasattr(raw_response, 'usage'):
                actual_usage = raw_response.usage
        
        # Print extraction result for debugging
        print("\n=== AI EXTRACTION RESULT ===")
        print(f"Model: {model}")
        if actual_usage:
            print(f"Actual tokens - Prompt: {actual_usage.prompt_tokens}, Completion: {actual_usage.completion_tokens}, Total: {actual_usage.total_tokens}")
        print(f"Extracted title: {response.report_title}")
        print(f"Source jurisdiction: {response.source_jurisdiction_code}")
        print(f"Jurisdiction scope: {response.jurisdiction_scope_type}")
        print("=== END OF AI EXTRACTION RESULT ===\n")

        # Add minimal validation for required fields to prevent data loss
        if not response.audit_scope:
            response.audit_scope = "Audit scope not specified in document"
            logging.warning("Audit scope field was missing, used default text")

        # Calculate processing time
        processing_time = int((time.time() - start_time) * 1000)  # ms

        # Use actual token counts if available, otherwise fall back to estimates
        if actual_usage:
            input_tokens = actual_usage.prompt_tokens
            output_tokens = actual_usage.completion_tokens
            total_tokens = actual_usage.total_tokens
        else:
            # Fallback to estimates only if actual usage is not available
            logging.warning("Could not get actual token usage from OpenAI, using estimates")
            input_tokens = len(pdf_text) // 4  # rough estimate
            output_tokens = 1000  # rough estimate
            total_tokens = input_tokens + output_tokens

        input_cost, output_cost, total_cost = _openai_costs(
            model, input_tokens, output_tokens
        )
        
        log = AIExtractionLog(model_name=model,
                              input_tokens=input_tokens,
                              output_tokens=output_tokens,
                              total_tokens=total_tokens,
                              input_cost=input_cost,
                              output_cost=output_cost,
                              total_cost=total_cost,
                              processing_time_ms=processing_time,
                              extraction_status="completed")
        
        # Log successful extraction with full details
        TokenUsageLogger.log_extraction(
            provider="OpenAI",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            input_cost=input_cost,
            output_cost=output_cost,
            total_cost=total_cost,
            processing_time_ms=processing_time,
            status="SUCCESS",
            report_title=response.report_title
        )
        
        # Log estimation accuracy if we have actual usage
        if actual_usage:
            estimated_input = len(pdf_text) // 4
            TokenUsageLogger.log_token_estimation_accuracy(estimated_input, input_tokens, "input")

        return (response, log)

    except Exception as e:
        # Calculate processing time even for error case
        processing_time = int((time.time() - start_time) * 1000)  # ms
        error_summary = _concise_extraction_error(e)
        input_tokens, output_tokens, total_tokens = _failed_usage(e)
        input_cost, output_cost, total_cost = _openai_costs(
            model, input_tokens, output_tokens
        )
        logging.error("Error extracting data with OpenAI: %s", error_summary)

        # Instructor retains cumulative usage even when response validation fails.
        log = AIExtractionLog(model_name=model,
                              input_tokens=input_tokens,
                              output_tokens=output_tokens,
                              total_tokens=total_tokens,
                              input_cost=input_cost,
                              output_cost=output_cost,
                              total_cost=total_cost,
                              processing_time_ms=processing_time,
                              extraction_status="failed",
                              error_details=error_summary)
        
        # Log the failure
        TokenUsageLogger.log_extraction(
            provider="OpenAI",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            input_cost=input_cost,
            output_cost=output_cost,
            total_cost=total_cost,
            processing_time_ms=processing_time,
            status="FAILURE",
            error=error_summary
        )

        raise AIExtractionFailure(
            f"Failed to extract data with OpenAI: {error_summary}", log
        ) from e


def extract_data_with_ai(
        pdf_text: str,
        provider: str = "openai",
        model: str = None) -> tuple[ReportData, AIExtractionLog]:
    """
    Extract structured data using the specified AI provider and model.
    
    Args:
        pdf_text: Text content of the PDF
        provider: AI provider to use ("openai" or "gemini")
        model: Specific model to use (for OpenAI: "gpt-5-nano", "gpt-4.1-nano")
        
    Returns:
        tuple: (ReportData object, AIExtractionLog object)
    """
    if provider.lower() == "gemini":
        if not GEMINI_AVAILABLE:
            raise ImportError(
                "Gemini extraction not available. Please install required dependencies."
            )

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found in environment variables")

        return extract_data_with_gemini(pdf_text, api_key)

    elif provider.lower() == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment variables")

        # Use specified model or default
        openai_model = model if model else OPENAI_MODEL_DEFAULT
        return extract_data_with_openai(pdf_text, api_key, openai_model)

    else:
        raise ValueError(
            f"Unknown AI provider: {provider}. Supported providers: 'openai', 'gemini'"
        )
