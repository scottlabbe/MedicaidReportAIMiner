import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";

import { Workbook } from "@oai/artifact-tool";


const projectRoot = process.cwd();
const sourcePath = path.join(projectRoot, "tmp", "pdf_inventory", "db_rows.json");
const pdfDir = path.join(projectRoot, "storage", "pdfs");
const outputPath = path.join(
  projectRoot,
  "exports",
  "non_hidden_pdf_inventory_2026-09-08.csv",
);

const csvColumns = [
  "pdf_status",
  "report_id",
  "report_title",
  "state",
  "audit_organization",
  "publication_date",
  "pdf_filename",
  "filename_is_exact",
  "filename_source",
  "expected_pdf_storage_path",
  "database_pdf_storage_path",
  "original_filename",
  "source_url",
  "database_file_hash_sha256",
  "database_content_sha256",
  "database_file_size_bytes",
  "local_file_size_bytes",
  "local_file_hash_matches_database",
  "local_file_size_matches_database",
  "local_pdf_header_valid",
  "naming_rule",
  "download_action",
];

function csvCell(value) {
  if (value === null || value === undefined) return "";
  const text = String(value);
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function normalizeStoredPath(value) {
  if (!value) return "";
  return String(value).trim().replaceAll("\\", "/").replace(/^\.\//, "");
}

const dbRows = JSON.parse(await fs.readFile(sourcePath, "utf8"));
const directoryEntries = await fs.readdir(pdfDir, { withFileTypes: true });
const localFiles = [];

for (const entry of directoryEntries) {
  if (!entry.isFile() || entry.name.startsWith(".") || !entry.name.toLowerCase().endsWith(".pdf")) {
    continue;
  }
  const absolutePath = path.join(pdfDir, entry.name);
  const bytes = await fs.readFile(absolutePath);
  localFiles.push({
    filename: entry.name,
    relativePath: path.posix.join("storage", "pdfs", entry.name),
    size: bytes.byteLength,
    rawSha256: crypto.createHash("sha256").update(bytes).digest("hex"),
    validPdfHeader: bytes.subarray(0, 5).toString("ascii") === "%PDF-",
  });
}

const localByFilename = new Map(localFiles.map((file) => [file.filename, file]));
const localByRawHash = new Map(localFiles.map((file) => [file.rawSha256, file]));
const linkedLocalFilenames = new Set();
const namingRule = "SHA-256 of concatenated extracted PDF text encoded as UTF-8, plus .pdf";

const inventory = dbRows.map((row) => {
  const storedPath = normalizeStoredPath(row.database_pdf_storage_path);
  const storedFilename = storedPath ? path.posix.basename(storedPath) : "";
  const contentFilename = row.database_content_sha256
    ? `${row.database_content_sha256}.pdf`
    : "";

  let localFile = null;
  let filenameSource = "";
  if (storedFilename && localByFilename.has(storedFilename)) {
    localFile = localByFilename.get(storedFilename);
    filenameSource = "database_pdf_storage_path";
  } else if (contentFilename && localByFilename.has(contentFilename)) {
    localFile = localByFilename.get(contentFilename);
    filenameSource = "database_content_sha256";
  } else if (
    row.database_file_hash_sha256 &&
    localByRawHash.has(row.database_file_hash_sha256)
  ) {
    localFile = localByRawHash.get(row.database_file_hash_sha256);
    filenameSource = "local_file_hash_match";
  }

  if (localFile) linkedLocalFilenames.add(localFile.filename);

  let pdfFilename = "";
  let expectedStoragePath = "";
  let filenameIsExact = "yes";
  if (localFile) {
    pdfFilename = localFile.filename;
    expectedStoragePath = localFile.relativePath;
  } else if (storedFilename) {
    pdfFilename = storedFilename;
    expectedStoragePath = storedPath;
    filenameSource = "database_pdf_storage_path";
  } else if (contentFilename) {
    pdfFilename = contentFilename;
    expectedStoragePath = path.posix.join("storage", "pdfs", contentFilename);
    filenameSource = "database_content_sha256";
  } else {
    pdfFilename = "<compute-content-sha256>.pdf";
    expectedStoragePath = "storage/pdfs/<compute-content-sha256>.pdf";
    filenameIsExact = "no";
    filenameSource = "compute_after_download";
  }

  const pdfStatus = localFile
    ? (localFile.validPdfHeader ? "present" : "present_invalid_pdf")
    : "missing";
  const rawHashMatches = localFile && row.database_file_hash_sha256
    ? (localFile.rawSha256 === row.database_file_hash_sha256 ? "yes" : "no")
    : (localFile ? "unknown" : "missing");
  const sizeMatches = localFile && row.database_file_size_bytes !== null
    ? (localFile.size === Number(row.database_file_size_bytes) ? "yes" : "no")
    : (localFile ? "unknown" : "missing");

  let downloadAction = "";
  if (pdfStatus === "missing" && filenameIsExact === "yes") {
    downloadAction = "Download source_url, verify the raw SHA-256 when possible, and save using pdf_filename.";
  } else if (pdfStatus === "missing") {
    downloadAction = "Download source_url, verify database_file_hash_sha256, extract PDF text, compute its UTF-8 SHA-256, and replace <compute-content-sha256> with that hash.";
  } else if (pdfStatus === "present_invalid_pdf") {
    downloadAction = "Replace the local file with a valid PDF from source_url and retain the canonical naming rule.";
  }

  return {
    pdf_status: pdfStatus,
    report_id: row.report_id,
    report_title: row.report_title,
    state: row.state,
    audit_organization: row.audit_organization,
    publication_date: row.publication_date,
    pdf_filename: pdfFilename,
    filename_is_exact: filenameIsExact,
    filename_source: filenameSource,
    expected_pdf_storage_path: expectedStoragePath,
    database_pdf_storage_path: storedPath,
    original_filename: row.original_filename,
    source_url: row.source_url,
    database_file_hash_sha256: row.database_file_hash_sha256,
    database_content_sha256: row.database_content_sha256,
    database_file_size_bytes: row.database_file_size_bytes,
    local_file_size_bytes: localFile?.size ?? "",
    local_file_hash_matches_database: rawHashMatches,
    local_file_size_matches_database: sizeMatches,
    local_pdf_header_valid: localFile ? (localFile.validPdfHeader ? "yes" : "no") : "missing",
    naming_rule: namingRule,
    download_action: downloadAction,
  };
});

const statusOrder = { missing: 0, present_invalid_pdf: 1, present: 2 };
inventory.sort((a, b) => {
  const statusDiff = statusOrder[a.pdf_status] - statusOrder[b.pdf_status];
  return statusDiff || Number(a.report_id) - Number(b.report_id);
});

const csvText = [
  csvColumns.join(","),
  ...inventory.map((row) => csvColumns.map((column) => csvCell(row[column])).join(",")),
].join("\r\n") + "\r\n";

// Parse through Artifact Tool so quoting, row count, and column count are validated
// as a spreadsheet before the CSV is delivered.
const workbook = await Workbook.fromCSV(csvText, { sheetName: "PDF Inventory" });
const inspected = await workbook.inspect({
  kind: "table",
  range: `PDF Inventory!A1:V${inventory.length + 1}`,
  include: "values",
  tableMaxRows: 6,
  tableMaxCols: csvColumns.length,
  maxChars: 12000,
});

await fs.mkdir(path.dirname(outputPath), { recursive: true });
await fs.writeFile(outputPath, csvText, "utf8");

const counts = inventory.reduce((acc, row) => {
  acc[row.pdf_status] = (acc[row.pdf_status] || 0) + 1;
  return acc;
}, {});
const missingWithoutExactFilename = inventory.filter(
  (row) => row.pdf_status === "missing" && row.filename_is_exact === "no",
).length;
const unlinkedLocalFiles = localFiles.filter(
  (file) => !linkedLocalFilenames.has(file.filename),
).length;

console.log(JSON.stringify({
  outputPath,
  databaseRows: dbRows.length,
  localPdfFiles: localFiles.length,
  counts,
  missingWithoutExactFilename,
  unlinkedLocalFiles,
  inspect: inspected.ndjson,
}, null, 2));
