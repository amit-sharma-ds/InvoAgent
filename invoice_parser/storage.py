"""SQLite storage for parsed invoices.

* invoices      : one row per invoice with fixed columns (NULL when a field was not found)
* line_items    : one row per table row of an invoice
* batches       : uploads / folder imports; batch_members lists every file of a batch,
                  including files that were already in the database (duplicates)
Original files are kept under data/files/, named by their SHA-256, so the same file is
never stored or processed twice.
"""
import hashlib
import json
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from . import config
from . import normalize as nz
from .companies import ENTRY_TYPES, MONEY_FIELDS, NO_COMPANY, NO_PROJECT, build_dashboard, known_companies
from .exporting import TIME_COLUMNS
from .extract import NAMED_TWICE_LABELS, REQUIRED_FIELDS, overall_confidence
from .timing import india_days

SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS invoices (
    id INTEGER PRIMARY KEY,
    batch_id INTEGER REFERENCES batches(id),     -- batch that first added the file
    file_name TEXT NOT NULL,
    file_sha256 TEXT NOT NULL UNIQUE,
    stored_path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',       -- queued | processing | done | failed
    error TEXT,
    pages INTEGER,
    method TEXT,
    overall_confidence REAL,
    processing_ms INTEGER,
    invoice_number TEXT,
    invoice_date TEXT,
    due_date TEXT,
    po_number TEXT,
    currency TEXT,
    seller_name TEXT,
    seller_address TEXT,
    seller_tax_id TEXT,
    seller_email TEXT,
    seller_phone TEXT,
    buyer_name TEXT,
    buyer_address TEXT,
    buyer_tax_id TEXT,
    buyer_email TEXT,
    buyer_phone TEXT,
    subtotal REAL,
    tax REAL,
    discount REAL,
    shipping REAL,                               -- shipping / freight charges
    total REAL,
    totals_ok INTEGER,
    line_items_ok INTEGER,
    line_item_count INTEGER,
    needs_review INTEGER,
    warnings TEXT,
    result_json TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    processed_at TEXT,
    review_status TEXT DEFAULT 'pending',       -- pending | approved | rejected
    review_note TEXT,
    reviewed_at TEXT,
    edited INTEGER DEFAULT 0,                    -- 1 when a reviewer corrected fields
    duplicate_of INTEGER,                        -- earlier invoice with the same seller + number
    invoice_key TEXT,                            -- invoice number without spaces / punctuation
    company TEXT,                                -- the company (folder) the invoice belongs to
    entry_type TEXT,                             -- set by hand: purchase (debit) | sale (credit)
    project TEXT                                 -- the project the bill is for (set by a person)
);
CREATE INDEX IF NOT EXISTS idx_invoices_status ON invoices(status);
CREATE INDEX IF NOT EXISTS idx_invoices_number ON invoices(invoice_number);
CREATE INDEX IF NOT EXISTS idx_invoices_seller ON invoices(seller_name);
CREATE TABLE IF NOT EXISTS batch_members (
    batch_id INTEGER NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
    invoice_id INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    PRIMARY KEY (batch_id, invoice_id)
);
CREATE TABLE IF NOT EXISTS line_items (
    id INTEGER PRIMARY KEY,
    invoice_id INTEGER NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    line_no INTEGER NOT NULL,
    description TEXT,
    quantity REAL,
    unit_price REAL,
    amount REAL
);
CREATE INDEX IF NOT EXISTS idx_items_invoice ON line_items(invoice_id);
CREATE TABLE IF NOT EXISTS app_settings (           -- settings kept with the invoices (your companies)
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL                             -- JSON
);
"""

# Columns added after the first release: added automatically to older databases.
_ADDED_COLUMNS = {"review_status": "TEXT DEFAULT 'pending'", "review_note": "TEXT", "reviewed_at": "TEXT",
                  "edited": "INTEGER DEFAULT 0", "duplicate_of": "INTEGER", "invoice_key": "TEXT",
                  "shipping": "REAL", "company": "TEXT", "entry_type": "TEXT", "project": "TEXT"}

# Columns shown in the table view (same set for every invoice; missing values are NULL).
TABLE_COLUMNS = [
    "id", "file_name", "created_at", "company", "project", "status", "needs_review", "review_status", "duplicate_of", "invoice_number",
    "invoice_date", "due_date", "po_number", "seller_name", "seller_tax_id", "buyer_name", "buyer_tax_id",
    "currency", "subtotal", "tax", "discount", "shipping", "total", "line_item_count", "overall_confidence",
]
# Columns written to CSV / Excel exports.
EXPORT_COLUMNS = [
    "id", "file_name", "company", "project", "entry_type", "status", "needs_review", "review_status", "review_note",
    "reviewed_at", "edited",
    "duplicate_of", "invoice_number", "invoice_date", "due_date", "po_number", "currency", "seller_name",
    "seller_address", "seller_tax_id", "seller_email", "seller_phone", "buyer_name", "buyer_address",
    "buyer_tax_id", "buyer_email", "buyer_phone", "subtotal", "tax", "discount", "shipping", "total", "totals_ok",
    "line_items_ok", "line_item_count", "overall_confidence", "pages", "method", "warnings", "error",
    "processing_ms", "created_at", "processed_at",
]
# Fields a reviewer can correct: column -> (kind, where the value lives in the parser result)
EDITABLE_FIELDS = {
    "invoice_number": ("text", ("invoice_number",)), "invoice_date": ("date", ("invoice_date",)),
    "due_date": ("date", ("due_date",)), "po_number": ("text", ("po_number",)),
    "currency": ("text", ("currency",)), "seller_name": ("text", ("seller", "name")),
    "seller_tax_id": ("text", ("seller", "tax_id")), "buyer_name": ("text", ("buyer", "name")),
    "buyer_tax_id": ("text", ("buyer", "tax_id")), "subtotal": ("amount", ("subtotal",)),
    "tax": ("amount", ("tax",)), "discount": ("amount", ("discount",)),
    "shipping": ("amount", ("shipping",)), "total": ("amount", ("total",)),
}
REVIEW_STATUSES = ("pending", "approved", "rejected")
SORTS = ("date", "company", "status")  # the orders of a list, each with the newest or the oldest first
DATES = ("uploaded", "invoice")  # the date a list goes by: the upload's or the one on the invoice
AMOUNT_COLUMNS = ("subtotal", "tax", "discount", "shipping", "total")
# What the search box looks in, with the line items' descriptions (and the amounts, when it has one)
SEARCH_COLUMNS = ("invoice_number", "po_number", "file_name", "company", "project", "seller_name", "seller_tax_id",
                  "buyer_name", "buyer_tax_id")
# Every column of the invoices table (the MongoDB store keeps the same fields).
INVOICE_COLUMNS = [
    "id", "batch_id", "file_name", "file_sha256", "stored_path", "status", "error", "pages", "method",
    "overall_confidence", "processing_ms", "invoice_number", "invoice_date", "due_date", "po_number", "currency",
    "seller_name", "seller_address", "seller_tax_id", "seller_email", "seller_phone", "buyer_name",
    "buyer_address", "buyer_tax_id", "buyer_email", "buyer_phone", "subtotal", "tax", "discount", "shipping",
    "total", "totals_ok", "line_items_ok", "line_item_count", "needs_review", "warnings", "result_json",
    "created_at", "started_at", "processed_at", "review_status", "review_note", "reviewed_at", "edited",
    "duplicate_of", "invoice_key", "company", "entry_type", "project",
]


def _most_common_names(pairs):
    counts = {}
    for tax_id, name in pairs:
        counts.setdefault(tax_id, {}).setdefault(name, 0)
        counts[tax_id][name] += 1
    return {t: max(names, key=names.get) for t, names in counts.items()}


KNOWN_PARTY = 0.95        # a party name read exactly as approved before for its GSTIN
KNOWN_PARTY_FIXED = 0.9   # ... or put back from a misreading of it


def _bare_name(name):
    """A name without 'M/s' (also misread: 'Mlis') and case, for comparing."""
    return re.sub(r"^(?:m\s*/+\s*s|m[il1]{1,2}[i/]?s)[.\s]+", "", (name or "").lower()).strip()


def known_party_names(result, store, warnings_key="warnings"):
    """A party name misread in handwriting ('Kavya Infotach') is replaced by the name typed for your company
    with that GSTIN, or approved before for it ('Kavya Infotech'), when the GSTIN passes its check digit and
    the two names are alike (so a misread GSTIN of another firm never renames a party). An approved name may
    itself have been misread, so it never replaces a name that was read well or is printed twice on the
    bill. The change is listed in the warnings."""
    from rapidfuzz import fuzz

    from .companies import _words

    fields = result.get("fields") or {}
    parties = [(k, (fields.get(k) or {}).get("value") or {}) for k in ("seller", "buyer")]
    ids = [p.get("tax_id") for _, p in parties if p.get("tax_id") and nz.GSTIN_RE.fullmatch(p["tax_id"])
           and nz.gstin_checksum_ok(p["tax_id"])]
    if not ids:
        return
    known = store.approved_party_names(ids)
    # your companies: the name typed with the GSTIN, unless the bill prints the same name with other legal
    # words ('KAVYA INFOTECH PRIVATE LIMITED' for 'Kavya Infotech Pvt Ltd'), which is kept as printed
    own = {f["gstin"]: f["name"] for f in (store.own_companies() if hasattr(store, "own_companies") else [])
           if f.get("gstin") in ids}
    known.update(own)
    learned = False
    for key, party in parties:
        name, approved = party.get("name"), known.get(party.get("tax_id"))
        if not name or not approved:
            continue
        is_own = party["tax_id"] in own
        if (_bare_name(name) == _bare_name(approved) or (is_own and _words(name) == _words(approved))):
            sure = KNOWN_PARTY  # read exactly as a person approved it before for this GSTIN
        elif not is_own and fields[key].get("source_label") in NAMED_TWICE_LABELS:
            continue  # printed on this bill in the heading and again after 'For': surer than an older reading
        elif fuzz.ratio(name.lower(), approved.lower()) < (60 if is_own else 75):
            continue
        elif not is_own and (fields[key].get("confidence") or 0) >= config.REVIEW_CONFIDENCE:
            sure = KNOWN_PARTY_FIXED  # the same firm, and read well: an older reading never changes a clear name
        else:
            party["name"] = approved
            sure = KNOWN_PARTY_FIXED
            whose = "your company's name" if is_own else "the name approved before"
            result.setdefault(warnings_key, []).append(
                f"{key.capitalize()} name was read as '{name}' and set to '{approved}', {whose} "
                f"for GSTIN {party['tax_id']}.")
        fields[key]["confidence"] = max(fields[key].get("confidence") or 0, sure)
        learned = True
    if learned:  # the app learns from approvals: a party known this way no longer sends the invoice to review
        result["overall_confidence"] = overall_confidence(fields)


def use_known(result, store):
    """What the app already knows put to use on a new reading: the GSTINs of your companies, the names known
    for a GSTIN and the numbers of a seller's other invoices. Each change is listed in the notes."""
    complete_own_gstin(result, store)
    known_party_names(result, store)
    known_number_series(result, store)


def complete_own_gstin(result, store):
    """The buyer's GSTIN written by hand with letters misread ('06BKXPT48223ZY' for '06BKXPT4822Q3ZY'):
    when the state and the PAN's first nine characters are those of one of your companies and at most three
    characters differ in all, it is that company's. No other firm's GSTIN starts the same way."""
    from rapidfuzz.distance import Levenshtein

    fields = result.get("fields") or {}
    buyer = (fields.get("buyer") or {}).get("value")
    if not buyer or buyer.get("tax_id") or not hasattr(store, "own_companies"):
        return
    seller_id = ((fields.get("seller") or {}).get("value") or {}).get("tax_id")
    if not seller_id:
        return  # the GSTIN on the bill may be the seller's
    own = {f["gstin"] for f in store.own_companies() if f.get("gstin") and f["gstin"] != seller_id}
    for token in re.findall(r"[0-9A-Z]{12,17}", (result.get("raw_text") or "").upper()):
        for gstin in own:
            if token[:11] == gstin[:11] and Levenshtein.distance(token, gstin) <= 3:
                buyer["tax_id"] = gstin
                result.setdefault("checks", {})["buyer_gstin_valid"] = True
                result.setdefault("warnings", []).append(
                    f"Buyer GSTIN was read as '{token}' and set to '{gstin}', your company's.")
                return


_LOOK_ALIKES = str.maketrans("IL|OQSBZG", "111005826")


def known_number_series(result, store):
    """An invoice number whose first letter was cut off by the photo's edge ('VIN/2026-27/023'), or read as a
    look-alike ('KV1N/...'), in a series known from at least two other invoices of the same seller
    ('KVIN/2026-27/...'). A series seen twice itself is never changed."""
    fields = result.get("fields") or {}
    field = fields.get("invoice_number")
    seller_id = ((fields.get("seller") or {}).get("value") or {}).get("tax_id")
    series = re.fullmatch(r"(.*[A-Za-z].*\D)(\d+)", (field or {}).get("value") or "")
    if not series or not seller_id or not hasattr(store, "seller_numbers") or not nz.gstin_checksum_ok(seller_id):
        return
    prefix, counts = series.group(1), {}
    for number in set(store.seller_numbers(seller_id)) - {field["value"]}:
        other = re.fullmatch(r"(.*\D)(\d+)", number or "")
        if other:
            counts[other.group(1)] = counts.get(other.group(1), 0) + 1
    if counts.get(prefix, 0) >= 2:
        return
    same = [k for k, seen in counts.items() if seen >= 2 and k != prefix and (
        (len(prefix) >= 4 and k[1:] == prefix) or k.upper().translate(_LOOK_ALIKES) == prefix.upper().translate(_LOOK_ALIKES))]
    if len(same) == 1:
        fixed = same[0] + series.group(2)
        result.setdefault("warnings", []).append(
            f"Invoice number was read as '{field['value']}' and set to '{fixed}', like this seller's other invoices.")
        field.update(value=fixed, confidence=max(field.get("confidence") or 0, KNOWN_PARTY_FIXED))
        result["overall_confidence"] = overall_confidence(fields)


def open_store():
    """The invoice store of this installation: MongoDB when MONGODB_URI is set (data shared by every
    computer and the server, nothing lost on a restart), else SQLite in data/live."""
    if config.MONGODB_URI:
        from .mongo_store import MongoInvoiceStore

        try:
            return MongoInvoiceStore()
        except Exception as exc:  # a wrong password or a blocked network must not take the site down
            import logging

            config.MONGODB_ERROR = f"{type(exc).__name__}: {str(exc)[:200]}"
            logging.getLogger(__name__).error("MongoDB is not reachable (%s); using local SQLite storage",
                                              config.MONGODB_ERROR)
    return InvoiceStore.for_workspace("live")


def corrections(row, values):
    """A reviewer's corrections to an invoice row -> the columns that change (with edited, the
    updated parser result and invoice_key), or {} when nothing changes. Raises ValueError for an
    amount or date that cannot be read."""
    result = json.loads(row["result_json"]) if row["result_json"] else {}
    fields = result.setdefault("fields", {})
    changes = {}
    for column, (kind, path) in EDITABLE_FIELDS.items():
        if column not in values:
            continue
        raw = (values[column] or "").strip()
        if kind == "amount":
            new = nz.parse_amount(raw) if raw else None
            if raw and new is None:
                raise ValueError(f"'{raw}' is not an amount.")
        elif kind == "date":
            new = nz.parse_date(raw) if raw else None
            if raw and new is None:
                raise ValueError(f"Could not read the date '{raw}'. Use for example 2026-09-23.")
        else:
            new = raw or None
        if new == row[column]:
            continue
        changes[column] = new
        corrected = {"confidence": 1.0, "source_label": "corrected by reviewer", "source_text": "", "page": None}
        if len(path) == 1:
            fields[path[0]] = {**corrected, "value": new} if new is not None else None
        else:
            party = fields.get(path[0]) or {**corrected, "value": {}}
            party["value"] = {**(party.get("value") or {}), path[1]: new}
            party.update(confidence=1.0, source_label="corrected by reviewer")
            fields[path[0]] = party
    if changes:
        changes.update(edited=1, result_json=json.dumps(result, ensure_ascii=False),
                       invoice_key=invoice_key(changes.get("invoice_number", row["invoice_number"])))
    return changes


def invoice_key(number):
    """'KVIN/2026-27/007' and 'KVIN 2026 27 007' compare equal."""
    return re.sub(r"[^A-Z0-9]", "", (number or "").upper()) or None
ITEM_COLUMNS = ["invoice_id", "invoice_number", "seller_name", "currency", "line_no", "description",
                "quantity", "unit_price", "amount"]
ITEM_FIELDS = ITEM_COLUMNS[4:]  # the line item's own columns; the others are its invoice's
STATUSES = ("queued", "processing", "done", "failed")


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sort_column(sort, items=False):
    """The column of a list that its sort names ('by_total': total), or None. The side (entry_type) is worked out
    after the invoices are read, so a list cannot be sorted by it."""
    column = sort[3:] if (sort or "").startswith("by_") else None
    return column if column != "entry_type" and column in (ITEM_COLUMNS if items else EXPORT_COLUMNS) else None


def searched_amount(q):
    """The amount in the search box ('5,40,440' or '540440.00'), or None."""
    text = q.strip().replace(",", "")
    return float(text) if re.fullmatch(r"\d{1,12}(?:\.\d{1,2})?", text) else None


def most_first(sums):
    """The totals of each currency, the one with the most rows first."""
    return sorted(sums, key=lambda r: (-r["count"], r["currency"] or ""))


def _minutes_ago(minutes):
    return (datetime.now().astimezone() - timedelta(minutes=minutes)).isoformat(timespec="seconds")


def flatten(result: dict) -> dict:
    """Parser result -> fixed database columns (None for anything not found)."""
    fields = result.get("fields") or {}

    def value(name):
        f = fields.get(name)
        return f.get("value") if f else None

    def party(name, key):
        f = fields.get(name)
        return (f.get("value") or {}).get(key) if f else None

    checks = result.get("checks") or {}
    totals_ok = checks.get("subtotal_plus_tax_minus_discount_equals_total")
    items_ok = checks.get("line_items_sum_equals_subtotal")
    conf = result.get("overall_confidence")
    missing_required = any(fields.get(n) is None for n in REQUIRED_FIELDS)
    # CGST that is not SGST, or a total that is not the amount in words, is a misread figure
    misread = any(checks.get(c) is False for c in ("cgst_equals_sgst", "total_matches_amount_in_words"))
    needs_review = ((conf or 0) < config.REVIEW_CONFIDENCE or totals_ok is False
                    or items_ok is False or missing_required or misread)
    return {
        "pages": result.get("pages"),
        "method": (result.get("extraction") or {}).get("method"),
        "overall_confidence": conf,
        "invoice_number": value("invoice_number"),
        "invoice_date": value("invoice_date"),
        "due_date": value("due_date"),
        "po_number": value("po_number"),
        "currency": value("currency"),
        "seller_name": party("seller", "name"),
        "seller_address": party("seller", "address"),
        "seller_tax_id": party("seller", "tax_id"),
        "seller_email": party("seller", "email"),
        "seller_phone": party("seller", "phone"),
        "buyer_name": party("buyer", "name"),
        "buyer_address": party("buyer", "address"),
        "buyer_tax_id": party("buyer", "tax_id"),
        "buyer_email": party("buyer", "email"),
        "buyer_phone": party("buyer", "phone"),
        "subtotal": value("subtotal"),
        "tax": value("tax"),
        "discount": value("discount"),
        "shipping": value("shipping"),
        "total": value("total"),
        "totals_ok": None if totals_ok is None else int(totals_ok),
        "line_items_ok": None if items_ok is None else int(items_ok),
        "line_item_count": len(result.get("line_items") or []),
        "needs_review": int(needs_review),
        "warnings": "; ".join(result.get("warnings") or []) or None,
        "result_json": json.dumps(result, ensure_ascii=False),
        "invoice_key": invoice_key(value("invoice_number")),
    }


def move_legacy_data_to_demo():
    """Older versions kept everything in data/invoices.db. That data (samples, tests) becomes the
    Demo workspace, so the Live workspace starts empty for real company invoices."""
    old_db, demo = config.DATA_DIR / "invoices.db", config.workspace_dir("demo")
    if not old_db.exists() or (demo / "invoices.db").exists():
        return False
    demo.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        src = config.DATA_DIR / f"invoices.db{suffix}"
        if src.exists():
            shutil.move(str(src), str(demo / src.name))
    if (config.DATA_DIR / "files").exists():
        shutil.move(str(config.DATA_DIR / "files"), str(demo / "files"))
    return True


class InvoiceStore:
    def __init__(self, db_path=None, files_dir=None):
        self.db_path = Path(db_path or config.DB_PATH)
        self.files_dir = Path(files_dir or config.FILES_DIR)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        with self._db() as con:
            existing = {row["name"] for row in con.execute("PRAGMA table_info(invoices)")}
            if existing:  # older database: add the newer columns before the indexes refer to them
                for column, kind in _ADDED_COLUMNS.items():
                    if column not in existing:
                        con.execute(f"ALTER TABLE invoices ADD COLUMN {column} {kind}")
            con.executescript(SCHEMA)
            con.execute("CREATE INDEX IF NOT EXISTS idx_invoices_key ON invoices(invoice_key)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_invoices_company ON invoices(company)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_invoices_project ON invoices(project)")

    @classmethod
    def for_workspace(cls, name):
        folder = config.workspace_dir(name)
        return cls(db_path=folder / "invoices.db", files_dir=folder / "files")

    @contextmanager
    def _db(self):
        con = sqlite3.connect(self.db_path, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")  # readers never block the writer
        con.execute("PRAGMA foreign_keys=ON")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    # --- adding files ------------------------------------------------------------------
    def create_batch(self, name, source="upload"):
        with self._db() as con:
            return con.execute("INSERT INTO batches(name, source, created_at) VALUES (?, ?, ?)",
                               (name, source, _now())).lastrowid

    def add_file(self, file_name, data, batch_id=None, queue=True, company=None, project=None):
        """Store a file. Returns (invoice_id, is_new). A file whose content is already stored
        is not added again (is_new=False) but is still recorded as part of the batch (and put in
        the company and the project when it has none). queue=False keeps a new file out of the
        background queue so the caller can process it right away."""
        sha = hashlib.sha256(data).hexdigest()
        with self._db() as con:
            row = con.execute("SELECT id FROM invoices WHERE file_sha256 = ?", (sha,)).fetchone()
            is_new = row is None
            if is_new:
                rel = f"{sha[:2]}/{sha}{Path(file_name).suffix.lower()}"
                path = self.files_dir / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(data)
                try:
                    invoice_id = con.execute(
                        "INSERT INTO invoices(batch_id, file_name, file_sha256, stored_path, status,"
                        " created_at, started_at, company, project) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (batch_id, Path(file_name).name, sha, rel, "queued" if queue else "processing",
                         _now(), None if queue else _now(), company or None, project or None)).lastrowid
                except sqlite3.IntegrityError:  # same file added at the same moment elsewhere
                    is_new = False
                    row = con.execute("SELECT id FROM invoices WHERE file_sha256 = ?", (sha,)).fetchone()
            if not is_new:
                invoice_id = row["id"]
                if company:
                    con.execute("UPDATE invoices SET company = ? WHERE id = ? AND company IS NULL",
                                (company, invoice_id))
                if project:
                    con.execute("UPDATE invoices SET project = ? WHERE id = ? AND project IS NULL",
                                (project, invoice_id))
            if batch_id:
                con.execute("INSERT OR IGNORE INTO batch_members(batch_id, invoice_id) VALUES (?, ?)",
                            (batch_id, invoice_id))
            return invoice_id, is_new

    def file_path(self, row) -> Path:
        return self.files_dir / row["stored_path"]

    # --- queue -------------------------------------------------------------------------
    def claim_next(self):
        """Atomically take the oldest queued invoice and mark it 'processing'."""
        with self._db() as con:
            row = con.execute(
                "UPDATE invoices SET status = 'processing', started_at = ?"
                " WHERE id = (SELECT id FROM invoices WHERE status = 'queued' ORDER BY id LIMIT 1)"
                " RETURNING id, file_name, stored_path", (_now(),)).fetchone()
        return dict(row) if row else None

    def _find_duplicate(self, invoice_id, row):
        """Another invoice with the same number from the same seller (GSTIN or name)."""
        if not row["invoice_key"] or len(row["invoice_key"]) < 3:
            return None
        with self._db() as con:
            others = con.execute("SELECT id, seller_name, seller_tax_id FROM invoices WHERE invoice_key = ?"
                                 " AND id != ? AND status = 'done' ORDER BY id", (row["invoice_key"], invoice_id))
            for other in others:
                if row["seller_tax_id"] and other["seller_tax_id"]:
                    same = row["seller_tax_id"] == other["seller_tax_id"]
                else:
                    a, b = invoice_key(row["seller_name"]), invoice_key(other["seller_name"])
                    same = not a or not b or a == b
                if same:
                    return other["id"]
        return None

    def save_result(self, invoice_id, result, processing_ms):
        row = flatten(result)
        duplicate = self._find_duplicate(invoice_id, row)
        if duplicate:
            result.setdefault("warnings", []).append(
                f"Possible duplicate of invoice #{duplicate}: same seller and invoice number.")
            result["duplicate_of"] = duplicate
            row = flatten(result)
            row["needs_review"] = 1
        row.update(status="done", error=None, processing_ms=processing_ms, processed_at=_now(),
                   duplicate_of=duplicate, review_status="pending", review_note=None, reviewed_at=None, edited=0)
        cols = list(row)
        items = [(invoice_id, n, it.get("description"), it.get("quantity"), it.get("unit_price"),
                  it.get("amount")) for n, it in enumerate(result.get("line_items") or [], 1)]
        with self._db() as con:
            con.execute(f"UPDATE invoices SET {', '.join(c + ' = ?' for c in cols)} WHERE id = ?",
                        [row[c] for c in cols] + [invoice_id])
            con.execute("DELETE FROM line_items WHERE invoice_id = ?", (invoice_id,))
            con.executemany("INSERT INTO line_items(invoice_id, line_no, description, quantity, unit_price, amount)"
                            " VALUES (?, ?, ?, ?, ?, ?)", items)

    def save_error(self, invoice_id, error):
        with self._db() as con:
            con.execute("UPDATE invoices SET status = 'failed', error = ?, needs_review = 1, processed_at = ?"
                        " WHERE id = ?", (error, _now(), invoice_id))

    def requeue(self, invoice_id=None, failed_only=False):
        """Put one invoice (or all failed ones) back in the queue, e.g. after improving the parser."""
        with self._db() as con:
            if invoice_id is not None:
                con.execute("UPDATE invoices SET status = 'queued', error = NULL WHERE id = ?", (invoice_id,))
            elif failed_only:
                con.execute("UPDATE invoices SET status = 'queued', error = NULL WHERE status = 'failed'")

    def reset_stuck(self, older_than_minutes=10):
        """After a crash, files left in 'processing' for too long go back to the queue."""
        with self._db() as con:
            con.execute("UPDATE invoices SET status = 'queued' WHERE status = 'processing'"
                        " AND (started_at IS NULL OR started_at <= ?)", (_minutes_ago(older_than_minutes),))

    # --- reading -----------------------------------------------------------------------
    @staticmethod
    def _where(q=None, status=None, review=None, batch_id=None, review_status=None, company=None, project=None,
               date_by=None, date_from=None, date_to=None, ids=None, alias="", item=""):
        """item: the name of the line items, when the rows are line items. A search then finds the items with
        that text in their description and all those of an invoice it finds."""
        p = f"{alias}." if alias else ""
        conds, args = [], []
        if ids is not None:
            conds.append(f"{p}id IN ({','.join('?' * len(ids))})")
            args += ids
        for column, value, none in (("company", company, NO_COMPANY), ("project", project, NO_PROJECT)):
            if value == none:
                conds.append(f"{p}{column} IS NULL")
            elif value:
                conds.append(f"{p}{column} = ?")
                args.append(value)
        if review_status in REVIEW_STATUSES:
            conds.append(f"COALESCE({p}review_status, 'pending') = ?")
            args.append(review_status)
        if q:
            found = [f"{p}{c} LIKE ?" for c in SEARCH_COLUMNS]
            found.append(f"{item}.description LIKE ?" if item else
                         f"{p}id IN (SELECT invoice_id FROM line_items WHERE description LIKE ?)")
            args += [f"%{q.strip()}%"] * len(found)
            amount = searched_amount(q)
            if amount is not None:
                found += [f"ABS({p}{c} - ?) < 0.005" for c in AMOUNT_COLUMNS]
                args += [amount] * len(AMOUNT_COLUMNS)
            conds.append(f"({' OR '.join(found)})")
        if status in STATUSES:
            conds.append(f"{p}status = ?")
            args.append(status)
        if review:
            conds.append(f"{p}needs_review = 1")
        if batch_id:
            conds.append(f"{p}id IN (SELECT invoice_id FROM batch_members WHERE batch_id = ?)")
            args.append(int(batch_id))
        if date_by == "invoice":
            limits = [(f"{p}invoice_date >= ?", date_from), (f"{p}invoice_date <= ?", date_to)]
        else:  # the day in India; datetime() is UTC whatever zone the time was saved in
            start, end = (when and f"{when:%Y-%m-%d %H:%M:%S}" for when in india_days(date_from, date_to))
            limits = [(f"datetime({p}created_at) >= ?", start), (f"datetime({p}created_at) < ?", end)]
        for cond, value in limits:
            if value:
                conds.append(cond)
                args.append(value)
        return (" WHERE " + " AND ".join(conds)) if conds else "", args

    @staticmethod
    def _order(sort, newest, date_by=None, alias="", item=""):
        """A list's order. By company or by review status: the newest or the oldest first within each one. By a
        column (see sort_column): from the highest (newest) or from the lowest. The empty ones come last. No sort
        (the downloads): as they were uploaded, which is also how they are numbered."""
        p, way = f"{alias}." if alias else "", "DESC" if newest else "ASC"
        keys, column = [], sort_column(sort, bool(item))
        if column in ITEM_FIELDS and item:
            keys += [f"{item}.{column} IS NULL", f"{item}.{column} COLLATE NOCASE {way}"]
        elif column and column not in ("id", "invoice_id", "created_at"):
            value = f"datetime({p}{column})" if column in TIME_COLUMNS else f"{p}{column} COLLATE NOCASE"
            keys += [f"{p}{column} IS NULL", f"{value} {way}"]
        elif sort == "company":
            keys += [f"{p}company IS NULL", f"{p}company COLLATE NOCASE"]
        elif sort == "status":
            keys.append(f"CASE COALESCE({p}review_status, 'pending') "
                        + " ".join(f"WHEN '{s}' THEN {n}" for n, s in enumerate(REVIEW_STATUSES)) + " END")
        if sort and date_by == "invoice":
            keys += [f"{p}invoice_date IS NULL", f"{p}invoice_date {way}"]
        return " ORDER BY " + ", ".join(keys + [f"{p}id {way}"])

    def search(self, limit=50, offset=0, sort=None, newest=True, columns=TABLE_COLUMNS, **filters):
        where, args = self._where(**filters)
        order = self._order(sort, newest, filters.get("date_by"))
        with self._db() as con:
            total = con.execute(f"SELECT COUNT(*) FROM invoices{where}", args).fetchone()[0]
            rows = con.execute(f"SELECT {', '.join(columns)} FROM invoices{where}{order} LIMIT ? OFFSET ?",
                               args + [limit, offset]).fetchall()
        return total, [dict(r) for r in rows]

    def search_items(self, limit=None, offset=0, sort=None, newest=False, **filters):
        """The line items of the invoices the filters leave (limit None: all of them)."""
        where, args = self._where(**filters, alias="i", item="li")
        order = self._order(sort, newest, filters.get("date_by"), alias="i", item="li")
        with self._db() as con:
            return [dict(r) for r in con.execute(
                "SELECT li.invoice_id, i.invoice_number, i.seller_name, i.currency, li.line_no, li.description,"
                " li.quantity, li.unit_price, li.amount FROM line_items li JOIN invoices i ON i.id = li.invoice_id"
                f"{where}{order}, li.line_no LIMIT ? OFFSET ?", args + [-1 if limit is None else limit, offset])]

    def totals(self, **filters):
        """How many rows a list has and what they add up to in each currency:
        {"invoices": [{"currency", "count", "subtotal", "tax", ...}], "items": [{"currency", "count", "amount"}]}."""
        where, args = self._where(**filters)
        of_items, item_args = self._where(**filters, alias="i", item="li")
        sums = ", ".join(f"SUM({c}) AS {c}" for c in AMOUNT_COLUMNS)
        with self._db() as con:
            invoices = con.execute(f"SELECT currency, COUNT(*) AS count, {sums} FROM invoices{where}"
                                   " GROUP BY currency", args).fetchall()
            items = con.execute("SELECT i.currency, COUNT(*) AS count, SUM(li.amount) AS amount FROM line_items li"
                                f" JOIN invoices i ON i.id = li.invoice_id{of_items} GROUP BY i.currency",
                                item_args).fetchall()
        return {"invoices": most_first(map(dict, invoices)), "items": most_first(map(dict, items))}

    def review_counts(self, **filters):
        """{"pending": 2, "approved": 5, "rejected": 1}: the invoices the other filters leave."""
        where, args = self._where(**{**filters, "review_status": None})
        with self._db() as con:
            found = {r[0]: r[1] for r in con.execute(
                f"SELECT COALESCE(review_status, 'pending'), COUNT(*) FROM invoices{where} GROUP BY 1", args)}
        return {s: found.get(s, 0) for s in REVIEW_STATUSES}

    def get(self, invoice_id):
        with self._db() as con:
            row = con.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
            if not row:
                return None
            items = con.execute("SELECT * FROM line_items WHERE invoice_id = ? ORDER BY line_no",
                                (invoice_id,)).fetchall()
        out = dict(row)
        out["line_items"] = [dict(i) for i in items]
        return out

    def export_rows(self, **filters):
        where, args = self._where(**filters)
        with self._db() as con:
            return [dict(r) for r in con.execute(
                f"SELECT {', '.join(EXPORT_COLUMNS)} FROM invoices{where} ORDER BY id", args)]

    def export_line_items(self, **filters):
        return self.search_items(**filters)

    def approved_party_names(self, tax_ids):
        """{GSTIN / tax ID: the name most often approved for it} from approved invoices (either party)."""
        ids = sorted({t for t in tax_ids if t})
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._db() as con:
            rows = con.execute(
                f"SELECT seller_tax_id AS t, seller_name AS n FROM invoices WHERE review_status = 'approved'"
                f" AND seller_tax_id IN ({marks}) AND seller_name IS NOT NULL UNION ALL"
                f" SELECT buyer_tax_id, buyer_name FROM invoices WHERE review_status = 'approved'"
                f" AND buyer_tax_id IN ({marks}) AND buyer_name IS NOT NULL", ids + ids).fetchall()
        return _most_common_names((r["t"], r["n"]) for r in rows)

    def seller_numbers(self, tax_id):
        """The invoice numbers of a seller's saved invoices (rejected ones left out)."""
        with self._db() as con:
            return [r[0] for r in con.execute(
                "SELECT invoice_number FROM invoices WHERE seller_tax_id = ? AND invoice_number IS NOT NULL"
                " AND status = 'done' AND COALESCE(review_status, '') != 'rejected'", (tax_id,))]

    def batch_summary(self, batch_id):
        members = "id IN (SELECT invoice_id FROM batch_members WHERE batch_id = ?)"
        with self._db() as con:
            batch = con.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
            if not batch:
                return None
            counts = {s: 0 for s in STATUSES}
            for row in con.execute(f"SELECT status, COUNT(*) AS n FROM invoices WHERE {members} GROUP BY status",
                                   (batch_id,)):
                counts[row["status"]] = row["n"]
            review = con.execute(f"SELECT COUNT(*) FROM invoices WHERE {members} AND needs_review = 1",
                                 (batch_id,)).fetchone()[0]
        total = sum(counts.values())
        finished = counts["done"] + counts["failed"]
        return {**dict(batch), **counts, "total": total, "finished": finished, "needs_review": review,
                "complete": finished == total}

    def list_batches(self, limit=10):
        with self._db() as con:
            ids = [r["id"] for r in con.execute("SELECT id FROM batches ORDER BY id DESC LIMIT ?", (limit,))]
        return [self.batch_summary(i) for i in ids]

    def stats(self):
        with self._db() as con:
            counts = {s: 0 for s in STATUSES}
            for row in con.execute("SELECT status, COUNT(*) AS n FROM invoices GROUP BY status"):
                counts[row["status"]] = row["n"]
            review = con.execute("SELECT COUNT(*) FROM invoices WHERE needs_review = 1").fetchone()[0]
        return {**counts, "total": sum(counts.values()), "needs_review": review}

    # --- review workflow --------------------------------------------------------------
    def update_fields(self, invoice_id, values):
        """A reviewer's corrections: updates the columns and the stored parser result."""
        row = self.get(invoice_id)
        if row is None:
            return None
        changes = corrections(row, values)
        if not changes:
            return row
        cols = list(changes)
        with self._db() as con:
            con.execute(f"UPDATE invoices SET {', '.join(c + ' = ?' for c in cols)} WHERE id = ?",
                        [changes[c] for c in cols] + [invoice_id])
        return self.get(invoice_id)

    def delete(self, invoice_ids):
        """Delete invoices: database rows, line items, batch links and the stored original files.
        Invoices that pointed to a deleted one as 'possible duplicate' lose that pointer.
        Returns the number deleted."""
        ids = sorted({int(i) for i in invoice_ids})
        if not ids:
            return 0
        marks = ",".join("?" * len(ids))
        with self._db() as con:
            rows = con.execute(f"SELECT id, stored_path FROM invoices WHERE id IN ({marks})"
                               " AND status != 'processing'", ids).fetchall()  # never mid-processing
            if not rows:
                return 0
            found = [r["id"] for r in rows]
            marks = ",".join("?" * len(found))
            con.execute(f"DELETE FROM line_items WHERE invoice_id IN ({marks})", found)
            con.execute(f"DELETE FROM batch_members WHERE invoice_id IN ({marks})", found)
            con.execute(f"UPDATE invoices SET duplicate_of = NULL WHERE duplicate_of IN ({marks})", found)
            con.execute(f"DELETE FROM invoices WHERE id IN ({marks})", found)
            paths = [r["stored_path"] for r in rows if r["stored_path"]]
            still_used = {r["stored_path"] for r in con.execute(
                f"SELECT stored_path FROM invoices WHERE stored_path IN ({','.join('?' * len(paths))})", paths)} \
                if paths else set()
        for rel in paths:
            if rel not in still_used:
                (self.files_dir / rel).unlink(missing_ok=True)
        return len(found)

    def set_review(self, invoice_id, status, note=None):
        """Approve / reject (clears the needs-review flag) or put back to pending."""
        if status not in REVIEW_STATUSES:
            raise ValueError(f"Unknown review status '{status}'.")
        with self._db() as con:
            con.execute("UPDATE invoices SET review_status = ?, review_note = ?, reviewed_at = ?,"
                        " needs_review = CASE WHEN ? = 'pending' THEN needs_review ELSE 0 END WHERE id = ?",
                        (status, (note or "").strip() or None, None if status == "pending" else _now(),
                         status, invoice_id))

    # --- dashboards ---------------------------------------------------------------------
    def overview(self, recent=8):
        month = datetime.now().strftime("%Y-%m")
        stats = self.stats()
        with self._db() as con:
            review = {r["s"]: r["n"] for r in con.execute(
                "SELECT COALESCE(review_status, 'pending') AS s, COUNT(*) AS n FROM invoices"
                " WHERE status = 'done' GROUP BY s")}
            duplicates = con.execute("SELECT COUNT(*) FROM invoices WHERE duplicate_of IS NOT NULL").fetchone()[0]
            totals = [dict(r) for r in con.execute(
                "SELECT COALESCE(currency, 'unknown') AS currency, COUNT(*) AS invoices, SUM(total) AS total,"
                " SUM(tax) AS tax, SUM(CASE WHEN substr(created_at, 1, 7) = ? THEN total ELSE 0 END) AS month_total"
                " FROM invoices WHERE status = 'done' AND COALESCE(review_status, 'pending') != 'rejected'"
                " AND (duplicate_of IS NULL OR review_status = 'approved')"  # a copy is not counted twice
                " GROUP BY currency ORDER BY total DESC", (month,))]
            recent_rows = [dict(r) for r in con.execute(
                "SELECT id, file_name, created_at, status, needs_review, review_status, duplicate_of, invoice_number,"
                " invoice_date, seller_name, total, currency FROM invoices ORDER BY id DESC LIMIT ?", (recent,))]
        return {**stats, "review": review, "duplicates": duplicates, "totals": totals, "recent": recent_rows}

    # rejected invoices and duplicate copies never count in money totals (an approved "duplicate" does)
    _COUNTED = ("status = 'done' AND COALESCE(review_status, 'pending') != 'rejected'"
                " AND (duplicate_of IS NULL OR review_status = 'approved')")

    def dashboard(self, currency=None, period="12m", today=None, company=None, project=None):
        """Figures for the Dashboard tab (see companies.build_dashboard)."""
        return build_dashboard(self.money_rows(), currency, period, today, company, self.company_names(),
                               self.own_companies(), project)

    # --- companies (folders) ------------------------------------------------------------
    def money_rows(self, company=None):
        """The counted invoices with the fields the dashboard and the company folders need."""
        where, args = self._where(company=company)
        where = (where + " AND " if where else " WHERE ") + self._COUNTED
        with self._db() as con:
            return [dict(r) for r in con.execute(
                f"SELECT {', '.join(MONEY_FIELDS)} FROM invoices{where} ORDER BY id", args)]

    def company_names(self):
        """Every known company: the folders that hold invoices and your own companies."""
        with self._db() as con:
            folders = [r[0] for r in con.execute("SELECT DISTINCT company FROM invoices WHERE company IS NOT NULL")]
        return known_companies(folders, self.own_companies())

    def own_companies(self):
        """Your own companies, set on the Companies page: [{"name", "gstin"}]."""
        with self._db() as con:
            row = con.execute("SELECT value FROM app_settings WHERE key = 'own_companies'").fetchone()
        return json.loads(row[0]) if row else []

    def set_own_companies(self, firms):
        with self._db() as con:
            con.execute("INSERT OR REPLACE INTO app_settings (key, value) VALUES ('own_companies', ?)",
                        (json.dumps(list(firms)),))

    def company_counts(self):
        """{company or None: {"invoices", "needs_review", "last_added"}}, one entry per company folder."""
        with self._db() as con:
            return {r["company"]: {"invoices": r["n"], "needs_review": r["review"], "last_added": r["last"]}
                    for r in con.execute(
                        "SELECT company, COUNT(*) AS n, SUM(CASE WHEN needs_review = 1 THEN 1 ELSE 0 END) AS review,"
                        " MAX(created_at) AS last FROM invoices GROUP BY company")}

    def set_company(self, invoice_ids, company, entry_type=None):
        """Move invoices to a company (None: no company). entry_type None: the side is found again."""
        ids = [int(i) for i in invoice_ids]
        if not ids:
            return 0
        with self._db() as con:
            return con.execute(
                f"UPDATE invoices SET company = ?, entry_type = ? WHERE id IN ({','.join('?' * len(ids))})",
                [company or None, entry_type if entry_type in ENTRY_TYPES else None] + ids).rowcount

    def set_project(self, invoice_ids, project):
        """Put invoices in a project (None: in no project)."""
        ids = [int(i) for i in invoice_ids]
        if not ids:
            return 0
        with self._db() as con:
            return con.execute(f"UPDATE invoices SET project = ? WHERE id IN ({','.join('?' * len(ids))})",
                               [project or None] + ids).rowcount

    def project_names(self):
        """Every project some invoice is in."""
        with self._db() as con:
            return sorted((r[0] for r in con.execute("SELECT DISTINCT project FROM invoices WHERE project IS NOT NULL")),
                          key=str.lower)

    def files_of(self, company):
        """The stored files of a company folder (NO_COMPANY: of the invoices without a company)."""
        where, args = self._where(company=company or NO_COMPANY)
        with self._db() as con:
            return [dict(r) for r in con.execute(
                f"SELECT id, file_name, file_sha256, stored_path FROM invoices{where} ORDER BY id", args)]

    def vendors(self):
        """One row per seller (by GSTIN, else by name) and currency."""
        with self._db() as con:
            return [dict(r) for r in con.execute(
                "SELECT COALESCE(NULLIF(seller_tax_id, ''), UPPER(TRIM(seller_name))) AS vendor_key,"
                " MAX(seller_name) AS name, MAX(seller_tax_id) AS gstin, currency, COUNT(*) AS invoices,"
                " SUM(CASE WHEN (duplicate_of IS NULL OR review_status = 'approved') AND COALESCE(review_status, 'pending') != 'rejected' THEN total END) AS total,"
                " SUM(CASE WHEN (duplicate_of IS NULL OR review_status = 'approved') AND COALESCE(review_status, 'pending') != 'rejected' THEN tax END) AS tax, MAX(invoice_date) AS last_invoice,"
                " SUM(CASE WHEN needs_review = 1 THEN 1 ELSE 0 END) AS needs_review,"
                " SUM(CASE WHEN duplicate_of IS NOT NULL THEN 1 ELSE 0 END) AS duplicates"
                " FROM invoices WHERE status = 'done' AND seller_name IS NOT NULL"
                " GROUP BY vendor_key, currency ORDER BY total DESC")]
