"""Values that the invoice itself, or what the app knows, proves; and the notes that still need a person.

Every firm, GSTIN and amount here is made up."""
import pytest

from invoice_parser import normalize as nz
from invoice_parser.extract import _cell_number, extract_invoice, parse_party
from invoice_parser.layout import build_lines
from invoice_parser.matcher import LabelMatcher
from invoice_parser.models import Page, Word
from invoice_parser.notes import settled, sort_notes
from invoice_parser.storage import InvoiceStore, flatten, use_known

OWN = "06BKXPT4822Q3ZY"     # Kavya Infotech (Haryana)
SUPPLIER = "09AGHPR3344C1ZG"  # OM TRADERS (Uttar Pradesh)


@pytest.fixture(scope="module")
def matcher():
    return LabelMatcher(use_embeddings=False)


def _row(y, *cells, conf=0.9, h=0.014):
    words = []
    for text, x in cells:
        for token in text.split():
            width = 0.009 * len(token)
            words.append(Word(token, x, y, x + width, y + h, conf, 0))
            x += width + 0.006
    return words


def _read(words, matcher):
    result = extract_invoice(build_lines([Page(0, words, "ocr", 0.9)]), matcher)
    return result, {k: (v or {}).get("value") for k, v in result["fields"].items()}


def _tally(*rows, foot="for Kavya Infotech"):
    """A Tally invoice: the heading, a buyer, the item table's titles, then the given rows."""
    return (_row(0.05, ("Kavya Infotech", 0.06), ("Invoice No.", 0.46), ("Dated", 0.70))
            + _row(0.07, ("12 Station Road", 0.06), ("KVIN/2026-27/031", 0.46), ("14-Oct-26", 0.70))
            + _row(0.09, (f"GSTIN/UIN: {OWN}", 0.06))
            + _row(0.20, ("Buyer (Bill to)", 0.06))
            + _row(0.22, ("OM TRADERS", 0.06))
            + _row(0.24, (f"GSTIN/UIN: {SUPPLIER}", 0.06))
            + _row(0.40, ("Description of Goods", 0.12), ("HSN/SAC", 0.40), ("Quantity", 0.50), ("Rate", 0.61),
                   ("Amount", 0.80))
            + [w for row in rows for w in row]
            + _row(0.90, (foot, 0.70)) + _row(0.93, ("Authorised Signatory", 0.70)))


# --- reading ----------------------------------------------------------------------------
def test_figures_with_the_separators_misread():
    assert nz.parse_amount("12.345.67") == 12345.67  # '12,345.67'
    assert nz.parse_amount("1.234.567") == 1234567 and nz.parse_amount("1.234,50") == 1234.5
    assert nz.parse_amount("1,23,456.00") == 123456
    assert _cell_number("12.345 67") == 12345.67 and _cell_number("1 234,56") == 1234.56
    assert _cell_number("1,20,000.00 21,600.00 21,600.00") is None  # a row of amounts, not one number


def test_the_date_under_dated_when_its_box_is_read_with_the_one_before(matcher):
    words = (_row(0.05, ("Kavya Infotech", 0.06), ("Invoice No.", 0.40), ("e-Way Bill No. Dated", 0.56))
             + _row(0.07, ("KVIN/2026-27/031", 0.40), ("14-Oct-26", 0.69)))
    result, got = _read(words, matcher)
    assert got["invoice_date"] == "2026-10-14" and result["fields"]["invoice_date"]["confidence"] >= 0.8
    assert not any("Invoice date" in w for w in result["warnings"])
    # the date of another box is still not the invoice's
    _, got = _read(_row(0.05, ("Kavya Infotech", 0.06), ("e-Way Bill Date", 0.66))
                   + _row(0.07, ("12 Station Road", 0.06), ("14-Oct-26", 0.67)), matcher)
    assert got["invoice_date"] is None


def test_the_tax_summary_below_the_invoice_is_not_its_total(matcher):
    words = _tally(_row(0.43, ("Scanner", 0.12), ("8471", 0.40), ("2 NOS", 0.50), ("60,000.00", 0.60), ("1,20,000.00", 0.78)),
                   _row(0.50, ("IGST OUTPUT 18%", 0.25), ("18 %", 0.61), ("21,600.00", 0.79)),
                   _row(0.54, ("Total", 0.36), ("2 NOS", 0.50), ("1,41,600.00", 0.78)),
                   _row(0.56, ("Amount Chargeabie (in words)", 0.06)),
                   _row(0.58, ("INR One Lakh Forty One Thousand Six Hundred Only", 0.06)),
                   _row(0.60, ("HSN/SAC", 0.10), ("Taxable", 0.50), ("IGST", 0.64), ("Total", 0.80)),
                   _row(0.62, ("8471", 0.06), ("1,20,000.00", 0.48), ("21,600.00", 0.64), ("21,600.00", 0.79)),
                   _row(0.64, ("Total 1,20,000.00", 0.42), ("21,600.00", 0.64), ("21,600.00", 0.79)),
                   _row(0.66, ("Tax Amount (in words) : INR Twenty One Thousand Six Hundred Only", 0.06)))
    result, got = _read(words, matcher)
    assert (got["subtotal"], got["tax"], got["total"]) == (120000.0, 21600.0, 141600.0)
    assert not any(w.startswith("Total was read") for w in result["warnings"])
    assert sort_notes(result)["check"] == [] and flatten(result)["needs_review"] == 0


def test_an_export_bill_without_tax_and_with_transport(matcher):
    words = _tally(_row(0.43, ("Scanner", 0.12), ("8471", 0.40), ("2 NOS", 0.50), ("60,000.00", 0.60), ("1,20,000.00", 0.78)),
                   _row(0.48, ("TRANSPORT EXP.", 0.25), ("2,500.00", 0.80)),
                   _row(0.54, ("Total", 0.36), ("2 NOS", 0.50), ("1,22,500.00", 0.78)),
                   _row(0.66, ("Tax Amount (in words):NIL", 0.06)))
    _, got = _read(words, matcher)
    assert (got["subtotal"], got["shipping"], got["tax"], got["total"]) == (120000.0, 2500.0, 0.0, 122500.0)


def test_the_supplier_of_a_purchase_voucher_is_not_the_box_with_its_invoice_number(matcher):
    words = (_row(0.05, ("Kavya Infotech", 0.06), ("Invoice No.", 0.46), ("Dated", 0.70))
             + _row(0.07, ("12 Station Road", 0.06), ("OMT/26-27/77", 0.46), ("2-Nov-26", 0.70))
             + _row(0.09, (f"GSTIN/UIN: {OWN}", 0.06), ("Supplier Invoice No. & Date.", 0.46))
             + _row(0.11, ("OMT/26-27/77 dt. 2-Nov-26", 0.46))
             + _row(0.20, ("Supplier (Bill from)", 0.06))
             + _row(0.22, ("Om Traders", 0.06))
             + _row(0.24, (f"GSTIN/UIN: {SUPPLIER}", 0.06)))
    result, got = _read(words, matcher)
    assert got["seller"]["name"] == "Om Traders" and got["seller"]["tax_id"] == SUPPLIER


def test_the_seller_is_the_firm_named_in_the_heading_and_at_the_foot(matcher):
    """Two bills in one photo: the one behind shows above the bill being read. And 'For' is read as 'Tor'."""
    for said in ("For: M/S OM TRADERS", "Tor M/S OM TRADERS"):
        words = (_row(0.02, ("Ganesha Softech", 0.06), ("Invoice No.", 0.50))
                 + _row(0.04, ("4 Market Lane", 0.06), ("412", 0.50))
                 + _row(0.10, (f"GSTIN : {SUPPLIER}", 0.06))
                 + _row(0.13, ("M/S OM TRADERS", 0.30))
                 + _row(0.20, ("M/s. Kavya Infotech", 0.06))
                 + _row(0.80, ("Grand Total 11,800.00", 0.60))
                 + _row(0.92, (said, 0.60)))
        result, got = _read(words, matcher)
        assert got["seller"]["name"] == "M/S OM TRADERS" and got["seller"]["tax_id"] == SUPPLIER, said
        assert not any("Seller" in w for w in sort_notes(result)["check"]), said


@pytest.mark.parametrize("foot", ["For: M/S OM TRADERS", "For M/S OM TRADERS"])
@pytest.mark.parametrize("signed", [True, False])
def test_m_s_read_as_a_box_of_its_own_stays_with_the_name(matcher, foot, signed):
    words = (_row(0.10, (f"GSTIN : {SUPPLIER}", 0.06)) + _row(0.13, ("M/S", 0.25), ("OM TRADERS", 0.36))
             + _row(0.90, (foot, 0.60)) + (_row(0.93, ("Authorised Signature", 0.60)) if signed else []))
    result, got = _read(words, matcher)
    assert got["seller"]["name"] == "M/S OM TRADERS" and got["seller"]["tax_id"] == SUPPLIER


def test_a_date_without_its_strokes_above_a_lower_label(matcher):
    words = (_row(0.10, ("M/S OM TRADERS", 0.30)) + _row(0.200, ("No. 538", 0.06), ("782026", 0.75), h=0.03)
             + _row(0.222, ("Date", 0.68)))
    result, got = _read(words, matcher)
    assert got["invoice_date"] == "2026-08-07" and not any("date" in w.lower() for w in result["warnings"])
    # the same figures without a 'Date' label beside them are not a date
    _, got = _read(_row(0.10, ("M/S OM TRADERS", 0.30)) + _row(0.200, ("No. 538", 0.06), ("782026", 0.75)), matcher)
    assert got["invoice_date"] is None


def test_the_letters_of_a_logo_are_not_part_of_the_name(matcher):
    for signed in (False, True):  # 'For OM TRADERS' alone, or above 'Authorised Signatory'
        for heading, foot, name in (("Om OM TRADERS", "OM TRADERS", "OM TRADERS"),
                                    ("M/S OM TRADERS", "OM TRADERS", "M/S OM TRADERS"),
                                    ("The Kavya Trading House", "Kavya Trading House", "The Kavya Trading House"),
                                    ("OM TRADERS", "M/S OM TRADERS", "OM TRADERS"),
                                    ("KVTKavya Trading House", "Kavya Trading House", "Kavya Trading House")):
            words = _row(0.13, (heading, 0.30)) + _row(0.90, (f"For {foot}", 0.60))
            _, got = _read(words + (_row(0.93, ("Authorised Signatory", 0.60)) if signed else []), matcher)
            assert got["seller"]["name"] == name, (heading, foot, signed)
    from invoice_parser.extract import _without_logo
    assert _without_logo("M/SOM TRADERS", "OM TRADERS") == "M/SOM TRADERS"
    assert _without_logo("Kavya Trading House", "Trading House") == "Kavya Trading House"  # a word, not a logo
    assert _without_logo("OM TRADERS", "OM TRADERS") == "OM TRADERS"


def test_a_state_or_a_gstin_is_never_a_party_name(matcher):
    words = (_row(0.05, ("Invoice No. : 12", 0.50))
             + _row(0.20, ("Buyer (Bill to)", 0.06), ("Haryana, Code 06", 0.22))
             + _row(0.22, ("Kavya Infotech", 0.06))
             + _row(0.24, (f"GSTIN/UIN {OWN}", 0.06)))
    _, got = _read(words, matcher)
    assert got["buyer"]["name"] == "Kavya Infotech" and got["buyer"]["tax_id"] == OWN
    assert parse_party(["NameKavyaInfotech Transport Name"])["name"] == "KavyaInfotech"
    assert parse_party(["M//s Om Traders"])["name"] == "M/s Om Traders" == parse_party(["Mlis Om Traders"])["name"]
    assert parse_party(["M/S OM TRADERS"])["name"] == "M/S OM TRADERS" and parse_party(["Mills India"])["name"] == "Mills India"


def test_names_that_look_like_labels_are_kept(matcher):
    for label, name in (("Buyer", "State Bank of Bharatpur"), ("Supplier", "ID Tech Systems")):
        _, got = _read(_row(0.20, (f"{label}", 0.06)) + _row(0.22, (name, 0.06)), matcher)
        assert got["buyer" if label == "Buyer" else "seller"]["name"] == name
    _, got = _read(_row(0.20, ("Supplier ID Tech Systems", 0.06)), matcher)
    assert got["seller"]["name"] == "ID Tech Systems"


def test_one_bill_with_its_title_twice_is_read_whole(matcher):
    words = (_row(0.02, ("TAX INVOICE", 0.40), ("Invoice No. : 77", 0.60)) + _row(0.05, ("GST Invoice", 0.40))
             + _row(0.08, ("M/S OM TRADERS", 0.30)) + _row(0.92, ("For M/S OM TRADERS", 0.60)))
    _, got = _read(words, matcher)
    assert got["invoice_number"] == "77" and got["seller"]["name"] == "M/S OM TRADERS"


def test_one_half_of_the_gst_unreadable(matcher):
    words = (_row(0.70, ("Total Amount Before Tax", 0.40), ("21186.44", 0.80))
             + _row(0.73, ("Add : CGST@ ....%", 0.40), ("1906.78", 0.80))
             + _row(0.76, ("Add : SGST@ ....%", 0.40))
             + _row(0.79, ("Add : IGST@ ....%", 0.40)))
    result, got = _read(words + _row(0.83, ("Total Amount After Tax", 0.40), ("25000", 0.80)), matcher)
    assert got["tax"] == 3813.56 and result["fields"]["tax"]["components"] == {"CGST": 1906.78, "SGST": 1906.78}
    assert any(w.startswith("SGST could not be read") for w in sort_notes(result)["fixed"])
    # the total does not say so: the figure stays as it was read and the check fails
    result, got = _read(words + _row(0.83, ("Total Amount After Tax", 0.40), ("29000", 0.80)), matcher)
    assert got["tax"] == 1906.78 and flatten(result)["needs_review"] == 1


def test_rows_printed_close_together_and_titles_read_as_one_box(matcher):
    words = (_row(0.40, ("Description of Goods", 0.06), ("HSN/SAC Quantity", 0.50), ("Rate", 0.70), ("Amount", 0.85))
             + _row(0.430, ("MCB 63 AMP", 0.08), ("8536", 0.50), ("2 NOS", 0.60), ("410.00", 0.70), ("820.00", 0.85), h=0.018)
             + _row(0.438, ("MCB BOX", 0.08), ("8537", 0.50), ("1 NOS", 0.60), ("95.00", 0.70), ("95.00", 0.85), h=0.018)
             + _row(0.47, ("Wire", 0.08), ("8544", 0.50), ("40 NOS", 0.60), ("17 50", 0.70), ("700.00", 0.85))
             + _row(0.60, ("Total", 0.40), ("1,615.00", 0.85)))
    result, _ = _read(words, matcher)
    assert [(i["quantity"], i["unit_price"], i["amount"]) for i in result["line_items"]] == [
        (2, 410.0, 820.0), (1, 95.0, 95.0), (40, 17.5, 700.0)]


def test_the_currency_is_sure_when_the_invoice_says_rupees(matcher):
    result, got = _read(_row(0.05, ("Invoice No. : 12", 0.06)) + _row(0.8, ("Total : 500.00", 0.06))
                        + _row(0.85, ("Rupees Five Hundred Only", 0.06)), matcher)
    assert got["currency"] == "INR" and result["fields"]["currency"]["confidence"] >= 0.9
    assert nz.detect_document_currency("", "VAT 20%  Kent TN9 9ZZ") == "GBP"
    assert nz.detect_document_currency("", "VAT 20%  Berlin 10115") is None


def test_handwriting_run_into_the_printed_labels(matcher):
    """'Total Amount After Tax' and '45210=00' read as one word with the stroke lost; '8,500=00' as '8500t=00';
    the buyer's name running up to 'Invoice No.'; a small CGST / SGST table beside the totals."""
    assert nz.parse_amount("45.21000") == 45210.0 and nz.parse_amount("45.210") == 45.21
    words = (_row(0.10, ("Name : Kavya Infotech Pvt. Ltd.", 0.06)) + _row(0.10, ("Invoice No.", 0.365), ("077", 0.80))
             + _row(0.75, ("CGST 90 6", 0.06), ("SGST", 0.25), ("IGST", 0.38), ("Total Before GST", 0.50), ("8500t=00", 0.80))
             + _row(0.77, ("766", 0.25))
             + _row(0.80, ("(+) CGST@ 9 %", 0.50), ("765.00", 0.80))
             + _row(0.83, ("(+) SGST@ 9 %", 0.50), ("765.00", 0.80))
             + _row(0.86, ("(+) IGST@", 0.50), ("%", 0.70))
             + _row(0.90, ("Total Amount After Tax45.21000", 0.50)))
    result, got = _read(words, matcher)
    assert got["invoice_number"] == "077" and got["buyer"]["name"] == "Kavya Infotech Pvt. Ltd."
    assert (got["subtotal"], got["tax"], got["total"]) == (8500.0, 1530.0, 45210.0)
    assert result["fields"]["tax"]["components"] == {"CGST": 765.0, "SGST": 765.0}
    assert flatten(result)["needs_review"] == 1  # they do not add up (charges without GST): a person looks


def test_a_label_that_belongs_to_the_word_before_is_not_split(matcher):
    words = _row(0.10, ("Supplier Invoice No. 55", 0.06))
    assert [c.text for c in build_lines([Page(0, words, "ocr", 0.9)])[0].cell_boxes] == ["Supplier Invoice No. 55"]


def test_two_bills_in_one_photo(matcher):
    words = (_row(0.02, ("Tax Invoice", 0.40), ("Invoice No", 0.60), ("Dated", 0.80))
             + _row(0.04, ("Ganesha Softech", 0.06), ("412", 0.60), ("3-Jul-26", 0.80))
             + _row(0.055, ("4 Market Lane", 0.06)) + _row(0.07, ("Near Bus Stand", 0.06)) + _row(0.085, ("Rampur", 0.06))
             + _row(0.10, (f"GSTIN : {SUPPLIER}", 0.06), ("TAX INVOICE", 0.45))
             + _row(0.13, ("M/S OM TRADERS", 0.30))
             + _row(0.200, ("No. 538", 0.06), ("7-8-2026", 0.75), h=0.03)
             + _row(0.222, ("Date", 0.68))
             + _row(0.80, ("Grand Total 11,800.00", 0.60))
             + _row(0.92, ("For M/S OM TRADERS", 0.60)))
    result, got = _read(words, matcher)
    assert (got["invoice_number"], got["invoice_date"]) == ("538", "2026-08-07")
    assert got["seller"]["name"] == "M/S OM TRADERS" and "Ganesha Softech" in result["raw_text"]
    assert not any("date" in w.lower() for w in result["warnings"])


def test_a_gstin_with_misread_letters_is_flagged(matcher):
    result, got = _read(_row(0.20, ("Buyer : Kavya Infotech", 0.06)) + _row(0.22, ("GSTIN : 0SBKXPT4822M3ZZ", 0.06)), matcher)
    assert result["checks"]["buyer_gstin_valid"] is False
    assert any(w.startswith("Buyer GSTIN is not valid") for w in sort_notes(result)["check"])


def test_a_bill_that_goes_on_on_a_page_that_is_not_there(matcher):
    result, got = _read(_row(0.05, ("Invoice No. : 12", 0.06)) + _row(0.9, ("continued ...", 0.80)), matcher)
    assert got["total"] is None and flatten(result)["needs_review"] == 1
    assert any("add all pages" in w for w in sort_notes(result)["check"])


# --- what the app knows -----------------------------------------------------------------
class _Store:
    def __init__(self, approved=None, numbers=()):
        self.approved, self.numbers = approved or {}, list(numbers)

    def approved_party_names(self, ids):
        return {k: v for k, v in self.approved.items() if k in ids}

    def own_companies(self):
        return [{"name": "Kavya Infotech", "gstin": OWN}]

    def seller_numbers(self, tax_id):
        return self.numbers


def _known(seller=None, buyer=None, number="KVIN/2026-27/031", text=""):
    def party(p):
        return {"value": {"name": p[0], "tax_id": p[1]}, "confidence": p[2], "source_label": p[3]} if p else None

    return {"fields": {"invoice_number": {"value": number, "confidence": 0.85}, "seller": party(seller),
                       "buyer": party(buyer)}, "warnings": [], "checks": {}, "raw_text": text}


def test_a_clear_name_is_never_changed_to_an_older_reading():
    """A name approved by mistake ('Om Tradors') must not come back on every later bill."""
    store = _Store({SUPPLIER: "Om Tradors"})
    for confidence, label in ((0.9, "Supplier"), (0.6, "(name in the heading and after 'For')")):
        result = _known(seller=("Om Traders", SUPPLIER, confidence, label))
        use_known(result, store)
        assert result["fields"]["seller"]["value"]["name"] == "Om Traders" and result["warnings"] == []
    result = _known(seller=("Om Tradcrs", SUPPLIER, 0.4, "M/s."))  # unclear handwriting
    use_known(result, _Store({SUPPLIER: "Om Traders"}))
    assert result["fields"]["seller"]["value"]["name"] == "Om Traders" and len(result["warnings"]) == 1
    result = _known(seller=("Mlis Om Traders", SUPPLIER, 0.4, "M/s."))
    use_known(result, _Store({SUPPLIER: "M/s Om Traders"}))
    assert result["warnings"] == [] and result["fields"]["seller"]["confidence"] == 0.95


def test_the_gstin_of_your_company_misread_in_handwriting():
    buyer, seller = ("SURESH MITTAL", None, 0.9, "M/s."), ("Om Traders", SUPPLIER, 0.9, "x")
    result = _known(seller=seller, buyer=buyer, text="Party GST No.. 06BKXPT482233Y  code.06")
    use_known(result, _Store())
    assert result["fields"]["buyer"]["value"] == {"name": "SURESH MITTAL", "tax_id": OWN}  # the name as written
    for other in ("06BKXPT4911Q3ZY", "27BKXPT482233Y", "06ABCDE482233Y"):  # another firm's, or another state
        result = _known(seller=seller, buyer=buyer, text=f"Party GST No. {other}")
        use_known(result, _Store())
        assert result["fields"]["buyer"]["value"]["tax_id"] is None, other
    # your own sale (that GSTIN is the seller's), or a seller without a GSTIN (it may be the seller's)
    for sold_by in (("Kavya Infotech", OWN, 0.9, "x"), ("Kavya Infotech", None, 0.9, "x")):
        sold = _known(seller=sold_by, buyer=buyer, text="GST No. 06BKXPT482233Y")
        use_known(sold, _Store())
        assert sold["fields"]["buyer"]["value"]["tax_id"] is None


def test_an_invoice_number_cut_off_by_the_edge_of_the_photo():
    seller = ("Kavya Infotech", OWN, 0.9, "x")
    series = ["KVIN/2026-27/018", "KVIN/2026-27/019"]
    for read, want in (("VIN/2026-27/023", "KVIN/2026-27/023"), ("KV1N/2026-27/023", "KVIN/2026-27/023"),
                       ("PO/2026-27/023", "PO/2026-27/023"), ("023", "023")):
        result = _known(seller=seller, number=read)
        use_known(result, _Store(numbers=series))
        assert result["fields"]["invoice_number"]["value"] == want, read
    for numbers in (series[:1], series + ["VIN/2026-27/001", "VIN/2026-27/002"]):  # seen once; a series of its own
        result = _known(seller=seller, number="VIN/2026-27/023")
        use_known(result, _Store(numbers=numbers))
        assert result["fields"]["invoice_number"]["value"] == "VIN/2026-27/023"


def test_the_numbers_of_a_seller_come_from_the_store(tmp_path):
    store = InvoiceStore(db_path=tmp_path / "t.db", files_dir=tmp_path / "files")
    for n, status in (("A-1", "approved"), ("A-2", "pending"), ("A-3", "rejected")):
        invoice_id, _ = store.add_file(f"{n}.pdf", n.encode(), queue=False)
        store.save_result(invoice_id, {"fields": {"invoice_number": {"value": n}, "seller": {
            "value": {"name": "OM TRADERS", "tax_id": SUPPLIER}}}, "line_items": [], "checks": {}, "warnings": []}, 1)
        if status != "pending":
            store.set_review(invoice_id, status)
    assert sorted(store.seller_numbers(SUPPLIER)) == ["A-1", "A-2"] and store.seller_numbers(OWN) == []


# --- what still needs a person -------------------------------------------------------------
TAX_NOTE = "Tax was read as 3,810.00 and set to 3,813.56: CGST and SGST at 18% of the taxable value 21,186.44. Please check."
SUB_NOTE = "Subtotal was read as 21,186.00 and corrected to 21,186.44: the paise follow from the total at this GST rate. Please check."
TYPE_NOTE = "GST type does not match the states: the seller is in Uttar Pradesh (09) and the buyer in Haryana (06)."


def _mended(sub_read="21,186.00", total=25000.0, total_label="Total", half=1906.78, text=""):
    def field(value, label, confidence=0.6):
        return {"value": value, "confidence": confidence, "source_label": label}

    return {"fields": {
        "subtotal": field(21186.44, f"Total Before Tax (corrected, read {sub_read})"),
        "tax": {**field(round(2 * half, 2), "CGST + SGST"), "components": {"CGST": half, "SGST": half}},
        "total": field(total, total_label), "currency": field("INR", "detected from text"),
        "invoice_number": field("14", "No.", 0.9), "invoice_date": field("2026-10-14", "Date", 0.9),
        "seller": {"value": {"name": "OM TRADERS", "tax_id": SUPPLIER}, "confidence": 0.95, "source_label": "x"},
        "buyer": {"value": {"name": "Kavya Infotech", "tax_id": OWN}, "confidence": 0.95, "source_label": "x"}},
        "line_items": [], "checks": {"gst_type_matches_states": False}, "raw_text": text,
        "warnings": ["Seller was inferred (no 'Seller/Vendor' label): please check it.", TAX_NOTE, SUB_NOTE, TYPE_NOTE],
        "overall_confidence": 0.7}


def test_figures_put_right_and_proven_do_not_ask_for_a_person():
    """The total as it was read = the taxable value (its rupees as read) + GST at exactly 18 %."""
    result = _mended(text=f"GSTIN {SUPPLIER}")
    notes = sort_notes(result)
    assert notes == {"check": [], "fixed": [TAX_NOTE, SUB_NOTE], "bill": [TYPE_NOTE]}
    shown = settled(result)
    assert all(shown["fields"][k]["confidence"] >= 0.9 for k in ("subtotal", "tax", "total", "currency"))
    assert shown["overall_confidence"] > 0.9 and result["fields"]["tax"]["confidence"] == 0.6  # the saved one as it was


@pytest.mark.parametrize("change", [
    {"total": 25900.0},                                       # they do not add up
    {"total_label": "Total (corrected, read 99,000.00)"},     # the total was put right as well, nothing else says it
    {"total_label": "Taxable value + tax"},                   # ... or worked out from the other two
    {"sub_read": "27,186.00"},                                # other rupees were read, and nothing else says 21,186
    {"half": 1906.00, "total": 24998.44},                     # adds up, but it is not a GST rate
])
def test_figures_put_right_but_not_proven_still_ask_for_a_person(change):
    result = _mended(**change)
    notes = sort_notes(result)
    assert TAX_NOTE in notes["check"] and SUB_NOTE in notes["check"] and TYPE_NOTE in notes["check"]
    assert settled(result)["fields"]["tax"]["confidence"] == 0.6


def test_a_round_off_is_no_proof_when_the_paise_may_not_have_been_read():
    """21,186 + GST at exactly 18 % = 24,999.48 and the total is 25,000: a round-off, or 21,186.44 whose
    paise were not read. With the paise read, 25,000 is a round-off."""
    result = _mended(half=1906.74)
    result["fields"]["subtotal"] = {"value": 21186.0, "confidence": 0.6, "source_label": "Total Before Tax"}
    result["warnings"] = [TAX_NOTE]
    assert sort_notes(result)["check"] == [TAX_NOTE]
    result["fields"]["subtotal"]["value"] = 21186.2
    result["fields"]["tax"].update(value=3813.52, components={"CGST": 1906.76, "SGST": 1906.76})
    assert sort_notes(result)["fixed"] == [TAX_NOTE]


def test_a_tax_that_is_not_the_sum_of_its_parts_is_not_proven():
    """The tax was worked out from the total, its parts are still the ones that were read."""
    result = _mended(total=25010.0)
    result["fields"]["tax"]["value"] = 3823.56  # 25,010 - 21,186.44: adds up, but CGST + SGST is 3,813.56
    assert TAX_NOTE in sort_notes(result)["check"]


def test_a_total_taken_from_the_words_needs_the_figure_too():
    result = _mended(total_label="Amount in words")
    result["checks"]["total_matches_amount_in_words"] = True  # the words compared with themselves
    assert TAX_NOTE in sort_notes(result)["check"]
    result["raw_text"] = "Total 25,000.00"
    assert TAX_NOTE in sort_notes(result)["fixed"]


def test_other_notes_keep_asking():
    result = _mended()
    result["fields"]["seller"]["confidence"] = 0.6
    spelling = ("Words read unclearly were set to their common spelling (Seller name: Lovistics → Logistics; "
                "Buyer address: Naggr → Nagar): please check them.")
    others = ["Possible duplicate of invoice #3: same seller and invoice number.", "Could not find invoice date.",
              "CGST and SGST should be equal."]
    result["warnings"] = ["Seller was inferred (no 'Seller/Vendor' label): please check it.", spelling] + others
    notes = sort_notes(result)
    assert notes["check"] == [result["warnings"][0], "Words read unclearly were set to their common spelling "
                              "(Seller name: Lovistics → Logistics): please check them."] + others
    assert notes["fixed"] == ["Words read unclearly were set to their common spelling (Buyer address: Naggr → Nagar)."]


def test_unequal_gst_halves_or_a_total_unlike_the_words_always_need_review():
    result = _mended()
    result["overall_confidence"] = 0.95
    result["checks"] = {}
    assert flatten(result)["needs_review"] == 0
    for check in ("cgst_equals_sgst", "total_matches_amount_in_words"):
        result["checks"] = {check: False}
        assert flatten(result)["needs_review"] == 1, check
