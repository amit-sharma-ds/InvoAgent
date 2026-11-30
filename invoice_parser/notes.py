"""Which of the reader's notes need a person.

Every note made while an invoice is read is kept (result["warnings"], also in the exports). sort_notes() puts
each one in its place:

  check  nothing on the invoice confirms the value, or a check fails: a person has to look
  fixed  a value that was put right and is proven, by the invoice's own figures or by a GSTIN
  bill   about the bill itself, which was read correctly (the wrong type of GST was charged ...)

Only "check" asks for a person. settled() applies the same proofs to the confidence of a result saved before
they existed, for showing it; nothing is saved.
"""
import copy
import re

from . import normalize as nz
from .extract import (NAMED_TWICE_LABELS, amounts_proven, confirm_amounts, overall_confidence, printed_figures,
                      total_confirmed)

KNOWN = 0.9  # a party known by its GSTIN (storage.known_party_names)

_AMOUNT_NOTE_RE = re.compile(r"(Subtotal|Tax|CGST|SGST|IGST|UTGST) (was read as|could not be read)"
                             r"|Total could not be read")
_KNOWN_NOTE_RE = re.compile(r"((Seller|Buyer) (name|GSTIN)|Invoice number) was read as '")
_LEGAL_WORD_RE = re.compile(r"(?i)(ltd|limited|pvt|private|llp|inc|co|company|corporation)\.?")
_SPELLING_RE = re.compile(r"(Words read unclearly were set to their common spelling) \((.+)\)(: please check them\.?)?$")


def _valid_gstin(party):
    gstin = ((party or {}).get("value") or {}).get("tax_id")
    return bool(gstin and nz.gstin_checksum_ok(gstin))


def party_known(party):
    """A party whose name does not need a person: printed twice on the bill (in the heading and after
    'For'), or known for its GSTIN."""
    if not party:
        return False
    return party.get("source_label") in NAMED_TWICE_LABELS or (
        _valid_gstin(party) and (party.get("confidence") or 0) >= KNOWN)


def sort_notes(result):
    """The notes of a result as {"check": [...], "fixed": [...], "bill": [...]}."""
    fields, checks = result.get("fields") or {}, result.get("checks") or {}
    items, notes = result.get("line_items") or [], result.get("warnings") or []
    figures = printed_figures(result.get("raw_text"))
    proven = amounts_proven(fields, checks, items, notes, figures)
    total_sure = proven or total_confirmed(fields, checks, figures)
    parties = {"Seller": party_known(fields.get("seller")), "Buyer": party_known(fields.get("buyer"))}
    out = {"check": [], "fixed": [], "bill": []}
    for note in notes:
        spelling = _SPELLING_RE.match(note)
        if re.match(r"(Seller|Buyer) was inferred", note):
            if not parties[note.split()[0]]:
                out["check"].append(note)
        elif note.startswith("Total was read as"):
            out["fixed" if total_sure else "check"].append(note)
        elif _AMOUNT_NOTE_RE.match(note):
            out["fixed" if proven else "check"].append(note)
        elif _KNOWN_NOTE_RE.match(note):
            out["fixed"].append(note)
        elif spelling:
            _sort_spelling(spelling, parties, out)
        elif note.startswith("GST type does not match"):
            sure = proven and _valid_gstin(fields.get("seller")) and _valid_gstin(fields.get("buyer"))
            out["bill" if sure else "check"].append(note)
        elif note.startswith("No line-item table"):
            out["bill" if total_sure else "check"].append(note)
        else:
            out["check"].append(note)
    return out


def _sort_spelling(match, parties, out):
    """A common word put right in an address needs nobody; in a name it does, unless the party is known or
    only 'Ltd', 'Pvt' and the like changed."""
    said, changes, tail = match.group(1), match.group(2).split("; "), match.group(3) or ""
    unsure = [c for c in changes if re.match(r"(Seller|Buyer) name:", c) and not parties[c.split()[0]]
              and not all(_LEGAL_WORD_RE.fullmatch(x.split("→")[-1].strip()) for x in c.split(":", 1)[1].split(","))]
    settled_changes = [c for c in changes if c not in unsure]
    if unsure:
        out["check"].append(f"{said} ({'; '.join(unsure)}){tail}")
    if settled_changes:
        out["fixed"].append(f"{said} ({'; '.join(settled_changes)}).")


def settled(result):
    """A copy of a saved result with the confidence its own proofs give it."""
    result = copy.deepcopy(result)
    fields = result.get("fields") or {}
    if not fields:
        return result
    confirm_amounts(fields, result.get("checks") or {}, result.get("warnings") or [], result.get("line_items") or [],
                    printed_figures(result.get("raw_text")))
    currency = fields.get("currency")
    if currency and currency.get("value") == "INR" and nz.INDIAN_MONEY_RE.search(result.get("raw_text") or ""):
        currency["confidence"] = max(currency.get("confidence") or 0, nz.SURE_CURRENCY)
    result["overall_confidence"] = max(result.get("overall_confidence") or 0, overall_confidence(fields))
    return result
