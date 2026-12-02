<img src="static/logo.svg" width="72" alt="InvoAgent logo">

# InvoAgent

**Live:** https://invoagent.onrender.com (Render free plan: it sleeps after 15 minutes without visits and wakes
in about a minute; invoices are kept in MongoDB, so a restart or deploy loses nothing; OCR is slower on its 0.1 CPU:
6-35 s per bill).

Invoice data from PDFs, scans and phone photos. Extract structured data from invoices in any layout (text PDFs, scanned PDFs, scans, phone photos),
store every result in a database, review it in a table, and export it to Excel / CSV.
Built for volume: hundreds or thousands of invoices are processed in parallel in the background.

Labels are matched by **meaning**, not by position: `Seller`, `Vendor`, `Supplier`, `Sold by`, `Bill from`,
`From` all map to the same field (synonyms + typo-tolerant matching + sentence embeddings).

Works from:
- the web UI: one file (result shown immediately), many files or a ZIP (background batch),
- the **folder import command** for thousands of files,
- your phone's camera (browser capture, no app needed) or a picture copied on the phone or PC (paste),
- a JSON API for other company systems.

No model training is required. See [Do I need a training dataset?](#do-i-need-a-training-dataset).

## Accuracy, speed and models at a glance

Measured on 30 November 2026 with the reading code in this repository (later changes were to the pages only); the
real handwritten bills were read again on 2 December with the same result. The development PC is a busy 2-core i3.

| Kind of bill | How it is read | Tested on | Fields right | Time per page (development PC) |
|---|---|---|---|---|
| **Printed, digital PDF** (Tally or other accounting export, an emailed PDF: it has a text layer) | The text layer, with **PyMuPDF** (no OCR) | 200 SuperStore-layout PDFs; the synthetic set's digital PDFs | **100%** (200 of 200 invoices; synthetic all right) | under 1 s |
| **Printed, scanned** (office scanner, scanned PDF, screenshot) | **RapidOCR** with PaddleOCR **PP-OCRv6 tiny** on ONNX Runtime | katanaml test and validation (public dataset); synthetic scans | **99.3% and 99.6%** (282 of 284, 526 of 528: the misses are wrong labels in the dataset); synthetic 100% | 4-6 s |
| **Printed, phone photo** | The same, after OpenCV flattens the page | 9 phone photos of a Tally GST invoice; 12 SuperStore-style photos; synthetic photos | **100%** (90 of 90, 132 of 132) | 5-8 s |
| **Handwritten bill-book form** (photo or scan) | The same, plus **PP-OCRv6 small** (8-bit) for the lines the first model doubts | Look-alike forms (dummy data, 3 hand styles, photo and scan); 6 real handwritten bills (kept private, never in this repository) | **96%** (96 of 100) and **93%** (89 of 96) | 10-20 s |

On the server (Render free plan, 0.1 CPU) the 22 company bills read so far (all read by OCR, 1-2 pages) took
6-35 s each, half of them 12 s or less (the app's own processing times).

**Is it 100% right?** Not on every field: no reader of photos and handwriting is. So the app proves what it can and
asks only about the rest:
- **Amounts are proven:** subtotal + tax - discount = total, the line items add up to the subtotal, CGST = SGST, and
  the total equals the amount in words. Amounts that pass are saved without a person. A misread GSTIN is
  repaired with its check digit where it can be.
- **An invoice goes to Review / Duplicates only when something is not proven:** a required field (number, date,
  seller, total) is missing, a check fails, or the reading is unsure. Every other invoice is saved as read, and a
  possible duplicate waits there too.
- **What no check can prove** is the spelling of a name or of an item's description. On the 6 real handwritten
  bills all numbers, dates and amounts were right; the 7 wrong fields were 1 buyer's name and 6 item descriptions of
  one hard-to-read bill.
- Fill in a missing field before approving: an approved invoice without a date is left out of the dashboard's GST
  figures.

**Why these models.** PP-OCRv6 tiny (6 MB) is the fastest model that reads as well as Tesseract or better on a CPU
without a GPU: 3-5x faster on the same pages. For handwriting the *small* recogniser is used; the larger *medium*
one read handwritten lines worse in a test and was 4.5x slower, and 8-bit weights made *small* 27% faster and as
accurate. Tesseract 5 is kept only as a fallback. Labels are matched by meaning with `all-MiniLM-L6-v2` on a PC,
and with synonyms and rapidfuzz on the server, with the same results on every test set. Reading handwriting better
still would take a large vision-language model on a GPU: it does not fit the free server, and a cloud AI service
would send the company's invoices outside, so neither is used.

**Which dataset.** None is used for training: the reader is rules plus pretrained models, and datasets only measure
it. The best public set for printed invoices is DocILE (see [Datasets for testing](#datasets-for-testing)). No
public set has Indian GST bills or handwritten bill books, so the best test set is 100-200 of the company's own
approved invoices; they never go into this repository.

### How fast (measured on the development PC)

The development PC is a 2-core / 4-thread Intel i3-3240 that also runs other programs. Time from upload
to finished result, one invoice at a time:

| What you upload | Time per invoice |
|---|---|
| **Digital PDF** (Tally or other accounting export, an emailed PDF: it has a text layer) | **under 1 s** (about 0.03 s each in bulk) |
| **Scanned PDF** (office scanner, a phone's *scan document* PDF: no text layer) | about **4-6 s** per page (was 13 s) |
| **Image file** PNG / JPG / JPEG / JFIF / TIFF / BMP / WEBP (a scan, a screenshot; a picture dragged from WhatsApp Web without a file extension is read by its type) | about **4-6 s** per page (was 18 s) |
| **Phone photo** (*Take photo* on the Add invoices page, or a photo from the gallery) | about **5-8 s** plus the upload (on average a SuperStore-style page 5 s, a dense Tally GST page 8 s, in the latest run with the PC busy; 3-5 s on a quieter PC); sideways and upside down a few seconds more |
| **Bill-book form filled in by hand** (photo or scan) | about **10-20 s** (look-alike forms 9 s on average; real bill photos 10-20 s) |

- Photos, scans and scanned PDFs are read by a small neural OCR model (PaddleOCR PP-OCRv6 tiny on ONNX
  Runtime) instead of Tesseract: on the same phone photos and the same busy PC, 22-32 s became about 4-5 s with
  more fields right (40 of 40 instead of 35 of 40); on scans it is 3-4x faster with the same accuracy (synthetic
  set 672 of 672 fields, katanaml 282 of 284 and 526 of 528, exactly as with Tesseract). Tesseract is kept only as
  a fallback. Pages written by hand get a second, larger model (see *Forms filled in by hand*).
- Before uploading, the browser makes a photo at most 3000 px (JPEG, quality 92): a 12 MP phone photo goes from
  about 1.8-5 MB to about 0.6 MB, which uploads several times faster on a mobile connection. The app reads
  photos at 2600 px, so nothing is lost: the Tally photos (90/90) and SuperStore photos (132/132) read the same
  from these copies (2600 px lost one SuperStore field, so 3000 is used). PDFs, ZIPs, TIFFs and small images are
  sent as they are.
- The file type does not change the speed: a PNG and a JPG of the same page take the same time. The number of
  pixels and the amount of text do.
- All times above were measured while another program on this PC used 30-90% of the CPU; on a free PC they
  are lower.
- The first invoice after starting the app takes 1-2 minutes longer while the label model loads (not on the
  server image, which has no model).
- A faster CPU or a server with more cores is the way to go much faster; see [Deploying online](#deploying-online-github--render).

---

## Using the app (left sidebar)

Every page has a **left sidebar** with one tab per job, so new features always get their own tab:

| Tab | What it is for |
|---|---|
| **Dashboard** (start page) | Counts of all invoices (need review, approved, rejected, possible duplicates, failed); total value, purchases (bills the company pays), sales (bills it raises), net, GST payable / to claim and companies at the top; purchases and sales by month, company-wise, project-wise, top suppliers and customers; for all or one company, all or one project, per currency, for the last 12 months, this / last financial year (Apr-Mar) or all years. Hover a bar for the numbers; "Show as a table" lists them; the recent invoices below |
| **Projects** (on the Dashboard) | A bill can be put in a project: on the Add invoices page (for the whole upload, offered again next time), on the invoice page, or for the bills selected in the Invoices list (**Set project**). One project can run in several of your companies. The Dashboard's **Project-wise** part shows each project's sales, purchases and **margin, all without GST** (GST is passed on or claimed back); a bill whose GST was not found counts with its whole total and the table says so. Choose a project at the top to see only its bills. With all companies shown, a bill from one of your companies to another is left out (the money stays inside the group; the page says how many), so a project's margin is the client's payment minus the outside suppliers' bills; each company's own books (one company chosen on the Dashboard) still count it as the seller's sale and the buyer's purchase |
| **Companies** | **Your companies** (typed once, with their GSTINs if wanted): a bill where one of them is the seller is a sale, where it is the buyer a purchase (a bill from one of them to another is the seller's sale), and every invoice goes into the folder of the company it names. One folder per company: invoices, purchases, sales, the company's own GSTIN (typed, or found from its invoices), and Open / Dashboard / Files (ZIP) |
| **Add invoices** | One place for everything: pick the company, then drop or choose PDFs, photos, a ZIP or a whole folder, take photos with the phone camera, or paste a copied picture (Ctrl+V, read straight away). The files are listed (thumbnail, size, remove) before they are sent with a progress bar; one invoice opens at once, more go to a background batch. On a PC (not on a web server) the new files of a folder, such as an office scanner's, can be imported by themselves: give the folder's path; each file then moves to its `imported` folder |
| **Invoices** | Every invoice with the date and time it was uploaded (Indian time, also on its own page, under Recent uploads and in the downloads). **Line items** next to **Invoices** shows every line item instead, **N items** in a row one invoice's items in a side panel, and above the table are the totals in each currency. Filter them by company, project and date (**From** / **To**, of the upload or of the invoice), search them (numbers, names, GSTINs, files, items, amounts), and sort them by date, company or status with the newest or the oldest first, or by any column (click its title); a choice applies at once. **All / Pending / Approved / Rejected** show how many there are of each, and a click shows only those. Move the selected ones to a company or a project or delete them; **Download** gives Excel or CSV |
| **Review / Duplicates** | Only the invoices a person must check: low confidence, failed checks, missing fields or a possible duplicate |
| **Vendors** | Every seller with GSTIN, invoice count, total billed and last invoice date |

On a narrow screen (phone) the sidebar becomes a scrollable tab bar at the top.

In every table a click anywhere on a row opens that invoice (Ctrl-click: new tab). Every invoice page has a
**Back** button that returns to the list you came from, with its search and filters.

Long tables come in pages of 20 rows (**Rows per page**: 10, 20, 50 or 100; **Previous** / **Next** below the
table). The Invoices page shows its main columns; **Show all columns** adds the others. A
wide table also has a scroll bar above it, so it scrolls sideways without going down to its end.

An invoice page shows the invoice details, amounts, seller and buyer as short labelled lists; a value the app
is not sure of has a **check** mark (where it was read from shows on the value). Only what nothing on the
invoice proves is asked (a field not found, a check that fails, a value worked out on its own): it is folded
into one line, **N things to check before you approve**. A value that was put right *and* is proven asks
nothing (see **Proven values** below); what was put right is listed under **Technical details**, and a fact
about the bill itself (the wrong type of GST) under **Cross-checks**. **Show line items** opens the items in a side panel. How the file was read (text, label matching,
time taken) is under **Technical details** at the end.

**Deleting:** the invoice page has a **Delete** button, and the Invoices list has check boxes with
**Delete selected**. Both ask for confirmation. Deleting removes the database row, its line items and the
stored original file; it cannot be undone (back up the `data` folder first if unsure). An invoice that is
being processed at that moment is not deleted.

### One shared database (MongoDB)

- With a MongoDB connection string the app keeps everything in MongoDB, database **`invoagent`** (next to other
  apps' databases on the same cluster): invoices, line items, approvals, corrections, batches and the original
  files. Every computer and the Render server then show the same invoices, and a server restart loses nothing.
- Give the connection string as the `MONGODB_URI` environment variable (Render: *Environment*), or on a PC put it
  in `data/mongodb_uri.txt` (one line; `data/*.txt` is never committed). Never put it in the code or in Git.
- **Space on a free 512 MB Atlas cluster:** a photo is stored as a JPEG of at most 2600 px (about 0.3-0.6 MB,
  camera details kept), a PDF as it is. The invoice is always read from the full original first. When the whole
  cluster would pass 450 MB (`MONGODB_FILES_LIMIT_MB`), new original files are no longer stored there (the
  invoice data still is), so the cluster's other databases never run out of space.
- Copy the invoices of a PC's SQLite database into MongoDB (ids, approvals and corrections kept, safe to repeat):
  `python scripts/move_to_mongodb.py --dry-run`, then without `--dry-run`.
- Without a connection string the app keeps SQLite in `data/live/` as before.
- The earlier *Demo* workspace was removed; its folder `data/demo/` is left on disk untouched.

### What an accounts team does with an invoice here (review workflow)

1. **Capture**: upload, ZIP, folder import or phone camera.
2. **Extract**: number, dates, PO number, seller and buyer (name, address, GSTIN), line items, tax, totals, currency.
3. **Check** automatically:
   - subtotal + tax + shipping/freight − discount = total, line items add up to the subtotal,
   - total in figures = **amount in words** ("Two Lakh Ninety Five Thousand Only"),
   - **OCR digit errors are repaired from the invoice's own arithmetic**: on a phone photo SGST was read as
     22,600 instead of 22,500. CGST must equal SGST, and total (confirmed by the amount in words) − taxable
     value = 45,000, so it is corrected and a warning says so. A value is only changed when the rest of the
     invoice proves it **and** the difference is a single digit; a real mistake on the invoice still fails its check,
   - **Proven values** ask for nobody. Amounts that were put right count as proven only when taxable value +
     tax = total exactly (or to the rupee the total was rounded to) **and** each of the three stands on a
     reading of its own: the total as read or the same as the amount in words; the taxable value as read (its
     paise aside), printed elsewhere or the sum of the line items; the tax as read or exactly a standard GST
     rate. A party is certain when its name is printed twice (in the heading and after *For* at the foot) or
     is known for its GSTIN. Anything else still goes to a person, and CGST that is not SGST, or a total that
     is not the amount in words, always does,
   - **What the app knows**: your companies' names by their GSTIN (also when a few of its characters were
     misread in handwriting), names approved before (only for a name that was *not* read well, so a name
     approved by mistake never replaces a clear one), and a seller's number series (`VIN/2026-27/023`, its
     first letter cut off by the photo, is `KVIN/2026-27/023` when two other invoices of that seller start so),
   - **GSTIN check digit** for seller and buyer (OCR mistakes such as `O`/`0` are repaired only when the check digit then fits),
   - **CGST = SGST**, and CGST+SGST for the same state vs IGST for different states (first two GSTIN digits);
     the warning names both states ("the seller is in Uttar Pradesh (09) and the buyer in Haryana (06), so
     IGST is expected, but the invoice shows CGST + SGST"),
   - **duplicate invoice**: the same invoice number from the same seller (same GSTIN, or same name) already
     exists, even as a different file or photo (`KVIN/2026-27/007` and `KVIN 2026 27 007` count as equal).
     The exact same file is never processed twice (SHA-256).
4. **Review**: anything doubtful goes to **Review / Duplicates**. On the invoice page a reviewer can **correct any
   value** (the change is saved to the database, the lists and the exports, marked "corrected by reviewer"),
   then **Approve** or **Reject** with a note. "Then open the next invoice to review" walks through the queue.
5. **Export**: Excel / CSV include `review_status`, `review_note`, `reviewed_at`, `edited` and `duplicate_of`,
   so accounting can import only approved invoices.

---

## Tech stack (what is used and why)

| Part | Tool | Why |
|---|---|---|
| Web app and UI | **Flask** + Jinja2 templates, plain CSS and JS | Simple, easy to use, no React build step |
| Web server | **waitress** | Production-grade WSGI server that runs on Windows |
| Database | **SQLite** (WAL mode) | One file, no server to install, handles many thousands of invoices; safe for concurrent readers |
| Background processing | Worker **threads** with a database-backed queue | Tesseract runs as a separate program, so threads OCR several files at once while the model is loaded once. Crash-safe: unfinished files are retried |
| Digital PDF text | **PyMuPDF** | Reads the text layer with exact word positions (milliseconds per file) |
| Image cleanup | **OpenCV** | Finds page edges in phone photos and flattens perspective, evens out shadows, straightens skew |
| OCR | **RapidOCR** with PaddleOCR's **PP-OCRv6 tiny** models on **ONNX Runtime** (CPU) | Neural text detection and recognition for photos, scans and scanned PDFs, 6 MB of models shipped in `invoice_parser/models` (Apache-2.0, checked by SHA-256, nothing downloaded at run time). 3-5x faster than Tesseract with the same or better accuracy; reads tilted, shadowed photos cleanly |
| Handwriting OCR | PaddleOCR's **PP-OCRv6 small** recogniser, 8-bit (14 MB, same folder; 27% faster than the 21 MB original, as accurate) | Only on pages that read poorly (forms filled in by hand), only for their doubtful lines |
| OCR fallback | **Tesseract 5** via `pytesseract` | Used only when the neural OCR is switched off or fails on a page |
| Label matching | Synonyms + **rapidfuzz** + **sentence-transformers** `all-MiniLM-L6-v2` | "Vendor", "Seller", "Supplier", "Billed by" get the same meaning; unknown wording still works. Decisions are cached on disk |
| Field parsing | Regular expressions, **python-dateutil**, custom amount parser | `1,234.50`, `1.234,50`, `1,23,456.00`, `05/03/2024`, `3 Mar 2024`, GSTIN / VAT IDs, e-mail, phone |
| Table parsing | Row heuristics with a `qty x rate = amount` check | Line items are verified arithmetically, which catches OCR digit errors |
| Exports | **openpyxl** (Excel), csv | Excel file with an *Invoices* sheet and a *Line items* sheet |
| Tests and sample data | **pytest**, **ReportLab**, PyMuPDF, OpenCV | Synthetic invoices, scans, scanned PDFs and phone photos with ground truth |

How a file moves through the system:

```
upload / folder import / camera / API
  -> storage.py   save the original (SHA-256 name, duplicates skipped), row status = queued
  -> worker.py    N threads take queued rows
       ingest.py      PDF text layer? use it. Otherwise render + OCR (preprocess.py, ocr.py)
       layout.py      words -> lines -> cells (two-column headers stay separate)
       extract.py     labels -> matcher.py -> canonical fields, party blocks, line items, cross-checks
  -> storage.py   fixed columns (NULL when missing) + line items; needs_review flag
  -> table view, Excel / CSV export, JSON API
```

---

## Setup (Windows)

1. **Python 3.12** (3.11 or 3.12 recommended for the OpenCV and torch wheels).
2. **Tesseract OCR**, needed for scanned PDFs and photos: `winget install UB-Mannheim.TesseractOCR`.
   The default location is `C:\Program Files\Tesseract-OCR\tesseract.exe`; set `TESSERACT_CMD` if it is elsewhere.
3. Install the packages:

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

4. Start the app:

```bash
python app.py
```

Open http://localhost:5077 and sign in.

### Sign-in (users and passwords)

Every page, download, phone-camera stream and API call needs a signed-in user. Manage users on the PC that runs
the app:

```bash
python scripts/set_password.py admin
```

It asks for the password twice (at least 8 characters). The same command changes an existing password;
`--list` shows the users and `--delete NAME` removes one. No restart is needed.

- Passwords are stored only as salted **scrypt hashes** in `data/users.json`, never as text.
- The session key is random and kept in `data/secret_key`, so a sign-in cookie cannot be forged. Sign-ins last
  12 hours; **Log out** is at the bottom of the sidebar.
- After 5 wrong passwords from one device, that device waits 15 minutes.
- The cookie is `HttpOnly` and `SameSite=Lax`: another web site cannot submit forms (such as Delete) with it.
- The JSON API also accepts the same user name and password as HTTP Basic auth, for other company systems.
- `data/users.json`, `data/secret_key`, `data/live/` and `data/demo/` are in `.gitignore`.

**Port 5077, not 5000, on purpose:** Flask's default port 5000 is often taken by another local project
(on this PC another Flask service uses it). The app checks the port at startup and refuses to start if
another program is already listening, so two projects can never share it. It also uses its own cookie name
(`invoice_parser_session`), because browsers share cookies across all `localhost` ports.
To use a different port, set `INVOICE_PARSER_PORT` (for example `$env:INVOICE_PARSER_PORT="5078"` in PowerShell).

The first start downloads the embedding model (about 90 MB, once). If that is not possible, the app still runs
with lexical matching; the result page shows which matcher was used.

---

## Handling hundreds or thousands of invoices

**Large amounts of saved data:** the dashboard, the Companies page and the automatic company folders compare
party names and GSTINs once and remember the answer (the same few parties come back on thousands of
invoices). Measured with 50,000 made-up invoices: dashboard 9-12 s → about 1-1.5 s, Companies page 11 s →
0.4 s. Invoices uploaded without a company read the saved invoices once a minute to find their company,
instead of once for every invoice of the batch.

**From the browser:** choose many files at once, or upload a ZIP. They are saved and queued, and the batch page
shows live progress (it refreshes every 3 seconds). You can close the page; processing continues in the background.

**From a folder (recommended for large volumes):**

```bash
python scripts/import_folder.py "D:\Invoices\2024" --export "D:\Invoices\2024.xlsx"
```

- Finds PDFs, images and ZIPs recursively.
- Files already in the database (same content, even with a different name) are not processed again.
- Uses all CPU cores minus one (`--workers N` to change). One bad file is marked *failed*; the rest continue.
- Safe to stop with Ctrl+C: run the same command again and it continues.
- The batch also appears in the web app, so you can review and export it there.

**Speed measured on this PC (4 CPU cores, 3 workers):**

| Input | Throughput |
|---|---|
| Digital PDF (has a text layer) | about 0.03 s per file |
| 300-DPI scanned invoice images (public dataset, 50 files) | 175 s in total, about 3.5 s per page |

| Phone photo (12-50 MP, one at a time) | about 3-5 s (fast neural OCR); upside down about 7 s |

This PC has a 2-core / 4-thread CPU (Intel i3-3240), and while these were measured another Python program on
port 8000 used 30-90% of the CPU; closing it, or a PC with more cores, makes photos noticeably faster.
Most of a photo's time is the OCR model reading every text line (about 75 lines on a Tally invoice).

So 1,000 digital PDFs take under a minute, and 1,000 scanned 300-DPI pages take about an hour on this 4-core PC.
More cores scale it almost linearly (`INVOICE_WORKERS`); an 8-core server roughly halves the time.

What was made faster:
- **Phone photos: 22-32 s → 4-5 s** (same photos, same busy PC). Tesseract was replaced for camera photos by
  PaddleOCR's PP-OCRv6 *tiny* text detector and recogniser (6 MB, ONNX Runtime on the CPU, via RapidOCR). Text
  lines are found on a 1280 px copy of the page and read from a 2000 px copy. No light flattening, deskewing or
  line removal is needed: tilted rows are levelled from the slope of the nearby text lines (a bent page tilts
  differently at the top and bottom). A sideways page is turned and a quick check of its widest lines decides
  which way up it is (4 lines, or 8 when the first 4 read about as well both ways round). Accuracy went up: real Tally photos 90 of 90 fields, SuperStore photos 132 of 132.
- **Phone photos, second step: 35% less CPU per photo, 3-4x less waiting on the busy PC** (old and new reader
  run in turn on the same photos: 16-18 s → about 4 s each, CPU 6.3 s → 4.1 s, same fields right):
  - Text lines are read in batches of lines of about the same width. The library padded every line to at least
    320 px and read 16 lines of mixed widths per call, so about half the work was padding.
  - ONNX Runtime's idle threads sleep instead of spinning; spinning threads fought the other program for the
    CPU.
  - The text lines are found once: the which-way-up check of a sideways page and the second reading of an upside
    down page reuse them, turned with the page. The check reads 4 lines both ways round in one model call,
    and 4 more only when it is close (about 0.4 s less on a photo taken sideways).
- Tried and not used for photos: finding lines on a 960 px copy (missed the Tally subtotal on 5 of 9 photos), an
  int8 version of the model (no faster on this CPU, worse text), 4 threads (slower than 2 here).
- The embedding model used to load at every start (72 s here). It now loads only when a never-seen label appears,
  and every label decision is saved in `data/label_cache.json`, so repeated labels never need the model again.
- Preprocessing was simplified. It is faster, and accuracy on scans went from 34% to 100% (see below).
- Each page is scaled so its letters are about 18 px tall before OCR (the median letter height is measured).
  On 300-DPI scans this cut OCR time by 37% with no change in accuracy.
- Deskew uses a quick coarse-to-fine search; files are processed in parallel; duplicates are skipped instantly.
- Doubtful words (low OCR confidence) are re-read together in one OCR call instead of one call per word;
  on a busy PC this saved up to 8 s per photo (a real Tally photo went from 63 s to about 36 s).
- The re-reading of doubtful words and the letterhead check run as two Tesseract processes at the same time
  (same words as before, checked word by word). The sideways-page check uses OpenCV's own nearest-neighbour
  search instead of importing scipy (that import alone took up to 13 s on a busy PC for the first photo).
- Tried and **not** used because they lowered accuracy on the real Tally photos (54 of 60 fields): a coarser tilt
  search (47/60), reading photos at 18 px instead of 24 px (48/60), and cutting the page in two halves (lower).
  The tilt angle must be precise, and Tesseract's time is set mostly by the amount of text on the page.

---

## The invoice table and exports

Every invoice gets the **same columns**. When a field is not on an invoice, its value is `NULL`. The table shows
it as a grey dash (–); in Excel and CSV it is an empty cell, so sums and filters work. Columns:

`invoice_number, invoice_date, due_date, po_number, currency, seller_name, seller_address, seller_tax_id,
seller_email, seller_phone, buyer_name, buyer_address, buyer_tax_id, buyer_email, buyer_phone, subtotal, tax,
discount, shipping, total, line_item_count, overall_confidence, needs_review, status, file_name, ...`

Line items go in a separate table (and Excel sheet): `invoice_id, invoice_number, seller_name, line_no,
description, quantity, unit_price, amount`.

- **Search and filters:** invoice no, seller, buyer, GSTIN or file name; company; project; status; "needs review
  only"; batch. The `company` and `project` columns are in the table and the exports.
- **Needs review:** an invoice is flagged when overall confidence is below 0.8, a required field
  (number, date, seller, total) is missing, the totals or line items do not add up, CGST is not SGST, or the total
  is not the amount in words. Flagged rows are highlighted.
- **Exports, viewed first:** the *Download* menu of the Invoices page gives the invoices its filters leave (also
  opened from a company folder or a finished batch) as Excel (two sheets, real date cells), *Invoices CSV* or
  *Line items CSV* (UTF-8, opens correctly in Excel), in the order they were uploaded.
- **Each invoice** has its own page with all fields, confidence, the source label each value came from,
  *View JSON* (shown on the page, with *Download JSON*), the original file, and a *Re-process* button.
- **Original file, viewed first:** *Original file* opens a page that shows every page of the PDF or photo as a
  picture (also on a phone, whose browser cannot show a PDF), with a *Download* button for the file itself.
- **Invoices page** (`/invoices`; the old Data sheet, `/data`, opens it): one spreadsheet-style table of the invoices
  with all export columns, a second one of every line item (`?sheet=items`), filters, search, click-to-sort columns
  and totals per currency (USD, INR, EUR ... are never added together). Only the rows of the page shown are read, so
  it stays fast with thousands of invoices; counts, totals and sorting are over all of them.

**Where the data is stored:** in MongoDB (database `invoagent`) when `MONGODB_URI` is set, else
`data/live/invoices.db` (SQLite). Each computer also keeps the full original files it received in
`data/live/files/`. `INVOICE_DATA_DIR` moves the local folder to another drive.

### JSON API (for other systems)

| Method and path | What it does |
|---|---|
| `POST /api/parse` (form field `file`) | Saves and parses one invoice, returns all fields as JSON (`invoice_id`, `duplicate`) |
| `GET /api/invoices?q=&status=&review=1&batch=&by=&from=&to=&limit=&offset=` | Table rows as JSON (`by=invoice`: `from` / `to` are invoice dates, else upload dates) |
| `GET /api/batches/<id>` | Batch progress (queued, processing, done, failed) |
| `GET /export/invoices.xlsx`, `/export/invoices.csv`, `/export/line_items.csv` | Downloads (same filters) |
| `GET /health` | Matcher in use, worker count, queue counts |

---

## Opening it from other devices (network link)

The app listens on the local network, so other PCs and phones on the same Wi-Fi/LAN can open
`http://<this-PC-IP>:5077` (on this PC: `http://192.168.1.180:5077`; `ipconfig` shows the address).

Windows blocks this by default when the network is marked **Public**. Do one of these yourself (it is a security
setting, so the app does not change it):
1. Settings → Network & Internet → your connection → Network profile type → **Private**, then click *Allow* when
   Windows asks the first time the app starts; or
2. In an **Administrator** PowerShell, allow only this port and only devices on your local network:

```bash
New-NetFirewallRule -DisplayName "Invoice Parser (port 5077, LAN only)" -Direction Inbound -Protocol TCP -LocalPort 5077 -RemoteAddress LocalSubnet -Action Allow
```

## Using a phone

- **Phone photo (best accuracy):** open `http://<PC-IP>:5077/upload` (or the Render link) on the phone, tap
  *Take photo* (once per bill; every photo is listed), then *Upload and extract*. This uses the full camera
  resolution, needs no app, and the photos are made smaller on the phone before they are sent.
- **Copied picture:** copy a bill's picture (WhatsApp, Gallery, a screenshot) and paste it on the Add invoices
  page (Ctrl+V on a PC, *Paste picture* on HTTPS / localhost); it is read straight away.
- Phone and PC must be on the **same network** for the PC's link (Wi-Fi and the PC's wired LAN on the same
  router is fine); the Render link works from anywhere.

Photos are flattened (page edges found, perspective corrected) and shadows are evened out before OCR.
A page photographed **sideways or upside down** is
turned upright automatically: phones often store a photo of paper lying flat on a desk without a rotation
tag. For best results, lay the paper flat, fill the frame with it, and avoid strong glare and shadows.

**Tested on real phone photos of a Tally GST invoice** (6 photos taken with a phone, plus one of them turned
sideways both ways and upside down = 9 pictures, 10 fields each): **90 of 90 fields** right with the fast neural
OCR, including the PO number and both GSTINs (Tesseract got 81 of 90: the PO number and seller GSTIN, printed
small, were often unreadable). Five more photos of the same invoice in the Live workspace: all fields right.

---

## Accuracy on the synthetic set

```bash
python scripts/make_sample_invoices.py --count 4 --scans --photos
python scripts/evaluate.py
pytest -q
```

The generator makes 5 different layouts (Seller / Vendor-without-label / From-To with EU numbers /
Indian GST with CGST+SGST / label-only headings). Each layout is produced as a digital PDF, a noisy scan image,
an image-only scanned PDF, and a phone photo (tilted page on a table, uneven light, JPEG).

Latest result: **672 / 672 fields correct (100%) on 80 documents**. That covers every input type
(digital PDF, scanned PDF, scan image, phone photo) and every layout.

| Change | Effect (measured) |
|---|---|
| Removed custom thresholding before OCR; Tesseract binarises | Scans: 34% → 100% |
| Light flattening for photos | Phone photos: 20% → 100% |
| `To:` added as a buyer label (only as a real label, not inside sentences) | EU layout buyer: 0% → 100% |

**Be careful with these numbers.** Synthetic invoices are cleaner and more regular than real ones. They prove the
pipeline works end to end; they do not predict accuracy on your suppliers' invoices. Measure that on 100 to 200 of
your own invoices: put each file next to a JSON file in the same format as `data/samples/*.json` and run
`python scripts/evaluate.py --dir path\to\folder`. The report lists every wrong field.

---

## Accuracy on a public invoice dataset

Dataset: [katanaml invoices-donut-data-v1](https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1)
(Hugging Face, MIT license). These are 300-DPI invoice images with labels for invoice number, date, seller and client
(name + address), both tax IDs, net / VAT / gross totals and line items. They are generated but realistic: seller and
client in two columns, tax IDs after a blank line, US dates, item tables with wrapped descriptions, and totals inside
a summary table.

| Run | Fields correct |
|---|---|
| Before tuning, validation split (50 invoices) | 46.8% |
| After tuning, validation split (50 invoices) | 99.6% (526 / 528) |
| **Held-out test split (26 invoices, never used while tuning)** | **99.3% (282 / 284)** |

The remaining misses were checked by hand, and the ones checked are errors in the dataset's labels:
`invoice_110` has 6 line items but is labelled with 0; `invoice_464`'s seller label is a tax ID; `invoice_366` shows a
total of $ 157 929,37 but is labelled 1,579,929.37. (`invoice_351`, labelled with 0 items, was not checked visually.)

What this dataset taught the parser (general rules, not tied to this dataset):
- Day/month order is decided per invoice: an unambiguous date first, then hints (GSTIN / INR → day first;
  USD or a US "STATE 12345" address → month first; EUR / GBP → day first), then the `DAY_FIRST` setting.
- Party blocks continue past a blank line for tax-ID, IBAN, e-mail and phone lines.
- Summary tables: each amount is matched to the column header above it (Net worth / VAT / Gross worth).
- Line items are read column by column (Qty / Price / Amount); wrapped descriptions are joined to their item,
  and quantities with units ("2,00 each", "5 pcs") are read.
- "Tax Id", "VAT No" and "Tax rate" are never taken as tax amounts.

Caveat: the invoices in this set share one visual layout, so it shows robustness on real-looking scans,
not on many different layouts. Your own suppliers' invoices are still the real test.

Reproduce (about 1 minute for the 26 test invoices):

```bash
curl -L --create-dirs -o datasets/katanaml/raw/test.parquet https://huggingface.co/api/datasets/katanaml-org/invoices-donut-data-v1/parquet/default/test/0.parquet
```

```bash
python -I scripts/convert_katanaml.py datasets/katanaml/raw/test.parquet datasets/katanaml/test
```

```bash
python scripts/evaluate.py --dir datasets/katanaml/test
```

---

## Datasets for testing

**Used for the accuracy numbers in this README:**

| Set | What it is | Result |
|---|---|---|
| **katanaml invoices-donut-data-v1** (Hugging Face, **MIT license**, no login): https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1 | 501 realistic invoice images (seller / client columns, tax IDs, item and summary tables) with labelled fields. The 26 test and 50 validation invoices are in `datasets/katanaml/` after the download command below | 99.3% (test), 99.6% (validation) |
| Synthetic set made by `scripts/make_sample_invoices.py` | 20 invoices in 5 layouts (GST India, EU, US classic, label-only, vendor) × 4 forms (digital PDF, scan, scanned PDF, phone photo) | 100% |
| SuperStore layout | 200 PDFs + 40 scans / photos + 12 phone-style photos | 100% / 39 of 40 / 12 of 12 |
| Real phone photos of a Tally GST invoice | 6 photos + 3 turned copies | 90 of 90 fields |
| Look-alike bill-book forms filled in by hand (dummy data) | 3 handwriting styles, each as a phone photo and a scan | 96 of 100 fields |
| Real handwritten bills (the company's own; kept private, not in this repository) | 6 photos | 89 of 96 fields |

**Best single public dataset for wider testing: DocILE** (Rossum), https://github.com/rossumai/docile ·
https://docile.rossum.ai. About 6,700 real business documents (mostly invoices, scanned and digital, many
vendors and layouts) with labels for 55 field types including line items. It needs a registration and you
must accept its terms; check that they allow your company's use. It has no Indian GST / Tally invoices and no
phone photos, and its answer format needs a small converter for `scripts/evaluate.py` (like
`scripts/convert_katanaml.py`).

Other sets:

| Dataset | What it is | Link |
|---|---|---|
| **FATURA** | 10,000 synthetic invoice images in 50 layouts, with JSON labels. Check the license on the page | https://zenodo.org/records/10371464 |
| **High-Quality Invoice Images for OCR** (Kaggle) | 8,000+ synthetic invoice images, about 1,500 with labels. Kaggle login needed | https://www.kaggle.com/datasets/osamahosamabdellatif/high-quality-invoice-images-for-ocr |
| **INV-CDIP** (Salesforce) | 350 labelled real scanned invoices. Labels are CC BY-NC 4.0 (non-commercial), so not used here | https://github.com/salesforce/inv-cdip |
| **SROIE** (ICDAR 2019) | Scanned receipts (company, date, total). Tests OCR more than invoice layout | https://www.kaggle.com/datasets/urbikn/sroie-datasetv2 |

No good public dataset of Indian GST / Tally invoices exists. The most important test set is **100-200 of your
own invoices** (Tally PDFs, scans and phone photos).

---

## Do I need a training dataset?

**Not for this version.** The parser is rule-based and uses pretrained embeddings, so it works on new layouts without
training. You need labelled examples only to **measure** accuracy (the ground-truth JSON files above).

Train a model only if measured accuracy on your real invoices is not good enough. Then:
- Fine-tuning a layout model such as LayoutLMv3 or Donut needs labelled invoices: a few hundred to a few thousand,
  such as DocILE, INV-CDIP, or your own annotated set.
- Start from the evaluation report's mistakes, so you label the cases that actually fail.
- Often a few synonyms in `invoice_parser/schema.py` fix a supplier's unusual label without any training.

---

## Deploying online (GitHub + Render)

The repository has a `Dockerfile`: Python 3.12, the Tesseract OCR program with the same English model as the
tested Windows install (checked by hash), and the web app. Render (or any Docker host) builds and runs it.

1. Render → **New → Web Service** → connect this GitHub repository (or paste its public URL). Render detects the
   Dockerfile; leave the start command empty.
2. **Instance type.** OCR needs CPU. A phone photo needs about 3-6 s of CPU time, so Render's free instance
   (0.1 CPU) is slower than the development PC: real company bills took 6-35 s each there, half of them 12 s or
   less. A 1-CPU instance is about as fast as the development PC.
3. **Environment variables:**

   | Name | Value |
   |---|---|
   | `INVOICE_ADMIN_USER` | the first user name, e.g. `admin` |
   | `INVOICE_ADMIN_PASSWORD` | its password (8+ characters). Used only when no user exists yet |
   | `FLASK_SECRET_KEY` | optional: a long random string, so sign-ins survive restarts without a disk |
   | `MONGODB_URI` | the MongoDB connection string (`mongodb+srv://...`). Keeps every invoice in MongoDB |

4. **MongoDB Atlas → Network Access** must allow Render's servers. A free Render instance has no fixed
   address, so the access list needs `0.0.0.0/0` (the database user's password still protects it).
5. **Data on the free instance:** with `MONGODB_URI` nothing is lost on a restart or deploy. Without it (or a paid
   disk at `/var/data`) every restart **erases** the invoices. Free instances also sleep after 15 minutes without
   visits (the next visit takes about a minute to wake up).
6. Health check path: `/health`.

Differences on the server: the sentence-transformers model is not installed (`USE_EMBEDDINGS=0`; it needs over
1 GB of RAM). Labels are then matched with the synonym list and rapidfuzz; on every test set above the results
were the same (synthetic 672/672, katanaml 282/284). On the server the phone camera works through the browser
(*Take photo* on the Add invoices page, over HTTPS).

Run the same image on your own PC or server:

```
docker build -t invoagent .
docker run -p 5077:10000 -e INVOICE_ADMIN_USER=admin -e INVOICE_ADMIN_PASSWORD=change-me -v invoagent-data:/var/data invoagent
```

---

## Configuration

Set these as environment variables (PowerShell: `$env:NAME="value"`):

| Variable | Default | Meaning |
|---|---|---|
| `INVOICE_PARSER_PORT` | `5077` | Web server port (kept away from Flask's common 5000). `PORT` (set by Render) is used when this is not set |
| `INVOICE_ADMIN_USER` / `INVOICE_ADMIN_PASSWORD` | not set | Servers: create the first sign-in user at start when none exists |
| `INVOICE_DATA_DIR` | `data` | Folder for the database, stored files and label cache |
| `MONGODB_URI` | not set (`data/mongodb_uri.txt` on a PC) | MongoDB connection string: all data in MongoDB, shared by every computer and the server |
| `MONGODB_DB` | `invoagent` | MongoDB database name |
| `MONGODB_FILES_LIMIT_MB` | `450` | No more original files are stored in MongoDB once the whole cluster would pass this |
| `INVOICE_DB_PATH` | `data/live/invoices.db` | SQLite database file (when `MONGODB_URI` is not set) |
| `INVOICE_WORKERS` | CPU cores − 1 (max 8) | Parallel worker threads |
| `REVIEW_CONFIDENCE` | `0.8` | Below this overall confidence an invoice is flagged for review |
| `TESSERACT_CMD` | `C:\Program Files\Tesseract-OCR\tesseract.exe` | Path to Tesseract |
| `OCR_LANG` | `eng` | Tesseract language(s), for example `eng+hin` |
| `OCR_CONFIG` | `--oem 3 --psm 6` | Tesseract page-segmentation options |
| `RENDER_DPI` | `300` | DPI used when OCR-ing PDF pages |
| `MAX_OCR_SIDE` | `4000` | Larger photos are scaled down to this before OCR |
| `USE_EMBEDDINGS` | `1` | `0` turns off the embedding model (lexical matching only) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Any sentence-transformers model |
| `DAY_FIRST` | `1` | Fallback for ambiguous dates such as `05/03/2024` when the invoice gives no clue (see below) |
| `OCR_TEXT_PX` | `18` | Pages are scaled so letters are about this many pixels tall before OCR |
| `FAST_PHOTO_OCR` | `1` | `0` reads photos and scans with Tesseract instead of the fast neural OCR |
| `HANDWRITING_OCR` | `1` | `0` turns off the second, larger model for pages written by hand |
| `PHOTO_OCR_THREADS` | all cores (`1` in the Docker image) | CPU threads for the phone-photo OCR |
| `PHOTO_OCR_PARALLEL` | `4` (fewer on smaller CPUs) | Batches of text lines the photo OCR reads at the same time (`1` = one after another) |
| `MAX_UPLOAD_MB` | `300` | Browser upload limit per request (use the folder import for more) |
| `FLASK_SECRET_KEY` | random, in `data/secret_key` | Session signing key (set it only to share one key between servers) |

---

## Project layout

```
app.py                      Web app (pages, exports, JSON API); starts the worker threads
invoice_parser/
  pipeline.py               InvoiceParser: parse one file -> result dict
  storage.py                SQLite store: invoices, line items, batches, review, corrections,
                            duplicate detection (SHA-256 file + seller/invoice number)
  mongo_store.py            the same in MongoDB (used when MONGODB_URI is set), files in GridFS
  worker.py                 background worker threads (queue in the database)
  exporting.py              CSV and Excel exports
  ingest.py                 PDF / image / multi-page TIFF loading, text layer vs OCR
  preprocess.py             page-edge flattening, light flattening, deskew
  ocr.py                    Tesseract wrapper (word boxes + confidence)
  fast_ocr.py               phone-photo OCR: PP-OCRv6 tiny models on ONNX Runtime (RapidOCR)
  models/                   PP-OCRv6 tiny detector + recogniser (6 MB), PP-OCRv6 small recogniser (14 MB, 8-bit, handwriting)
  layout.py                 words -> lines -> cells
  matcher.py                label -> field: exact, fuzzy, embedding (+ label cache)
  schema.py                 canonical fields, synonyms, guard words
  extract.py                fields, party blocks, line items, cross-checks, GST checks
  normalize.py              amounts, amount in words, dates, GSTIN check digit + OCR repair, currency
  timing.py                 saved times shown in Indian time
  companies.py              company folders, your companies, purchase / sale side, projects, dashboard figures
  file_view.py              the original file's pages as pictures for the View page (PDFs and photos)
  notes.py                  which notes need a person (check / put right and proven / about the bill)
  settings.py               settings changed in the app (the folder to import from)
templates/, static/         Plain HTML, CSS and JS pages
scripts/import_folder.py          bulk import of a folder (thousands of files)
scripts/move_to_mongodb.py        copy a PC's SQLite invoices into MongoDB
scripts/make_sample_invoices.py   synthetic invoices, scans, scanned PDFs, photos + ground truth
scripts/evaluate.py               accuracy report (per field, input type, layout)
scripts/convert_katanaml.py       turns the public katanaml dataset into the evaluation format
datasets/                         downloaded public datasets (not committed)
tests/                            pytest suite (parser, storage, workers, exports, web app)
data/live/, data/demo/             one database + stored files per workspace (created at runtime)
data/                             label cache, samples, phone settings
```

---

## Layouts handled without labels

Real invoices often leave out the labels a parser would look for. These cases are handled:

| On the invoice | How it is read |
|---|---|
| Seller printed only as a name at the top (`SuperStore`), no "Seller:" label | Letterhead rule: a short name above the first label on page 1 (flagged "please check") |
| Seller only in `for Kavya Infotech / Authorised Signatory` | Signature-block rule |
| Seller only identified by the first GSTIN block | Tax-ID block rule |
| `INVOICE` with `# 5873` under it | A bare `#` near the top is the invoice number |
| `Bill To` / `Ship To` side by side, `Ship Mode: Standard Class` on the right at the same height | Each party block is read by x-position under its own heading, so neighbouring columns never mix |
| Labels in boxes with the value *below* (Tally) | Value-below rule |
| White text on a dark table header bar (scans / photos) | Dark bars are inverted before OCR |
| A small word on the same line as a big title (OCR misreads it) | Words with very low OCR confidence are read again on their own (at most 8 per page) |
| `Shipping`, `Freight`, `Delivery charges`, `Packing and forwarding` | Own `shipping` column, included in the totals check |
| `Order ID : MX-2012-...` | Stored as the order / PO number |
| `Total  1 NOS  2,95,000.00` (Tally prints the total quantity in the Total row) | A number with a unit (`NOS`, `pcs`, `kg` ...) is never taken as money; on a tilted photo the amount at the same height further right is used |
| `For: M/S OM TRADERS` at the foot (no *Authorised Signatory*), or another bill showing above in the photo | The firm named both in the heading and after *For* is the seller |
| `e-Way Bill No. Dated` read as one box | The date below the word *Dated* is the invoice date |
| `Supplier Invoice No.` on a purchase voucher | The name of a box, not the supplier; the supplier is under `Supplier (Bill from)` |
| The HSN / tax summary under a Tally invoice | Its `Total` row is never the invoice's total |
| Only one of CGST and SGST readable | The other is equal, when taxable value + both = total |
| `Tax Amount (in words): NIL` (export under LUT) | Tax is 0 |
| `continued ...` at the end and no total | Says that the bill's next page is not in the file |
| Total read wrongly, but the amount in words and a figure printed on the invoice agree | The total is corrected to that amount, with a warning |
| No readable line items and no printed subtotal | Subtotal = total - tax, only when the total is confirmed by the amount in words and that subtotal is printed on the invoice |
| Item table over two or more pages (`continued ...`, the head printed again on page 2) | The rows go on after the repeated column titles; the repeated head (parties, GSTINs) is skipped and does not end the table |
| The items' sum printed under them without a label (Tally) | Not an item: it ends the table and is the subtotal (also when the total was rounded off) |
| The end of the address (`... Phase no 2`) and the invoice number below `Invoice No.` read as one cell | Only the words under the label are the number |
| `Invoice No.` beside another heading (`e-Way Bill No. Dated`), the number (`OJ/2026-27/019`) below it | The heading beside the label has no number: the number is read under the label. The `No.` of `Sl / No.` over the item table is not an invoice-number label |

Tested on 200 invoices in the SuperStore layout (all fields 200/200) and 40 scan / phone-photo versions of them.

## Forms filled in by hand

Many suppliers use printed bill books ('Tax Invoice' forms) and write the buyer, number, date, items and
amounts in by hand. Such a page is recognised by its many doubtful lines; those lines are read again by a
larger model (PP-OCRv6 small), which reads handwriting much better ('3805' for '380S', '42288' for '4R88',
the circled quantity '①' as 1). Then:

| On the form | How it is read |
|---|---|
| Amount column split into `Rs.` and `P.` boxes: `42288 \| 14` | One amount, 42288.14 |
| Rupees and paise with a stroke: `3805=93`, `42288/14` | 3805.93, 42288.14 |
| A stroke after the figure read as a letter: `49900t`, or `49,900/-` | 49900 |
| `Total Amount Before Tax`, `Total Amount After Tax`, `TOTAL` above `GRAND TOTAL` | Subtotal, total, subtotal |
| `Add : CGST @ ...%` | A tax line |
| `Name :`, `M/s.`, `No.`, `Party GST No.` | Buyer, buyer, invoice number, buyer's GSTIN (`No.` and `Name` only as labels of their own, never the end of `A/c No.` or `Bank Name`) |
| Value written right of and below its label, date in boxes `11 \| 09 \| 2026` | Read |
| A written date read badly: `Date:1R 8 25.`, box lines read as `1` (`10 1 7 1 25`), `11` read as `77` | Read again as a date (day, month 1-12, year): the most likely reading that is a date, 12/8/25; its confidence is that of its figures |
| A faint `Date:` box the line finder dropped on a tilted photo | Looked for again at a lower threshold |
| Amount in words over two lines, between the tax rows on the right | Read as one amount and checked against the total |
| GSTIN written with an `x` or a round letter read as `0` (`06BKxPT4822032Y`) | Repaired with the GSTIN check digit: 06BKXPT4822Q3ZY |
| Words written without a space (`SURESHMITTAL`) | Split where the gap between letters is wide |
| Words written with wide spaces beside a label: `To: Mr  K.  Verma` | One name, `Mr K. Verma` (not `Mr`) |
| A mostly printed form with a few words written in (`fitting` read as `fiing`) | The item, party name and party address lines the fields came from are read again by the larger model, which wins when surer. On a page that reads well as a whole only the item and name lines with a doubtful letter (below 0.6) are (a WhatsApp copy of such a form read every line at 0.9+ but `internal` as `intermal`); about 0-1 s more on a printed photo |
| A misread common word in a party's name or address: `Lovistics`, `L+d`, `maombai`, `m umbai`, `Naggr`, `Bulding`, `Plot Ho.12`, `Andheri(e)` | Set to the common spelling (Logistics, Ltd, Mumbai, Nagar, Building, Plot No. 12, Andheri (E)) when the reader doubted a letter of it (below 0.9) and exactly one common word is that close in look-alike letters; listed in a warning. Names get only business words (Pvt, Ltd, Traders, Logistics ...), addresses also places (Mumbai, Andheri, Nagar ...). Text from a PDF's text layer is never changed |
| A grand total in whole rupees within a rupee of subtotal + tax | Round-off, not a misread |
| The form's printed border on a scan | Not taken for the page edge, so the header (seller, GSTIN) is kept |

Measured on look-alike bill-book forms (dummy data, three handwriting styles, each as a phone photo and as a
scan): 96 of 100 fields, about 9 s per page; the rest were letters the models misread (a written '1' read
as '7'). Handwriting varies far more than print: check handwritten invoices in **Review / Duplicates** before
approving them.

## Limitations

- **OCR quality limits scans and photos.** Blur, folds, glare, handwriting and very small print reduce accuracy.
  The confidence score and the *needs review* flag show which invoices to check.
- **Line items are heuristic.** Rows are read as `qty x rate = amount`; merged cells and multi-line descriptions
  can be missed. Use the line-item cross-check to decide what to review.
- **Non-English labels** need the matching Tesseract language pack (`OCR_LANG`) and label synonyms in that language.
- **SQLite fits one machine.** For many users on a network, the same storage layer can move to PostgreSQL later.
- **Security:** the server listens on the local network so phones can reach it, and it needs a sign-in. It
  serves plain HTTP (no TLS), so use it on the company's trusted network; for access over the internet put it
  behind HTTPS (a reverse proxy) or a VPN.
