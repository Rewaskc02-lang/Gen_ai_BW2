# Mirai Academic & Hostel Policy Advisor

Place your authorized copy of `mirai_academic_and_hostel_handbook_50p.pdf` in the repository root. Copy `.env.example` to `.env` and enter your own Gemini key.

Run ./Start.command on macOS and visit http://127.0.0.1:8765. A fresh copy needs uv and internet for initial dependency installation. Alternatively install requirements.txt in a Python 3.12 environment and run python -m uvicorn advisor:app --port 8765. Keep the supplied confidential PDF local.

## Connection to the class project

The design follows https://github.com/provks/GenAI, especially notebooks 3.1–3.4 and day4-rag-website/student_notes.md.

- Ingestion uses pypdf on the original 50 pages. Repeated headers, footers and operational boilerplate are removed from the search text. LangChain's recursive splitter uses 500 characters and 50 overlap, retaining page metadata. The 190 chunks are rebuilt on startup.
- Search combines BM25 with cosine similarity on sparse character TF-IDF vectors using reciprocal rank fusion. This lightweight variation runs offline. It lacks the paraphrase coverage of dense neural embeddings. The similarity floor of 0.075 and title-term check are heuristics.
- Add GEMINI_API_KEY to .env in this directory and set MODEL_NAME (default gemini-3.5-flash-lite). The Python backend reads this file on every request. Keep it private.
- For a relevant match the backend sends the question and retrieved passage to Google Gemini. Only use this service with authorization to share the handbook passages. Gemini selects sentence IDs using structured output. The server returns source sentences or computes attendance using the table. Unsupported questions return the class fallback. Missing keys and API errors are reported separately.
- The FastAPI POST /ask endpoint accepts a JSON object with a question field. The web interface displays answers and source links. Each question is independent.

## Assessment evidence

| Case | Expected result | PDF page |
| --- | --- | --- |
| 72% attendance | 4 marks. Below the 75% final exam minimum unless covered by approved medical exemption, up to 15% | 7, §3.4 |
| Medical leave | Submit to the Campus Manager within 7 days of recovery counted from the last illness or treatment day. Late requests are rejected and absence counts against attendance with no relaxation. | 24, §7.1 |
| Pool and squash | No subscription fee stated. The late fee on page 18 concerns unpaid dues. | No supporting page |
| New club | At least 40% of the whole batch. Faculty Coordinator reviews proposal and budget before Management. | 38, §10.2 |
| Wi-Fi | No password supplied. | No supporting page |

Run python verify.py for offline retrieval tests with simulated model selection. Run python check_live.py with the server running and approved Gemini access for end-to-end checks. The cases above are expected results.

The server shares one Gemini client and caches up to 256 normalized questions in memory. Restart after editing .env or replacing the PDF. Restarting clears the cache.
