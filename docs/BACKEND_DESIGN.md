# Voice First Civic Grievance Backend and Agent Design

Version 0.1.0 • 29 November 2026

This document explains the implemented backend for the grievance agents portion of the Scaler × Wispr hackathon project. It is intended for the developer owning department identification, template selection, conversational form completion, grievance filing, and resolution tracking. The ASR and frontend teammates can use its API contracts to connect their work.

The backend uses FastAPI, Pydantic v2, SQLite, Gemini structured output and an optional Groq fallback. It provides a working prototype with realistic fictional forms. A citizen can describe a problem, complete a validated draft, review the destination and facts, explicitly authorize storage and filing, receive a simulated tracking number, and retrieve the complaint later. Authorized demo operators can record progress and resolution. Real government submission and physical repair are not implemented.

## 1 Scope and delivery boundaries

The implemented unit starts at a finalized text transcript. That transcript can be typed, produced by a speech recognizer, or supplied from another team member's voice interface. It ends at a persisted simulated grievance and its status history.

| Capability | Implemented behavior |
| --- | --- |
| Department identification | Gemini classifies against a fixed category catalog; server maps category to a demo department |
| Template retrieval | Registry selects a Pydantic class; REST catalog exposes generated JSON Schema |
| Field completion | Gemini extracts schema-constrained values; server merges supported values into persisted state |
| Clarification | Server computes missing required fields and returns one localized question |
| Citizen correction | Later supported extractions replace earlier values; full form replacement permits deletion and category changes |
| Confirmation and filing | Explicit boolean confirmation and storage consent, exact draft revision, atomic SQLite transaction |
| Tracking | Owner token and simulated tracking ID retrieve the recorded status and history |
| Resolution | Authorized operator transitions with version checks and evidence notes |
| Model-free demonstration | Limited deterministic routing plus manual validated form completion |

The backend accepts finalized voice turns when local speech recognition is enabled and can synthesize the agent's next question. The voice client owns microphone capture and end-of-turn detection.

“Resolve the fields” means gather and validate the information needed for filing. “Resolve the grievance” means record an authorized operator's report of remedial work. An LLM has no permission to claim that a drain was repaired or to close a complaint on its own.

## 2 System architecture

```mermaid
flowchart TD
    A[Voice interface or text client] --> B[Final transcript]
    B --> C[Session API and access check]
    C --> D[Routing agent]
    D --> E{Clear supported category}
    E -->|No| F[Ask citizen which problem to file]
    E -->|Yes| G[Pydantic template registry]
    G --> H[Field extraction agent]
    H --> I[Schema validation and evidence quote check]
    I --> J[Merge draft and find missing fields]
    J -->|Incomplete| K[Localized follow up question]
    J -->|Complete| L[Citizen reviews exact revision]
    L --> M[Explicit confirmation and storage consent]
    M --> N[Atomic simulated registration]
    N --> O[SQLite grievance and status history]
    P[Authorized demo operator] --> Q[Resolution transition validator]
    Q --> O
    O --> R[Owner authenticated status lookup]
```

The two agent roles run in a bounded sequence. There is no autonomous loop or model-selected tool execution. The routing agent and extraction agent use the same configurable generation interface with Gemini primary and optional Groq fallback, but have separate prompts, input contexts, and output schemas. The application handles template retrieval, readiness, consent, persistence, tracking, and resolution rules deterministically.

The selected form is small enough to pass directly to the model. A vector database or retrieval framework would add complexity without helping this six-template catalog. A future deployment with many jurisdiction-specific forms can introduce a versioned registry lookup without changing the citizen workflow.

## 3 Project layout

| File | Responsibility |
| --- | --- |
| `app/models.py` | Common fields, API requests, sessions, route decisions, statuses and evidence |
| `app/templates.py` | Six department detail models, registry, required fields, normalization and schema export |
| `app/agents.py` | Gemini and Groq REST adapters, per-step fallback, shared prompts, mock provider and error handling |
| `app/conversation.py` | Evidence-gated merging, missing fields, localized questions and public session view |
| `app/storage.py` | SQLite transactions, token checks, revisions, registration and resolution transitions |
| `app/main.py` | App factory, routes, request validation and CORS configuration |
| `app/config.py` | Environment loading and Gemini startup checks |
| `examples/sample_grievances.json` | Complete fictional examples for all templates |
| `examples/demo.py` | Executable local filing and tracking demonstration |
| `tests/test_backend.py` | Behavior and provider contract tests |
| `requirements.lock.txt` | Exact versions installed for verification |

## 4 Pydantic template design

There are two kinds of validation. During conversation, fields may be null because citizens provide information gradually. Before registration, the application checks a separate explicit list of required fields. JSON Schema's own `required` list describes object structure, while the catalog's `required_fields` describes business completion requirements. A client must use the latter to determine what remains to be collected.

Every template shares `CommonFields`. Each category then has its own detail class, such as `Drainage` or `Streetlight`. The registry dynamically creates a typed extraction envelope with three properties: `common`, the selected typed `details`, and an `evidence` list. For example:

```python
from app.models import Category
from app.templates import extraction_model

DrainageExtraction = extraction_model(Category.drainage)
schema = DrainageExtraction.model_json_schema()
result = DrainageExtraction.model_validate_json(model_response_text)
```

The generated schema is sent through Gemini's `responseJsonSchema`. The backend also validates the returned JSON with Pydantic. A model response passing JSON validation still needs evidence checks, completeness checks, and citizen review. Correct JSON shape does not establish that the facts are correct.

All fixed models reject unknown keys with `extra="forbid"`. Category-specific detail values are validated again when a draft is edited or filed. A water form cannot silently retain drainage-only keys. Null is distinct from false: `immediate_danger=false` is a valid citizen answer, while null means that the answer is unknown. Positive counts reject zero and negative values. The optional PIN code must be six digits and start with a nonzero digit; that check does not establish geographic validity.

### Common form fields

All names and identifiers below are prototype design choices. A future government integration must verify the actual authority's form and authentication requirements.

| Field | Type | Filing requirement | Meaning and validation |
| --- | --- | --- | --- |
| `description` | string or null | Required | Factual problem account, up to 2000 characters |
| `state` | string or null | Required | Citizen supplied state name |
| `district` | string or null | Required | Citizen supplied district name |
| `local_body` | string or null | Required | Corporation, municipality or gram panchayat name |
| `locality` | string or null | Required | Neighbourhood, village or area |
| `street_or_landmark` | string or null | Required | Street or recognizable nearby location |
| `duration` | string or null | Required | Spoken duration such as “two days”; no guessed timestamp |
| `immediate_danger` | boolean or null | Required | Citizen answer about immediate danger |
| `ward` | string or null | Optional | Ward name or number, only when supplied |
| `pincode` | string or null | Optional | Six-digit Indian PIN format |
| `affected_people` | integer or null | Optional | 1 to 1,000,000; estimate only if citizen supplies one |

Short strings have a 160-character limit. Whitespace-only strings are invalid. No Aadhaar number, date of birth, caste, religion, phone number, or legal identity is required for this prototype. Location and transcript content may still contain personal information and require appropriate handling.

## 5 Hypothetical department forms

Every destination intentionally begins with “Demo”. These names represent plausible civic functions, not verified offices. Actual responsibility depends on local body, asset ownership, state arrangements, and issue type. A sewer issue and a stormwater issue may belong to different authorities in a real city. A municipal streetlight unit may differ from an electricity distribution utility. This prototype does not resolve those distinctions.

### Drainage and sewerage

Destination: **Demo Sewerage and Drainage Cell**. Category: `drainage`.

| Detail field | Allowed values or type | Required |
| --- | --- | --- |
| `issue_type` | `overflow`, `blocked_drain`, `open_manhole`, `damaged_sewer` | Yes |
| `sewage_entering_homes` | boolean | Yes |
| `recurrence` | Short string, for example “after heavy rain” | No |

Example: wastewater has overflowed beside a bus stop for two days, without entering homes. The agent should ask for the locality and landmark if missing, then ask about home entry. An open manhole may create danger; the backend asks the common danger question but does not infer that nobody is at risk.

### Water supply

Destination: **Demo Water Supply Cell**. Category: `water`.

| Detail field | Allowed values or type | Required |
| --- | --- | --- |
| `issue_type` | `no_supply`, `low_pressure`, `leak`, `suspected_contamination` | Yes |
| `supply_type` | `public_tap`, `house_connection`, `public_pipeline`, `unknown` | Yes |
| `visible_discoloration` | boolean | No |
| `consumer_reference` | Short string | No |

Example: a public tap has had no water since yesterday. `unknown` is acceptable for connection type only when the citizen indicates that they do not know. Suspected contamination records an observation, not a laboratory conclusion. A consumer number is optional so that lack of paperwork does not block the prototype.

### Solid waste

Destination: **Demo Solid Waste Management Cell**. Category: `waste`.

| Detail field | Allowed values or type | Required |
| --- | --- | --- |
| `issue_type` | `missed_collection`, `dumping`, `overflowing_bin`, `burning` | Yes |
| `waste_type` | `household`, `construction`, `mixed`, `unknown` | Yes |
| `last_collection` | Short string | No |

Example: a community bin contains mixed waste and has overflowed for three days. Hazardous, biomedical, or industrial material needs additional routing rules before a real deployment; the model must not invent such an authority from this catalog.

### Roads and footpaths

Destination: **Demo Roads and Public Works Cell**. Category: `roads`.

| Detail field | Allowed values or type | Required |
| --- | --- | --- |
| `issue_type` | `pothole`, `damaged_surface`, `subsidence`, `damaged_footpath` | Yes |
| `road_name` | Short string | Yes |
| `traffic_obstruction` | boolean | Yes |
| `approximate_size` | Short string, in the citizen's words | No |

Example: a pothole on Sample Road obstructs traffic near a school gate. The road name is deliberately required in addition to the common landmark because the responsible asset must be identifiable. Its ownership is not verified by the prototype.

### Street lighting

Destination: **Demo Street Lighting Cell**. Category: `streetlight`.

| Detail field | Allowed values or type | Required |
| --- | --- | --- |
| `issue_type` | `not_working`, `flickering`, `damaged_pole`, `exposed_wiring` | Yes |
| `lights_affected` | Integer from 1 to 10,000 | Yes |
| `pole_reference` | Short string | No |

Example: two streetlights outside a library have not worked for one week. The citizen need not approach a damaged pole to read its number. Exposed wiring can be described without asking the citizen to inspect or touch it.

### General civic triage

Destination: **Demo Civic Triage Desk**. Category: `other`.

| Detail field | Allowed values or type | Required |
| --- | --- | --- |
| `issue_type` | Short description | Yes |
| `requested_help` | String up to 2000 characters | Yes |

The routing agent cannot automatically file an unclear or unsupported issue into `other`. It asks which single civic problem the citizen wishes to report. A citizen or assisted user may explicitly select `other` through the form editor, complete the triage template, review it, and file it. That record remains a demo triage request, not proof that the issue belongs to a government authority.

## 6 Agent contracts and prompts

### Routing agent

Input includes the fixed category catalog, current category, up to twelve earlier transcript turns, and the current transcript. Output is the `Route` model:

```json
{
  "category": "drainage",
  "confidence": 0.88,
  "reason": "Citizen describes drainage overflow",
  "needs_clarification": false
}
```

The application accepts a route only when it is a supported specific category, the clarification flag is false, and confidence is at least 0.75. This threshold is a configurable design choice in code, not a measured accuracy guarantee. The reported confidence is a model estimate, not calibrated probability or speech recognition confidence.

An ambiguous route clears the draft category and category details, preserves common fields, and returns a category clarification. It invalidates an earlier ready state. Multiple independent grievances are handled one at a time; the citizen chooses the first, and starts another session for a separate complaint.

The system prompt explicitly treats transcripts as data, asks the model to honor explicit corrections, retains the category for ordinary follow-up answers, and forbids registration or resolution claims. The actual prompt is in `ROUTER_PROMPT` in `app/agents.py`.

### Extraction agent

Input includes the selected category, existing draft, recent transcript context, and current transcript. Output uses the selected category's actual Pydantic extraction envelope. It contains partial common fields, category details, and supporting evidence quotes:

```json
{
  "common": {"duration": "two days"},
  "details": {"issue_type": "overflow"},
  "evidence": [
    {"field": "common.duration", "quote": "two days"},
    {"field": "details.issue_type", "quote": "overflow"}
  ]
}
```

This compact example omits the null fields for readability. The generated schema describes the full extraction envelope. The prompt asks the model to return null for values not supplied in the current turn. The server merges only non-null values whose field path has an evidence quote found exactly in that transcript. Unsupported values are ignored and remain missing or retain their previous value.

The quote check establishes that quoted text occurred; it does not prove semantic entailment. A model can associate a real quote with the wrong field or wrong interpretation. Negation, transliteration, units, implicit quantities and code switching still require evaluation and citizen confirmation.

### Template and validation workflow

Template selection, missing-field detection and filing are application services, not extra model agents. This makes their outputs predictable and keeps model calls bounded. A successful conversational turn uses two model calls. A turn requiring route clarification uses one. Retry policy permits up to two additional attempts per call for network failures, HTTP 429, and selected server errors, with waits of one then two seconds. Short numeric Retry-After headers are respected up to five seconds; a longer wait or HTTP-date ends the request with an actionable error instead of retrying too early. There is a 30-second HTTP client timeout per attempt and a 4096-token output cap. There is no streaming and no hard overall turn deadline, so clients should allow for retry latency. When Groq fallback is enabled, the attempt budget changes to one Gemini attempt followed by up to two Groq attempts per generation step, as described in section 11.

Safety-blocked output, incomplete output, malformed JSON and invalid schemas return a 502 response with a specific application error code. Provider quota limits return 429 and temporary service or network failures return 503. The error detail contains code, message, retryable, upstream_status and draft_unchanged. HTTP 402 from a provider is classified as ai_billing_required and is not retried; a failed fallback reports ai_all_providers_failed with an actionable subscription message. Provider response bodies and credentials are not returned. Server warnings contain only the schema name, attempt number and sanitized status or error code. The saved draft and revision remain unchanged when an AI step fails. The manual form editor provides a recovery path without model availability.

## 7 Conversation and confirmation behavior

1. Create a session with `language` set to `en`, `ta`, `ml`, or `hi`. This controls the backend's question language; the speech component may identify language before session creation.
2. Send a final transcript with the current `expected_revision`.
3. Receive the structured draft, route, missing field paths, one next question, revision, destination and simulation flag.
4. Ask the next question aloud. Send the answer as another turn. Common fields survive between turns; the citizen does not need to repeat accepted answers.
5. Use `PUT /draft` for direct corrections, explicit deletions or model-free form completion. This endpoint replaces the entire draft, so the frontend should fetch the latest state first.
6. When `state=ready`, show or read all material facts and the destination from `confirmation_summary`. Ask both for confirmation and permission to store/register the complaint.
7. Send `/submit` only after the citizen agrees. The model never produces those flags.
8. Communicate the simulated tracking ID and retain the session token for status lookup.

If the citizen says no, keep editing or call `/cancel` with the current revision. Cancellation stops further edits and filing; it does not delete previously stored draft data. Submitted grievances are immutable snapshots in this version. Post-submission factual amendments require a future workflow; operators can record status notes but cannot replace the filed form.

The questions and fixed workflow messages have English, Tamil, Malayalam and Hindi strings. These translations need native-speaker review. Structured enum values and demo department labels remain English. `confirmation_summary` is structured data, not a localized speech string. The voice teammate must render every populated field, localize labels, and announce the simulation clearly before asking consent. The backend cannot prove that a client actually read the summary or obtained consent; it records the client's explicit assertions against a revision.

When the citizen reports immediate danger, the response includes a localized safety message stating that the platform does not dispatch emergency assistance. There is no emergency triage engine or guaranteed danger detection. The prototype does not promise response times or service-level deadlines.

## 8 REST API contracts

Base path is `/v1`, except `/health`. Swagger is available at `/docs`, and the generated OpenAPI schema at `/openapi.json`.

| Method and path | Access | Purpose |
| --- | --- | --- |
| `GET /health` | Public | Process liveness, provider mode and simulation flag |
| `GET /v1/templates` | Public | All template schemas, versions, destinations and filing requirements |
| `POST /v1/sessions` | Public | Create a draft session and return its bearer token once |
| `GET /v1/sessions/{id}` | Session bearer | Retrieve current draft and next question |
| `POST /v1/sessions/{id}/turns` | Session bearer | Route and extract a transcript |
| `PUT /v1/sessions/{id}/draft` | Session bearer | Replace a draft after form editing |
| `POST /v1/sessions/{id}/cancel` | Session bearer | Cancel an unsubmitted session |
| `POST /v1/sessions/{id}/submit` | Session bearer | Confirm and register a complete draft |
| `GET /v1/grievances/{tracking_id}` | Same session bearer | Retrieve filed complaint and status history |
| `POST /v1/operator/grievances/{tracking_id}/status` | Operator key | Apply an allowed simulated status transition |

### Create a session

```http
POST /v1/sessions
Content-Type: application/json

{"language":"ta"}
```

The response contains `id`, `access_token`, `revision=0`, `state=collecting`, an empty draft and the first question. Save the token securely; later reads do not return it. The token is a session capability, not a verified identity. A tracking ID alone does not grant access.

### Send a transcript

```http
POST /v1/sessions/SESSION_ID/turns
Authorization: Bearer SESSION_TOKEN
Content-Type: application/json

{"expected_revision":0,"text":"எங்க streetல இரண்டு நாளா drainage overflow ஆகுது."}
```

An illustrative successful response has `draft.category=drainage`, a citizen-derived description and duration if accepted by extraction, and a question for the earliest missing common field. Exact extraction depends on the chosen model; the example is not a claim of verified live language performance. Mock mode extracts only the initial description.

### Complete or correct the form

```http
PUT /v1/sessions/SESSION_ID/draft
Authorization: Bearer SESSION_TOKEN
Content-Type: application/json

{
  "expected_revision":1,
  "draft":{
    "category":"drainage",
    "common":{
      "description":"Wastewater is overflowing beside the bus stop.",
      "state":"Tamil Nadu",
      "district":"Example District",
      "local_body":"Example Municipality",
      "locality":"Sample Nagar",
      "street_or_landmark":"Sample Street bus stop",
      "duration":"two days",
      "immediate_danger":false
    },
    "details":{"issue_type":"overflow","sewage_entering_homes":false}
  }
}
```

This request uses fictional location values. A successful edit increments the revision to 2 and returns `state=ready`. Optional fields may be omitted or explicitly null. Unknown detail fields, blank strings and invalid enums fail validation. When changing category, replace the details with fields for the new template.

### Confirm and submit

```http
POST /v1/sessions/SESSION_ID/submit
Authorization: Bearer SESSION_TOKEN
Content-Type: application/json

{"expected_revision":2,"confirmed":true,"consent_to_store":true}
```

The response contains a random `SIM-...` tracking ID, `simulated=true`, `status=registered`, `version=1`, the filed draft, template version, destination, submission revision, consent assertions and initial history event. It never claims a government acknowledgement.

### Track and update

```http
GET /v1/grievances/SIM_TRACKING_ID
Authorization: Bearer SESSION_TOKEN
```

```http
POST /v1/operator/grievances/SIM_TRACKING_ID/status
X-Operator-Key: SERVER_SIDE_OPERATOR_KEY
Content-Type: application/json

{"expected_version":1,"status":"assigned","note":"Assigned to a simulated drainage crew"}
```

Do not expose the operator key to the citizen interface. Requests with the citizen token alone cannot update statuses.

### Error handling

| Code | Meaning | Client action |
| --- | --- | --- |
| 401 | Missing bearer credentials or expired session | Request credentials or begin a new session |
| 403 | Operator endpoint denied | Keep operator access in authorized tooling |
| 404 | Unknown record or wrong owner token | Avoid disclosing record existence |
| 409 | Stale revision, noneditable session or invalid status transition | Fetch current state and reconcile the action |
| 422 | Invalid field, missing mandatory value, consent or evidence | Correct the specific form/action |
| 429 | Gemini quota or rate limit | Check quota and retry later; keep the same revision |
| 502 | Provider configuration error, blocked or invalid model output | Check the application error code; correct configuration or use manual edit |
| 503 | Temporary Gemini or network failure after bounded retries | Retry later using the unchanged draft revision |

`/health` is liveness only; it does not call Gemini or verify ongoing database readiness. No collection endpoint exposes all citizen grievances.

## 9 Persistence and concurrency

SQLite stores sessions and grievances in `DATABASE_PATH`, defaulting to `data/civic.sqlite3`. Sessions contain the token hash, revision, state, partial form, latest route, accepted transcript turns with evidence, and timestamps. Grievances contain an immutable submitted form snapshot plus mutable status, version and ordered event history. JSON is stored as text inside the tables for prototype simplicity.

The session token is randomly generated with 32 bytes of entropy and stored only as a SHA-256 hash. Comparison uses a constant-time function. Tokens expire seven days after creation. There is no refresh, recovery, or account-based ownership transfer; losing a token or reaching expiry prevents further citizen access to that record in this prototype. Data is not automatically deleted at expiry.

Draft revisions start at zero. Each successful turn, form edit, cancellation or submission increments the revision. A turn performs model work before saving, then uses an SQL compare-and-swap update. If another request changed that session in the meantime, saving fails with 409. The client must fetch the current state before retrying. Concurrent requests can still consume model tokens before one loses that race.

Registration uses `BEGIN IMMEDIATE`, re-reads the authorized session, checks the current revision and required fields, inserts the complaint, and marks the session submitted in one transaction. `session_id` is unique in the grievances table. A repeated confirmed submit for an already submitted session returns the original grievance even if the original revision is supplied. This is deliberate retry behavior: no second complaint is created. A new independent grievance requires a new session.

SQLite write-ahead logging and transaction boundaries are appropriate for a local hackathon deployment. Production migration should use normalized PostgreSQL tables, schema migrations, stronger retention controls, backups, per-event audit storage and operational monitoring. The history list here is application-controlled and is not a tamper-evident audit ledger.

## 10 Resolution lifecycle

```mermaid
stateDiagram-v2
    [*] --> registered
    registered --> assigned
    assigned --> in_progress
    in_progress --> resolved
    resolved --> closed
    resolved --> reopened
    closed --> reopened
    reopened --> assigned
    reopened --> in_progress
```

Each transition requires the current grievance version and a nonempty note. Resolution and closure additionally require a nonempty `resolution_evidence` note. The application increments the version and appends a timestamped history entry with actor `demo_operator`.

Evidence is text describing a simulated inspection or work report; there is no attachment upload, image analysis, external verification or signed officer identity. Reopening records a reported recurrence or failed resolution. In this prototype an operator performs it after hearing the citizen; there is no direct citizen reopening endpoint.

An operator can move a grievance from `in_progress` to `resolved`, but cannot skip from registration straight to closure. An AI suggestion cannot change any of these states. There is no background scheduler, automatic escalation, duplicate detection across sessions, officer assignment registry or real remediation dispatch.

## 11 Gemini setup and provider behavior

Create `.env` from `.env.example`. Keep `AI_PROVIDER=mock` while no API key is available. To enable Gemini, set `AI_PROVIDER=gemini`, `GEMINI_API_KEY`, and `GEMINI_MODEL`, then restart the service. The provider uses the documented `generateContent` REST endpoint and server-side `x-goog-api-key` header. It requests JSON output with the Pydantic-generated schema. Model identifiers and availability change, so the configuration requires an identifier available to your account rather than hardcoding an assumed current model.

Gemini is the primary provider and Groq is an implemented optional fallback. Set `GROQ_API_KEY` in the ignored `.env`; `GROQ_MODEL` defaults to `openai/gpt-oss-20b` and can be changed to an available structured-output model. Restart the backend after changing environment settings. No Groq request is made while its key is empty or while `AI_PROVIDER=mock`.

When fallback is configured, each generation step makes one Gemini attempt. On an HTTP, network, invalid structured-output or incomplete-output failure, the application sends the same instruction, context and Pydantic schema to Groq. That provider uses the official chat completions endpoint with server-side bearer authentication and strict JSON Schema output, as described in [Groq custom structured outputs](https://console.groq.com/docs/structured-outputs). It permits at most two attempts, with the second reserved for transient HTTP or network failures and short Retry-After handling. A successful Gemini routing decision can therefore be followed by Groq extraction if only extraction fails. There is no recursive failover or additional filing request.

Without a configured fallback, Gemini retains its three-attempt retry policy. A valid low-confidence route or missing field is a normal conversation result and does not trigger fallback. Explicit Gemini moderation blocks are not rerouted. If Groq also fails, the API returns `ai_all_providers_failed` with a sanitized message and the final provider status; the draft and revision remain unchanged. Both providers feed the same Pydantic validation, evidence quote checks and citizen confirmation requirements.

`GET /health` reports `fallback_provider=groq` when configured, otherwise null. This is configuration visibility, not a connectivity probe. The public session `provider` field continues to identify the configured primary; server logs identify fallback attempts without recording prompts or credentials. In fallback mode the selected transcript and draft context can be sent to both providers. Include both providers in the product's AI processing disclosure.

Groq replaced Mistral as the fallback. A live forced-fallback test with openai/gpt-oss-20b passed routing, extraction, readiness, confirmed simulated filing, duplicate protection and tracking on 29 November 2026. The adapter expands required properties for strict schema compatibility while preserving nullable fields. The extraction prompt requires verbatim evidence and fully qualified field paths.

The REST contract is covered using mocked HTTP responses. A live English fixture also passed routing and extraction with `gemini-3.1-flash-lite` on 29 November 2026, using the supplied key stored only in the ignored `.env`. The resulting drainage draft contained all required fields and reached the ready state. One transient HTTP 503 was recovered by the existing retry policy. This verifies that model and schema combination for one fictional example; broader latency, token usage, code-mixed extraction quality, and cost still require evaluation. There is no claim that the proposal's 95% routing or 90% completion targets have been achieved.

The Google structured output and generation references describe the schema and HTTP interfaces used here: [Gemini structured outputs](https://ai.google.dev/gemini-api/docs/structured-output) and [generateContent reference](https://ai.google.dev/api/generate-content). Pydantic behavior is documented in [JSON Schema](https://docs.pydantic.dev/latest/concepts/json_schema/) and [model validation](https://docs.pydantic.dev/latest/concepts/models/). These support the technical contract, not the fictional department forms.

## 12 Voice teammate integration

Use the [voice-to-voice quickstart](VOICE_PIPELINE.md) to start all three services, submit a sample recording, and play the spoken reply.

Send each finalized utterance, await the response, and retain the returned revision. Every turn has a 2000-character text limit, and sessions allow at most forty accepted conversational turns. Long-lived follow-up context is limited to twelve earlier turns, while the structured draft retains accepted facts.

### Local CPU speech recognition

From this repository, launch whisper-server:

```bash
scripts/stt.sh
```

On first run, the launcher downloads a pinned whisper.cpp revision from GitHub, a pinned revision of the mixed-calibrated `ggml-large-v3-code-switch-q5_0-mixed.bin` from GL3MON, and Silero VAD from Hugging Face. It verifies both model checksums, builds a CPU-native release, and caches the downloads and build under this repo's ignored `build/stt/` directory. Later launches reuse that cache. [Hugging Face model](https://huggingface.co/GL3MON/whisper-large-v3-code-switch-lora)

First run needs network access, about 2 GB of free disk space, and a Linux build environment with a C/C++ compiler, Make, curl, tar, flock, and sha256sum. The launcher uses CMake on `PATH`, or `WHISPER_CMAKE` if set. If neither is available, it uses Python's pip to install CMake into the same cache. Use `scripts/stt.sh build` to explicitly rebuild the server. Set `WHISPER_THREADS` or `WHISPER_PORT` in the shell to override the defaults of 12 threads and port 8081.

Set `WHISPER_URL=http://127.0.0.1:8081` in the API environment and start it with `uvicorn app.main:create_app --factory`. Keep whisper-server on loopback. It retains both models between turns after the first inference. Native Silero VAD filters each utterance before multilingual transcription. The session language supplies the primary-language hint and avoids a separate language-detection pass. Short utterances use a smaller encoder context. Inference uses one greedy candidate and disables temperature retries. Whisper uses segment timestamps internally to stop decoding short clips and returns plain text. Tune the thread count to the physical cores available on the deployment host.

Create a session as usual, then send up to 30 seconds of mono, 16 kHz, 16-bit PCM WAV as the request body:

```bash
curl --fail-with-body \
  -H "Authorization: Bearer $ACCESS_TOKEN" -H "Content-Type: audio/wav" \
  --data-binary @turn.wav \
  "http://localhost:8000/v1/sessions/$SESSION_ID/audio-turns?expected_revision=0"
```

On success the response includes the normal turn fields and `transcript`. For silence, the API returns HTTP 422 with `detail.code` set to `no_speech` and leaves the revision unchanged. Stale revisions return HTTP 409. When inference is busy, HTTP 503 carries a `Retry-After` header. The API keeps raw audio in memory for inference and stores the resulting text with the conversation. Clients that already produce transcripts can use `/turns` directly.

After a turn, read `next_question` in the selected language. Use `missing_fields` to render corresponding form controls and the template schema to provide valid choices. Preserve booleans as true/false values, not translated strings. The common location fields are plain strings, so the backend cannot verify whether a district belongs to the named state.

For readiness, render the canonical `confirmation_summary`, including all optional values that were populated. Read the destination as a simulated department. If the citizen changes anything, send the edit or correction, receive a new revision, and read the updated summary before confirmation. Speech such as “yes” must not be automatically interpreted by the extraction model as filing permission; the voice interface handles the explicit confirmation step and then calls `/submit`.

Store the access token outside URLs and avoid logging it. For a browser client, a backend-for-frontend with a secure cookie is preferable to long-lived browser storage in a real deployment. The prototype itself returns bearer tokens and does not implement cookie sessions or verified citizen accounts.

### Local multilingual speech synthesis

Run `scripts/tts.sh` in a separate terminal. It needs `uv`, `curl`, `flock`, and `ffmpeg` for the default voice sample. The first launch installs Pocket TTS with CPU-only PyTorch and downloads the pinned [Multilingual Pocket TTS checkpoint](https://huggingface.co/Thanushttk/pocket-tts-multilingual) and its voice sample under `build/tts/`. The server keeps the model and voice in memory and listens on loopback port 8082. Set `POCKET_TTS_THREADS` to override the two-thread default, `POCKET_TTS_PORT` to change the port, or `POCKET_TTS_VOICE` to use an absolute path to your own voice WAV.

Set `POCKET_TTS_URL=http://127.0.0.1:8082` in the API's `.env`. Each successful audio turn then includes a `speech` object. When `speech.status` is `ready`, base64-decode `speech.data_base64` to play a complete 24 kHz WAV. The audio reads the safety message when present, followed by the next question. If synthesis is busy or unavailable, the saved turn still returns the next question as text and `speech.status` indicates why audio is absent.

## 13 Local verification and demonstration

Install the pinned API dependencies and start the service using the [voice-to-voice quickstart](VOICE_PIPELINE.md#1-start-the-local-services). The executable `examples/demo.py` uses a fictional drainage form to exercise ready-state validation, explicit confirmation, idempotent registration and tracking against the running server. Each of the six templates has a complete example in `examples/sample_grievances.json`.

Automated tests cover all six filing templates; required-field behavior; false versus unknown answers; invalid category details, PIN formats, blank values and counts; owner isolation; consent rejection; stale confirmation; duplicate submission; cancellation; persistence across app instances; concurrent registration; compare-and-swap conflicts; evidence filtering and corrections; mixed-script preservation; resolution authorization and transitions; mocked Gemini schema/header behavior; and blocked or malformed model responses.

Verification on 29 November 2026 initially completed with **36 tests passing**. A running Uvicorn instance also passed the real localhost HTTP demo for form completion, simulated registration, retry protection and status lookup; its OpenAPI document exposed the expected ten paths. Python compilation checks passed. After improving provider diagnostics and bounded retries, **45 tests passed**, including provider status mapping, safe errors, unchanged drafts after failure, recovery after two temporary failures, Retry-After handling and documented Swagger error responses. The installed Starlette version emitted one test-client deprecation warning for its current HTTPX integration; it did not affect the checks. A subsequent live Gemini routing and extraction check also passed as described in section 11. An additional live test exercised session creation, the exact short drainage complaint shown in Swagger, and persisted session retrieval through the API. It returned HTTP 200, category drainage, duration two days, revision 1 and the next question “Which state is this in?” after recovering from one network timeout. These results do not include native-speaker usability testing or a real government submission.

Model performance needs a separate labelled evaluation with realistic transcripts. Include Tamil–English, Malayalam–English and Hindi–English examples, incorrect ASR place names, negation, corrections, multiple simultaneous issues and unsupported categories. Measure routing accuracy and abstention together, per-field extraction accuracy, unsupported-value rate, completion rate, interaction count and end-to-end latency. Test with native speakers and report results per language instead of averaging away disparities.

## 14 Deployment limitations and next work

This is an implemented hackathon backend, not a production government integration. Before using real citizen data, add verified identity or recoverable access, HTTPS, rate limiting, request budgets, retention and deletion, operational logs with redaction, provider data-handling review, database migrations and deployment monitoring. Public session creation currently has no rate limit; Gemini-enabled internet exposure could incur uncontrolled costs.

Application code does not log prompts or tokens, but SQLite stores transcripts and complaint data in plaintext. Gateway, reverse-proxy and process logging must be configured separately. Raw citizen transcript text and the current draft are sent to Gemini in live mode. Consent to store and submit is collected at the final filing step; earlier draft storage and third-party AI processing need an upfront disclosure and consent flow in the eventual product. Final submission consent alone does not cover that earlier processing.

The configured CORS origins restrict browser cross-origin use; CORS does not authenticate clients. The shared operator key is a demo control, not individual staff accountability. Production needs officer roles, jurisdiction permissions and an approved authority catalog. Language strings need review, and full spoken summaries need implementation in the voice layer.

The supplied server-side Gemini key and the verified `gemini-3.1-flash-lite` model are now configured locally. The next integration step is to run the broader live language evaluation and connect finalized transcripts to the session endpoints. A later government adapter must replace the simulated registration boundary with approved submission semantics, real acknowledgement IDs and retry/reconciliation behavior while retaining explicit citizen confirmation.
