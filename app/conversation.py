from fastapi import HTTPException

from app.agents import ProviderError
from app.models import Draft, Session, TurnRecord, TurnRequest
from app.storage import Store
from app.templates import DEPARTMENTS, missing_fields, normalize

# Fixed text keeps model-generated claims out of filing confirmations.
LABELS = {
    "en": ["Describe the problem", "Which state is this in?", "Which district?", "What is the local body name?",
           "Which locality?", "What street or nearby landmark?", "How long has this been happening?",
           "Is anyone in immediate danger?", "What type of issue is it?", "Is sewage entering homes?",
           "What kind of water connection or source?", "What kind of waste?", "What is the road name?",
           "Is traffic obstructed?", "How many lights are affected?", "What help do you need?"],
    "ta": ["பிரச்சினையை விவரிக்கவும்", "எந்த மாநிலம்?", "எந்த மாவட்டம்?", "உள்ளாட்சி அமைப்பின் பெயர் என்ன?",
           "எந்த பகுதி?", "தெரு அல்லது அருகிலுள்ள அடையாளம் என்ன?", "எவ்வளவு காலமாக இந்த பிரச்சினை உள்ளது?",
           "யாருக்காவது உடனடி ஆபத்து உள்ளதா?", "எந்த வகையான பிரச்சினை?", "கழிவுநீர் வீடுகளுக்குள் வருகிறதா?",
           "எந்த வகையான குடிநீர் இணைப்பு?", "எந்த வகையான குப்பை?", "சாலையின் பெயர் என்ன?",
           "போக்குவரத்து தடைப்பட்டுள்ளதா?", "எத்தனை தெருவிளக்குகள் பாதிக்கப்பட்டுள்ளன?", "என்ன உதவி தேவை?"],
    "ml": ["പ്രശ്നം വിവരിക്കുക", "ഏത് സംസ്ഥാനം?", "ഏത് ജില്ല?", "തദ്ദേശ സ്ഥാപനത്തിന്റെ പേര് എന്താണ്?",
           "ഏത് പ്രദേശം?", "തെരുവോ അടുത്തുള്ള അടയാളമോ എന്താണ്?", "എത്ര കാലമായി ഈ പ്രശ്നം ഉണ്ട്?",
           "ആർക്കെങ്കിലും അടിയന്തര അപകടമുണ്ടോ?", "ഏത് തരത്തിലുള്ള പ്രശ്നം?", "മലിനജലം വീടുകളിൽ കയറുന്നുണ്ടോ?",
           "ഏത് തരത്തിലുള്ള കുടിവെള്ള കണക്ഷൻ?", "ഏത് തരത്തിലുള്ള മാലിന്യം?", "റോഡിന്റെ പേര് എന്താണ്?",
           "ഗതാഗതം തടസ്സപ്പെട്ടോ?", "എത്ര വിളക്കുകൾ ബാധിച്ചു?", "എന്ത് സഹായമാണ് വേണ്ടത്?"],
    "hi": ["समस्या बताइए", "कौन सा राज्य?", "कौन सा जिला?", "स्थानीय निकाय का नाम क्या है?",
           "कौन सा इलाका?", "सड़क या पास का पहचान स्थल क्या है?", "समस्या कब से है?",
           "क्या किसी को तत्काल खतरा है?", "किस प्रकार की समस्या है?", "क्या सीवेज घरों में आ रहा है?",
           "पानी के कनेक्शन या स्रोत का प्रकार क्या है?", "किस तरह का कचरा है?", "सड़क का नाम क्या है?",
           "क्या यातायात बाधित है?", "कितनी लाइटें प्रभावित हैं?", "आपको क्या मदद चाहिए?"],
}
PATHS = ["common.description", "common.state", "common.district", "common.local_body", "common.locality",
         "common.street_or_landmark", "common.duration", "common.immediate_danger", "details.issue_type",
         "details.sewage_entering_homes", "details.supply_type", "details.waste_type", "details.road_name",
         "details.traffic_obstruction", "details.lights_affected", "details.requested_help"]
MESSAGES = {
    "en": {
        "category": "Which single civic problem would you like to report first?",
        "ready": "Review the draft and destination below. May we store and register this simulated complaint?",
        "danger": "This service does not dispatch emergency assistance. Seek immediate local emergency help if needed.",
        "submitted": "Your simulated complaint is registered. Save the tracking ID and your access token.",
        "cancelled": "This draft has been cancelled.",
    },
    "ta": {
        "category": "முதலில் எந்த ஒரு குடிமைப் பிரச்சினையைப் பதிவு செய்ய விரும்புகிறீர்கள்?",
        "ready": "கீழே உள்ள வரைவு மற்றும் துறையைச் சரிபார்க்கவும். இந்த மாதிரி புகாரைச் சேமித்துப் பதிவு செய்யலாமா?",
        "danger": "இந்த சேவை அவசர உதவியை அனுப்பாது. தேவைப்பட்டால் உடனடியாக உள்ளூர் அவசர உதவியை நாடவும்.",
        "submitted": "உங்கள் மாதிரி புகார் பதிவு செய்யப்பட்டது. கண்காணிப்பு எண்ணையும் அணுகல் குறியீட்டையும் சேமிக்கவும்.",
        "cancelled": "இந்த வரைவு ரத்து செய்யப்பட்டது.",
    },
    "ml": {
        "category": "ആദ്യം ഏത് ഒരു പൊതുസേവന പ്രശ്നം അറിയിക്കാനാണ് ആഗ്രഹിക്കുന്നത്?",
        "ready": "താഴെയുള്ള കരടും വകുപ്പും പരിശോധിക്കുക. ഈ മാതൃക പരാതി സൂക്ഷിച്ച് രജിസ്റ്റർ ചെയ്യാമോ?",
        "danger": "ഈ സേവനം അടിയന്തര സഹായം അയയ്ക്കില്ല. ആവശ്യമെങ്കിൽ ഉടൻ പ്രാദേശിക അടിയന്തര സഹായം തേടുക.",
        "submitted": "നിങ്ങളുടെ മാതൃക പരാതി രജിസ്റ്റർ ചെയ്തു. ട്രാക്കിംഗ് നമ്പറും പ്രവേശന ടോക്കണും സൂക്ഷിക്കുക.",
        "cancelled": "ഈ കരട് റദ്ദാക്കി.",
    },
    "hi": {
        "category": "पहले कौन सी एक नागरिक समस्या दर्ज करना चाहते हैं?",
        "ready": "नीचे मसौदे और विभाग की जाँच करें। क्या इस नमूना शिकायत को सहेजकर दर्ज करें?",
        "danger": "यह सेवा आपातकालीन सहायता नहीं भेजती। ज़रूरत हो तो तुरंत स्थानीय आपातकालीन सहायता लें।",
        "submitted": "आपकी नमूना शिकायत दर्ज हो गई है। ट्रैकिंग नंबर और अपना एक्सेस टोकन सहेजें।",
        "cancelled": "यह मसौदा रद्द कर दिया गया है।",
    },
}


def public_view(session: Session, provider: str) -> dict:
    missing = missing_fields(session.draft)
    messages = MESSAGES[session.language]
    if session.state in {"submitted", "cancelled"}:
        question = messages[session.state]
    elif "category" in missing:
        question = messages["category"]
    elif missing:
        question = LABELS[session.language][PATHS.index(missing[0])]
    else:
        question = messages["ready"]
    return dict(
        id=session.id, language=session.language, revision=session.revision, state=session.state,
        draft=session.draft.model_dump(), route=session.route.model_dump() if session.route else None,
        department=DEPARTMENTS.get(session.draft.category), missing_fields=missing,
        next_question=question, safety_message=messages["danger"] if session.draft.common.immediate_danger else None,
        tracking_id=session.tracking_id, simulated=True, provider=provider,
        expires_at=session.expires_at,
        # Machine-readable summary is canonical; TTS teammate should localize enum labels and read all fields.
        confirmation_summary={"draft": session.draft.model_dump(),
                              "department": DEPARTMENTS.get(session.draft.category), "simulated": True},
    )


def load_turn(store: Store, session_id: str, token: str, expected_revision: int) -> Session:
    session = store.get(session_id, token)
    store.check_editable(session, expected_revision)
    if len(session.turns) >= 40:
        raise HTTPException(422, "Conversation limit reached; use form editing or start a new session")
    return session


async def apply_turn(store: Store, session: Session, request: TurnRequest, provider) -> Session:
    try:
        session = await process_turn(session, request.text, provider)
    except ProviderError as error:
        raise HTTPException(error.status_code, error.detail()) from None
    store.save(session, request.expected_revision)
    return session


async def process_turn(session: Session, text: str, provider) -> Session:
    route = await provider.route(session, text)
    session.route = route
    if route.needs_clarification or route.confidence < 0.75 or route.category.value == "other":
        # Invalidating the category also invalidates readiness of a formerly complete draft.
        session.draft = Draft(common=session.draft.common)
        session.turns.append(TurnRecord(text=text))
    else:
        extracted = await provider.extract(session, text, route.category)
        common = session.draft.common.model_dump()
        details = session.draft.details.copy() if session.draft.category == route.category else {}
        accepted = []
        evidence = {item.field: item for item in extracted.evidence if item.quote in text}
        for group, values in (("common", extracted.common.model_dump()), ("details", extracted.details.model_dump())):
            target = common if group == "common" else details
            for key, value in values.items():
                path = f"{group}.{key}"
                if value is not None and path in evidence:
                    target[key] = value
                    accepted.append(evidence[path])
        session.draft = normalize(Draft(category=route.category, common=common, details=details))
        session.turns.append(TurnRecord(text=text, evidence=accepted))
    session.revision += 1
    session.state = "collecting" if missing_fields(session.draft) else "ready"
    return session
