from .schemas import Advice, Pair, PlanDay


def pair(en, ta):
    return Pair(en=en, ta=ta)


CAUTION = pair(
    "This is a possible cause, not a confirmed diagnosis. Similar symptoms can come from pests, water stress or nutrient problems. Do not choose or mix pesticides from this result; confirm the crop, disease and current product label with a local agricultural officer. Recovery in seven days is not guaranteed.",
    "இது சாத்தியமான காரணம்; உறுதிப்படுத்தப்பட்ட நோயறிதல் அல்ல. பூச்சி, நீர்ப்பற்றாக்குறை அல்லது ஊட்டச்சத்துக் குறைபாடும் இதே அறிகுறிகளை ஏற்படுத்தலாம். இந்த முடிவை மட்டும் வைத்து பூச்சிக்கொல்லியைத் தேர்வு செய்யவோ கலக்கவோ வேண்டாம். உள்ளூர் வேளாண் அலுவலருடன் பயிர், நோய், தற்போதைய மருந்து லேபிளை உறுதி செய்யுங்கள். ஏழு நாட்களில் குணமாகும் உத்தரவாதம் இல்லை.")

EXPERT = pair("Contact your local agricultural officer or KVK with clear photos, crop age and recent irrigation/spray history.",
    "தெளிவான படங்கள், பயிரின் வயது, அண்மைய பாசனம் மற்றும் தெளிப்பு விவரங்களுடன் உள்ளூர் வேளாண் அலுவலர் அல்லது வேளாண் அறிவியல் நிலையத்தை அணுகுங்கள்.")

REVIEW = pair("Compare fresh symptoms with your first photos. Record new spots and the number of newly affected plants; share any worsening with your adviser.",
    "புதிய அறிகுறிகளை முதல் நாள் படங்களுடன் ஒப்பிடுங்கள். புதிய புள்ளிகளையும் புதிதாகப் பாதித்த செடிகளின் எண்ணிக்கையையும் பதிவு செய்து, பாதிப்பு அதிகரித்தால் ஆலோசகரிடம் தெரிவியுங்கள்.")

TITLES = [pair("Observe & record", "கவனித்துப் பதிவு செய்யுங்கள்"),
    pair("Take a careful first step", "கவனமாக முதல் நடவடிக்கை எடுங்கள்"),
    pair("Check nearby plants", "அருகிலுள்ள செடிகளைப் பாருங்கள்"),
    pair("Review growing conditions", "வளரும் சூழலை ஆய்வு செய்யுங்கள்"),
    pair("Review progress", "முன்னேற்றத்தை மதிப்பிடுங்கள்"),
    pair("Recheck new growth", "புதிய வளர்ச்சியை மீண்டும் பாருங்கள்"),
    pair("Compare & decide next steps", "ஒப்பிட்டு அடுத்த நடவடிக்கையை முடிவு செய்யுங்கள்")]


def make_advice(kb, condition, selection, uncertain=False, urgent=False, out_of_scope=False, reason=None, crop="auto", candidates=None, vision=None):
    specific = condition is not None and not uncertain
    status = "possible_match" if specific else "out_of_scope" if out_of_scope else "needs_more_information"
    if specific:
        title = pair("Possible: " + condition["name"]["en"], "சாத்தியம்: " + condition["name"]["ta"])
        summary = pair("The supplied information is consistent with this condition in the reference collection. Check the distinguishing signs below before acting.",
            "நீங்கள் அளித்த தகவல்கள் மேற்கோள் தொகுப்பில் உள்ள இந்த நோயுடன் ஒத்திருக்கின்றன. நடவடிக்கை எடுக்கும் முன் கீழே உள்ள முக்கிய அறிகுறிகளைச் சரிபாருங்கள்.")
        check = Pair(**condition["check"])
        questions = []
    else:
        title = pair("More information is needed", "மேலும் தகவல் தேவை")
        summary = pair("I cannot reliably identify the cause from these inputs. Follow the observation plan and get a local assessment before disease-specific treatment.",
            "இந்தத் தகவல்களைக் கொண்டு காரணத்தை நம்பகமாக அடையாளம் காண முடியவில்லை. நோய்க்கான குறிப்பிட்ட சிகிச்சைக்கு முன் கண்காணிப்புத் திட்டத்தைப் பின்பற்றி உள்ளூர் ஆய்வு பெறுங்கள்.")
        check = pair("Send one sharp photo of the whole plant and one of each side of an affected leaf. Describe the colour, shape and spread of symptoms.",
            "முழுச் செடியின் தெளிவான படத்தையும் பாதித்த இலையின் இருபக்கப் படங்களையும் அனுப்புங்கள். அறிகுறிகளின் நிறம், வடிவம், பரவல் குறித்து கூறுங்கள்.")
        questions = [pair("Which crop is affected, and how old is it?", "எந்தப் பயிர் பாதித்துள்ளது? அதன் வயது என்ன?"),
            pair("When did this start, and are neighbouring plants affected?", "இது எப்போது தொடங்கியது? அருகிலுள்ள செடிகளும் பாதித்துள்ளனவா?"),
            pair("What changed in watering, weather or spraying recently?", "அண்மையில் பாசனம், வானிலை அல்லது தெளிப்பில் என்ன மாற்றம் ஏற்பட்டது?")]
        if reason == "crop_conflict":
            questions.insert(0, pair("The selected crop conflicts with the text or image screening. Confirm the crop before continuing.",
                "தேர்ந்தெடுத்த பயிருக்கும் உரை அல்லது பட ஆய்வுக்கும் முரண்பாடு உள்ளது. தொடரும் முன் பயிரை உறுதி செய்யுங்கள்."))
    if not specific:
        if crop in kb.crops:
            questions[0] = pair("How old is the crop, and which parts are affected?",
                "பயிரின் வயது என்ன? எந்தப் பகுதிகள் பாதித்துள்ளன?")
        messages = {
            "not_leaf": pair("This photo does not show a clear crop leaf", "இந்தப் படத்தில் தெளிவான பயிர் இலை தெரியவில்லை"),
            "unclear": pair("The leaf photo is too unclear", "இலைப் படம் தெளிவாக இல்லை"),
            "low_evidence": pair("The photo does not distinguish a disease reliably", "படத்திலிருந்து நோயை நம்பகமாக வேறுபடுத்த முடியவில்லை"),
            "crop_conflict": pair("Confirm the crop: the inputs disagree", "உள்ளீடுகள் முரண்படுகின்றன; பயிரை உறுதி செய்யுங்கள்"),
            "image_text_conflict": pair("The photo and described symptoms disagree", "படமும் கூறிய அறிகுறிகளும் முரண்படுகின்றன"),
            "crop_not_in_image_model": pair("Photo diagnosis is not supported for this crop yet", "இந்தப் பயிருக்குப் பட நோயறிதல் இன்னும் ஆதரிக்கப்படவில்லை"),
            "unsupported_crop": pair("The pictured crop is outside the care collection", "படத்தில் உள்ள பயிர் பராமரிப்புத் தொகுப்பில் இல்லை"),
            "healthy_or_out_of_distribution": pair("No disease signs or non-leaf image", "நோய் அறிகுறி இல்லை அல்லது பயிர் இலைப் படம் அல்ல"),
        }
        if reason in messages:
            title = messages[reason]
            if reason == "crop_not_in_image_model":
                summary = pair("Describe the symptoms in Tamil or English to use the crop's text guidance. The image model covers tomato, potato, maize and bell pepper.",
                    "இந்தப் பயிருக்கான உரை வழிகாட்டலைப் பெற அறிகுறிகளைத் தமிழில் அல்லது ஆங்கிலத்தில் கூறுங்கள். பட மாதிரி தக்காளி, உருளைக்கிழங்கு, மக்காச்சோளம் மற்றும் குடைமிளகாயை ஆதரிக்கிறது.")
        elif reason == "outside_guidance":
            label = (vision or {}).get("predicted_label", {})
            title = pair("Possible image finding: " + label.get("en", "unknown"),
                "படத்தில் சாத்தியமான பாதிப்பு: " + label.get("ta", "தெரியவில்லை"))
            summary = pair("The image model suggests a condition with no source-backed care record in this app. Seek confirmation; a disease-specific treatment plan cannot be supplied.",
                "பட மாதிரி சுட்டும் பாதிப்புக்கான ஆதாரமுள்ள பராமரிப்புப் பதிவு இந்தச் செயலியில் இல்லை. நிபுணரிடம் உறுதி செய்யுங்கள்; குறிப்பிட்ட சிகிச்சைத் திட்டத்தை வழங்க முடியாது.")
        elif reason == "no_visible_disease":
            status = "no_visible_disease"
            title = pair("No clear disease signs in this leaf photo", "இந்த இலைப் படத்தில் தெளிவான நோய் அறிகுறி தெரியவில்லை")
            summary = pair("The classifier favours an apparently healthy leaf. One photo cannot establish whole-plant health; report wilting, pests or other changes separately.",
                "பட மாதிரி வெளிப்படையான நோயற்ற இலையாகக் கருதுகிறது. ஒரு படம் முழுச் செடியின் நலத்தை உறுதி செய்யாது; வாடல், பூச்சி அல்லது பிற மாற்றங்களைத் தனியாகக் கூறுங்கள்.")
            check = pair("Inspect the whole plant, leaf undersides and new growth. Keep a baseline photo.",
                "முழுச் செடி, இலையின் கீழ்ப்பக்கம் மற்றும் புதிய வளர்ச்சியைப் பாருங்கள். ஒப்பீட்டுக்காக ஒரு படத்தை வைத்திருங்கள்.")
            questions = []
        elif not reason and candidates and not out_of_scope:
            status = "differential"
            title = pair("Several causes match; check the distinguishing signs", "பல காரணங்கள் பொருந்துகின்றன; வேறுபடுத்தும் அறிகுறிகளைப் பாருங்கள்")
            checks = [kb.conditions[r["condition_id"]]["check"] for r in candidates[:2]]
            check = pair(" ".join(c["en"] for c in checks), " ".join(c["ta"] for c in checks))
        elif out_of_scope:
            title = pair("Crop information is needed", "பயிர் பற்றிய தகவல் தேவை")
    urgency = pair("If symptoms spread quickly, whole plants wilt or many plants are affected, contact an agricultural officer today; do not wait for Day 7.",
        "அறிகுறிகள் வேகமாகப் பரவினால், முழுச் செடி வாடினால் அல்லது பல செடிகள் பாதித்தால் இன்றே வேளாண் அலுவலரை அணுகுங்கள்; ஏழாம் நாள் வரை காத்திருக்க வேண்டாம்.")
    if urgent:
        urgency = pair("Seek agricultural help today. Rapid spread or a potentially serious wilt/blight needs prompt assessment. The seven-day plan does not delay this visit.",
            "இன்றே வேளாண் உதவி பெறுங்கள். வேகமான பரவல் அல்லது தீவிரமான வாடல், கருகல் இருக்கக்கூடும் என்பதால் உடனடி ஆய்வு தேவை. ஏழுநாள் திட்டத்திற்காக இந்த ஆய்வைத் தாமதிக்க வேண்டாம்.")
    day1 = pair("Mark a few affected plants and photograph the same leaves for comparison. Note crop age, onset, irrigation and recent sprays.",
        "பாதித்த சில செடிகளைக் குறியிட்டு ஒப்பிடுவதற்காக அதே இலைகளைப் படம் எடுங்கள். பயிரின் வயது, பாதிப்பு தொடங்கிய நாள், பாசனம், அண்மைய தெளிப்புகளைப் பதிவு செய்யுங்கள்.")
    if urgent:
        day1 = pair(EXPERT.en + " " + day1.en, EXPERT.ta + " " + day1.ta)
    actions = [day1, EXPERT,
        pair("Look at nearby plants without moving diseased material between them. Record whether new plants show similar signs.",
            "நோயுற்ற பொருட்களைச் செடிகளுக்கு இடையில் எடுத்துச் செல்லாமல் அருகிலுள்ள செடிகளைப் பாருங்கள். புதிய செடிகளில் இதே அறிகுறிகள் உள்ளனவா பதிவு செய்யுங்கள்."),
        pair("Record soil moisture, rainfall and recent fertiliser use. Ask an adviser before changing irrigation or fertiliser; rice and upland crops need different care.",
            "மண் ஈரம், மழை, அண்மைய உரப் பயன்பாட்டைப் பதிவு செய்யுங்கள். பாசனம் அல்லது உரத்தை மாற்றும் முன் ஆலோசனை பெறுங்கள்; நெல்லுக்கும் பிற பயிர்களுக்கும் பராமரிப்பு வேறுபடும்."),
        REVIEW,
        pair("Check new leaves and nearby plants again. If fresh symptoms increase or plants wilt, get prompt local help.",
            "புதிய இலைகளையும் அருகிலுள்ள செடிகளையும் மீண்டும் பாருங்கள். புதிய அறிகுறிகள் அதிகரித்தால் அல்லது செடிகள் வாடினால் உடனே உள்ளூர் உதவி பெறுங்கள்."),
        pair("Compare with Day 1 and show your record to an adviser. Persistent or worsening symptoms need reassessment; continue any professionally prescribed plan only as directed.",
            "முதல் நாளுடன் ஒப்பிட்டு உங்கள் பதிவை ஆலோசகரிடம் காட்டுங்கள். நீடிக்கும் அல்லது அதிகரிக்கும் அறிகுறிகளுக்கு மீண்டும் ஆய்வு தேவை; நிபுணர் வழங்கிய திட்டத்தை அவர் கூறியபடியே தொடருங்கள்.")]
    source_ids = [[] for _ in range(7)]
    if specific:
        site = condition["monitoring"]["site"]
        context = condition["monitoring"]["context"]
        actions[0] = pair(
            "Mark a few plants and take baseline photos of " + site["en"] + ". Record when this started.",
            "சில செடிகளைக் குறியிட்டு முதல் நாள் படங்களை எடுங்கள். கவனிக்க வேண்டியவை: " + site["ta"] + ". பாதிப்பு தொடங்கிய நாளைப் பதிவு செய்யுங்கள்.")
        if urgent:
            actions[0] = pair(EXPERT.en + " " + actions[0].en, EXPERT.ta + " " + actions[0].ta)
        actions[2] = pair("Inspect nearby plants for " + site["en"] + ". Count newly affected plants without moving diseased material.",
            "அருகிலுள்ள செடிகளில் கவனிக்க வேண்டியவை: " + site["ta"] + ". நோயுற்ற பொருட்களை இடமாற்றாமல் புதிதாகப் பாதித்த செடிகளை எண்ணுங்கள்.")
        actions[3] = pair("Record " + context["en"] + ". Discuss these observations before changing irrigation or fertiliser.",
            "பதிவு செய்ய வேண்டியவை: " + context["ta"] + ". பாசனம் அல்லது உரத்தை மாற்றும் முன் இந்தக் குறிப்புகளுடன் ஆலோசனை பெறுங்கள்.")
        actions[4] = pair("Repeat the first photos of " + site["en"] + ". Compare new lesions and the number of affected plants.",
            "மீண்டும் படம் எடுக்க வேண்டியவை: " + site["ta"] + ". புதிய புள்ளிகளையும் பாதித்த செடிகளின் எண்ணிக்கையையும் முதல் நாளுடன் ஒப்பிடுங்கள்.")
        actions[5] = pair("Recheck " + site["en"] + " and fresh growth. Seek prompt help if symptoms spread or plants wilt.",
            "மீண்டும் கவனிக்க வேண்டியவை: " + site["ta"] + " மற்றும் புதிய வளர்ச்சி. அறிகுறிகள் பரவினால் அல்லது செடிகள் வாடினால் உடனே உதவி பெறுங்கள்.")
        actions[6] = pair("Share this week's photos and counts with your adviser to confirm or revise " + condition["name"]["en"] + ". Follow their next steps; do not assume recovery.",
            "இந்த வாரப் படங்கள் மற்றும் எண்ணிக்கைகளை ஆலோசகரிடம் காட்டி " + condition["name"]["ta"] + " என்ற சாத்தியத்தை உறுதி செய்யவோ மாற்றவோ கேளுங்கள். அவர் கூறும் அடுத்த நடவடிக்கைகளைப் பின்பற்றுங்கள்; குணமடைந்ததாகக் கருத வேண்டாம்.")
        by_id = {a["id"]: a for a in condition["actions"]}
        a = by_id[selection.day2_action_id]
        actions[1] = Pair(**a["text"]); source_ids[1] = a["source_ids"]
        if selection.day5_action_id in by_id:
            a = by_id[selection.day5_action_id]
            actions[4] = Pair(**a["text"]); source_ids[4] = a["source_ids"]
        elif selection.day5_action_id == "contact_expert":
            actions[4] = EXPERT
    if status == "no_visible_disease":
        actions[0] = pair("Keep a dated photo of the whole plant and both leaf surfaces as a baseline.",
            "முழுச் செடி மற்றும் இலையின் இருபக்கப் படங்களைத் தேதியுடன் ஒப்பீட்டுக்காக வைத்திருங்கள்.")
        actions[1] = pair("Check soil moisture and normal crop needs; do not start disease treatment from this photo.",
            "மண் ஈரம் மற்றும் பயிரின் வழக்கமான தேவைகளைப் பாருங்கள்; இந்தப் படத்தைக் கொண்டு நோய்ச் சிகிச்சையைத் தொடங்க வேண்டாம்.")
        actions[2] = pair("Look at nearby plants and record any new changes.",
            "அருகிலுள்ள செடிகளைப் பார்த்து புதிய மாற்றங்களைப் பதிவு செய்யுங்கள்.")
    plan = [PlanDay(day=i+1, title=TITLES[i], action=a, source_ids=source_ids[i],
        basis="source_adapted" if source_ids[i] else "monitoring_protocol") for i, a in enumerate(actions)]
    return Advice(status=status,
        title=title, summary=summary, check=check, caution=CAUTION, urgency=urgency, questions=questions, plan=plan)


def narration(advice, warnings, alternatives=None, has_sources=False):
    parts = ["உழவன் ஏர். பயிர் பராமரிப்பு அறிக்கை.", advice.title.ta, advice.summary.ta,
             advice.check.ta, advice.caution.ta, advice.urgency.ta]
    parts += [w["ta"] for w in warnings]
    if alternatives:
        parts.append("மேலும் ஆய்வு செய்ய வேண்டிய சாத்தியமான காரணங்கள்; இவை உறுதிப்படுத்தப்பட்ட நோய்கள் அல்ல.")
        parts += [a["ta"] for a in alternatives]
    parts += [q.ta for q in advice.questions]
    parts.append("அடுத்த ஏழு நாட்களுக்கான பராமரிப்பு மற்றும் கண்காணிப்புத் திட்டம்.")
    for d in advice.plan:
        parts += [f"நாள் {('ஒன்று', 'இரண்டு', 'மூன்று', 'நான்கு', 'ஐந்து', 'ஆறு', 'ஏழு')[d.day-1]}.", d.title.ta, d.action.ta]
    parts.append("இந்த நாட்காட்டி செயலியின் கண்காணிப்புத் திட்டம்; ஏழு நாட்களில் குணமாகும் சிகிச்சை உத்தரவாதம் அல்ல.")
    if has_sources:
        parts.append("இந்த அறிக்கையில் பயன்படுத்திய வேளாண் ஆதாரங்களின் இணைப்புகளைத் திரையில் பார்க்கலாம்.")
    return "\n".join(parts)
