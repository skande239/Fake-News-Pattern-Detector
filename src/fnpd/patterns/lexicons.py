# Multilingual lexicons for manipulative linguistic patterns.
# Languages: 'en' (English), 'ar' (Arabic)

CATEGORIES = [
    "sensationalism",
    "conspiracy",
    "ad_hominem",
    "false_certainty",
    "clickbait",
    "us_vs_them",
]

# Per-language phrase lexicons (regex-friendly strings)
LEXICONS = {
    "en": {
        "sensationalism": [
            "shocking",
            "jaw[-\s]?dropping",
            "explosive",
            "revealed",
            "exposed",
            "breakthrough",
            "must[-\s]?see",
            "unbelievable",
            "you won'?t believe",
            "goes viral",
            "mind[-\s]?blowing",
        ],
        "conspiracy": [
            "deep state",
            "false flag",
            "globalist[s]?",
            "shadowy elite[s]?",
            "secret cabal",
            "new world order",
            "they don'?t want you to know",
            "cover[-\s]?up",
            "hoax",
            "psy[-\s]?op",
        ],
        "ad_hominem": [
            "idiot",
            "moron",
            "clown",
            "buffoon",
            "shill",
            "traitor",
            "sheeple",
            "libtard",
            "snowflake",
            "thug",
        ],
        "false_certainty": [
            "undeniable fact",
            "proven",
            "guaranteed",
            "no doubt",
            "everyone knows",
            "irrefutable",
            "beyond (any )?doubt",
            "without question",
            "case closed",
        ],
        "clickbait": [
            "you won'?t believe",
            "what happens next",
            "one weird trick",
            "before you [^\s]+",
            "this simple trick",
            "top \\d+",
            "\\d+ (reasons|ways|tricks)",
            "(shocking|amazing) reason why",
        ],
        "us_vs_them": [
            "us vs them",
            "they are coming for",
            "war on",
            "enemy of",
            "real patriots",
            "the elites",
            "mainstream media",
            "people like you",
            "take our country back",
        ],
    },
    "ar": {
        "sensationalism": [
            "كارثي",
            "مروع",
            "صادم",
            "لن تصدق",
            "مذهل",
            "غير مسبوق",
            "فضيحة",
        ],
        "conspiracy": [
            "المؤامرة",
            "الحكومة العميقة",
            "الدولة العميقة",
            "خطة سرية",
            "التعتيم",
            "أجندة خفية",
            "الحقيقة الكاملة",
        ],
        "ad_hominem": [
            "غبي",
            "أحمق",
            "جهلة",
            "خائن",
            "قطيع",
        ],
        "false_certainty": [
            "حقيقة لا تقبل الجدل",
            "مؤكد",
            "لا شك",
            "الجميع يعلم",
            "بدون نقاش",
            "الحقيقة الكاملة",
        ],
        "clickbait": [
            "لن تصدق",
            "شاهد ماذا حدث",
            "أغرب حيلة",
            "قبل أن",
            "أبسط طريقة",
            "أفضل \\d+",
            "\\d+ سبب",
            "\\d+ طريقة",
        ],
        "us_vs_them": [
            "نحن وهم",
            "هم قادمون",
            "حرب على",
            "عدو الشعب",
            "النخب",
            "الإعلام الرئيسي",
            "استعادة بلادنا",
        ],
    },
}

# Explanations for user-friendly output
CATEGORY_EXPLANATIONS = {
    "sensationalism": "Sensational or emotionally charged language intended to provoke excitement or outrage.",
    "conspiracy": "Conspiracy framing suggesting secret plots or powerful hidden groups.",
    "ad_hominem": "Personal attacks or insults directed at individuals or groups.",
    "false_certainty": "Expressions that overstate certainty or claim proof without nuance.",
    "clickbait": "Clickbait patterns designed to bait curiosity or exaggerate outcomes.",
    "us_vs_them": "Polarizing language framing issues as a conflict between in-groups and out-groups.",
}

# Heuristic cue regex patterns (some language-agnostic, some language-specific)
# keys: cue_name -> regex string (raw). Arabic punctuation and digits included.
CUE_REGEX_SPECS = {
    # Language-agnostic
    "excess_exclamations": r"!{2,}|‼+",
    "ellipses": r"\.{3,}|…{1,}",
    "numbers_anywhere": r"\b(?:[0-9\u0660-\u0669][0-9,\u0660-\u0669\u066B\u066C]*)\b",
    "rhetorical_qmarks": r"\?{1,}\s*$|\?!|!\?|؟{1,}$",

    # English-specific
    "all_caps_words_en": r"\b[A-Z]{4,}\b",

    # Arabic-specific numerals/scales and military framing
    "ar_thousand_scale": r"\b(?:\d+|[\u0660-\u0669]+)\s*(ألف|مليون|مليار)\b",
    "ar_military": r"\b(جندي|جنود|احتلال|غزو|قصف|صاروخ|دبابة|معركة)\b",
    "ar_passive_reporting": r"(كشفت تفاصيل|بحسب مصادر|وفقًا لمصادر|أفادت تقارير|حسب زعم)",
}
