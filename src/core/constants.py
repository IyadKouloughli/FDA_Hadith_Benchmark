"""Core constants and dynamic symbols for ArabicWordBERT FDA-MLM."""

PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3
MASK_SURFACE_ID = 4
SPACE_ID = 5
MASK_DIAC_ID = 6

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[SPACE]", "[MASK_DIAC]"]

DIAC_NONE = "∅"

# Standard Arabic Diacritics
FATHA = "\u064E"
DAMMA = "\u064F"
KASRA = "\u0650"
SUKUN = "\u0652"
SHADDA = "\u0651"
TANWIN_FATH = "\u064B"
TANWIN_DAMM = "\u064C"
TANWIN_KASR = "\u064D"
SUPERSCRIPT_ALEF = "\u0670"

# Shadda combinations
SHADDA_FATHA = "\u0651\u064E"
SHADDA_DAMMA = "\u0651\u064F"
SHADDA_KASRA = "\u0651\u0650"
SHADDA_TANWIN_FATH = "\u0651\u064B"
SHADDA_TANWIN_DAMM = "\u0651\u064C"
SHADDA_TANWIN_KASR = "\u0651\u064D"

KNOWN_COMBO_SYMBOLS = [
    DIAC_NONE,
    FATHA,
    DAMMA,
    KASRA,
    SUKUN,
    SHADDA,
    TANWIN_FATH,
    TANWIN_DAMM,
    TANWIN_KASR,
    SUPERSCRIPT_ALEF,
    SHADDA_FATHA,
    SHADDA_DAMMA,
    SHADDA_KASRA,
    SHADDA_TANWIN_FATH,
    SHADDA_TANWIN_DAMM,
    SHADDA_TANWIN_KASR,
]

COMBO_NAMES = {
    DIAC_NONE: "none",
    FATHA: "fatha",
    DAMMA: "damma",
    KASRA: "kasra",
    SUKUN: "sukun",
    SHADDA: "shadda",
    TANWIN_FATH: "tanwin_fath",
    TANWIN_DAMM: "tanwin_damm",
    TANWIN_KASR: "tanwin_kasr",
    SUPERSCRIPT_ALEF: "superscript_alef",
    SHADDA_FATHA: "shadda_fatha",
    SHADDA_DAMMA: "shadda_damma",
    SHADDA_KASRA: "shadda_kasra",
    SHADDA_TANWIN_FATH: "shadda_tanwin_fath",
    SHADDA_TANWIN_DAMM: "shadda_tanwin_damm",
    SHADDA_TANWIN_KASR: "shadda_tanwin_kasr",
}

CASE_ENDING_SYMBOLS = {
    FATHA,
    DAMMA,
    KASRA,
    TANWIN_FATH,
    TANWIN_DAMM,
    TANWIN_KASR,
    SUKUN,
    SHADDA_FATHA,
    SHADDA_DAMMA,
    SHADDA_KASRA,
    SHADDA_TANWIN_FATH,
    SHADDA_TANWIN_DAMM,
    SHADDA_TANWIN_KASR,
}
