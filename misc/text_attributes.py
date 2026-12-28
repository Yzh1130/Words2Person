"""Structured text attribute parser and mutual-exclusivity rules for TAG-PEDES.

Slots parsed (8 total):
  1. upper_color  : color bound to upper-body garment
  2. lower_color  : color bound to lower-body garment
  3. upper_type   : long_sleeve / short_sleeve / sleeveless
  4. lower_type   : long_pants / shorts / skirt
  5. shoe_color   : color bound to footwear
  6. bag          : backpack / hand_shoulder_bag / both_bags / no_bag
  7. hat          : has_hat / no_hat
  8. gender       : male / female

Key guarantees:
  - Colors are bound to specific body parts via local phrase windows (never bag-of-colors).
  - Synonyms (e.g. grey/gray, sneakers/shoes, trousers/pants) are normalized.
  - Similar or ambiguous color pairs (e.g. navy vs black, beige vs white, grey vs black/white)
    are explicitly marked non-mutually-exclusive.
  - "Not mentioned" (None) is NEVER treated as a difference / mutual exclusion.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

SLOT_NAMES: Tuple[str, ...] = (
    "upper_color",
    "lower_color",
    "upper_type",
    "lower_type",
    "shoe_color",
    "bag",
    "hat",
    "gender",
)

COLOR_VALUES: Tuple[str, ...] = (
    "black",
    "white",
    "grey",
    "blue",
    "navy",
    "red",
    "green",
    "yellow",
    "orange",
    "pink",
    "purple",
    "brown",
    "beige",
)

SLOT_VOCAB: Dict[str, Tuple[str, ...]] = {
    "upper_color": COLOR_VALUES,
    "lower_color": COLOR_VALUES,
    "upper_type": ("long_sleeve", "short_sleeve", "sleeveless"),
    "lower_type": ("long_pants", "shorts", "skirt"),
    "shoe_color": COLOR_VALUES,
    "bag": ("backpack", "hand_shoulder_bag", "both_bags", "no_bag"),
    "hat": ("has_hat", "no_hat"),
    "gender": ("male", "female"),
}

# Pairs of colors that are visually similar or ambiguous under aerial/ground lighting
# and therefore MUST NOT be treated as mutually exclusive.
NON_MUTEX_COLOR_PAIRS = frozenset(
    frozenset(pair)
    for pair in [
        ("navy", "black"),
        ("navy", "blue"),
        ("navy", "grey"),
        ("beige", "white"),
        ("beige", "brown"),
        ("beige", "yellow"),
        ("beige", "grey"),
        ("grey", "black"),
        ("grey", "white"),
        ("brown", "black"),
        ("brown", "grey"),
        ("brown", "orange"),
        ("brown", "red"),
        ("pink", "red"),
        ("pink", "purple"),
        ("pink", "white"),
        ("orange", "red"),
        ("orange", "yellow"),
        ("purple", "blue"),
    ]
)

# Non-color slot non-exclusive pairs (beyond identical values).
# Note: "no_bag" and "no_hat" do NOT participate in mutual exclusion because
# absence of mention or visual absence in text does not guarantee absence in images.
NON_MUTEX_OTHER_PAIRS: Dict[str, frozenset] = {
    "upper_type": frozenset(
        frozenset(p) for p in [("sleeveless", "short_sleeve")]
    ),
    "lower_type": frozenset(),
    "bag": frozenset(
        frozenset(p)
        for p in [
            ("both_bags", "backpack"),
            ("both_bags", "hand_shoulder_bag"),
            ("no_bag", "backpack"),
            ("no_bag", "hand_shoulder_bag"),
            ("no_bag", "both_bags"),
        ]
    ),
    "hat": frozenset(
        frozenset(p) for p in [("has_hat", "no_hat")]
    ),
    "gender": frozenset(),
}


def are_values_mutually_exclusive(slot: str, val_a: Optional[str], val_b: Optional[str]) -> bool:
    """Return True iff both values are explicitly present and mutually exclusive."""
    if val_a is None or val_b is None:
        return False
    if val_a == val_b:
        return False
    vocab = SLOT_VOCAB[slot]
    if val_a not in vocab or val_b not in vocab:
        return False
    pair = frozenset((val_a, val_b))
    if slot in ("upper_color", "lower_color", "shoe_color"):
        return pair not in NON_MUTEX_COLOR_PAIRS
    return pair not in NON_MUTEX_OTHER_PAIRS.get(slot, frozenset())


def build_mutex_matrices() -> Dict[str, List[List[int]]]:
    """Return {slot: KxK binary mutual-exclusivity matrix} indexed by SLOT_VOCAB[slot]."""
    mats: Dict[str, List[List[int]]] = {}
    for slot, vocab in SLOT_VOCAB.items():
        k = len(vocab)
        mat = [[0] * k for _ in range(k)]
        for i, vi in enumerate(vocab):
            for j, vj in enumerate(vocab):
                mat[i][j] = 1 if are_values_mutually_exclusive(slot, vi, vj) else 0
        mats[slot] = mat
    return mats


# ---------------------------------------------------------------------------
# Color normalization
# ---------------------------------------------------------------------------

SINGLE_COLOR_MAP: Dict[str, str] = {
    "black": "black",
    "white": "white",
    "gray": "grey",
    "grey": "grey",
    "grayish": "grey",
    "greyish": "grey",
    "silver": "grey",
    "charcoal": "grey",
    "ash": "grey",
    "navy": "navy",
    "blue": "blue",
    "bluish": "blue",
    "cyan": "blue",
    "teal": "blue",
    "turquoise": "blue",
    "azure": "blue",
    "cobalt": "blue",
    "indigo": "navy",
    "red": "red",
    "reddish": "red",
    "maroon": "red",
    "burgundy": "red",
    "crimson": "red",
    "scarlet": "red",
    "wine": "red",
    "green": "green",
    "greenish": "green",
    "olive": "green",
    "lime": "green",
    "emerald": "green",
    "mint": "green",
    "yellow": "yellow",
    "yellowish": "yellow",
    "gold": "yellow",
    "golden": "yellow",
    "mustard": "yellow",
    "orange": "orange",
    "coral": "orange",
    "peach": "orange",
    "pink": "pink",
    "pinkish": "pink",
    "magenta": "pink",
    "rose": "pink",
    "fuchsia": "pink",
    "purple": "purple",
    "purplish": "purple",
    "violet": "purple",
    "lavender": "purple",
    "lilac": "purple",
    "plum": "purple",
    "brown": "brown",
    "brownish": "brown",
    "chocolate": "brown",
    "chestnut": "brown",
    "coffee": "brown",
    "camel": "brown",
    "tan": "brown",
    "beige": "beige",
    "khaki": "beige",
    "cream": "beige",
    "ivory": "beige",
    "off-white": "beige",
    "sand": "beige",
}

MULTI_WORD_COLOR_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    (r"\bdark[\s-]+blue\b", "navy"),
    (r"\bnavy[\s-]+blue\b", "navy"),
    (r"\blight[\s-]+blue\b", "blue"),
    (r"\bsky[\s-]+blue\b", "blue"),
    (r"\broyal[\s-]+blue\b", "blue"),
    (r"\bdark[\s-]+gr[ae]y\b", "grey"),
    (r"\blight[\s-]+gr[ae]y\b", "grey"),
    (r"\bdark[\s-]+green\b", "green"),
    (r"\blight[\s-]+green\b", "green"),
    (r"\barmy[\s-]+green\b", "green"),
    (r"\bolive[\s-]+green\b", "green"),
    (r"\bdark[\s-]+red\b", "red"),
    (r"\bbright[\s-]+red\b", "red"),
    (r"\bdark[\s-]+brown\b", "brown"),
    (r"\blight[\s-]+brown\b", "brown"),
    (r"\bdark[\s-]+purple\b", "purple"),
    (r"\blight[\s-]+purple\b", "purple"),
    (r"\blight[\s-]+pink\b", "pink"),
    (r"\bhot[\s-]+pink\b", "pink"),
    (r"\bbright[\s-]+yellow\b", "yellow"),
    (r"\blight[\s-]+yellow\b", "yellow"),
    (r"\boff[\s-]+white\b", "off-white"),
    (r"\bdark[\s-]+colored\b", "dark_colored"),
    (r"\blight[\s-]+colored\b", "light_colored"),
    (r"\bmulti[\s-]+colored\b", "multicolor"),
    (r"\bmulticolored\b", "multicolor"),
    (r"\bmulti[\s-]+color\b", "multicolor"),
)

# Normalize multi-word garment & accessory phrases into single underscored tokens
# so token-window color binding is exact and unambiguous.
PHRASE_NORMALIZATIONS: Tuple[Tuple[str, str], ...] = (
    # Sleeve descriptors
    (r"\blong[\s-]+sleeved\b", "long_sleeved"),
    (r"\blong[\s-]+sleeve\b", "long_sleeved"),
    (r"\bshort[\s-]+sleeved\b", "short_sleeved"),
    (r"\bshort[\s-]+sleeve\b", "short_sleeved"),
    (r"\bhalf[\s-]+sleeved\b", "short_sleeved"),
    (r"\bhalf[\s-]+sleeve\b", "short_sleeved"),
    (r"\brolled[\s-]+up\s+sleeves\b", "rolled_sleeves"),
    # Upper garments
    (r"\bt[\s-]+shirts?\b", "tshirt"),
    (r"\btshirts?\b", "tshirt"),
    (r"\bpolo\s+shirts?\b", "polo_shirt"),
    (r"\btank\s+tops?\b", "tank_top"),
    (r"\bdown\s+jackets?\b", "down_jacket"),
    (r"\bsuit\s+jackets?\b", "suit_jacket"),
    (r"\bdenim\s+jackets?\b", "denim_jacket"),
    (r"\bleather\s+jackets?\b", "leather_jacket"),
    (r"\btrack\s+jackets?\b", "track_jacket"),
    (r"\btrench\s+coats?\b", "trench_coat"),
    (r"\bupper\s+garments?\b", "upper_garment"),
    (r"\bupper\s+clothes\b", "upper_clothes"),
    (r"\bupper\s+clothing\b", "upper_clothes"),
    (r"\bupper\s+body\s+clothing\b", "upper_clothes"),
    (r"\bhooded\s+tops?\b", "hoodie"),
    (r"\bhooded\s+jackets?\b", "hooded_jacket"),
    (r"\bhooded\s+sweatshirts?\b", "hoodie"),
    # Lower garments
    (r"\bshort\s+pants\b", "short_pants"),
    (r"\bcapri\s+pants\b", "capri_pants"),
    (r"\bcargo\s+pants\b", "cargo_pants"),
    (r"\btrack\s+pants\b", "track_pants"),
    (r"\bsweat\s+pants\b", "sweatpants"),
    (r"\blong\s+pants\b", "long_pants_tok"),
    (r"\bdenim\s+jeans\b", "jeans"),
    (r"\bdenim\s+shorts\b", "denim_shorts"),
    (r"\bjean\s+shorts\b", "denim_shorts"),
    (r"\blower\s+clothes\b", "lower_clothes"),
    (r"\blower\s+clothing\b", "lower_clothes"),
    (r"\blower\s+garments?\b", "lower_garment"),
    (r"\bmini\s+skirts?\b", "miniskirt"),
    (r"\bmaxi\s+dress(?:es)?\b", "dress_noun"),
    (r"\bsundress(?:es)?\b", "dress_noun"),
    # Footwear
    (r"\bsport\s+shoes\b", "sport_shoes"),
    (r"\bsports\s+shoes\b", "sport_shoes"),
    (r"\bathletic\s+shoes\b", "sport_shoes"),
    (r"\brunning\s+shoes\b", "sport_shoes"),
    (r"\bleather\s+shoes\b", "leather_shoes"),
    (r"\bcasual\s+shoes\b", "casual_shoes"),
    (r"\bcanvas\s+shoes\b", "canvas_shoes"),
    (r"\bflip[\s-]+flops\b", "sandals"),
    (r"\bhigh\s+heels\b", "heels"),
    # Bags & Hats
    (r"\bschool\s+bags?\b", "schoolbag"),
    (r"\bbook\s+bags?\b", "bookbag"),
    (r"\bhand\s+bags?\b", "handbag"),
    (r"\bshoulder\s+bags?\b", "shoulder_bag"),
    (r"\bcross[\s-]+body\s+bags?\b", "crossbody_bag"),
    (r"\bmessenger\s+bags?\b", "messenger_bag"),
    (r"\btote\s+bags?\b", "tote_bag"),
    (r"\bsling\s+bags?\b", "sling_bag"),
    (r"\bwaist\s+bags?\b", "waist_bag"),
    (r"\bfanny\s+packs?\b", "fanny_pack"),
    (r"\bshopping\s+bags?\b", "shopping_bag"),
    (r"\bplastic\s+bags?\b", "plastic_bag"),
    (r"\bduffel\s+bags?\b", "duffel_bag"),
    (r"\bgym\s+bags?\b", "gym_bag"),
    (r"\bnormal\s+bags?\b", "normal_bag"),
    (r"\bbaseball\s+caps?\b", "baseball_cap"),
    (r"\bbucket\s+hats?\b", "bucket_hat"),
    (r"\bsun\s+hats?\b", "sun_hat"),
    (r"\bface\s+masks?\b", "face_mask"),
    # Structural helpers
    (r"\bpaired\s+with\b", "paired_with"),
)

UPPER_HEAD_NOUNS = frozenset(
    {
        "tshirt",
        "tee",
        "polo_shirt",
        "polo",
        "shirt",
        "shirts",
        "top",
        "tops",
        "blouse",
        "blouses",
        "jacket",
        "jackets",
        "down_jacket",
        "suit_jacket",
        "denim_jacket",
        "leather_jacket",
        "track_jacket",
        "hooded_jacket",
        "coat",
        "coats",
        "overcoat",
        "trench_coat",
        "windbreaker",
        "parka",
        "hoodie",
        "hoodies",
        "sweater",
        "sweaters",
        "sweatshirt",
        "sweatshirts",
        "cardigan",
        "blazer",
        "pullover",
        "fleece",
        "vest",
        "vests",
        "tank_top",
        "camisole",
        "jersey",
        "upper_garment",
        "upper_clothes",
        "outerwear",
    }
)

LOWER_HEAD_NOUNS = frozenset(
    {
        "pants",
        "long_pants_tok",
        "capri_pants",
        "cargo_pants",
        "track_pants",
        "trousers",
        "jeans",
        "leggings",
        "sweatpants",
        "joggers",
        "slacks",
        "chinos",
        "khakis",
        "shorts",
        "short_pants",
        "denim_shorts",
        "skirt",
        "skirts",
        "miniskirt",
        "bottoms",
        "lower_clothes",
        "lower_garment",
    }
)

SHOE_HEAD_NOUNS = frozenset(
    {
        "shoe",
        "shoes",
        "sport_shoes",
        "leather_shoes",
        "casual_shoes",
        "canvas_shoes",
        "sneaker",
        "sneakers",
        "boot",
        "boots",
        "sandal",
        "sandals",
        "loafer",
        "loafers",
        "slipper",
        "slippers",
        "heels",
        "footwear",
        "trainers",
    }
)

DRESS_HEAD_NOUNS = frozenset({"dress", "dresses", "dress_noun"})

NON_GARMENT_BARRIER_NOUNS = frozenset(
    {
        "hair",
        "beard",
        "hat",
        "hats",
        "cap",
        "caps",
        "baseball_cap",
        "bucket_hat",
        "sun_hat",
        "beanie",
        "helmet",
        "backpack",
        "backpacks",
        "rucksack",
        "schoolbag",
        "bag",
        "bags",
        "handbag",
        "shoulder_bag",
        "crossbody_bag",
        "messenger_bag",
        "tote_bag",
        "tote",
        "purse",
        "sling_bag",
        "waist_bag",
        "fanny_pack",
        "shopping_bag",
        "plastic_bag",
        "duffel_bag",
        "gym_bag",
        "normal_bag",
        "strap",
        "straps",
        "belt",
        "umbrella",
        "phone",
        "box",
        "suitcase",
        "bicycle",
        "bike",
        "wheel",
        "glasses",
        "sunglasses",
        "face_mask",
        "mask",
        "scarf",
        "logo",
        "stripe",
        "stripes",
        "accents",
        "sole",
        "soles",
        "pocket",
        "sleeves",
        "sleeve",
        "collar",
        "object",
        "item",
        "items",
        "wall",
        "floor",
        "ground",
        "background",
        "street",
        "road",
        "paving",
        "building",
        "surface",
        "car",
    }
)

CLAUSE_BOUNDARY_TOKENS = frozenset(
    {
        ",",
        ".",
        ";",
        ":",
        "!",
        "?",
        "(",
        ")",
        "with",
        "paired_with",
        "wearing",
        "wears",
        "wore",
        "dressed",
        "attired",
        "clad",
        "sporting",
        "donning",
        "carrying",
        "carries",
        "holding",
        "holds",
        "has",
        "have",
        "having",
        "is",
        "are",
        "was",
        "were",
        "in",
        "on",
        "over",
        "under",
        "beneath",
        "while",
        "featuring",
        "including",
        "against",
        "from",
        "into",
        "to",
        "of",
        "that",
        "which",
        "who",
        "also",
        "additionally",
        "embellished",
        "adorned",
        "stepping",
    }
)

IMPLICIT_SHORT_SLEEVE_NOUNS = frozenset({"tshirt", "tee", "polo_shirt", "polo"})
IMPLICIT_LONG_SLEEVE_NOUNS = frozenset(
    {
        "jacket",
        "jackets",
        "down_jacket",
        "suit_jacket",
        "denim_jacket",
        "leather_jacket",
        "track_jacket",
        "hooded_jacket",
        "coat",
        "coats",
        "overcoat",
        "trench_coat",
        "windbreaker",
        "parka",
        "hoodie",
        "hoodies",
        "sweater",
        "sweaters",
        "sweatshirt",
        "sweatshirts",
        "cardigan",
        "blazer",
        "pullover",
        "fleece",
    }
)
IMPLICIT_SLEEVELESS_NOUNS = frozenset({"tank_top", "camisole"})

LONG_PANTS_NOUNS = frozenset(
    {
        "pants",
        "long_pants_tok",
        "cargo_pants",
        "track_pants",
        "trousers",
        "jeans",
        "leggings",
        "sweatpants",
        "joggers",
        "slacks",
        "chinos",
        "khakis",
    }
)
SHORTS_NOUNS = frozenset({"shorts", "short_pants", "denim_shorts"})
SKIRT_NOUNS = frozenset({"skirt", "skirts", "miniskirt"})

# Whole-image refusal / template-leak captions (must return all slots = None).
# Carefully avoids matching partial-attribute disclaimers such as
# "footwear is not visible so I cannot provide a description of that".
REFUSAL_CAPTION_RX = re.compile(
    r"(?:"
    r"\b(?:cannot|can't|unable\s+to)\s+provide\s+(?:a|any)\s+"
    r"(?:detailed\s+|comprehensive\s+|full\s+|accurate\s+)?description\s+"
    r"(?:in\s+the\s+requested\s+style|as\s+requested|consistent\s+with|"
    r"of\s+(?:this|the)\s+(?:image|person|individual|photo|picture|scene))\b"
    r"|\b(?:cannot|can't|unable\s+to)\s+describe\s+(?:this|the)\s+"
    r"(?:image|person|individual|photo|picture|scene)\b"
    r"|\b(?:cannot|can't|unable\s+to)\s+assist\s+with\s+(?:this|that)\b"
    r"|\b(?:sorry|apologize)\b[^.]{0,60}\b(?:cannot|can't|unable\s+to)\s+"
    r"(?:describe|provide|identify|assist|see|analyze)\b"
    r"|\bas\s+an\s+ai\b"
    r"|\bif\s+you\s+have\s+(?:another|a\s+clearer|any\s+other)\s+(?:image|photo|picture)\b"
    r"|\[mention\s+any\s+visible"
    r"|\bno\s+person\s+(?:is\s+|appears\s+to\s+be\s+)?visible\b"
    r"|\btoo\s+(?:blurry|dark|low[\s-]+resolution|unclear)\s+to\s+"
    r"(?:describe|identify)\s+(?:the\s+|a\s+)?(?:person|individual|image|subject)\b"
    r"|\b(?:cannot|can't)\s+(?:see|identify|recognize)\s+(?:the\s+|a\s+)?"
    r"(?:person|individual|subject)\s+clearly\s+enough\s+to\s+describe\b"
    r")"
)

# Outer layer described only with generic/unclear clothing wording
OUTER_UNCLEAR_CLOTHING_RX = re.compile(
    r"\b(?:dark|dark_colored|light|light_colored|patterned|striped|plaid|multicolor|"
    r"colorful|heavy|winter|layered|outer|casual|formal|indistinct)\s+"
    r"(?:clothing|clothes|outfit|attire|garment|garments|wear|outerwear)\b"
    r"|\b(?:outerwear|outer\s+(?:layer|garment|clothing))\b"
)

# Clause splitters that terminate negation scope and start a new positive/independent clause
_CLAUSE_PUNCT_RX = re.compile(r"[.;!?()]+")
_COMMA_NEW_CLAUSE_RX = re.compile(
    r",\s+(?=(?:and|but|while|although|whereas|however|wearing|wears|carrying|carries|"
    r"holding|holds|has|have|having|with|who|which|he|she|they|the|there|his|her|their|it)\b)"
)
_COORD_VP_SPLIT_RX = re.compile(
    r"\s+(?=(?:and\s+(?:is|are|was|were|appears?|seems?|wears?|wearing|carries|carrying|"
    r"holds?|holding|has|have|having|with\s+(?:a|an)\b|there\s+(?:is|are)\b)|"
    r"but\s+(?:is|are|appears?|seems?|wears?|wearing|carries|carrying|holds?|holding|has|have|with)\b|"
    r"(?:is|are|was|were)\s+(?:wearing|carrying|holding|dressed|attired|clad|sporting)\b|"
    r"(?:wears|carries|holds)\s+(?:a|an)\b|"
    r"while\s+(?:wearing|carrying|holding)\b|"
    r"whereas\b|however\b))"
)

_NEG_TRIGGER_RX = re.compile(
    r"\b(?:no|not|without|neither|none|never|lacks?|lacking|absent)\b"
)
_NEG_CONTRAST_END_RX = re.compile(r"\b(?:except|other\s+than|besides|apart\s+from)\b")
_META_NO_MENTION_RX = re.compile(
    r"\bno\s+mention\s+of\b[^,.;!?]*"
)
_UNCERTAIN_ACCESSORY_RX = re.compile(
    r"\b(?:unclear|not\s+clear|cannot\s+tell|can't\s+tell|hard\s+to\s+tell|"
    r"difficult\s+to\s+(?:tell|determine|see|discern)|"
    r"unable\s+to\s+(?:tell|determine|see|discern)|"
    r"impossible\s+to\s+(?:tell|determine)|"
    r"whether|if\s+(?:there\s+is|he|she|they|the\s+person))\b"
)

HAS_HAT_RX = re.compile(
    r"\b(hat|hats|cap|caps|baseball_cap|bucket_hat|sun_hat|beanie|helmet|beret|fedora|visor|headwear|headgear)\b"
)
NEG_HAT_NOUN_RX = re.compile(
    r"\b(hat|hats|cap|caps|baseball_cap|bucket_hat|sun_hat|beanie|helmet|beret|fedora|visor|headwear|headgear)\b"
)

BACKPACK_RX = re.compile(r"\b(backpack|backpacks|rucksack|knapsack|schoolbag|bookbag)\b")
EXPLICIT_OTHER_BAG_RX = re.compile(
    r"\b(handbag|shoulder_bag|crossbody_bag|crossbody|messenger_bag|tote_bag|tote|"
    r"satchel|purse|clutch|sling_bag|briefcase|duffel_bag|gym_bag|"
    r"shopping_bag|plastic_bag|waist_bag|fanny_pack|normal_bag)\b"
)
GENERIC_BAG_RX = re.compile(r"\bbags?\b")
NEG_BAG_NOUN_RX = re.compile(
    r"\b(bag|bags|backpack|backpacks|rucksack|knapsack|schoolbag|bookbag|"
    r"handbag|shoulder_bag|crossbody_bag|messenger_bag|tote_bag|purse|belongings)\b"
)
ANAPHORIC_THE_BAG_RX = re.compile(r"\bthe\s+(?:same\s+)?bags?\b")
HOLDING_OR_CARRYING_BAG_RX = re.compile(
    r"\b(?:carrying|carries|holding|holds|has|have|wearing|wears|with|slung|toting|"
    r"include|includes)\s+"
    r"(?!the\s+(?:same\s+)?bags?\b)"
    r"(?:(?:a|an|one|another|second|small|large|medium|big|little|tiny|oversized|"
    r"black|white|red|blue|brown|grey|gray|green|yellow|pink|purple|orange|beige|navy|"
    r"dark|light|dark_colored|light_colored|bright|colorful|patterned|striped|plaid|"
    r"plastic|shopping|paper|cloth|fabric|canvas|leather|nylon|woven|mesh|reusable|"
    r"handheld|hand-held|shoulder|side|crossbody|tote|messenger|duffel|gym|drawstring|"
    r"[a-z]+(?:-[a-z]+)?)\s+){0,4}bags?\b"
)
ALT_BAG_OR_BACKPACK_RX = re.compile(
    r"\b(?:backpack|backpacks)\b[^,.;]{0,30}\bor\b[^,.;]{0,35}"
    r"\b(?:bags?|handbag|shoulder_bag|crossbody_bag|messenger_bag|tote_bag|tote|purse|sling_bag)\b"
    r"|\b(?:bags?|handbag|shoulder_bag|crossbody_bag|messenger_bag|tote_bag|tote|purse|sling_bag)\b"
    r"[^,.;]{0,35}\bor\b[^,.;]{0,30}\b(?:backpack|backpacks)\b"
)
POST_NOT_VISIBLE_HAT_RX = re.compile(
    r"\b(?:hat|hats|cap|caps|headwear|headgear)\b[^,.;]{0,15}\b(?:is|are)\s+not\s+"
    r"(?:visible|clear|clearly\s+visible|discernible)\b"
)
POST_NOT_VISIBLE_BAG_RX = re.compile(
    r"\b(?:bag|bags|backpack|backpacks|handbag|shoulder_bag|messenger_bag|tote_bag)\b"
    r"[^,.;]{0,15}\b(?:is|are)\s+not\s+(?:visible|clear|clearly\s+visible|discernible)\b"
)

MALE_RX = re.compile(r"\b(male|man|boy|gentleman|he|his|him)\b")
FEMALE_RX = re.compile(r"\b(female|woman|girl|lady|she|her|hers)\b")
UNCERTAIN_GENDER_RX = re.compile(
    r"\b(?:"
    r"(?:possibly|probably|maybe|perhaps|likely|potentially|presumably)\s+"
    r"(?:a\s+|an\s+)?(?:young\s+|older\s+|adult\s+|elderly\s+)?(?:male|female|man|woman|boy|girl|gentleman|lady)"
    r"|(?:might|could|may)\s+be\s+(?:a\s+|an\s+)?(?:young\s+|older\s+|adult\s+|elderly\s+)?"
    r"(?:male|female|man|woman|boy|girl|gentleman|lady)"
    r"|(?:gender|sex)\s+(?:is\s+|appears\s+(?:to\s+be\s+)?)?"
    r"(?:unclear|unknown|indeterminate|ambiguous|uncertain|not\s+(?:clear|visible|discernible|determinable|identifiable))"
    r"|(?:unclear|unknown|indeterminate|ambiguous|uncertain)\s+(?:gender|sex)"
    r"|(?:cannot|can't|unable\s+to|hard\s+to|difficult\s+to)\s+(?:determine|tell|identify|discern)\s+"
    r"(?:the\s+|their\s+)?(?:gender|sex|whether\s+[^,.;]{0,30}(?:male|female|man|woman))"
    r")\b"
)

NON_COLOR_MODIFIER_STOP = frozenset(
    {
        "dark",
        "light",
        "dark_colored",
        "light_colored",
        "multicolor",
        "colorful",
        "striped",
        "plaid",
        "patterned",
        "camouflage",
        "camo",
        "floral",
        "checkered",
        "printed",
    }
)


_COMPILED_COLOR_REPLACEMENTS = tuple(
    (re.compile(pat), repl) for pat, repl in MULTI_WORD_COLOR_REPLACEMENTS
)
_COMPILED_PHRASE_NORMALIZATIONS = tuple(
    (re.compile(pat), repl) for pat, repl in PHRASE_NORMALIZATIONS
)
_TOKEN_RX = re.compile(r"[a-z0-9_]+(?:-[a-z0-9_]+)?|[.,;:!?()]")


def _normalize_text(caption: str) -> str:
    text = caption.lower()
    for rx, repl in _COMPILED_COLOR_REPLACEMENTS:
        text = rx.sub(repl, text)
    for rx, repl in _COMPILED_PHRASE_NORMALIZATIONS:
        text = rx.sub(repl, text)
    return text


def _tokenize(norm_text: str) -> List[str]:
    # Keep punctuation tokens as explicit phrase boundaries
    return _TOKEN_RX.findall(norm_text)


def _extract_left_modifiers(tokens: Sequence[str], head_idx: int, max_window: int = 6) -> List[str]:
    """Collect pre-modifiers strictly to the left of ``head_idx`` within the same NP."""
    mods: List[str] = []
    start = max(0, head_idx - max_window)
    for j in range(head_idx - 1, start - 1, -1):
        tok = tokens[j]
        if tok in CLAUSE_BOUNDARY_TOKENS:
            break
        if (
            tok in UPPER_HEAD_NOUNS
            or tok in LOWER_HEAD_NOUNS
            or tok in SHOE_HEAD_NOUNS
            or tok in DRESS_HEAD_NOUNS
            or tok in NON_GARMENT_BARRIER_NOUNS
        ):
            break
        if tok in ("and", "or"):
            # Allow "blue and white striped top" ONLY when the token before "and" is a color
            if j > start and tokens[j - 1] in SINGLE_COLOR_MAP:
                mods.append(tok)
                continue
            break
        mods.append(tok)
    mods.reverse()
    return mods


def _extract_color_from_modifiers(mods: Sequence[str]) -> Tuple[Optional[str], bool]:
    """Return ``(normalized_color_or_None, is_multi_or_ambiguous)`` from NP modifiers."""
    if any(m in ("multicolor", "colorful", "camouflage", "camo") for m in mods):
        return None, True
    colors_found: List[str] = []
    for m in mods:
        if m in SINGLE_COLOR_MAP:
            c = SINGLE_COLOR_MAP[m]
            if c not in colors_found:
                colors_found.append(c)
        elif "-" in m:
            parts = [SINGLE_COLOR_MAP[p] for p in m.split("-") if p in SINGLE_COLOR_MAP]
            for c in parts:
                if c not in colors_found:
                    colors_found.append(c)
    if len(colors_found) == 1:
        return colors_found[0], False
    if len(colors_found) > 1:
        return None, True
    return None, False


def _is_negated_before(tokens: Sequence[str], idx: int) -> bool:
    left = tokens[max(0, idx - 4):idx]
    return any(t in ("no", "not", "without") for t in left)


def _resolve_color_candidates(candidates: Sequence[Tuple[Optional[str], bool]]) -> Optional[str]:
    """Resolve color mentions for a single body part conservatively.

    If a body part has conflicting explicit colors (e.g. 'grey jacket over yellow shirt')
    or only multi-color mentions, return None to preserve high precision.
    """
    explicit = [c for c, is_multi in candidates if c is not None and not is_multi]
    if not explicit:
        return None
    unique = list(dict.fromkeys(explicit))
    if len(unique) == 1:
        return unique[0]
    # If all detected colors are non-mutually-exclusive (e.g. navy and blue), pick first;
    # otherwise conflicting colors (e.g. grey jacket over yellow shirt) -> None.
    first = unique[0]
    if all(not are_values_mutually_exclusive("upper_color", first, other) for other in unique[1:]):
        return first
    return None


def _split_clauses(norm: str) -> List[str]:
    """Split normalized text into negation-bounded clauses."""
    clauses: List[str] = []
    for sent in _CLAUSE_PUNCT_RX.split(norm):
        sent = sent.strip()
        if not sent:
            continue
        for comma_part in _COMMA_NEW_CLAUSE_RX.split(sent):
            comma_part = comma_part.strip()
            if not comma_part:
                continue
            for vp_part in _COORD_VP_SPLIT_RX.split(comma_part):
                vp_part = vp_part.strip()
                if vp_part:
                    clauses.append(vp_part)
    return clauses


def _partition_negation_scope(clause: str) -> Tuple[str, str]:
    """Split a single clause into ``(positive_text, negated_text)``.

    Negation applies strictly from the negation trigger to the end of this clause
    (or until an explicit contrast marker like 'except'/'other than').
    """
    cleaned = _META_NO_MENTION_RX.sub(" ", clause)
    m_neg = _NEG_TRIGGER_RX.search(cleaned)
    if m_neg is None:
        return cleaned, ""
    before = cleaned[: m_neg.start()]
    after = cleaned[m_neg.start() :]
    m_contrast = _NEG_CONTRAST_END_RX.search(after)
    if m_contrast is not None:
        neg_part = after[: m_contrast.start()]
        pos_part = before + " " + after[m_contrast.end() :]
    else:
        neg_part = after
        pos_part = before
    return pos_part.strip(), neg_part.strip()


def _parse_hat_and_bag(norm: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse hat and bag slots with strict clause-level negation scoping."""
    has_pos_hat = False
    has_explicit_no_hat = False
    has_uncertain_hat = False

    has_backpack = False
    has_explicit_other_bag = False
    has_generic_bag_pos = False
    has_holding_carrying_bag_pos = False
    has_alt_only_bag_backpack = False
    has_explicit_no_bag = False
    has_uncertain_bag = False

    for sent in _CLAUSE_PUNCT_RX.split(norm):
        sent = sent.strip()
        if not sent:
            continue
        # Sentence-level uncertainty ("unclear whether ... is wearing a hat or carrying a bag")
        # must remain intact so VP splitting cannot detach the uncertainty frame.
        if _UNCERTAIN_ACCESSORY_RX.search(sent):
            if HAS_HAT_RX.search(sent):
                has_uncertain_hat = True
            if BACKPACK_RX.search(sent) or EXPLICIT_OTHER_BAG_RX.search(sent) or GENERIC_BAG_RX.search(sent):
                has_uncertain_bag = True
            continue

        clauses: List[str] = []
        for comma_part in _COMMA_NEW_CLAUSE_RX.split(sent):
            comma_part = comma_part.strip()
            if not comma_part:
                continue
            for vp_part in _COORD_VP_SPLIT_RX.split(comma_part):
                vp_part = vp_part.strip()
                if vp_part:
                    clauses.append(vp_part)

        for clause in clauses:
            # Handle post-nominal "hat/bag is not visible" as uncertain
            clause_work = clause
            if POST_NOT_VISIBLE_HAT_RX.search(clause_work):
                has_uncertain_hat = True
                clause_work = POST_NOT_VISIBLE_HAT_RX.sub(" ", clause_work)
            if POST_NOT_VISIBLE_BAG_RX.search(clause_work):
                has_uncertain_bag = True
                clause_work = POST_NOT_VISIBLE_BAG_RX.sub(" ", clause_work)

            pos_part, neg_part = _partition_negation_scope(clause_work)

            # Hat
            if neg_part and NEG_HAT_NOUN_RX.search(neg_part):
                has_explicit_no_hat = True
            if pos_part and HAS_HAT_RX.search(pos_part):
                has_pos_hat = True

            # Bag
            if neg_part and NEG_BAG_NOUN_RX.search(neg_part):
                has_explicit_no_bag = True
            if pos_part:
                if ALT_BAG_OR_BACKPACK_RX.search(pos_part):
                    # Uncertain single item ("a messenger bag or a small backpack"): not both_bags
                    has_alt_only_bag_backpack = True
                    continue
                bp_in_clause = bool(BACKPACK_RX.search(pos_part))
                other_in_clause = bool(EXPLICIT_OTHER_BAG_RX.search(pos_part))
                gen_in_clause = bool(GENERIC_BAG_RX.search(pos_part))
                if bp_in_clause:
                    has_backpack = True
                if other_in_clause:
                    has_explicit_other_bag = True
                if gen_in_clause:
                    has_generic_bag_pos = True
                    scrubbed = ANAPHORIC_THE_BAG_RX.sub(" ", pos_part)
                    if HOLDING_OR_CARRYING_BAG_RX.search(scrubbed):
                        has_holding_carrying_bag_pos = True

    # Resolve hat
    hat: Optional[str] = None
    if has_pos_hat and not has_explicit_no_hat:
        hat = "has_hat"
    elif has_explicit_no_hat and not has_pos_hat and not has_uncertain_hat:
        hat = "no_hat"

    # Resolve bag
    bag: Optional[str] = None
    second_bag_present = has_explicit_other_bag or (
        has_backpack and has_holding_carrying_bag_pos
    )
    if has_backpack and second_bag_present:
        bag = "both_bags"
    elif has_backpack:
        bag = "backpack"
    elif has_explicit_other_bag:
        bag = "hand_shoulder_bag"
    elif has_generic_bag_pos or has_alt_only_bag_backpack:
        # Generic bag/bags without an explicit bag type (including "bag on shoulder/back")
        # must resolve directly to None and must not fall through to no_bag.
        bag = None
    elif has_explicit_no_bag and not has_uncertain_bag:
        bag = "no_bag"

    return hat, bag


def _is_inner_layer_upper(tokens: Sequence[str], idx: int) -> bool:
    """Return True if the upper-garment token at ``idx`` is explicitly described as an inner layer."""
    n = len(tokens)
    # 1. Trailing marker in same clause: "... shirt underneath" / "... shirt beneath" / "... shirt under it/the/a"
    for j in range(idx + 1, min(n, idx + 5)):
        tok = tokens[j]
        if tok in (",", ".", ";", "!", "?", "and", "paired_with"):
            break
        if tok in ("underneath", "beneath"):
            return True
        if tok == "under" and j + 1 < n and tokens[j + 1] in ("it", "the", "a", "an", "his", "her", "their"):
            return True
    # 2. Preceding "over" introducing this NP in the same sentence: "dark jacket over a white shirt"
    for j in range(idx - 1, max(-1, idx - 6), -1):
        tok = tokens[j]
        if tok in (",", ".", ";", "!", "?"):
            break
        if tok == "over":
            # Confirm an outer upper garment or outer clothing word exists earlier in the same sentence
            left_span = tokens[max(0, j - 8) : j]
            if any(
                t in UPPER_HEAD_NOUNS
                or t in ("clothing", "clothes", "outfit", "attire", "garment", "garments", "outerwear")
                for t in left_span
            ):
                return True
            break
    return False


def parse_caption_attributes(caption: str) -> Dict[str, Optional[str]]:
    """Parse 8 structured attribute slots from a single English pedestrian caption."""
    norm = _normalize_text(caption)
    if REFUSAL_CAPTION_RX.search(norm):
        return {slot: None for slot in SLOT_NAMES}

    tokens = _tokenize(norm)

    upper_colors: List[Tuple[Optional[str], bool]] = []
    outer_upper_colors: List[Tuple[Optional[str], bool]] = []
    inner_upper_colors: List[Tuple[Optional[str], bool]] = []
    lower_colors: List[Tuple[Optional[str], bool]] = []
    shoe_colors: List[Tuple[Optional[str], bool]] = []
    dress_colors: List[Tuple[Optional[str], bool]] = []

    upper_types_explicit: List[str] = []
    upper_types_implicit: List[str] = []
    lower_types: List[str] = []
    has_dress_noun = False
    has_vest_noun = False
    has_other_upper_noun = False

    for idx, tok in enumerate(tokens):
        if _is_negated_before(tokens, idx):
            continue

        # Dress as a noun (never verb 'dressed')
        if tok in DRESS_HEAD_NOUNS:
            # Guard against "dress shoes" / "dress shirt" / "dress pants"
            next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            if next_tok in SHOE_HEAD_NOUNS or next_tok in UPPER_HEAD_NOUNS or next_tok in LOWER_HEAD_NOUNS:
                continue
            has_dress_noun = True
            mods = _extract_left_modifiers(tokens, idx)
            dress_colors.append(_extract_color_from_modifiers(mods))
            lower_types.append("skirt")
            if "sleeveless" in mods:
                upper_types_explicit.append("sleeveless")
            elif "short_sleeved" in mods:
                upper_types_explicit.append("short_sleeve")
            elif "long_sleeved" in mods:
                upper_types_explicit.append("long_sleeve")
            continue

        if tok in UPPER_HEAD_NOUNS:
            mods = _extract_left_modifiers(tokens, idx)
            col_cand = _extract_color_from_modifiers(mods)
            upper_colors.append(col_cand)
            if _is_inner_layer_upper(tokens, idx):
                inner_upper_colors.append(col_cand)
            else:
                outer_upper_colors.append(col_cand)
            if tok in ("vest", "vests"):
                has_vest_noun = True
            else:
                has_other_upper_noun = True
            if "long_sleeved" in mods:
                upper_types_explicit.append("long_sleeve")
            elif "short_sleeved" in mods:
                upper_types_explicit.append("short_sleeve")
            elif "sleeveless" in mods:
                upper_types_explicit.append("sleeveless")
            else:
                if tok in IMPLICIT_SLEEVELESS_NOUNS:
                    upper_types_implicit.append("sleeveless")
                elif tok in IMPLICIT_SHORT_SLEEVE_NOUNS:
                    upper_types_implicit.append("short_sleeve")
                elif tok in IMPLICIT_LONG_SLEEVE_NOUNS:
                    upper_types_implicit.append("long_sleeve")
            continue

        if tok in LOWER_HEAD_NOUNS:
            mods = _extract_left_modifiers(tokens, idx)
            lower_colors.append(_extract_color_from_modifiers(mods))
            if tok in SKIRT_NOUNS:
                lower_types.append("skirt")
            elif tok in SHORTS_NOUNS:
                lower_types.append("shorts")
            elif tok == "capri_pants":
                # Capri pants are mid-length; adding both candidates lets the conflict
                # resolution rule produce None even for "shorts or capri pants".
                lower_types.extend(("shorts", "long_pants"))
            elif tok in LONG_PANTS_NOUNS:
                if "short" in mods:
                    lower_types.append("shorts")
                else:
                    lower_types.append("long_pants")
            elif tok in ("lower_clothes", "lower_garment", "bottoms"):
                if "short" in mods:
                    lower_types.append("shorts")
                elif "long" in mods:
                    lower_types.append("long_pants")
            continue

        if tok in SHOE_HEAD_NOUNS:
            mods = _extract_left_modifiers(tokens, idx)
            shoe_colors.append(_extract_color_from_modifiers(mods))
            continue

    # Resolve upper_color: when an outer garment/clothing has unclear color,
    # NEVER promote an inner-layer garment's color (e.g. "dark clothing with a white shirt underneath").
    outer_explicit_colors = [c for c, is_multi in outer_upper_colors if c is not None and not is_multi]
    outer_has_unclear = (
        (len(outer_upper_colors) > 0 and len(outer_explicit_colors) == 0)
        or (len(outer_upper_colors) == 0 and bool(OUTER_UNCLEAR_CLOTHING_RX.search(norm)))
    )
    if inner_upper_colors and outer_has_unclear:
        upper_color = None
    else:
        upper_color = _resolve_color_candidates(upper_colors)

    lower_color = _resolve_color_candidates(lower_colors)
    shoe_color = _resolve_color_candidates(shoe_colors)
    if has_dress_noun:
        d_col = _resolve_color_candidates(dress_colors)
        if upper_color is None and not upper_colors:
            upper_color = d_col
        if lower_color is None and not lower_colors:
            lower_color = d_col

    # Resolve upper_type: when a vest is worn over an upper garment, leave sleeve length None
    vest_over_upper = has_vest_noun and (
        has_other_upper_noun
        or bool(re.search(r"\bvests?\s+over\b|\bover\s+(?:it|their|his|her)\b", norm))
    )
    upper_type: Optional[str] = None
    if vest_over_upper:
        upper_type = None
    elif upper_types_explicit:
        uniq = list(dict.fromkeys(upper_types_explicit))
        upper_type = uniq[0] if len(uniq) == 1 else None
    elif upper_types_implicit:
        uniq = list(dict.fromkeys(upper_types_implicit))
        if len(uniq) == 1:
            upper_type = uniq[0]
        elif set(uniq) == {"long_sleeve", "short_sleeve"} and "over" in tokens:
            # e.g. "wearing a jacket over a t-shirt" -> outerwear is long_sleeve
            upper_type = "long_sleeve"
        else:
            upper_type = None

    # Resolve lower_type
    lower_type: Optional[str] = None
    if lower_types:
        uniq = list(dict.fromkeys(lower_types))
        lower_type = uniq[0] if len(uniq) == 1 else None

    # Resolve hat and bag with clause-scoped negation
    hat, bag = _parse_hat_and_bag(norm)

    # Resolve gender (uncertain/hedged gender -> None)
    gender: Optional[str] = None
    if not UNCERTAIN_GENDER_RX.search(norm):
        has_male = bool(MALE_RX.search(norm))
        has_female = bool(FEMALE_RX.search(norm))
        if has_male and not has_female:
            gender = "male"
        elif has_female and not has_male:
            gender = "female"

    return {
        "upper_color": upper_color,
        "lower_color": lower_color,
        "upper_type": upper_type,
        "lower_type": lower_type,
        "shoe_color": shoe_color,
        "bag": bag,
        "hat": hat,
        "gender": gender,
    }


def encode_attributes_to_indices(attrs: Dict[str, Optional[str]]) -> Dict[str, int]:
    """Encode parsed slot values to integer indices (-1 for not mentioned)."""
    out: Dict[str, int] = {}
    for slot in SLOT_NAMES:
        val = attrs.get(slot)
        if val is None:
            out[slot] = -1
        else:
            out[slot] = SLOT_VOCAB[slot].index(val)
    return out
