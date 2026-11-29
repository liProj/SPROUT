"""Fixed, a-priori text knowledge (written before any result was looked at; never edited per
support set, shot or seed).

CLASS_PROMPTS  several symptom descriptions per class, per dataset (the counterpart of LUCID's
               structured symptom knowledge, but used through the frozen text tower).
SYMPTOM_BANK   a dataset-agnostic bank of leaf appearance / symptom phrases; it spans the
               "symptom subspace" that image features are projected onto.
"""
T = "a photo of {}."

CLASS_PROMPTS = {
    "neem": {
        "Healthy Leaf": ["a uniformly green healthy leaf with no spots or holes",
                         "a healthy green leaf with an intact surface",
                         "a clean dark green leaf without any disease symptoms"],
        "Powdery Mildew": ["a leaf covered with white powdery spots",
                           "a leaf with powdery mildew, a white dusty fungal coating",
                           "a leaf with small pale specks scattered over its surface"],
        "Shot Hole Leaf": ["a leaf with small holes and missing tissue",
                           "a leaf with shot hole disease, round holes in the blade",
                           "a damaged leaf with perforations and ragged missing parts"],
        "Yellow Leaf": ["a yellow, chlorotic leaf",
                        "a leaf that has turned yellowish green",
                        "a pale yellow leaf with loss of green colour"],
    },
    "tulsi": {
        "Downy Mildew": ["a leaf with downy mildew, pale yellow patches and greyish mould",
                         "a leaf with diffuse yellowing between the veins and fuzzy grey growth",
                         "a leaf with blotchy yellow-green discolouration from mildew"],
        "Healthy": ["a uniformly green healthy leaf with no spots",
                    "a healthy green leaf with an intact surface",
                    "a clean green leaf without any disease symptoms"],
        "Web Blight": ["a leaf with web blight, brown dead blotches and shrivelled tissue",
                       "a leaf with large brown necrotic areas and a scorched, curled edge",
                       "a wilted leaf with dark brown blighted patches"],
        "Yellow Spot": ["a green leaf with distinct yellow spots",
                        "a leaf with small round yellow spots on a green blade",
                        "a leaf speckled with yellow dots"],
    },
    "jujube": {
        "Anthracnose": ["a leaf with anthracnose, dark brown sunken lesions",
                        "a leaf with irregular dark necrotic spots",
                        "a browning leaf with dead tissue patches"],
        "Healthy": ["a uniformly green healthy leaf with no spots",
                    "a healthy glossy green leaf with an intact surface",
                    "a clean green leaf without any disease symptoms"],
        "Insect Damage": ["a leaf with holes chewed by insects",
                          "a leaf with insect feeding damage and missing tissue",
                          "a leaf with winding leaf miner trails"],
        "Powdery Mildew": ["a leaf covered with white powdery spots",
                           "a leaf with powdery mildew, a white dusty fungal coating",
                           "a leaf with whitish grey powder on its surface"],
        "Yellow Leaf": ["a yellow, chlorotic leaf",
                        "a leaf that has turned yellowish",
                        "a dull yellow-brown discoloured leaf"],
    },
}

# species that the article does not use but that ship in the same two deposits; their prompts
# reuse the phrasing above (same symptom -> same three sentences) so nothing is tuned per species
_H = CLASS_PROMPTS["neem"]["Healthy Leaf"]
_SH = CLASS_PROMPTS["neem"]["Shot Hole Leaf"]
_Y = CLASS_PROMPTS["neem"]["Yellow Leaf"]
_WB = CLASS_PROMPTS["tulsi"]["Web Blight"]
_BS = ["a leaf with bacterial spot, small dark brown spots",
       "a leaf with scattered dark angular spots with yellow halos",
       "a leaf dotted with small black-brown lesions"]
CLASS_PROMPTS.update({
    "camphor": {"Bacterial Spot": _BS, "Healthy Leaf": _H, "Shot Hole": _SH},
    "sojina": {"Bacterial Spot": _BS, "Healthy Leaf": _H, "Yellow Leaf": _Y},
    "haritaki": {"Bacterial Spot": _BS, "Healthy Leaf": _H, "Shot Hole": _SH},
    "kalanchoe": {"Healthy": _H, "Web Blight": _WB, "Yellow": _Y,
                  "Yellow Blight": ["a yellow leaf with brown dead blotches",
                                    "a yellowing leaf with dark blighted patches",
                                    "a chlorotic leaf with scorched necrotic areas"]},
    "neem2": {"Healthy": _H, "Spot": _BS, "Web Blight": _WB, "Yellow": _Y},
})

# class-name-only prompts (ablation: no symptom knowledge)
def name_prompts(species, classes):
    return [[f"a photo of a {species} leaf: {c.lower()}."] for c in classes]


_COLOUR = ["dark green", "bright green", "light green", "yellowish green", "yellow", "pale yellow",
           "brown", "reddish brown", "dark brown", "black", "grey", "white", "purple", "orange"]
_LESION = ["small round spots", "large irregular blotches", "tiny specks", "ring-shaped spots",
           "angular spots bounded by veins", "spots with a yellow halo", "sunken lesions",
           "water-soaked patches", "dead necrotic tissue", "scorched margins", "a burnt tip",
           "streaks along the veins", "a mosaic of light and dark green", "mottled discolouration",
           "yellowing between the veins", "uniform yellowing", "blotchy yellow patches"]
_SURFACE = ["a white powdery coating", "greyish fuzzy mould", "a dusty surface", "a sooty black film",
            "rust-coloured pustules", "raised blisters", "a wrinkled surface", "a glossy smooth surface",
            "a matte smooth surface", "fine webbing", "sticky residue", "scabby rough patches"]
_SHAPE = ["small holes", "large holes", "many round perforations", "chewed edges", "torn edges",
          "missing pieces", "a curled margin", "a rolled blade", "a shrivelled blade", "a wilted blade",
          "a distorted shape", "an intact outline", "winding tunnels", "a ragged outline"]

SYMPTOM_BANK = ([f"a {c} leaf" for c in _COLOUR]
                + [f"a leaf with {c} spots" for c in _COLOUR]
                + [f"a leaf with {x}" for x in _LESION + _SURFACE + _SHAPE]
                + ["a healthy leaf", "a diseased leaf", "a damaged leaf", "a leaf with no symptoms",
                   "a leaf with fungal disease", "a leaf with insect damage", "a dying leaf",
                   "a fresh leaf", "an old leaf", "a nutrient-deficient leaf"])


def class_prompts(ds, classes):
    return [[T.format(p) for p in CLASS_PROMPTS[ds][c]] for c in classes]


def bank():
    return [T.format(p) for p in SYMPTOM_BANK]
