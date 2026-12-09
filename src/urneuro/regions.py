"""Plain-language notes on the 34 Desikan–Killiany cortical regions (interface content only; no computation).

Used by the Cortical Thickness page's Regions tab and surface map. Each entry: (lobe, where it is, what it is
involved in). Lobes follow FreeSurfer's strict lobe grouping (mri_annotation2label --lobesStrict): cingulate and
insula are kept apart from the four lobes, and paracentral counts as frontal. Functions are simplified summaries
for orientation, not a complete account.
"""

from __future__ import annotations

DK_REGIONS: dict[str, tuple[str, str, str]] = {
    "bankssts": ("Temporal", "Banks of the superior temporal sulcus",
                 "Hearing speech and voices; seeing biological motion; social perception"),
    "caudalanteriorcingulate": ("Cingulate", "Middle of the cingulate gyrus, above the corpus callosum",
                                "Monitoring errors and conflict; attention and motor control"),
    "caudalmiddlefrontal": ("Frontal", "Back part of the middle frontal gyrus, in front of the motor strip",
                            "Eye movements (frontal eye fields); attention; working memory"),
    "cuneus": ("Occipital", "Inner (medial) surface of the occipital lobe, above the calcarine sulcus",
               "Early vision (lower visual field)"),
    "entorhinal": ("Temporal", "Front of the parahippocampal gyrus, beside the hippocampus",
                   "Gateway between the hippocampus and the rest of cortex; memory; often involved in mesial temporal epilepsy"),
    "fusiform": ("Temporal", "Underside of the temporal and occipital lobes",
                 "Recognising faces, written words and objects"),
    "inferiorparietal": ("Parietal", "Lower outer parietal lobe, behind the supramarginal gyrus (includes the angular gyrus)",
                         "Language, reading and number; attention; combining senses"),
    "inferiortemporal": ("Temporal", "Lowest gyrus on the outer temporal surface",
                         "Object recognition; knowledge of meaning"),
    "isthmuscingulate": ("Cingulate", "Narrow back end of the cingulate, curving under the back of the corpus callosum",
                         "Memory; part of the default mode network"),
    "lateraloccipital": ("Occipital", "Outer surface of the occipital lobe", "Seeing shapes and objects"),
    "lateralorbitofrontal": ("Frontal", "Underside of the frontal lobe, outer part",
                             "Reward, decisions and controlling emotion"),
    "lingual": ("Occipital", "Inner occipital surface, below the calcarine sulcus",
                "Vision (upper visual field); colour and word form"),
    "medialorbitofrontal": ("Frontal", "Underside of the frontal lobe, inner part (gyrus rectus)",
                            "Valuing outcomes; reward; emotion"),
    "middletemporal": ("Temporal", "Middle gyrus of the outer temporal surface",
                       "Understanding language; knowledge of meaning; seeing motion (back part)"),
    "parahippocampal": ("Temporal", "Parahippocampal gyrus, behind the entorhinal cortex",
                        "Memory for places and scenes"),
    "paracentral": ("Frontal", "Inner surface where the motor and sensory strips meet at the top",
                    "Movement and sensation of the leg and foot"),
    "parsopercularis": ("Frontal", "Back part of the inferior frontal gyrus (part of Broca's area)",
                        "Producing speech; planning articulation"),
    "parsorbitalis": ("Frontal", "Front, lower part of the inferior frontal gyrus", "Meaning in language"),
    "parstriangularis": ("Frontal", "Middle part of the inferior frontal gyrus (part of Broca's area)",
                         "Language: choosing and combining words"),
    "pericalcarine": ("Occipital", "Banks of the calcarine sulcus", "Primary visual cortex (V1)"),
    "postcentral": ("Parietal", "Postcentral gyrus, just behind the central sulcus",
                    "Primary touch and body-position cortex"),
    "posteriorcingulate": ("Cingulate", "Back half of the cingulate gyrus above the corpus callosum",
                           "Attention, memory and self-related thinking; default mode network"),
    "precentral": ("Frontal", "Precentral gyrus, just in front of the central sulcus", "Primary motor cortex"),
    "precuneus": ("Parietal", "Inner surface of the parietal lobe",
                  "Imagery, memory retrieval and self-related thinking; default mode network"),
    "rostralanteriorcingulate": ("Cingulate", "Front of the cingulate, around the front of the corpus callosum",
                                 "Emotion and its regulation"),
    "rostralmiddlefrontal": ("Frontal", "Front part of the middle frontal gyrus (dorsolateral prefrontal cortex)",
                             "Working memory, planning and control"),
    "superiorfrontal": ("Frontal", "Superior frontal gyrus, including its inner surface",
                        "Planning movement (supplementary motor area); cognitive control"),
    "superiorparietal": ("Parietal", "Upper parietal lobe", "Spatial attention; reaching and guiding movement by sight"),
    "superiortemporal": ("Temporal", "Top gyrus of the outer temporal surface",
                         "Hearing and understanding speech (its back part on the left includes Wernicke's area)"),
    "supramarginal": ("Parietal", "Supramarginal gyrus, around the end of the lateral fissure",
                      "Speech sounds; touch; using tools"),
    "frontalpole": ("Frontal", "Very front tip of the frontal lobe", "Abstract reasoning and long-range planning"),
    "temporalpole": ("Temporal", "Front tip of the temporal lobe",
                     "Knowledge of people and concepts; social and emotional meaning; often involved in temporal lobe epilepsy"),
    "transversetemporal": ("Temporal", "Heschl's gyrus, on top of the temporal lobe inside the lateral fissure",
                           "Primary auditory cortex"),
    "insula": ("Insula", "Hidden inside the lateral fissure, under the frontal and temporal lobes",
               "Body-state awareness, taste, emotion and autonomic control; insular seizures can mimic temporal lobe seizures"),
}

THICKNESS_NOTE = (
    "Thickness varies a lot between healthy regions, so compare a region with itself (left vs right, or across "
    "people), not with other regions. In FreeSurfer, the temporal pole, entorhinal cortex and insula usually come "
    "out among the thickest, and the visual regions around the calcarine sulcus (pericalcarine, cuneus, lingual) "
    "among the thinnest. The temporal pole and entorhinal cortex sit near the skull base, where surfaces are least "
    "reliable: check them on slices before trusting their values."
)

LOBE_ORDER = ["Frontal", "Parietal", "Occipital", "Temporal", "Cingulate", "Insula"]
LOBES: dict[str, list[str]] = {lobe: sorted(r for r, v in DK_REGIONS.items() if v[0] == lobe) for lobe in LOBE_ORDER}

# One-letter lobe tags for pickers, e.g. "superiorfrontal (F)". Typing the letter in brackets filters a picker by lobe.
LOBE_LETTER = {"Frontal": "F", "Parietal": "P", "Occipital": "O", "Temporal": "T", "Cingulate": "C", "Insula": "I"}


def lobe_label(lobe: str) -> str:
    """'Frontal (F)'; anything that is not a lobe (such as '(none)') is returned unchanged."""
    return f"{lobe} ({LOBE_LETTER[lobe]})" if lobe in LOBE_LETTER else lobe


def region_label(region: str) -> str:
    """'superiorfrontal (F)'; anything that is not a Desikan–Killiany region is returned unchanged."""
    return f"{region} ({LOBE_LETTER[DK_REGIONS[region][0]]})" if region in DK_REGIONS else region
